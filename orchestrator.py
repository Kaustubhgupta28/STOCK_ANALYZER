"""
Phase 3 + 4: LangGraph orchestrator with synthesis.

Wires Phase 1 (data_layer), Phase 2 (sentiment_layer), and a final
reasoning step into one graph:

    START -> resolve -> [technical, fundamentals, sentiment] (parallel) -> synthesize -> END

The fan-out (resolve -> 3 parallel nodes) is a deterministic dispatch, not
an LLM-driven tool-picking agent — we always want all three analyses for
any ticker, so there's no decision to delegate to a model there. The LLM
enters at two points: sentiment scoring (Phase 2, cheap/fast Groq call)
and the final synthesize node (Phase 4, one larger-model reasoning call
that weighs all three signals into a Buy/Hold/Sell verdict).

Each node — including synthesize — is wrapped in try/except so one
failure (missing data, API error) doesn't crash the whole run; it shows
up under state["errors"] instead, and the rest of the pipeline still
produces output.
"""

from __future__ import annotations

import json
from typing import Optional, TypedDict

from groq import Groq
from langgraph.graph import END, START, StateGraph

import data_layer
import sentiment_layer


class AgentState(TypedDict, total=False):
    symbol: str
    market: str  # "auto" | "IN" | "US" — input only
    company_name: Optional[str]  # optional override for the news search query
    resolved_ticker: str
    technical: dict
    fundamentals: dict
    sentiment: dict
    verdict: dict
    errors: dict


SYNTHESIS_MODEL = "openai/gpt-oss-120b"

SYNTHESIS_SYSTEM_PROMPT = """You are a senior equity analyst. You will be given technical, fundamental, and news-sentiment data for one stock, gathered independently. Synthesize them into a single actionable view for a retail investor — don't just average the three signals mechanically; use judgment about which matters more given the context (e.g. strong fundamentals can outweigh short-term technical weakness; a stock in a strong uptrend with weak fundamentals may suit a short-term trade but not a long-term hold). If any data source is marked 'unavailable', factor that into your confidence — don't claim certainty you don't have.

Respond with ONLY a JSON object, no other text, no markdown fences:
{"recommendation": "Buy" | "Hold" | "Sell", "confidence": <float 0.0-1.0>, "time_horizon": "<e.g. Short-term (days-weeks) / Medium-term (months) / Long-term (1yr+)>", "reasoning": "<3-5 sentences citing specific numbers/signals from the technical, fundamental, AND sentiment data>", "key_risks": "<1-2 sentences on what could invalidate this call>", "data_quality_note": "<caveats about missing/limited data, or empty string if all three sources were available>"}"""


# ---------------------------------------------------------------------------
# Pure helpers (testable without network)
# ---------------------------------------------------------------------------

def derive_news_query(ticker: str) -> str:
    """Best-effort search query built from a raw ticker when no company_name
    is supplied. The 'stock' suffix biases Google News toward financial
    coverage rather than unrelated results sharing the same word."""
    base = ticker.split(".")[0]
    return f"{base} stock"


def news_market_from_ticker(resolved_ticker: str) -> str:
    """Infers the news region from an already-resolved ticker's suffix."""
    if resolved_ticker.endswith((".NS", ".BO")):
        return "IN"
    return "US"


def format_signals_for_prompt(state: dict) -> str:
    """Turns the graph state into a readable brief for the synthesis model.
    Pure string formatting — testable with any synthetic state dict."""
    ticker = state.get("resolved_ticker") or state.get("symbol", "UNKNOWN")
    errors = state.get("errors", {})
    lines = [f"Ticker: {ticker}", ""]

    technical = state.get("technical")
    if technical:
        lines += [
            "TECHNICAL ANALYSIS:",
            f"- Last price: {technical.get('last_price')} (1-day change: {technical.get('change_pct_1d')}%)",
            f"- RSI(14): {technical.get('rsi_14')} -> {technical.get('rsi_signal')}",
            f"- MACD: {technical.get('macd_signal')}",
            f"- Trend (price vs SMA50/200): {technical.get('trend')}",
            f"- Bollinger position: {technical.get('bollinger_position')}",
            f"- Volume: {technical.get('volume_signal')}",
        ]
    else:
        note = f" ({errors['technical']})" if errors.get("technical") else ""
        lines.append(f"TECHNICAL ANALYSIS: unavailable{note}")
    lines.append("")

    fundamentals = state.get("fundamentals")
    if fundamentals:
        lines += [
            "FUNDAMENTALS:",
            f"- Company: {fundamentals.get('company_name')} | Sector: {fundamentals.get('sector')}",
            f"- PE (trailing/forward): {fundamentals.get('pe_trailing')}/{fundamentals.get('pe_forward')}",
            f"- PEG: {fundamentals.get('peg_ratio')} | P/B: {fundamentals.get('price_to_book')}",
            f"- ROE: {fundamentals.get('return_on_equity')} | Profit margin: {fundamentals.get('profit_margin')}",
            f"- Debt/Equity: {fundamentals.get('debt_to_equity')} | Revenue growth YoY: {fundamentals.get('revenue_growth_yoy')}",
            f"- 52-week range: {fundamentals.get('week52_low')}-{fundamentals.get('week52_high')}",
            f"- Analyst recommendation: {fundamentals.get('analyst_recommendation')} | Target price: {fundamentals.get('target_mean_price')}",
        ]
    else:
        note = f" ({errors['fundamentals']})" if errors.get("fundamentals") else ""
        lines.append(f"FUNDAMENTALS: unavailable{note}")
    lines.append("")

    sentiment = state.get("sentiment")
    if sentiment:
        lines += [
            "NEWS SENTIMENT:",
            f"- Score: {sentiment.get('sentiment_score')} ({sentiment.get('sentiment_label')}) | Confidence: {sentiment.get('confidence')}",
            f"- Based on {sentiment.get('articles_analyzed')} articles",
            f"- Summary: {sentiment.get('summary')}",
        ]
    else:
        note = f" ({errors['sentiment']})" if errors.get("sentiment") else ""
        lines.append(f"NEWS SENTIMENT: unavailable{note}")

    return "\n".join(lines)


_VALID_RECOMMENDATIONS = {"Buy", "Hold", "Sell"}


def _parse_synthesis_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "recommendation": "Hold",
            "confidence": 0.0,
            "time_horizon": "N/A",
            "reasoning": "Could not parse synthesis model response.",
            "key_risks": "",
            "data_quality_note": "Synthesis model output was not valid JSON.",
            "raw_response": raw_text,
        }

    recommendation = data.get("recommendation", "Hold")
    if recommendation not in _VALID_RECOMMENDATIONS:
        recommendation = "Hold"
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.5))))

    return {
        "recommendation": recommendation,
        "confidence": round(confidence, 2),
        "time_horizon": data.get("time_horizon", ""),
        "reasoning": data.get("reasoning", ""),
        "key_risks": data.get("key_risks", ""),
        "data_quality_note": data.get("data_quality_note", ""),
    }


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def resolve_node(state: AgentState) -> dict:
    ticker = data_layer.resolve_ticker(state["symbol"], state.get("market", "auto"))
    return {"resolved_ticker": ticker}


def technical_node(state: AgentState) -> dict:
    ticker = state["resolved_ticker"]
    try:
        df = data_layer.fetch_ohlcv(ticker)
        result = data_layer.compute_technical_indicators(df)
        result["ticker"] = ticker
        return {"technical": result}
    except Exception as e:
        return {"errors": {**state.get("errors", {}), "technical": str(e)}}


def fundamentals_node(state: AgentState) -> dict:
    ticker = state["resolved_ticker"]
    try:
        info = data_layer.fetch_fundamentals_raw(ticker)
        result = data_layer.compute_fundamental_summary(info)
        result["ticker"] = ticker
        return {"fundamentals": result}
    except Exception as e:
        return {"errors": {**state.get("errors", {}), "fundamentals": str(e)}}


def sentiment_node(state: AgentState) -> dict:
    ticker = state["resolved_ticker"]
    query = state.get("company_name") or derive_news_query(ticker)
    market = news_market_from_ticker(ticker)
    try:
        result = sentiment_layer.get_sentiment_data(query, market=market)
        return {"sentiment": result}
    except Exception as e:
        return {"errors": {**state.get("errors", {}), "sentiment": str(e)}}


def synthesize_node(state: AgentState) -> dict:
    """Fan-in point: runs only after technical, fundamentals, AND sentiment
    have all finished (LangGraph waits for every incoming edge before
    scheduling a node). Calls the reasoning model once to weigh all three
    signals into a single verdict."""
    if not state.get("technical") and not state.get("fundamentals") and not state.get("sentiment"):
        return {
            "verdict": {
                "recommendation": "Hold",
                "confidence": 0.0,
                "time_horizon": "N/A",
                "reasoning": "No data could be retrieved from any of the three sources.",
                "key_risks": "Analysis could not be performed — verify the ticker symbol.",
                "data_quality_note": f"All data sources failed: {state.get('errors', {})}",
            }
        }

    prompt = format_signals_for_prompt(state)
    try:
        client = Groq()  # falls back to GROQ_API_KEY env var
        response = client.chat.completions.create(
            model=SYNTHESIS_MODEL,
            max_completion_tokens=600,
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        verdict = _parse_synthesis_json(response.choices[0].message.content)
        return {"verdict": verdict}
    except Exception as e:
        return {"errors": {**state.get("errors", {}), "synthesis": str(e)}}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("resolve", resolve_node)
    graph.add_node("technical", technical_node)
    graph.add_node("fundamentals", fundamentals_node)
    graph.add_node("sentiment", sentiment_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "resolve")
    # Fan-out: all three start as soon as resolve finishes, run concurrently
    graph.add_edge("resolve", "technical")
    graph.add_edge("resolve", "fundamentals")
    graph.add_edge("resolve", "sentiment")
    # Fan-in: synthesize only runs once all three branches complete
    graph.add_edge("technical", "synthesize")
    graph.add_edge("fundamentals", "synthesize")
    graph.add_edge("sentiment", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_analysis(symbol: str, market: str = "auto", company_name: str | None = None) -> dict:
    """Runs the full pipeline for one ticker and returns the combined
    state: {resolved_ticker, technical, fundamentals, sentiment, verdict,
    errors}."""
    graph = get_graph()
    initial_state: AgentState = {"symbol": symbol, "market": market}
    if company_name:
        initial_state["company_name"] = company_name
    return graph.invoke(initial_state)


if __name__ == "__main__":
    # Needs internet (Yahoo Finance + Google News) and ANTHROPIC_API_KEY
    # (for sentiment scoring) — won't run in a sandboxed env with no network.
    result = run_analysis("RELIANCE.NS")
    print(result)
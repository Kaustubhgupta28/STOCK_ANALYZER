"""
Phase 2: Sentiment layer for the stock analysis agent.

Same fetch/compute split as Phase 1:
- fetch_news_rss()                 -> network (Google News RSS)
- parse_feed_entries(), _build_rss_url()  -> pure, testable
- compute_sentiment_from_headlines() -> network (Groq API)
- _parse_sentiment_json()          -> pure, testable

Uses openai/gpt-oss-20b on Groq for sentiment scoring — it's a cheap,
fast classification task, no need to spend the bigger model's tokens on
it. The heavier reasoning model is reserved for Phase 4's synthesis node.
"""

from __future__ import annotations

import json
import urllib.parse
from typing import Literal

import feedparser
from groq import Groq

Market = Literal["IN", "US"]

DEFAULT_SENTIMENT_MODEL = "openai/gpt-oss-20b"

_REGION_PARAMS = {
    "IN": "hl=en-IN&gl=IN&ceid=IN:en",
    "US": "hl=en-US&gl=US&ceid=US:en",
}

SENTIMENT_SYSTEM_PROMPT = """You are a financial news sentiment analyst.

Given a list of recent news headlines about a company, assess the overall
sentiment they convey about its near-term outlook.

Respond with ONLY a JSON object, no other text, no markdown fences:
{"sentiment_score": <float -1.0 to 1.0>, "sentiment_label": "Bearish" | "Neutral" | "Bullish", "confidence": <float 0.0 to 1.0>, "summary": "<1-2 sentence reasoning citing specific themes from the headlines>"}

sentiment_score: -1.0 = very negative, 0.0 = neutral, 1.0 = very positive.
confidence: how clear-cut the signal is. Low confidence if headlines are
mixed, sparse, or mostly unrelated to business fundamentals (e.g. routine
stock-price-movement headlines with no real news)."""


# ---------------------------------------------------------------------------
# News: fetch (network)
# ---------------------------------------------------------------------------

def fetch_news_rss(query: str, market: Market = "US", max_articles: int = 8) -> list[dict]:
    """Fetches recent headlines for `query` from Google News RSS."""
    url = _build_rss_url(query, market)
    feed = feedparser.parse(
        url, request_headers={"User-Agent": "Mozilla/5.0 (compatible; StockAgent/1.0)"}
    )
    return parse_feed_entries(feed.entries, max_articles=max_articles)


# ---------------------------------------------------------------------------
# News: compute (pure — testable without network)
# ---------------------------------------------------------------------------

def _build_rss_url(query: str, market: Market = "US") -> str:
    encoded_query = urllib.parse.quote(query)
    region = _REGION_PARAMS.get(market, _REGION_PARAMS["US"])
    return f"https://news.google.com/rss/search?q={encoded_query}&{region}"


def parse_feed_entries(entries: list, max_articles: int = 8) -> list[dict]:
    """
    Normalizes feedparser entries (or any dict-like objects with the same
    shape) into a clean list of {title, link, published, source} dicts.
    Skips entries with no title.
    """
    articles = []
    for entry in entries[:max_articles]:
        title = (entry.get("title") or "").strip()
        if not title:
            continue
        source = ""
        src = entry.get("source")
        if isinstance(src, dict):
            source = src.get("title", "")
        articles.append(
            {
                "title": title,
                "link": entry.get("link", ""),
                "published": entry.get("published", ""),
                "source": source,
            }
        )
    return articles


def get_news_articles(query: str, market: Market = "US", max_articles: int = 8) -> list[dict]:
    """One-call convenience wrapper for the news side."""
    return fetch_news_rss(query, market=market, max_articles=max_articles)


# ---------------------------------------------------------------------------
# Sentiment: compute via Claude (network)
# ---------------------------------------------------------------------------

def compute_sentiment_from_headlines(
    headlines: list[str],
    api_key: str | None = None,
    model: str = DEFAULT_SENTIMENT_MODEL,
) -> dict:
    if not headlines:
        return {
            "sentiment_score": 0.0,
            "sentiment_label": "Neutral",
            "confidence": 0.0,
            "summary": "No recent headlines found.",
        }

    client = Groq(api_key=api_key)  # falls back to GROQ_API_KEY env var
    headline_list = "\n".join(f"- {h}" for h in headlines)

    response = client.chat.completions.create(
        model=model,
        max_completion_tokens=300,
        messages=[
            {"role": "system", "content": SENTIMENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Headlines:\n{headline_list}"},
        ],
    )
    raw_text = response.choices[0].message.content
    return _parse_sentiment_json(raw_text)


# ---------------------------------------------------------------------------
# Sentiment: parse model output (pure — testable without API calls)
# ---------------------------------------------------------------------------

def _parse_sentiment_json(raw_text: str) -> dict:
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
            "sentiment_score": 0.0,
            "sentiment_label": "Neutral",
            "confidence": 0.0,
            "summary": "Could not parse model response as JSON.",
            "raw_response": raw_text,
        }

    score = max(-1.0, min(1.0, float(data.get("sentiment_score", 0.0))))
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.5))))

    return {
        "sentiment_score": round(score, 2),
        "sentiment_label": data.get("sentiment_label", "Neutral"),
        "confidence": round(confidence, 2),
        "summary": data.get("summary", ""),
    }


# ---------------------------------------------------------------------------
# Combined convenience wrapper
# ---------------------------------------------------------------------------

def get_sentiment_data(
    query: str,
    market: Market = "US",
    max_articles: int = 8,
    api_key: str | None = None,
    model: str = DEFAULT_SENTIMENT_MODEL,
) -> dict:
    """
    Full pipeline: fetch news for `query` -> score sentiment via Claude.
    `query` should be a company name (e.g. "Reliance Industries"), not a
    ticker — news search works far better on names than on symbols.
    """
    articles = get_news_articles(query, market=market, max_articles=max_articles)
    headlines = [a["title"] for a in articles]
    result = compute_sentiment_from_headlines(headlines, api_key=api_key, model=model)
    result["query"] = query
    result["articles_analyzed"] = len(headlines)
    result["headlines"] = headlines
    return result


if __name__ == "__main__":
    # Quick manual smoke test (needs internet + ANTHROPIC_API_KEY env var set
    # — won't run in a sandboxed env with no network/key)
    print(get_sentiment_data("Reliance Industries", market="IN"))
    print(get_sentiment_data("Apple Inc", market="US"))
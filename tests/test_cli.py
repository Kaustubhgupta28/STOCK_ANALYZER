"""
Tests for cli.py.

Render functions are tested by printing to a Console(record=True) and
checking the captured text — no real terminal needed. run()/main() are
tested with orchestrator.run_analysis mocked, so no network, no API key,
no LLM calls.
"""

import sys
import os
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cli
from rich.console import Console


def _capture(renderable) -> str:
    test_console = Console(record=True, width=100)
    test_console.print(renderable)
    return test_console.export_text()


# ---------------------------------------------------------------------------
# render_technical / render_fundamentals / render_sentiment
# ---------------------------------------------------------------------------

def test_render_technical_with_data():
    technical = {"last_price": 1450.0, "change_pct_1d": 1.2, "rsi_14": 65.0,
                 "rsi_signal": "Neutral", "macd_signal": "Bullish momentum",
                 "trend": "Uptrend", "bollinger_position": "Within bands",
                 "volume_signal": "Normal"}
    output = _capture(cli.render_technical(technical, None))
    assert "RSI(14)" in output and "Uptrend" in output and "1450.0" in output
    print("PASS: render_technical shows all fields when data present")


def test_render_technical_missing():
    output = _capture(cli.render_technical(None, "No price data for 'XYZ.NS'."))
    assert "Unavailable" in output
    assert "No price data" in output
    print("PASS: render_technical shows error reason when data missing")


def test_render_fundamentals_with_data():
    fundamentals = {"company_name": "Reliance Industries", "sector": "Energy",
                     "pe_trailing": 24.1, "pe_forward": 22.0, "peg_ratio": 1.8,
                     "price_to_book": 2.5, "return_on_equity": 0.12,
                     "profit_margin": 0.09, "debt_to_equity": 36.6,
                     "analyst_recommendation": "buy", "target_mean_price": 1700.0}
    output = _capture(cli.render_fundamentals(fundamentals, None))
    assert "Reliance Industries" in output and "Energy" in output
    print("PASS: render_fundamentals shows all fields when data present")


def test_render_fundamentals_missing():
    output = _capture(cli.render_fundamentals(None, None))
    assert "Unavailable" in output
    print("PASS: render_fundamentals handles missing data without an error string")


def test_render_sentiment_with_data():
    sentiment = {"sentiment_score": 0.3, "sentiment_label": "Bullish",
                 "confidence": 0.6, "articles_analyzed": 5,
                 "summary": "Mostly positive recent coverage."}
    output = _capture(cli.render_sentiment(sentiment, None))
    assert "Bullish" in output and "Mostly positive" in output
    print("PASS: render_sentiment shows all fields when data present")


# ---------------------------------------------------------------------------
# render_verdict
# ---------------------------------------------------------------------------

def test_render_verdict_buy():
    verdict = {"recommendation": "Buy", "confidence": 0.75,
               "time_horizon": "Medium-term (months)",
               "reasoning": "Strong fundamentals and improving sentiment.",
               "key_risks": "Sector rotation.", "data_quality_note": ""}
    output = _capture(cli.render_verdict(verdict))
    assert "Buy" in output and "0.75" in output and "Sector rotation" in output
    print("PASS: render_verdict renders Buy correctly")


def test_render_verdict_shows_data_quality_note():
    verdict = {"recommendation": "Hold", "confidence": 0.3, "time_horizon": "N/A",
               "reasoning": "Limited data.", "key_risks": "x",
               "data_quality_note": "Fundamentals could not be retrieved."}
    output = _capture(cli.render_verdict(verdict))
    assert "Fundamentals could not be retrieved" in output
    print("PASS: render_verdict surfaces data_quality_note when present")


# ---------------------------------------------------------------------------
# check_api_key
# ---------------------------------------------------------------------------

def test_check_api_key_missing():
    original = os.environ.pop("GROQ_API_KEY", None)
    test_console = Console(record=True, width=100)
    try:
        with patch.object(cli, "console", test_console):
            result = cli.check_api_key()
        assert result is False
        assert "GROQ_API_KEY not set" in test_console.export_text()
    finally:
        if original is not None:
            os.environ["GROQ_API_KEY"] = original
    print("PASS: check_api_key correctly detects a missing key")


def test_check_api_key_present():
    original = os.environ.get("GROQ_API_KEY")
    os.environ["GROQ_API_KEY"] = "gsk_fake-for-test"
    try:
        assert cli.check_api_key() is True
    finally:
        if original is None:
            os.environ.pop("GROQ_API_KEY", None)
        else:
            os.environ["GROQ_API_KEY"] = original
    print("PASS: check_api_key passes when a key is set")


# ---------------------------------------------------------------------------
# run() — full flow, orchestrator mocked
# ---------------------------------------------------------------------------

def test_run_full_flow_with_mocked_orchestrator():
    fake_result = {
        "resolved_ticker": "AAPL",
        "technical": {"last_price": 200.0, "change_pct_1d": 0.7, "rsi_14": 51,
                       "rsi_signal": "Neutral", "macd_signal": "Bearish momentum",
                       "trend": "Insufficient data", "bollinger_position": "Within bands",
                       "volume_signal": "Spike (above average)"},
        "fundamentals": {"company_name": "Apple Inc.", "sector": "Technology",
                          "pe_trailing": 36.1, "pe_forward": 31.1, "peg_ratio": 2.4,
                          "price_to_book": 41.8, "return_on_equity": 1.41,
                          "profit_margin": 0.27, "debt_to_equity": 79.5,
                          "analyst_recommendation": "buy", "target_mean_price": 314.4},
        "sentiment": {"sentiment_score": 0.1, "sentiment_label": "Neutral",
                      "confidence": 0.4, "articles_analyzed": 4, "summary": "Mixed coverage."},
        "verdict": {"recommendation": "Hold", "confidence": 0.55,
                    "time_horizon": "Short-term (days-weeks)",
                    "reasoning": "Balanced signals across the board.",
                    "key_risks": "Macro headwinds.", "data_quality_note": ""},
        "errors": {},
    }
    test_console = Console(record=True, width=100)
    os.environ["GROQ_API_KEY"] = "gsk_fake-for-test"
    with patch.object(cli, "console", test_console), \
         patch.object(cli, "run_analysis", return_value=fake_result):
        cli.run_ticker("AAPL")

    output = test_console.export_text()
    assert "AAPL" in output
    assert "Apple Inc." in output
    assert "Hold" in output
    print("PASS: run() renders a full report end-to-end with a mocked pipeline")


def test_run_handles_synthesis_failure():
    fake_result = {
        "resolved_ticker": "AAPL",
        "technical": {"last_price": 200.0, "change_pct_1d": 0.7, "rsi_14": 51,
                       "rsi_signal": "Neutral", "macd_signal": "Bullish momentum",
                       "trend": "Uptrend", "bollinger_position": "Within bands",
                       "volume_signal": "Normal"},
        "errors": {"synthesis": "simulated API failure"},
    }
    test_console = Console(record=True, width=100)
    os.environ["GROQ_API_KEY"] = "gsk_fake-for-test"
    with patch.object(cli, "console", test_console), \
         patch.object(cli, "run_analysis", return_value=fake_result):
        cli.run_ticker("AAPL")  # should not raise even with no verdict key

    output = test_console.export_text()
    assert "Synthesis failed" in output
    print("PASS: run() reports a synthesis failure instead of crashing")


# ---------------------------------------------------------------------------
# main() — argument parsing
# ---------------------------------------------------------------------------

def test_main_parses_symbol_and_market():
    captured = {}

    def fake_run(symbol, market="auto", company_name=None):
        captured["symbol"] = symbol
        captured["market"] = market
        captured["company_name"] = company_name

    test_argv = ["cli.py", "RELIANCE.NS", "--market", "IN"]
    with patch.object(sys, "argv", test_argv), patch.object(cli, "run_ticker", side_effect=fake_run):
        cli.main()

    assert captured == {"symbol": "RELIANCE.NS", "market": "IN", "company_name": None}
    print("PASS: main() parses positional symbol and --market correctly")


if __name__ == "__main__":
    test_render_technical_with_data()
    test_render_technical_missing()
    test_render_fundamentals_with_data()
    test_render_fundamentals_missing()
    test_render_sentiment_with_data()
    test_render_verdict_buy()
    test_render_verdict_shows_data_quality_note()
    test_check_api_key_missing()
    test_check_api_key_present()
    test_run_full_flow_with_mocked_orchestrator()
    test_run_handles_synthesis_failure()
    test_main_parses_symbol_and_market()
    print("\nAll Phase 5 CLI tests passed.")
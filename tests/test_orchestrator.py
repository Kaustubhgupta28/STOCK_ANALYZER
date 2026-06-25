"""
Tests for orchestrator.py.

The pure helpers (derive_news_query, news_market_from_ticker) are tested
directly. The graph itself is tested by mocking the network-touching
functions in data_layer / sentiment_layer, so we can verify the LangGraph
wiring (parallel fan-out, state merging, per-node error isolation) without
any internet access or API key.
"""

import sys
import os
import json
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import orchestrator
import data_layer


def _fake_ohlcv(days: int = 60) -> pd.DataFrame:
    dates = pd.date_range(
        start=pd.Timestamp.today().normalize() - pd.tseries.offsets.BDay(days - 1),
        periods=days, freq="B",
    )
    close = 100 + np.cumsum(np.random.default_rng(1).normal(0, 1, days))
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99,
         "Close": close, "Volume": np.full(days, 1_000_000.0)},
        index=dates,
    )


def _fake_groq_client(payload: dict) -> MagicMock:
    """Mocks the Groq() client so synthesize_node doesn't make a real
    API call. payload is what the model would have replied with as JSON."""
    client = MagicMock()
    response = MagicMock()
    response.choices = [MagicMock(message=MagicMock(content=json.dumps(payload)))]
    client.chat.completions.create.return_value = response
    return client


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_derive_news_query_strips_suffix():
    assert orchestrator.derive_news_query("RELIANCE.NS") == "RELIANCE stock"
    assert orchestrator.derive_news_query("AAPL") == "AAPL stock"
    print("PASS: derive_news_query strips exchange suffix")


def test_news_market_from_ticker():
    assert orchestrator.news_market_from_ticker("RELIANCE.NS") == "IN"
    assert orchestrator.news_market_from_ticker("TCS.BO") == "IN"
    assert orchestrator.news_market_from_ticker("AAPL") == "US"
    print("PASS: news_market_from_ticker infers region correctly")


# ---------------------------------------------------------------------------
# Graph wiring (mocked network calls)
# ---------------------------------------------------------------------------

def test_graph_parallel_fanout_all_succeed():
    fake_info = {
        "longName": "Reliance Industries", "currentPrice": 1450.0,
        "sector": "Energy", "trailingPE": 24.1,
    }
    fake_sentiment = {
        "sentiment_score": 0.3, "sentiment_label": "Bullish",
        "confidence": 0.6, "summary": "Mixed but mostly positive coverage.",
        "query": "RELIANCE stock", "articles_analyzed": 5, "headlines": ["..."],
    }

    with patch.object(data_layer, "resolve_ticker", return_value="RELIANCE.NS"), \
         patch.object(data_layer, "fetch_ohlcv", return_value=_fake_ohlcv()), \
         patch.object(data_layer, "fetch_fundamentals_raw", return_value=fake_info), \
         patch("sentiment_layer.get_sentiment_data", return_value=fake_sentiment), \
         patch.object(orchestrator, "Groq", return_value=_fake_groq_client(
             {"recommendation": "Buy", "confidence": 0.7, "time_horizon": "Medium-term (months)",
              "reasoning": "Positive across all three signals.", "key_risks": "Valuation risk.",
              "data_quality_note": ""})):
        result = orchestrator.run_analysis("RELIANCE.NS")

    assert result["resolved_ticker"] == "RELIANCE.NS"
    assert "technical" in result and result["technical"]["ticker"] == "RELIANCE.NS"
    assert "fundamentals" in result and result["fundamentals"]["company_name"] == "Reliance Industries"
    assert "sentiment" in result and result["sentiment"]["sentiment_label"] == "Bullish"
    assert result["verdict"]["recommendation"] == "Buy"
    assert not result.get("errors")
    print("PASS: all three branches + synthesis populate state when everything succeeds")


def test_graph_isolates_single_node_failure():
    """If fundamentals fails (e.g. thinly-covered stock), technical and
    sentiment should still come through — the whole run shouldn't crash."""
    fake_sentiment = {
        "sentiment_score": 0.0, "sentiment_label": "Neutral",
        "confidence": 0.2, "summary": "Sparse coverage.",
        "query": "XYZ stock", "articles_analyzed": 1, "headlines": ["..."],
    }

    with patch.object(data_layer, "resolve_ticker", return_value="XYZ.NS"), \
         patch.object(data_layer, "fetch_ohlcv", return_value=_fake_ohlcv()), \
         patch.object(data_layer, "fetch_fundamentals_raw", side_effect=ValueError("No fundamentals data for 'XYZ.NS'.")), \
         patch("sentiment_layer.get_sentiment_data", return_value=fake_sentiment), \
         patch.object(orchestrator, "Groq", return_value=_fake_groq_client(
             {"recommendation": "Hold", "confidence": 0.3, "time_horizon": "N/A",
              "reasoning": "Fundamentals unavailable, limited basis for a call.",
              "key_risks": "Missing fundamental data.",
              "data_quality_note": "Fundamentals could not be retrieved."})):
        result = orchestrator.run_analysis("XYZ.NS")

    assert "technical" in result  # succeeded despite fundamentals failing
    assert "sentiment" in result  # succeeded despite fundamentals failing
    assert "fundamentals" not in result
    assert "fundamentals" in result.get("errors", {})
    assert "No fundamentals data" in result["errors"]["fundamentals"]
    assert result["verdict"]["recommendation"] == "Hold"  # synthesis still ran on partial data
    print("PASS: single-node failure isolated, synthesis still runs on partial data ->", result["errors"])


def test_graph_uses_explicit_company_name_when_given():
    captured_query = {}

    def fake_get_sentiment_data(query, market="US", **kwargs):
        captured_query["query"] = query
        return {"sentiment_score": 0.0, "sentiment_label": "Neutral",
                "confidence": 0.5, "summary": "", "query": query,
                "articles_analyzed": 0, "headlines": []}

    with patch.object(data_layer, "resolve_ticker", return_value="AAPL"), \
         patch.object(data_layer, "fetch_ohlcv", return_value=_fake_ohlcv()), \
         patch.object(data_layer, "fetch_fundamentals_raw", return_value={"longName": "Apple Inc."}), \
         patch("sentiment_layer.get_sentiment_data", side_effect=fake_get_sentiment_data), \
         patch.object(orchestrator, "Groq", return_value=_fake_groq_client(
             {"recommendation": "Hold", "confidence": 0.5, "time_horizon": "N/A",
              "reasoning": "x", "key_risks": "x", "data_quality_note": ""})):
        orchestrator.run_analysis("AAPL", company_name="Apple Inc.")

    assert captured_query["query"] == "Apple Inc."  # explicit override used, not derived query
    print("PASS: explicit company_name overrides the derived ticker-based query")


if __name__ == "__main__":
    test_derive_news_query_strips_suffix()
    test_news_market_from_ticker()
    test_graph_parallel_fanout_all_succeed()
    test_graph_isolates_single_node_failure()
    test_graph_uses_explicit_company_name_when_given()
    print("\nAll Phase 3 orchestrator tests passed.")
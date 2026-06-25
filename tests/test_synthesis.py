"""
Tests for the Phase 4 synthesis pieces in orchestrator.py:
format_signals_for_prompt() and _parse_synthesis_json() (pure), plus two
behavioral edge cases for synthesize_node — skipping the API call entirely
when there's no data, and gracefully catching a synthesis-call failure.
"""

import sys
import os
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import orchestrator


# ---------------------------------------------------------------------------
# format_signals_for_prompt — pure
# ---------------------------------------------------------------------------

def test_format_signals_includes_all_three_sections():
    state = {
        "resolved_ticker": "AAPL",
        "technical": {"last_price": 200.0, "change_pct_1d": 1.2, "rsi_14": 55,
                       "rsi_signal": "Neutral", "macd_signal": "Bullish momentum",
                       "trend": "Uptrend", "bollinger_position": "Within bands",
                       "volume_signal": "Normal"},
        "fundamentals": {"company_name": "Apple Inc.", "sector": "Technology",
                          "pe_trailing": 30, "pe_forward": 28, "peg_ratio": 2.0,
                          "price_to_book": 40, "return_on_equity": 1.4,
                          "profit_margin": 0.27, "debt_to_equity": 80,
                          "revenue_growth_yoy": 0.1, "week52_low": 180,
                          "week52_high": 220, "analyst_recommendation": "buy",
                          "target_mean_price": 230},
        "sentiment": {"sentiment_score": 0.4, "sentiment_label": "Bullish",
                      "confidence": 0.7, "articles_analyzed": 6,
                      "summary": "Mostly positive product coverage."},
    }
    prompt = orchestrator.format_signals_for_prompt(state)
    assert "TECHNICAL ANALYSIS:" in prompt
    assert "FUNDAMENTALS:" in prompt
    assert "NEWS SENTIMENT:" in prompt
    assert "AAPL" in prompt
    assert "Uptrend" in prompt
    assert "Apple Inc." in prompt
    assert "Bullish" in prompt
    print("PASS: prompt includes all three sections with real values")


def test_format_signals_marks_missing_source_with_error():
    state = {
        "resolved_ticker": "XYZ.NS",
        "technical": {"last_price": 50.0, "change_pct_1d": 0, "rsi_14": 50,
                       "rsi_signal": "Neutral", "macd_signal": "Neutral",
                       "trend": "Sideways / mixed", "bollinger_position": "Within bands",
                       "volume_signal": "Normal"},
        "sentiment": {"sentiment_score": 0.0, "sentiment_label": "Neutral",
                      "confidence": 0.1, "articles_analyzed": 0, "summary": "No coverage."},
        "errors": {"fundamentals": "No fundamentals data for 'XYZ.NS'."},
    }
    prompt = orchestrator.format_signals_for_prompt(state)
    assert "FUNDAMENTALS: unavailable" in prompt
    assert "No fundamentals data for 'XYZ.NS'." in prompt
    print("PASS: missing source clearly flagged with its error reason")


# ---------------------------------------------------------------------------
# _parse_synthesis_json — pure
# ---------------------------------------------------------------------------

def test_parse_synthesis_json_clean():
    raw = '{"recommendation": "Buy", "confidence": 0.75, "time_horizon": "Medium-term (months)", "reasoning": "Strong momentum and fundamentals.", "key_risks": "Sector rotation.", "data_quality_note": ""}'
    result = orchestrator._parse_synthesis_json(raw)
    assert result["recommendation"] == "Buy"
    assert result["confidence"] == 0.75
    print("PASS: clean synthesis JSON parsed ->", result)


def test_parse_synthesis_json_rejects_invalid_recommendation():
    raw = '{"recommendation": "Strong Buy", "confidence": 0.9, "time_horizon": "x", "reasoning": "x", "key_risks": "x", "data_quality_note": ""}'
    result = orchestrator._parse_synthesis_json(raw)
    assert result["recommendation"] == "Hold"  # not in {Buy, Hold, Sell} -> safe default
    print("PASS: invalid recommendation label defaults to Hold")


def test_parse_synthesis_json_clamps_confidence():
    raw = '{"recommendation": "Sell", "confidence": 5.0, "time_horizon": "x", "reasoning": "x", "key_risks": "x", "data_quality_note": ""}'
    result = orchestrator._parse_synthesis_json(raw)
    assert result["confidence"] == 1.0
    print("PASS: out-of-bounds confidence clamped")


def test_parse_synthesis_json_handles_malformed():
    result = orchestrator._parse_synthesis_json("not valid json at all")
    assert result["recommendation"] == "Hold"
    assert result["confidence"] == 0.0
    assert "raw_response" in result
    print("PASS: malformed synthesis output handled gracefully")


# ---------------------------------------------------------------------------
# synthesize_node behavior
# ---------------------------------------------------------------------------

def test_synthesize_node_skips_api_call_when_all_sources_failed():
    """No technical, no fundamentals, no sentiment in state -> should
    return a 'no data' verdict WITHOUT ever touching the Anthropic client."""
    state = {"resolved_ticker": "FAKE.NS",
             "errors": {"technical": "x", "fundamentals": "y", "sentiment": "z"}}

    with patch.object(orchestrator, "Groq") as mock_groq_cls:
        result = orchestrator.synthesize_node(state)

    mock_groq_cls.assert_not_called()  # API never touched — saved a wasted call
    assert result["verdict"]["recommendation"] == "Hold"
    assert result["verdict"]["confidence"] == 0.0
    print("PASS: synthesize_node short-circuits and skips the API call when all sources failed")


def test_synthesize_node_catches_api_failure():
    """If the Anthropic call itself raises (auth error, rate limit, etc),
    synthesize_node should capture it under errors, not crash."""
    state = {"resolved_ticker": "AAPL", "technical": {"last_price": 200}}

    broken_client = MagicMock()
    broken_client.chat.completions.create.side_effect = RuntimeError("simulated API failure")

    with patch.object(orchestrator, "Groq", return_value=broken_client):
        result = orchestrator.synthesize_node(state)

    assert "verdict" not in result
    assert "synthesis" in result.get("errors", {})
    assert "simulated API failure" in result["errors"]["synthesis"]
    print("PASS: synthesis API failure caught gracefully ->", result["errors"])


if __name__ == "__main__":
    test_format_signals_includes_all_three_sections()
    test_format_signals_marks_missing_source_with_error()
    test_parse_synthesis_json_clean()
    test_parse_synthesis_json_rejects_invalid_recommendation()
    test_parse_synthesis_json_clamps_confidence()
    test_parse_synthesis_json_handles_malformed()
    test_synthesize_node_skips_api_call_when_all_sources_failed()
    test_synthesize_node_catches_api_failure()
    print("\nAll Phase 4 synthesis tests passed.")
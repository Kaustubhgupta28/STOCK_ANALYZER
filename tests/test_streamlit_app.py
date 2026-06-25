"""
Tests for streamlit_app.py using Streamlit's built-in headless testing
framework (AppTest) — no real browser, no `streamlit run` needed.

orchestrator.run_analysis is mocked, so these run with no internet and no
GROQ_API_KEY required for the actual analysis call (a key still needs to
be present in os.environ for the app's own upfront check to pass, but we
set a fake one for that).
"""

import sys
import os
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from streamlit.testing.v1 import AppTest
import orchestrator

APP_PATH = os.path.join(os.path.dirname(__file__), "..", "streamlit_app.py")

FAKE_RESULT = {
    "resolved_ticker": "AAPL",
    "technical": {"last_price": 200.0, "change_pct_1d": 0.7, "rsi_14": 51,
                   "rsi_signal": "Neutral", "macd_signal": "Bullish momentum",
                   "trend": "Uptrend", "bollinger_position": "Within bands",
                   "volume_signal": "Normal"},
    "fundamentals": {"company_name": "Apple Inc.", "sector": "Technology",
                      "pe_trailing": 30.0, "pe_forward": 28.0, "peg_ratio": 2.0,
                      "return_on_equity": 1.4, "analyst_recommendation": "buy",
                      "target_mean_price": 230.0},
    "sentiment": {"sentiment_score": 0.3, "sentiment_label": "Bullish",
                  "confidence": 0.6, "articles_analyzed": 5,
                  "summary": "Mostly positive recent coverage."},
    "verdict": {"recommendation": "Buy", "confidence": 0.7,
                "time_horizon": "Medium-term (months)",
                "reasoning": "Strong fundamentals and bullish momentum align.",
                "key_risks": "Valuation risk.", "data_quality_note": ""},
    "errors": {},
}


def _set_fake_key():
    os.environ["GROQ_API_KEY"] = "gsk_fake-for-test"


def _clear_key():
    os.environ.pop("GROQ_API_KEY", None)


# ---------------------------------------------------------------------------

def test_app_shows_error_when_key_missing():
    _clear_key()
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert len(at.error) == 1
    assert "GROQ_API_KEY not set" in at.error[0].value
    # Form should never render — st.stop() was called before it
    assert len(at.text_input) == 0
    print("PASS: app shows a clear error and halts when GROQ_API_KEY is missing")


def test_app_renders_form_when_key_present():
    _set_fake_key()
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert len(at.error) == 0
    assert at.text_input(key="symbol_input") is not None
    assert at.selectbox(key="market_select") is not None
    assert at.button[0] is not None
    print("PASS: form renders correctly when a key is present")


def test_app_warns_on_empty_symbol_submit():
    _set_fake_key()
    at = AppTest.from_file(APP_PATH)
    at.run()
    at.button[0].click().run()
    assert len(at.warning) == 1
    assert "Enter a ticker symbol" in at.warning[0].value
    print("PASS: submitting with no symbol shows a warning instead of crashing")


def test_app_full_flow_with_mocked_analysis():
    _set_fake_key()
    with patch.object(orchestrator, "run_analysis", return_value=FAKE_RESULT):
        at = AppTest.from_file(APP_PATH)
        at.run()
        at.text_input(key="symbol_input").input("AAPL").run()
        at.button[0].click().run()

    assert not at.exception, f"App raised: {at.exception}"
    all_markdown = " ".join(m.value for m in at.markdown)
    assert "Buy" in all_markdown
    assert any("AAPL" in s.value for s in at.subheader)
    print("PASS: full analyze flow renders verdict + ticker with a mocked pipeline")


def test_app_shows_unavailable_for_missing_source():
    _set_fake_key()
    partial_result = {
        "resolved_ticker": "XYZ.NS",
        "technical": FAKE_RESULT["technical"],
        "sentiment": FAKE_RESULT["sentiment"],
        "verdict": FAKE_RESULT["verdict"],
        "errors": {"fundamentals": "No fundamentals data for 'XYZ.NS'."},
    }
    with patch.object(orchestrator, "run_analysis", return_value=partial_result):
        at = AppTest.from_file(APP_PATH)
        at.run()
        at.text_input(key="symbol_input").input("XYZ.NS").run()
        at.button[0].click().run()

    assert not at.exception, f"App raised: {at.exception}"
    assert len(at.warning) >= 1
    assert any("No fundamentals data" in w.value for w in at.warning)
    print("PASS: missing data source shown as a warning with its reason, app doesn't crash")


def test_app_shows_synthesis_error_without_crashing():
    _set_fake_key()
    no_verdict_result = {
        "resolved_ticker": "AAPL",
        "technical": FAKE_RESULT["technical"],
        "errors": {"synthesis": "simulated API failure"},
    }
    with patch.object(orchestrator, "run_analysis", return_value=no_verdict_result):
        at = AppTest.from_file(APP_PATH)
        at.run()
        at.text_input(key="symbol_input").input("AAPL").run()
        at.button[0].click().run()

    assert not at.exception, f"App raised: {at.exception}"
    assert len(at.error) >= 1
    assert any("Synthesis failed" in e.value for e in at.error)
    print("PASS: synthesis failure (no verdict key) reported cleanly, no crash")


if __name__ == "__main__":
    test_app_shows_error_when_key_missing()
    test_app_renders_form_when_key_present()
    test_app_warns_on_empty_symbol_submit()
    test_app_full_flow_with_mocked_analysis()
    test_app_shows_unavailable_for_missing_source()
    test_app_shows_synthesis_error_without_crashing()
    print("\nAll Streamlit dashboard tests passed.")
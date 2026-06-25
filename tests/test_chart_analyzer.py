"""
Tests for chart_analyzer.py pure functions.
No network or GROQ_API_KEY needed — tests cover:
  - _get_media_type() — filename -> MIME type mapping
  - _encode_image()   — bytes -> base64 data-URI
  - _safe_parse_json() — model output parsing (clean, fenced, malformed)
  - analyze_chart()   — Groq vision client fully mocked, both branches tested
"""

import sys, os, json
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import chart_analyzer


def test_get_media_type():
    assert chart_analyzer._get_media_type("chart.png") == "image/png"
    assert chart_analyzer._get_media_type("chart.jpg") == "image/jpeg"
    assert chart_analyzer._get_media_type("chart.jpeg") == "image/jpeg"
    assert chart_analyzer._get_media_type("chart.webp") == "image/webp"
    assert chart_analyzer._get_media_type("chart.unknown") == "image/png"  # safe default
    print("PASS: _get_media_type handles all expected extensions + unknown fallback")


def test_encode_image_produces_data_uri():
    fake_bytes = b"fake image bytes"
    uri = chart_analyzer._encode_image(fake_bytes, "image/png")
    assert uri.startswith("data:image/png;base64,")
    import base64
    decoded = base64.b64decode(uri.split(",")[1])
    assert decoded == fake_bytes
    print("PASS: _encode_image produces correct base64 data-URI")


def test_safe_parse_json_clean():
    raw = '{"direction": "Bullish", "confidence": 0.75, "next_candles_expected": "Green (Up)", "reasoning": "Strong uptrend.", "key_levels_to_watch": "1400", "invalidation": "Break below 1350"}'
    result = chart_analyzer._safe_parse_json(raw)
    assert result["direction"] == "Bullish"
    assert result["confidence"] == 0.75
    print("PASS: _safe_parse_json handles clean JSON")


def test_safe_parse_json_with_markdown_fence():
    raw = '```json\n{"direction": "Bearish", "confidence": 0.6}\n```'
    result = chart_analyzer._safe_parse_json(raw)
    assert result["direction"] == "Bearish"
    print("PASS: _safe_parse_json strips markdown fences")


def test_safe_parse_json_malformed():
    raw = "Sorry I cannot analyze this image."
    result = chart_analyzer._safe_parse_json(raw)
    assert result["parse_error"] is True
    assert "raw_response" in result
    print("PASS: _safe_parse_json returns parse_error dict on malformed input")


def _fake_groq_vision_client(patterns_payload: dict, prediction_payload: dict) -> MagicMock:
    """Mocks Groq() so both vision calls return fake but valid JSON responses."""
    client = MagicMock()
    call_count = [0]

    def fake_create(**kwargs):
        response = MagicMock()
        if call_count[0] == 0:
            response.choices = [MagicMock(message=MagicMock(content=json.dumps(patterns_payload)))]
        else:
            response.choices = [MagicMock(message=MagicMock(content=json.dumps(prediction_payload)))]
        call_count[0] += 1
        return response

    client.chat.completions.create.side_effect = fake_create
    return client


def test_analyze_chart_full_flow():
    fake_patterns = {
        "pattern_count": 1,
        "pattern_1_name": "Bullish Engulfing",
        "pattern_1_type": "Bullish",
        "pattern_1_location": "recent 2 candles",
        "pattern_1_signal": "Potential reversal to upside.",
        "pattern_1_strength": "Strong",
        "trend": "Downtrend",
        "support_resistance": "Support at 1300",
        "volume_observation": "Rising volume on last candle"
    }
    fake_prediction = {
        "direction": "Bullish", "confidence": 0.7,
        "next_candles_expected": "Green (Up)",
        "reasoning": "Bullish engulfing at support with volume confirmation.",
        "key_levels_to_watch": "1300 support, 1350 resistance",
        "invalidation": "Close below 1300"
    }

    with patch.object(chart_analyzer, "Groq",
                      return_value=_fake_groq_vision_client(fake_patterns, fake_prediction)):
        result = chart_analyzer.analyze_chart(b"fake image bytes", filename="chart.png")

    assert result["patterns_data"]["patterns"][0]["name"] == "Bullish Engulfing"
    assert result["prediction_data"]["direction"] == "Bullish"
    assert result["prediction_data"]["confidence"] == 0.7
    print("PASS: analyze_chart full flow with mocked vision calls ->", result["prediction_data"]["direction"])


def test_analyze_chart_handles_api_failure_gracefully():
    broken_client = MagicMock()
    broken_client.chat.completions.create.side_effect = RuntimeError("simulated API failure")

    with patch.object(chart_analyzer, "Groq", return_value=broken_client):
        result = chart_analyzer.analyze_chart(b"fake image bytes", filename="chart.png")

    assert "error" in result["patterns_data"]
    assert "error" in result["prediction_data"]
    assert "simulated API failure" in result["patterns_data"]["error"]
    print("PASS: analyze_chart gracefully captures API failures without crashing")


if __name__ == "__main__":
    test_get_media_type()
    test_encode_image_produces_data_uri()
    test_safe_parse_json_clean()
    test_safe_parse_json_with_markdown_fence()
    test_safe_parse_json_malformed()
    test_analyze_chart_full_flow()
    test_analyze_chart_handles_api_failure_gracefully()
    print("\nAll chart analyzer tests passed.")
"""
Chart Analyzer — candlestick pattern recognition + directional prediction.

Uses Groq's vision model (meta-llama/llama-4-scout-17b-16e-instruct) to:
  1. Identify ALL candlestick patterns visible in the uploaded chart screenshot.
  2. Give a short-term directional prediction (bullish/bearish) with reasoning.

Two separate API calls are made:
  - pattern_call : structured list of every pattern found, with exact location
                   on the chart and what it signals.
  - prediction_call : overall bias (Up/Down/Neutral), confidence, key reasons.

Both are pure vision — no ticker or numerical data required. The user just
uploads a screenshot of any candlestick chart (TradingView, Zerodha, etc).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from groq import Groq

VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

PATTERN_SYSTEM_PROMPT = """You are an expert technical analyst. Analyse this candlestick chart image carefully.

Identify every candlestick pattern you can see. Also note the overall trend, support/resistance levels, and volume.

You MUST respond with ONLY a single valid JSON object. No text before or after. No markdown. No backticks.
Use only simple string values — no arrays of objects. Example of the exact format required:

{"pattern_1_name":"Bearish Engulfing","pattern_1_type":"Bearish","pattern_1_location":"last 2 candles","pattern_1_signal":"Reversal to downside","pattern_1_strength":"Strong","pattern_2_name":"Doji","pattern_2_type":"Neutral","pattern_2_location":"mid chart","pattern_2_signal":"Indecision","pattern_2_strength":"Moderate","pattern_count":2,"trend":"Downtrend","support_resistance":"Support at 1300, Resistance at 1400","volume_observation":"Volume spike at reversal"}

If only 1 pattern found use pattern_count:1. If none found use pattern_count:0. Always include trend, support_resistance, volume_observation."""

PREDICTION_SYSTEM_PROMPT = """You are a senior technical analyst. Look at this candlestick chart carefully.

Give your honest short-term directional call based purely on what you see in the chart.

You MUST respond with ONLY a single valid JSON object. No text before or after. No markdown. No backticks. Example format:

{"direction":"Bullish","confidence":0.7,"next_candles_expected":"Green (Up)","reasoning":"Price is above SMA20 and SMA50 with bullish candles forming higher lows. Volume is increasing on up days.","key_levels_to_watch":"SMA20 at 1350, Resistance at 1400","invalidation":"Close below SMA50 would cancel bullish call"}

direction must be exactly one of: Bullish, Bearish, Neutral. confidence between 0.0 and 1.0."""


def _encode_image(image_bytes: bytes, media_type: str = "image/png") -> str:
    """Returns a base64 data-URI string ready for Groq's image_url content type."""
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{media_type};base64,{b64}"


def _call_vision(client: Groq, system_prompt: str, image_data_uri: str, max_tokens: int = 1000) -> str:
    """Single Groq vision API call. Returns raw text."""
    response = client.chat.completions.create(
        model=VISION_MODEL,
        max_completion_tokens=max_tokens,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": system_prompt},
                    {"type": "image_url", "image_url": {"url": image_data_uri}},
                ],
            }
        ],
    )
    return response.choices[0].message.content


def _safe_parse_json(raw: str) -> dict:
    """Strips markdown fences if present, then parses JSON. Returns raw on failure."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"parse_error": True, "raw_response": raw}


def _get_media_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {"jpg": "image/jpeg", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".webp": "image/webp"}.get(ext, "image/png")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _extract_patterns_from_flat(data: dict) -> list[dict]:
    """Converts the flat pattern_1_name / pattern_2_name format into a list of dicts."""
    patterns = []
    count = int(data.get("pattern_count", 0))
    for i in range(1, count + 1):
        name = data.get(f"pattern_{i}_name", "")
        if name:
            patterns.append({
                "name": name,
                "type": data.get(f"pattern_{i}_type", "Neutral"),
                "location": data.get(f"pattern_{i}_location", ""),
                "signal": data.get(f"pattern_{i}_signal", ""),
                "strength": data.get(f"pattern_{i}_strength", ""),
            })
    return patterns


def analyze_chart(
    image_bytes: bytes,
    filename: str = "chart.png",
    api_key: str | None = None,
) -> dict:
    """
    Full chart analysis pipeline:
      1. Pattern recognition — every candlestick pattern visible.
      2. Directional prediction — bullish/bearish bias with reasoning.

    Args:
        image_bytes : raw bytes of the uploaded chart image.
        filename    : original filename (used to infer media type).
        api_key     : Groq API key (falls back to GROQ_API_KEY env var).

    Returns a dict with keys: patterns_data, prediction_data, error (if any).
    """
    client = Groq(api_key=api_key)
    media_type = _get_media_type(filename)
    data_uri = _encode_image(image_bytes, media_type)

    result = {}

    try:
        raw_patterns = _call_vision(client, PATTERN_SYSTEM_PROMPT, data_uri, max_tokens=1000)
        pdata = _safe_parse_json(raw_patterns)
        pdata["patterns"] = _extract_patterns_from_flat(pdata)
        result["patterns_data"] = pdata
    except Exception as e:
        result["patterns_data"] = {"error": str(e)}

    try:
        raw_prediction = _call_vision(client, PREDICTION_SYSTEM_PROMPT, data_uri, max_tokens=500)
        result["prediction_data"] = _safe_parse_json(raw_prediction)
    except Exception as e:
        result["prediction_data"] = {"error": str(e)}

    return result


if __name__ == "__main__":
    # Quick test with a local file — needs GROQ_API_KEY set
    import sys
    if len(sys.argv) < 2:
        print("Usage: python chart_analyzer.py path/to/chart.png")
        sys.exit(1)
    with open(sys.argv[1], "rb") as f:
        img = f.read()
    result = analyze_chart(img, filename=sys.argv[1])
    print(json.dumps(result, indent=2))
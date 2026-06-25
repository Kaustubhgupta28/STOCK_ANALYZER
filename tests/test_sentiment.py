"""
Tests for the pure functions in sentiment_layer.py.
No network or ANTHROPIC_API_KEY needed — these test URL building, RSS entry
parsing, and model-output parsing with synthetic inputs.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sentiment_layer import _build_rss_url, parse_feed_entries, _parse_sentiment_json


def test_build_rss_url_india():
    url = _build_rss_url("Reliance Industries", market="IN")
    assert "hl=en-IN" in url and "gl=IN" in url
    assert "Reliance" in url or "Reliance%20Industries" in url
    print("PASS: India RSS url ->", url)


def test_build_rss_url_us():
    url = _build_rss_url("Apple Inc", market="US")
    assert "hl=en-US" in url and "gl=US" in url
    print("PASS: US RSS url ->", url)


def test_build_rss_url_encodes_special_chars():
    url = _build_rss_url("AT&T", market="US")
    assert "&T" not in url.split("q=")[1].split("&hl")[0]  # raw & must be encoded
    print("PASS: special characters encoded ->", url)


def test_parse_feed_entries_basic():
    fake_entries = [
        {"title": "Company beats earnings estimates", "link": "http://x.com/1",
         "published": "Fri, 20 Jun 2026", "source": {"title": "Reuters"}},
        {"title": "  Stock rallies on strong guidance  ", "link": "http://x.com/2",
         "published": "Fri, 20 Jun 2026"},
    ]
    result = parse_feed_entries(fake_entries, max_articles=8)
    assert len(result) == 2
    assert result[0]["source"] == "Reuters"
    assert result[1]["title"] == "Stock rallies on strong guidance"  # whitespace trimmed
    assert result[1]["source"] == ""  # missing source -> empty string, not crash
    print("PASS: feed entry parsing ->", result)


def test_parse_feed_entries_skips_empty_titles():
    fake_entries = [{"title": "", "link": "x"}, {"title": "Real headline", "link": "y"}]
    result = parse_feed_entries(fake_entries)
    assert len(result) == 1
    assert result[0]["title"] == "Real headline"
    print("PASS: empty-title entries skipped")


def test_parse_feed_entries_respects_max_articles():
    fake_entries = [{"title": f"Headline {i}", "link": "x"} for i in range(20)]
    result = parse_feed_entries(fake_entries, max_articles=5)
    assert len(result) == 5
    print("PASS: max_articles limit respected")


def test_parse_sentiment_json_clean():
    raw = '{"sentiment_score": 0.6, "sentiment_label": "Bullish", "confidence": 0.8, "summary": "Strong earnings beat."}'
    result = _parse_sentiment_json(raw)
    assert result["sentiment_score"] == 0.6
    assert result["sentiment_label"] == "Bullish"
    print("PASS: clean JSON parsed ->", result)


def test_parse_sentiment_json_with_markdown_fence():
    raw = '```json\n{"sentiment_score": -0.4, "sentiment_label": "Bearish", "confidence": 0.7, "summary": "Layoffs announced."}\n```'
    result = _parse_sentiment_json(raw)
    assert result["sentiment_score"] == -0.4
    assert result["sentiment_label"] == "Bearish"
    print("PASS: markdown-fenced JSON parsed ->", result)


def test_parse_sentiment_json_clamps_out_of_bounds_score():
    raw = '{"sentiment_score": 2.5, "sentiment_label": "Bullish", "confidence": 1.4, "summary": "x"}'
    result = _parse_sentiment_json(raw)
    assert result["sentiment_score"] == 1.0  # clamped to max
    assert result["confidence"] == 1.0  # clamped to max
    print("PASS: out-of-bounds values clamped ->", result)


def test_parse_sentiment_json_handles_malformed_input():
    raw = "Sorry, I cannot provide a JSON response right now."
    result = _parse_sentiment_json(raw)
    assert result["sentiment_label"] == "Neutral"
    assert result["sentiment_score"] == 0.0
    assert "raw_response" in result
    print("PASS: malformed model output handled gracefully")


if __name__ == "__main__":
    test_build_rss_url_india()
    test_build_rss_url_us()
    test_build_rss_url_encodes_special_chars()
    test_parse_feed_entries_basic()
    test_parse_feed_entries_skips_empty_titles()
    test_parse_feed_entries_respects_max_articles()
    test_parse_sentiment_json_clean()
    test_parse_sentiment_json_with_markdown_fence()
    test_parse_sentiment_json_clamps_out_of_bounds_score()
    test_parse_sentiment_json_handles_malformed_input()
    print("\nAll Phase 2 compute-layer tests passed.")

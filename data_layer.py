"""
Phase 1: Data layer for the stock analysis agent.

Design principle: fetch functions (network) are kept separate from compute
functions (pure). This means the indicator math can be unit-tested with
synthetic data, with no internet connection required.

Works for both Indian (NSE/BSE) and US tickers via yfinance.
"""

from __future__ import annotations

import datetime as dt
from typing import Literal

import numpy as np
import pandas as pd
import yfinance as yf

Market = Literal["auto", "IN", "US"]


# ---------------------------------------------------------------------------
# Ticker resolution
# ---------------------------------------------------------------------------

def resolve_ticker(symbol: str, market: Market = "auto") -> str:
    """
    Normalize a raw symbol into a yfinance-compatible ticker.

    market="IN" -> appends .NS (NSE) if no suffix is already present.
    market="US" -> returns the symbol unchanged.
    market="auto" -> if the symbol already carries a .NS/.BO suffix, leaves
                      it as-is. Otherwise tries the plain symbol first; if
                      no price history comes back, falls back to .NS then .BO.
                      (This fallback requires a network call, so it only
                      triggers when market="auto" and disambiguation is
                      actually needed.)
    """
    symbol = symbol.strip().upper()

    if market == "US":
        return symbol

    if market == "IN":
        return symbol if symbol.endswith((".NS", ".BO")) else f"{symbol}.NS"

    # auto
    if symbol.endswith((".NS", ".BO")):
        return symbol

    if _has_price_history(symbol):
        return symbol
    if _has_price_history(f"{symbol}.NS"):
        return f"{symbol}.NS"
    if _has_price_history(f"{symbol}.BO"):
        return f"{symbol}.BO"

    # Nothing resolved — return the plain symbol and let the caller's
    # fetch step surface a clear "no data" error.
    return symbol


def _has_price_history(ticker: str) -> bool:
    try:
        df = yf.Ticker(ticker).history(period="5d")
        return not df.empty
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Technical: fetch (network)
# ---------------------------------------------------------------------------

def fetch_ohlcv(ticker: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    """Raw OHLCV history. Raises ValueError if nothing comes back."""
    df = yf.Ticker(ticker).history(period=period, interval=interval)
    if df.empty:
        raise ValueError(
            f"No price data for '{ticker}'. Check the symbol/suffix "
            f"(e.g. RELIANCE.NS for NSE, RELIANCE.BO for BSE)."
        )
    return df


# ---------------------------------------------------------------------------
# Technical: compute (pure — testable without network)
# ---------------------------------------------------------------------------

def compute_technical_indicators(df: pd.DataFrame) -> dict:
    """
    Takes an OHLCV DataFrame (columns: Open, High, Low, Close, Volume)
    and returns the latest indicator readings + simple rule-based signals.
    """
    close = df["Close"]
    volume = df["Volume"]

    rsi = _rsi(close, window=14)
    macd_line, signal_line, hist = _macd(close)
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    bb_mid = sma20
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    vol_avg20 = volume.rolling(20).mean()

    last_price = float(close.iloc[-1])
    prev_price = float(close.iloc[-2]) if len(close) > 1 else last_price
    change_pct_1d = round((last_price - prev_price) / prev_price * 100, 2) if prev_price else 0.0

    rsi_last = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else None
    macd_hist_last = float(hist.iloc[-1]) if not np.isnan(hist.iloc[-1]) else None
    macd_hist_prev = float(hist.iloc[-2]) if len(hist) > 1 and not np.isnan(hist.iloc[-2]) else None

    sma20_last = _safe_last(sma20)
    sma50_last = _safe_last(sma50)
    sma200_last = _safe_last(sma200)
    bb_upper_last = _safe_last(bb_upper)
    bb_lower_last = _safe_last(bb_lower)
    vol_last = float(volume.iloc[-1])
    vol_avg20_last = _safe_last(vol_avg20)

    return {
        "last_price": round(last_price, 2),
        "change_pct_1d": change_pct_1d,
        "rsi_14": round(rsi_last, 2) if rsi_last is not None else None,
        "rsi_signal": _rsi_signal(rsi_last),
        "macd_histogram": round(macd_hist_last, 4) if macd_hist_last is not None else None,
        "macd_signal": _macd_signal(macd_hist_last, macd_hist_prev),
        "sma_20": round(sma20_last, 2) if sma20_last else None,
        "sma_50": round(sma50_last, 2) if sma50_last else None,
        "sma_200": round(sma200_last, 2) if sma200_last else None,
        "trend": _trend_signal(last_price, sma50_last, sma200_last),
        "bollinger_upper": round(bb_upper_last, 2) if bb_upper_last else None,
        "bollinger_lower": round(bb_lower_last, 2) if bb_lower_last else None,
        "bollinger_position": _bollinger_signal(last_price, bb_upper_last, bb_lower_last),
        "volume_signal": _volume_signal(vol_last, vol_avg20_last),
        "as_of": str(df.index[-1].date()),
    }


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder's smoothing (standard RSI definition)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)  # neutral when undefined (e.g. no losses yet)


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _safe_last(series: pd.Series):
    val = series.iloc[-1]
    return None if pd.isna(val) else float(val)


def _rsi_signal(rsi: float | None) -> str:
    if rsi is None:
        return "Insufficient data"
    if rsi >= 70:
        return "Overbought"
    if rsi <= 30:
        return "Oversold"
    return "Neutral"


def _macd_signal(hist_last: float | None, hist_prev: float | None) -> str:
    if hist_last is None:
        return "Insufficient data"
    if hist_prev is not None:
        if hist_prev <= 0 < hist_last:
            return "Bullish crossover"
        if hist_prev >= 0 > hist_last:
            return "Bearish crossover"
    return "Bullish momentum" if hist_last > 0 else "Bearish momentum"


def _trend_signal(price: float, sma50: float | None, sma200: float | None) -> str:
    if sma50 is None or sma200 is None:
        return "Insufficient data (need 200+ days history)"
    if price > sma50 > sma200:
        return "Uptrend"
    if price < sma50 < sma200:
        return "Downtrend"
    return "Sideways / mixed"


def _bollinger_signal(price: float, upper: float | None, lower: float | None) -> str:
    if upper is None or lower is None:
        return "Insufficient data"
    if price >= upper:
        return "At/above upper band (overbought zone)"
    if price <= lower:
        return "At/below lower band (oversold zone)"
    return "Within bands"


def _volume_signal(last: float, avg20: float | None) -> str:
    if not avg20:
        return "Insufficient data"
    if last > 1.5 * avg20:
        return "Spike (above average)"
    if last < 0.5 * avg20:
        return "Below average"
    return "Normal"


def get_technical_data(symbol: str, market: Market = "auto", period: str = "6mo") -> dict:
    """One-call convenience wrapper: resolve -> fetch -> compute."""
    ticker = resolve_ticker(symbol, market)
    df = fetch_ohlcv(ticker, period=period)
    result = compute_technical_indicators(df)
    result["ticker"] = ticker
    return result


# ---------------------------------------------------------------------------
# Fundamentals: fetch (network)
# ---------------------------------------------------------------------------

def fetch_fundamentals_raw(ticker: str) -> dict:
    info = yf.Ticker(ticker).info
    if not info or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
        raise ValueError(f"No fundamentals data for '{ticker}'.")
    return info


# ---------------------------------------------------------------------------
# Fundamentals: compute (pure — testable without network)
# ---------------------------------------------------------------------------

def compute_fundamental_summary(info: dict) -> dict:
    """
    Clean extraction of the fields that matter for analysis.
    Deliberately does NOT label things as "cheap"/"expensive" — PE/PB fair
    values are sector- and market-dependent, so that judgment is left to
    the reasoning layer (Phase 4), which has full context.
    """
    g = info.get  # shorthand
    return {
        "company_name": g("longName") or g("shortName"),
        "sector": g("sector"),
        "industry": g("industry"),
        "currency": g("currency"),
        "market_cap": g("marketCap"),
        "pe_trailing": g("trailingPE"),
        "pe_forward": g("forwardPE"),
        "eps_trailing": g("trailingEps"),
        "peg_ratio": g("pegRatio") or g("trailingPegRatio"),
        "price_to_book": g("priceToBook"),
        "debt_to_equity": g("debtToEquity"),
        "return_on_equity": g("returnOnEquity"),
        "profit_margin": g("profitMargins"),
        "revenue_growth_yoy": g("revenueGrowth"),
        "dividend_yield": g("dividendYield"),
        "week52_high": g("fiftyTwoWeekHigh"),
        "week52_low": g("fiftyTwoWeekLow"),
        "analyst_recommendation": g("recommendationKey"),
        "target_mean_price": g("targetMeanPrice"),
    }


def get_fundamental_data(symbol: str, market: Market = "auto") -> dict:
    ticker = resolve_ticker(symbol, market)
    info = fetch_fundamentals_raw(ticker)
    result = compute_fundamental_summary(info)
    result["ticker"] = ticker
    return result


if __name__ == "__main__":
    # Quick manual smoke test (needs internet — won't run in a sandboxed env)
    for sym in ["RELIANCE.NS", "AAPL"]:
        print(f"\n--- {sym} ---")
        print("Technical:", get_technical_data(sym))
        print("Fundamentals:", get_fundamental_data(sym))

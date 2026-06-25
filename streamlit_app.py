"""
Streamlit dashboard for the stock analysis agent.

Tab 1 — Ticker Analysis  : technical + fundamental + sentiment + LLM verdict
Tab 2 — Chart Analysis   : upload a candlestick screenshot ->
                           pattern recognition + directional prediction

Run with:
    streamlit run streamlit_app.py
"""

import os
import streamlit as st
from orchestrator import run_analysis
from chart_analyzer import analyze_chart

st.set_page_config(
    page_title="Stock Analysis Agent",
    page_icon="📈",
    layout="centered",
)

RECOMMENDATION_COLOR = {"Buy": "green", "Hold": "orange", "Sell": "red"}
DIRECTION_COLOR = {"Bullish": "green", "Bearish": "red", "Neutral": "orange"}
DIRECTION_EMOJI = {"Bullish": "🟢", "Bearish": "🔴", "Neutral": "🟡"}

st.title("📈 Stock Analysis Agent")
st.caption("Technical + Fundamental + Sentiment + Chart Vision — India & US markets")

if not os.environ.get("GROQ_API_KEY"):
    st.error(
        "GROQ_API_KEY not set. Set it before launching Streamlit:\n\n"
        '`$env:GROQ_API_KEY="gsk_..."` in PowerShell, then run '
        "`streamlit run streamlit_app.py` again."
    )
    st.stop()

tab1, tab2 = st.tabs(["📊 Ticker Analysis", "🕯️ Chart Pattern Analysis"])

# ============================================================
# TAB 1 — Ticker Analysis (existing feature)
# ============================================================
with tab1:
    with st.form("analyze_form"):
        col1, col2 = st.columns([3, 1])
        with col1:
            symbol = st.text_input(
                "Ticker symbol", placeholder="RELIANCE.NS or AAPL", key="symbol_input"
            )
        with col2:
            market = st.selectbox("Market", ["auto", "IN", "US"], key="market_select")
        company_name = st.text_input(
            "Company name (optional — improves news search accuracy)",
            placeholder="e.g. Reliance Industries",
            key="company_name_input",
        )
        submitted = st.form_submit_button("Analyze")

    if submitted:
        if not symbol.strip():
            st.warning("Enter a ticker symbol first.")
            st.stop()

        with st.spinner(f"Analyzing {symbol}... (~10-20s)"):
            result = run_analysis(
                symbol.strip(), market=market,
                company_name=(company_name.strip() or None)
            )

        errors = result.get("errors", {})
        st.subheader(result.get("resolved_ticker", symbol))

        verdict = result.get("verdict")
        if verdict:
            rec = verdict.get("recommendation", "Hold")
            color = RECOMMENDATION_COLOR.get(rec, "gray")
            st.markdown(f"### :{color}[{rec}] — confidence {verdict.get('confidence')}")
            st.write(f"**Horizon:** {verdict.get('time_horizon')}")
            st.write(verdict.get("reasoning"))
            st.write(f"**Key risks:** {verdict.get('key_risks')}")
            if verdict.get("data_quality_note"):
                st.caption(f"Note: {verdict['data_quality_note']}")
        elif "synthesis" in errors:
            st.error(f"Synthesis failed: {errors['synthesis']}")

        st.divider()
        col_t, col_f, col_s = st.columns(3)

        with col_t:
            st.markdown("**Technical**")
            technical = result.get("technical")
            if technical:
                st.metric("Price", technical.get("last_price"),
                          f"{technical.get('change_pct_1d')}%")
                st.write(f"RSI(14): {technical.get('rsi_14')} — {technical.get('rsi_signal')}")
                st.write(f"MACD: {technical.get('macd_signal')}")
                st.write(f"Trend: {technical.get('trend')}")
                st.write(f"Bollinger: {technical.get('bollinger_position')}")
                st.write(f"Volume: {technical.get('volume_signal')}")
            else:
                st.warning(f"Unavailable: {errors.get('technical', '')}")

        with col_f:
            st.markdown("**Fundamentals**")
            fundamentals = result.get("fundamentals")
            if fundamentals:
                st.write(fundamentals.get("company_name"))
                st.write(f"Sector: {fundamentals.get('sector')}")
                st.write(f"PE: {fundamentals.get('pe_trailing')} / {fundamentals.get('pe_forward')}")
                st.write(f"PEG: {fundamentals.get('peg_ratio')}")
                st.write(f"ROE: {fundamentals.get('return_on_equity')}")
                st.write(f"Analyst: {fundamentals.get('analyst_recommendation')} "
                         f"(target {fundamentals.get('target_mean_price')})")
            else:
                st.warning(f"Unavailable: {errors.get('fundamentals', '')}")

        with col_s:
            st.markdown("**Sentiment**")
            sentiment = result.get("sentiment")
            if sentiment:
                st.write(f"Score: {sentiment.get('sentiment_score')} — {sentiment.get('sentiment_label')}")
                st.write(f"Confidence: {sentiment.get('confidence')}")
                st.write(f"Articles: {sentiment.get('articles_analyzed')}")
                st.write(sentiment.get("summary"))
            else:
                st.warning(f"Unavailable: {errors.get('sentiment', '')}")

# ============================================================
# TAB 2 — Chart Pattern Analysis (new feature)
# ============================================================
with tab2:
    st.markdown("Upload a **candlestick chart screenshot** (TradingView, Zerodha, etc) — "
                "the AI will identify every visible pattern and give a directional prediction.")

    uploaded = st.file_uploader(
        "Upload chart image", type=["png", "jpg", "jpeg", "webp"], key="chart_upload"
    )

    if uploaded is not None:
        st.image(uploaded, caption="Uploaded chart", use_container_width=True)
        analyze_chart_btn = st.button("🔍 Analyze Chart", key="chart_analyze_btn")

        if analyze_chart_btn:
            image_bytes = uploaded.read()
            with st.spinner("Reading chart patterns + making prediction... (~10s)"):
                result = analyze_chart(image_bytes, filename=uploaded.name)

            # ---------- PREDICTION ----------
            pred = result.get("prediction_data", {})
            if "error" in pred:
                st.error(f"Prediction failed: {pred['error']}")
            elif "parse_error" in pred:
                st.warning("Could not parse prediction response.")
                st.text(pred.get("raw_response", ""))
            else:
                direction = pred.get("direction", "Neutral")
                color = DIRECTION_COLOR.get(direction, "gray")
                emoji = DIRECTION_EMOJI.get(direction, "🟡")
                confidence = pred.get("confidence", 0)

                st.markdown("---")
                st.markdown(f"## {emoji} :{color}[{direction}] — confidence {confidence:.0%}")
                st.markdown(f"**Next candles expected:** {pred.get('next_candles_expected', 'N/A')}")
                st.write(pred.get("reasoning", ""))

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown("**Key levels to watch**")
                    st.write(pred.get("key_levels_to_watch", "N/A"))
                with col_r:
                    st.markdown("**Invalidation signal**")
                    st.write(pred.get("invalidation", "N/A"))

            st.markdown("---")

            # ---------- PATTERNS ----------
            patt = result.get("patterns_data", {})
            if "error" in patt:
                st.error(f"Pattern recognition failed: {patt['error']}")
            elif "parse_error" in patt:
                st.warning("Could not parse pattern response.")
                st.text(patt.get("raw_response", ""))
            else:
                st.markdown("### 🕯️ Patterns Detected")

                # Trend + S/R + Volume
                meta_col1, meta_col2, meta_col3 = st.columns(3)
                with meta_col1:
                    st.metric("Overall Trend", patt.get("trend", "N/A"))
                with meta_col2:
                    st.markdown("**Support / Resistance**")
                    st.write(patt.get("support_resistance", "Not visible"))
                with meta_col3:
                    st.markdown("**Volume**")
                    st.write(patt.get("volume_observation", "Not visible"))

                patterns = patt.get("patterns", [])
                if not patterns:
                    st.info("No clear candlestick patterns detected in this chart.")
                else:
                    st.markdown(f"**{len(patterns)} pattern(s) found:**")
                    for i, p in enumerate(patterns, 1):
                        ptype = p.get("type", "Neutral")
                        pcolor = "green" if "Bullish" in ptype else "red" if "Bearish" in ptype else "gray"
                        strength = p.get("strength", "")
                        strength_badge = {"Strong": "🔴", "Moderate": "🟡", "Weak": "⚪"}.get(strength, "")

                        with st.expander(
                            f"{i}. {p.get('name', 'Unknown')} — "
                            f":{pcolor}[{ptype}] {strength_badge} {strength}"
                        ):
                            st.write(f"**Location on chart:** {p.get('location', 'N/A')}")
                            st.write(f"**Signal:** {p.get('signal', 'N/A')}")

        st.caption(
            "⚠️ Chart analysis is AI-generated pattern recognition, not financial advice. "
            "Always combine with your own research before making trading decisions."
        )
"""
Phase 5: CLI interface for the stock analysis agent.

Usage:
    # Ticker analysis (full pipeline)
    python cli.py RELIANCE.NS
    python cli.py AAPL --market US
    python cli.py TCS.NS --company-name "Tata Consultancy Services"
    python cli.py                         (interactive prompt)

    # Chart image analysis
    python cli.py --chart path/to/chart.png
    python cli.py --chart chart.png --chart-only
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.columns import Columns

from orchestrator import run_analysis
from chart_analyzer import analyze_chart

console = Console()

RECOMMENDATION_COLOR = {"Buy": "bold green", "Hold": "bold yellow", "Sell": "bold red"}
DIRECTION_COLOR      = {"Bullish": "bold green", "Bearish": "bold red", "Neutral": "bold yellow"}
DIRECTION_EMOJI      = {"Bullish": "🟢", "Bearish": "🔴", "Neutral": "🟡"}


def check_api_key() -> bool:
    if not os.environ.get("GROQ_API_KEY"):
        console.print(
            "[bold red]GROQ_API_KEY not set.[/bold red]\n"
            'Set it with: [cyan]$env:GROQ_API_KEY="gsk_..."[/cyan]  (PowerShell)'
        )
        return False
    return True


# ---------------------------------------------------------------------------
# Ticker report rendering
# ---------------------------------------------------------------------------

def render_technical(technical: dict | None, error: str | None) -> Table:
    table = Table(title="Technical", show_header=False, box=None, title_justify="left")
    if not technical:
        table.add_row("Status", f"[red]Unavailable[/red]" + (f" ({error})" if error else ""))
        return table
    table.add_row("Price",     f"{technical.get('last_price')} ({technical.get('change_pct_1d')}%)")
    table.add_row("RSI(14)",   f"{technical.get('rsi_14')} — {technical.get('rsi_signal')}")
    table.add_row("MACD",      str(technical.get("macd_signal")))
    table.add_row("Trend",     str(technical.get("trend")))
    table.add_row("Bollinger", str(technical.get("bollinger_position")))
    table.add_row("Volume",    str(technical.get("volume_signal")))
    return table


def render_fundamentals(fundamentals: dict | None, error: str | None) -> Table:
    table = Table(title="Fundamentals", show_header=False, box=None, title_justify="left")
    if not fundamentals:
        table.add_row("Status", f"[red]Unavailable[/red]" + (f" ({error})" if error else ""))
        return table
    table.add_row("Company",     f"{fundamentals.get('company_name')} ({fundamentals.get('sector')})")
    table.add_row("PE (t/f)",    f"{fundamentals.get('pe_trailing')} / {fundamentals.get('pe_forward')}")
    table.add_row("PEG / P-B",   f"{fundamentals.get('peg_ratio')} / {fundamentals.get('price_to_book')}")
    table.add_row("ROE / Margin",f"{fundamentals.get('return_on_equity')} / {fundamentals.get('profit_margin')}")
    table.add_row("Debt/Eq",     str(fundamentals.get("debt_to_equity")))
    table.add_row("Analyst",     f"{fundamentals.get('analyst_recommendation')} (target {fundamentals.get('target_mean_price')})")
    return table


def render_sentiment(sentiment: dict | None, error: str | None) -> Table:
    table = Table(title="Sentiment", show_header=False, box=None, title_justify="left")
    if not sentiment:
        table.add_row("Status", f"[red]Unavailable[/red]" + (f" ({error})" if error else ""))
        return table
    table.add_row("Score",    f"{sentiment.get('sentiment_score')} — {sentiment.get('sentiment_label')}")
    table.add_row("Conf.",    str(sentiment.get("confidence")))
    table.add_row("Articles", str(sentiment.get("articles_analyzed")))
    table.add_row("Summary",  str(sentiment.get("summary")))
    return table


def render_verdict(verdict: dict) -> Panel:
    rec    = verdict.get("recommendation", "Hold")
    style  = RECOMMENDATION_COLOR.get(rec, "bold white")
    border = style.split()[-1]
    body   = (
        f"[{style}]{rec}[/{style}]   confidence: {verdict.get('confidence')}\n"
        f"Horizon: {verdict.get('time_horizon')}\n\n"
        f"{verdict.get('reasoning')}\n\n"
        f"[bold]Key risks:[/bold] {verdict.get('key_risks')}"
    )
    if verdict.get("data_quality_note"):
        body += f"\n[dim]Note: {verdict['data_quality_note']}[/dim]"
    return Panel(body, title="Verdict", border_style=border)


# ---------------------------------------------------------------------------
# Chart report rendering
# ---------------------------------------------------------------------------

def render_chart_prediction(pred: dict) -> Panel:
    direction = pred.get("direction", "Neutral")
    style     = DIRECTION_COLOR.get(direction, "bold white")
    border    = style.split()[-1]
    emoji     = DIRECTION_EMOJI.get(direction, "🟡")
    conf      = pred.get("confidence", 0)
    body = (
        f"{emoji} [{style}]{direction}[/{style}]   confidence: {conf:.0%}\n"
        f"Next candles: {pred.get('next_candles_expected', 'N/A')}\n\n"
        f"{pred.get('reasoning', '')}\n\n"
        f"[bold]Key levels:[/bold] {pred.get('key_levels_to_watch', 'N/A')}\n"
        f"[bold]Invalidation:[/bold] {pred.get('invalidation', 'N/A')}"
    )
    return Panel(body, title="Chart Prediction", border_style=border)


def render_chart_patterns(pdata: dict) -> None:
    patterns = pdata.get("patterns", [])
    console.print(f"\n[bold]Trend:[/bold] {pdata.get('trend', 'N/A')}")
    console.print(f"[bold]Support/Resistance:[/bold] {pdata.get('support_resistance', 'N/A')}")
    console.print(f"[bold]Volume:[/bold] {pdata.get('volume_observation', 'N/A')}\n")

    if not patterns:
        console.print("[yellow]No clear candlestick patterns detected.[/yellow]")
        return

    console.print(f"[bold]{len(patterns)} pattern(s) found:[/bold]")
    for i, p in enumerate(patterns, 1):
        ptype   = p.get("type", "Neutral")
        pcolor  = "green" if "Bullish" in ptype else "red" if "Bearish" in ptype else "dim"
        strength = p.get("strength", "")
        console.print(
            f"\n  {i}. [bold {pcolor}]{p.get('name')}[/bold {pcolor}]"
            f" [{pcolor}]({ptype})[/{pcolor}] — {strength}"
        )
        console.print(f"     Location: {p.get('location', '')}")
        console.print(f"     Signal  : {p.get('signal', '')}")


# ---------------------------------------------------------------------------
# Main runners
# ---------------------------------------------------------------------------

def run_ticker(symbol: str, market: str = "auto", company_name: str | None = None) -> None:
    if not check_api_key():
        sys.exit(1)
    console.print(f"\n[bold]Analyzing {symbol}...[/bold] (~10-20s)\n")
    result = run_analysis(symbol, market=market, company_name=company_name)
    errors = result.get("errors", {})

    console.rule(f"[bold]{result.get('resolved_ticker', symbol)}[/bold]")
    console.print(Columns([
        render_technical(result.get("technical"), errors.get("technical")),
        render_fundamentals(result.get("fundamentals"), errors.get("fundamentals")),
        render_sentiment(result.get("sentiment"), errors.get("sentiment")),
    ]))

    if "verdict" in result:
        console.print(render_verdict(result["verdict"]))
    elif "synthesis" in errors:
        console.print(f"[red]Synthesis failed: {errors['synthesis']}[/red]")


def run_chart(chart_path: str) -> None:
    if not check_api_key():
        sys.exit(1)
    path = Path(chart_path)
    if not path.exists():
        console.print(f"[red]File not found: {chart_path}[/red]")
        sys.exit(1)

    console.print(f"\n[bold]Analyzing chart:[/bold] {path.name} (~10s)\n")
    image_bytes = path.read_bytes()
    result = analyze_chart(image_bytes, filename=path.name)

    console.rule("[bold]Chart Analysis[/bold]")

    pred = result.get("prediction_data", {})
    if "error" in pred:
        console.print(f"[red]Prediction failed: {pred['error']}[/red]")
    elif "parse_error" in pred:
        console.print(f"[yellow]Could not parse prediction.[/yellow]\n{pred.get('raw_response','')}")
    else:
        console.print(render_chart_prediction(pred))

    pdata = result.get("patterns_data", {})
    if "error" in pdata:
        console.print(f"[red]Pattern recognition failed: {pdata['error']}[/red]")
    elif "parse_error" in pdata:
        console.print(f"[yellow]Could not parse patterns.[/yellow]\n{pdata.get('raw_response','')}")
    else:
        render_chart_patterns(pdata)


def main():
    parser = argparse.ArgumentParser(
        description="Stock Analysis Agent — ticker analysis + chart pattern recognition"
    )
    parser.add_argument("symbol",       nargs="?",  help="Ticker (e.g. RELIANCE.NS or AAPL)")
    parser.add_argument("--market",     choices=["auto","IN","US"], default="auto")
    parser.add_argument("--company-name", default=None)
    parser.add_argument("--chart",      default=None, metavar="PATH",
                        help="Path to a candlestick chart image for pattern analysis")
    parser.add_argument("--chart-only", action="store_true",
                        help="Skip ticker analysis, only run chart analysis")
    args = parser.parse_args()

    if args.chart and args.chart_only:
        run_chart(args.chart)
        return

    if args.chart and not args.symbol:
        run_chart(args.chart)
        return

    if args.chart and args.symbol:
        run_ticker(args.symbol, market=args.market, company_name=args.company_name)
        console.print()
        run_chart(args.chart)
        return

    symbol = args.symbol or console.input("Enter ticker symbol: ").strip()
    if not symbol:
        console.print("[red]No ticker provided.[/red]")
        sys.exit(1)
    run_ticker(symbol, market=args.market, company_name=args.company_name)


if __name__ == "__main__":
    main()
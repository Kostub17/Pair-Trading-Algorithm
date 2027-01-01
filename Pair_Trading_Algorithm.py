"""
Pairs Trading Analysis
Metrics: Correlation, Cointegration (Engle-Granger), ADF on Spread,
         OLS Hedge Ratio, Rolling Z-Score, Signal Generation, Backtest PnL

By default compares a non-cointegrated pair (XOM vs GS) against a
cointegrated one (V vs MA). Run with --help for options.
"""

import argparse
import inspect
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import yfinance as yf
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


# ── Default Parameters ────────────────────────────────────────────────────────
DEFAULT_PAIRS = [
    ("XOM", "GS"),   # energy vs banking: correlated, but not cointegrated
    ("V",   "MA"),   # two card networks: same business model, cointegrated
]
START = "2018-01-01"
END = "2026-01-01"
Z_ENTRY = 2.0
Z_EXIT = 0.5
ROLL_WINDOW = 60   # rolling window (trading days) for z-score
COST_BPS = 5.0     # cost per trade, in basis points of the dollar value traded

# statsmodels >= 0.15 warns unless adfuller's return type is chosen explicitly;
# older versions don't accept the argument at all.
_ADF_KWARGS = ({"result_object": False}
               if "result_object" in inspect.signature(adfuller).parameters else {})


# ── 1. Fetch Data ─────────────────────────────────────────────────────────────
def fetch_prices(ticker1, ticker2, start, end):
    """Download adjusted close prices for both tickers, aligned on common dates."""
    raw = yf.download([ticker1, ticker2], start=start, end=end, auto_adjust=True, progress=False)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]].rename(columns={"Close": ticker1})

    return prices[[ticker1, ticker2]].dropna()


# ── 2–3. Hedge Ratio & Spread ─────────────────────────────────────────────────
def hedge_ratio_ols(p1, p2):
    """Regress p1 on p2 (with intercept). Returns (hedge_ratio, intercept)."""
    model = OLS(np.asarray(p1), add_constant(np.asarray(p2))).fit()
    return model.params[1], model.params[0]


def compute_spread(p1, p2, hedge_ratio, intercept):
    return p1 - hedge_ratio * p2 - intercept


# ── 4. Half-Life of Mean Reversion ───────────────────────────────────────────
def half_life(spread):
    """Half-life (in days) from an AR(1) fit of Δspread on lagged spread.

    Returns NaN if the spread shows no mean reversion (λ >= 0).
    """
    spread_lag  = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()
    ols_hl      = OLS(spread_diff.values, add_constant(spread_lag.values)).fit()
    lam         = ols_hl.params[1]
    return -np.log(2) / lam if lam < 0 else np.nan


# ── 5. Rolling Z-Score ────────────────────────────────────────────────────────
def rolling_zscore(spread, window):
    roll_mean = spread.rolling(window).mean()
    roll_std  = spread.rolling(window).std()
    return (spread - roll_mean) / roll_std


# ── 6. Signal Generation ──────────────────────────────────────────────────────
def generate_signals(zscore, z_entry, z_exit):
    """Position in the spread: +1 long, -1 short, 0 flat.

    Enter when |z| > z_entry; exit when z reverts inside ±z_exit.
    """
    signals  = pd.Series(0, index=zscore.index)
    position = 0
    for i, z in enumerate(zscore):
        if np.isnan(z):
            signals.iloc[i] = 0
            continue
        if position == 0:
            if z >  z_entry: position = -1
            elif z < -z_entry: position =  1
        elif position ==  1 and z > -z_exit: position = 0
        elif position == -1 and z <  z_exit: position = 0
        signals.iloc[i] = position
    return signals


# ── 7. Simple PnL Backtest ────────────────────────────────────────────────────
def annualised_sharpe(daily_pnl):
    std = daily_pnl.std()
    return (daily_pnl.mean() / std) * np.sqrt(252) if std != 0 else 0.0


def backtest(spread, signals, notional=None, cost_bps=0.0):
    """Trade yesterday's signal against today's spread change.

    One unit of spread = 1 share of ticker1 against hedge_ratio shares of
    ticker2. If `notional` (the dollar value of both legs of one unit) is
    given, every change in position pays cost_bps on the value traded,
    covering commission, bid-ask spread and slippage.
    """
    spread_ret = spread.diff()
    gross_ret  = signals.shift(1) * spread_ret

    if notional is not None and cost_bps:
        turnover = signals.diff().abs().fillna(signals.abs())   # units of spread traded
        costs    = turnover * notional * cost_bps / 10_000
    else:
        costs = pd.Series(0.0, index=spread.index)

    strat_ret = gross_ret - costs
    # A trade is one round trip: count each move from flat into a position
    num_trades = int(((signals != 0) & (signals.shift(1, fill_value=0) == 0)).sum())
    return {
        "strat_ret": strat_ret,
        "cum_pnl": strat_ret.cumsum(),
        "cum_pnl_gross": gross_ret.cumsum(),
        "total_costs": costs.sum(),
        "num_trades": num_trades,
        "sharpe": annualised_sharpe(strat_ret),
        "sharpe_gross": annualised_sharpe(gross_ret),
    }


# ── Full Analysis ─────────────────────────────────────────────────────────────
def analyze_pair(prices, ticker1, ticker2, z_entry, z_exit, roll_window, cost_bps=0.0):
    """Run every statistical test and the backtest; return results as a dict."""
    p1, p2 = prices[ticker1], prices[ticker2]

    correlation = p1.corr(p2)
    hedge_ratio, intercept = hedge_ratio_ols(p1, p2)
    spread = compute_spread(p1, p2, hedge_ratio, intercept)

    # ADF test on spread (stationarity). Note: because the spread comes from an
    # estimated regression, standard ADF critical values are somewhat too lenient;
    # the Engle-Granger test below applies the correct ones.
    adf_pval = adfuller(spread, autolag="AIC", **_ADF_KWARGS)[1]

    # Cointegration test (Engle-Granger)
    coint_stat, coint_pval, coint_crit = coint(p1, p2)

    hl      = half_life(spread)
    zscore  = rolling_zscore(spread, roll_window)
    signals = generate_signals(zscore, z_entry, z_exit)
    bt      = backtest(spread, signals,
                       notional=p1 + abs(hedge_ratio) * p2, cost_bps=cost_bps)

    return {
        "ticker1": ticker1, "ticker2": ticker2,
        "p1": p1, "p2": p2,
        "correlation": correlation,
        "hedge_ratio": hedge_ratio, "intercept": intercept,
        "spread": spread,
        "adf_pval": adf_pval,
        "coint_pval": coint_pval,
        "half_life": hl,
        "zscore": zscore,
        "signals": signals,
        "z_entry": z_entry, "z_exit": z_exit, "roll_window": roll_window,
        "cost_bps": cost_bps,
        **bt,
    }


# ── Verdict ───────────────────────────────────────────────────────────────────
def score_pair(r):
    """Check each metric against its threshold. Returns (checks, score, verdict)."""
    checks = {
        "corr":   r["correlation"] > 0.6,
        "coint":  r["coint_pval"]  < 0.05,
        "adf":    r["adf_pval"]    < 0.05,
        "hl":     not np.isnan(r["half_life"]) and 5 <= r["half_life"] <= 126,
        "sharpe": r["sharpe"] > 0.5,
    }
    score = sum(checks.values())
    verdict = (
        "✅ STRONG PAIR — suitable for pairs trading"  if score >= 4 else
        "⚠️  MODERATE PAIR — use with caution"          if score == 3 else
        "❌ WEAK PAIR — not recommended for pairs trading"
    )
    return checks, score, verdict


# ── Report ────────────────────────────────────────────────────────────────────
def chk(ok): return "✅ PASS" if ok else "❌ FAIL"


def print_report(r):
    checks, score, verdict = score_pair(r)

    SEP = "=" * 58
    print(SEP)
    print(f"  PAIRS TRADING ANALYSIS: {r['ticker1']} vs {r['ticker2']}")
    print(SEP)

    print(f"\n{'METRIC':<35} {'VALUE':>10}   {'STATUS'}")
    print("-" * 58)
    print(f"{'Pearson Correlation':<35} {r['correlation']:>10.4f}   {chk(checks['corr'])}  (threshold > 0.60)")
    print(f"{'Cointegration p-value':<35} {r['coint_pval']:>10.4f}   {chk(checks['coint'])}  (threshold < 0.05)")
    print(f"{'ADF p-value (spread)':<35} {r['adf_pval']:>10.4f}   {chk(checks['adf'])}  (threshold < 0.05)")
    hl_str = f"{r['half_life']:.1f} days" if not np.isnan(r["half_life"]) else "N/A"
    print(f"{'Half-Life of Mean Reversion':<35} {hl_str:>10}   {chk(checks['hl'])}  (5–126 days ideal)")
    print(f"{'Annualised Sharpe (net of costs)':<35} {r['sharpe']:>10.4f}   {chk(checks['sharpe'])}  (threshold > 0.50)")
    print(f"{'Annualised Sharpe (before costs)':<35} {r['sharpe_gross']:>10.4f}")
    print(f"{'Transaction Costs (' + format(r['cost_bps'], 'g') + ' bps)':<35} {r['total_costs']:>10.2f}")
    print(f"{'OLS Hedge Ratio':<35} {r['hedge_ratio']:>10.4f}")
    print(f"{'Round-Trip Trades':<35} {r['num_trades']:>10}")
    print(f"{'Score':<35} {score}/5")
    print("-" * 58)
    print(f"\n  VERDICT: {verdict}")
    print(f"\n{SEP}\n")


def print_comparison(results):
    """Side-by-side table of every analysed pair."""
    scored = [(r, *score_pair(r)) for r in results]
    col = 18
    width = 30 + col * len(results)

    # Single-width marks keep the columns aligned (emoji render double-width)
    def mark(ok): return "✓" if ok else "✗"

    def row(label, cells):
        print(f"{label:<30}" + "".join(f"{c:>{col}}" for c in cells))

    print("=" * width)
    print("  PAIR COMPARISON")
    print("=" * width)
    row("", [f"{r['ticker1']} / {r['ticker2']}" for r in results])
    print("-" * width)
    row("Pearson Correlation",   [f"{r['correlation']:.4f} {mark(c['corr'])}"  for r, c, _, _ in scored])
    row("Cointegration p-value", [f"{r['coint_pval']:.4f} {mark(c['coint'])}"  for r, c, _, _ in scored])
    row("ADF p-value (spread)",  [f"{r['adf_pval']:.4f} {mark(c['adf'])}"      for r, c, _, _ in scored])
    row("Half-Life (days)",      [(f"{r['half_life']:.1f}" if not np.isnan(r["half_life"]) else "N/A")
                                  + f" {mark(c['hl'])}"                        for r, c, _, _ in scored])
    row("Sharpe (net of costs)", [f"{r['sharpe']:.4f} {mark(c['sharpe'])}"     for r, c, _, _ in scored])
    row("Sharpe (before costs)", [f"{r['sharpe_gross']:.4f}"                   for r, *_ in scored])
    row("Transaction Costs ($)", [f"{r['total_costs']:.2f}"                    for r, *_ in scored])
    row("OLS Hedge Ratio",       [f"{r['hedge_ratio']:.4f}"                    for r, *_ in scored])
    row("Round-Trip Trades",     [f"{r['num_trades']}"                         for r, *_ in scored])
    row("Score",                 [f"{s}/5"                                     for _, _, s, _ in scored])
    row("Verdict",               ["STRONG" if s >= 4 else "MODERATE" if s == 3 else "WEAK"
                                  for _, _, s, _ in scored])
    print("=" * width + "\n")


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_analysis(r, save_path):
    t1, t2 = r["ticker1"], r["ticker2"]
    p1, p2 = r["p1"], r["p2"]
    spread, zscore, signals = r["spread"], r["zscore"], r["signals"]
    cum_pnl = r["cum_pnl"]
    z_entry, z_exit = r["z_entry"], r["z_exit"]

    fig = plt.figure(figsize=(16, 14))
    fig.suptitle(f"Pairs Trading Analysis: {t1} vs {t2}", fontsize=15, fontweight="bold")
    gs_layout = gridspec.GridSpec(4, 1, figure=fig, hspace=0.45)

    # — Price history
    ax1 = fig.add_subplot(gs_layout[0])
    ax1b = ax1.twinx()
    ax1.plot(p1.index, p1, color="steelblue",  label=t1)
    ax1b.plot(p2.index, p2, color="darkorange", label=t2, alpha=0.8)
    ax1.set_ylabel(t1, color="steelblue")
    ax1b.set_ylabel(t2, color="darkorange")
    ax1.set_title(f"Price History  ({t1} left axis, {t2} right axis)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    # — Spread
    ax2 = fig.add_subplot(gs_layout[1])
    ax2.plot(spread.index, spread, color="purple", linewidth=0.8)
    ax2.axhline(spread.mean(), color="black", linestyle="--", linewidth=0.8, label="Mean")
    ax2.fill_between(spread.index, spread.mean() - spread.std(),
                     spread.mean() + spread.std(), alpha=0.15, color="purple")
    ax2.set_title(f"Spread  ({t1} − {r['hedge_ratio']:.3f}×{t2} − {r['intercept']:.2f})")
    ax2.legend()

    # — Rolling Z-Score + signals
    ax3 = fig.add_subplot(gs_layout[2])
    ax3.plot(zscore.index, zscore, color="teal", linewidth=0.8, label="Z-Score")
    ax3.axhline( z_entry, color="red",    linestyle="--", linewidth=1, label=f"Entry ±{z_entry}")
    ax3.axhline(-z_entry, color="red",    linestyle="--", linewidth=1)
    ax3.axhline( z_exit,  color="orange", linestyle=":",  linewidth=1, label=f"Exit ±{z_exit}")
    ax3.axhline(-z_exit,  color="orange", linestyle=":",  linewidth=1)
    ax3.axhline(0, color="black", linewidth=0.5)

    long_mask  = signals ==  1
    short_mask = signals == -1
    ax3.fill_between(zscore.index, -z_entry - 1, z_entry + 1,
                     where=long_mask,  alpha=0.12, color="green", label="Long spread")
    ax3.fill_between(zscore.index, -z_entry - 1, z_entry + 1,
                     where=short_mask, alpha=0.12, color="red",   label="Short spread")
    ax3.set_title(f"Rolling Z-Score ({r['roll_window']}-day window)")
    ax3.set_ylim(-z_entry - 1, z_entry + 1)
    ax3.legend(loc="upper left", fontsize=8)

    # — Cumulative PnL
    ax4 = fig.add_subplot(gs_layout[3])
    ax4.plot(cum_pnl.index, r["cum_pnl_gross"], color="gray", linestyle="--",
             linewidth=0.8, label="Before costs")
    ax4.plot(cum_pnl.index, cum_pnl, color="darkgreen", linewidth=1,
             label=f"After costs ({r['cost_bps']:g} bps)")
    ax4.axhline(0, color="black", linewidth=0.6)
    ax4.fill_between(cum_pnl.index, 0, cum_pnl,
                     where=(cum_pnl >= 0), alpha=0.2, color="green")
    ax4.fill_between(cum_pnl.index, 0, cum_pnl,
                     where=(cum_pnl <  0), alpha=0.2, color="red")
    ax4.set_title(f"Cumulative Strategy PnL  (Sharpe: {r['sharpe']:.2f} net, "
                  f"{r['sharpe_gross']:.2f} before costs)")
    ax4.set_ylabel("Cumulative Spread PnL ($)")
    ax4.legend(loc="upper left", fontsize=8)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_comparison(results, save_path):
    """One column per pair: rebased prices, standardised spread, cumulative PnL.

    The spread row shares its y-axis so a stationary spread and a drifting one
    can be compared directly.
    """
    n = len(results)
    fig, axes = plt.subplots(3, n, figsize=(7 * n, 11), squeeze=False)
    fig.suptitle("Cointegrated vs Non-Cointegrated Pairs", fontsize=15, fontweight="bold")

    for j, r in enumerate(results):
        t1, t2 = r["ticker1"], r["ticker2"]
        _, score, _ = score_pair(r)

        # — Prices rebased to 100: both pairs can look like they "move together"
        ax = axes[0, j]
        ax.plot(r["p1"].index, 100 * r["p1"] / r["p1"].iloc[0], color="steelblue",  label=t1)
        ax.plot(r["p2"].index, 100 * r["p2"] / r["p2"].iloc[0], color="darkorange", label=t2, alpha=0.8)
        ax.set_title(f"{t1} / {t2}   (score {score}/5)\n"
                     f"Prices rebased to 100  ·  correlation {r['correlation']:.2f}")
        ax.legend(loc="upper left")

        # — Spread in standard deviations: only the cointegrated one keeps returning to 0
        ax = axes[1, j]
        spread = r["spread"]
        std_spread = (spread - spread.mean()) / spread.std()
        ax.plot(std_spread.index, std_spread, color="purple", linewidth=0.8)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.axhline( r["z_entry"], color="red", linestyle="--", linewidth=0.8)
        ax.axhline(-r["z_entry"], color="red", linestyle="--", linewidth=0.8)
        hl_str = f"{r['half_life']:.0f} d" if not np.isnan(r["half_life"]) else "N/A"
        ax.set_title(f"Standardised spread  ·  coint p = {r['coint_pval']:.4f}"
                     f"  ·  half-life {hl_str}")
        ax.set_ylabel("Std devs from mean")

        # — Cumulative PnL of the z-score strategy
        ax = axes[2, j]
        cum_pnl = r["cum_pnl"]
        ax.plot(cum_pnl.index, r["cum_pnl_gross"], color="gray", linestyle="--",
                linewidth=0.8, label="Before costs")
        ax.plot(cum_pnl.index, cum_pnl, color="darkgreen", linewidth=1,
                label=f"After costs ({r['cost_bps']:g} bps)")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.fill_between(cum_pnl.index, 0, cum_pnl, where=(cum_pnl >= 0), alpha=0.2, color="green")
        ax.fill_between(cum_pnl.index, 0, cum_pnl, where=(cum_pnl <  0), alpha=0.2, color="red")
        ax.set_title(f"Cumulative strategy PnL  ·  Sharpe {r['sharpe']:.2f} net of costs")
        ax.set_ylabel("Cumulative Spread PnL ($)")
        ax.legend(loc="upper left", fontsize=8)

    # Same scale on every spread panel so the difference is visible at a glance
    lim = max(abs(a) for ax in axes[1] for a in ax.get_ylim())
    for ax in axes[1]:
        ax.set_ylim(-lim, lim)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ── Main ──────────────────────────────────────────────────────────────────────
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Test stock pairs for cointegration and backtest a z-score mean-reversion strategy.",
    )
    parser.add_argument("--pair", nargs=2, action="append", metavar=("TICKER1", "TICKER2"),
                        help="pair to analyse; repeat for several pairs "
                             "(default: XOM GS and V MA)")
    parser.add_argument("--start", default=START, help=f"start date, YYYY-MM-DD (default: {START})")
    parser.add_argument("--end", default=END, help=f"end date, YYYY-MM-DD (default: {END})")
    parser.add_argument("--z-entry", type=float, default=Z_ENTRY,
                        help=f"|z| above which a position is opened (default: {Z_ENTRY})")
    parser.add_argument("--z-exit", type=float, default=Z_EXIT,
                        help=f"|z| below which a position is closed (default: {Z_EXIT})")
    parser.add_argument("--window", type=int, default=ROLL_WINDOW,
                        help=f"rolling window in trading days for the z-score (default: {ROLL_WINDOW})")
    parser.add_argument("--cost-bps", type=float, default=COST_BPS,
                        help=f"transaction cost per trade in basis points of the value traded; "
                             f"0 disables costs (default: {COST_BPS:g})")
    parser.add_argument("--no-show", action="store_true",
                        help="save charts without opening a window")
    args = parser.parse_args(argv)
    args.pair = [(a.upper(), b.upper()) for a, b in args.pair] if args.pair else DEFAULT_PAIRS
    return args


def main(argv=None):
    # The report uses Unicode symbols; Windows consoles and redirected output
    # otherwise default to a legacy code page that can't encode them.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    all_results = []

    for ticker1, ticker2 in args.pair:
        print(f"Fetching {ticker1} and {ticker2} from Yahoo Finance...")
        prices = fetch_prices(ticker1, ticker2, args.start, args.end)
        print(f"Data loaded: {len(prices)} trading days ({prices.index[0].date()} → {prices.index[-1].date()})\n")

        results = analyze_pair(prices, ticker1, ticker2, args.z_entry, args.z_exit, args.window,
                               cost_bps=args.cost_bps)
        print_report(results)

        save_path = f"pairs_trading_{ticker1}_{ticker2}.png"
        plot_analysis(results, save_path)
        print(f"Chart saved → {save_path}\n")
        all_results.append(results)

    if len(all_results) > 1:
        print_comparison(all_results)
        save_path = "pairs_trading_comparison.png"
        plot_comparison(all_results, save_path)
        print(f"Comparison chart saved → {save_path}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()

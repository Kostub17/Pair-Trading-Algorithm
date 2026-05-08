"""
Pairs Trading Analysis: XOM vs GS
Metrics: Correlation, Cointegration (Engle-Granger), ADF on Spread,
         OLS Hedge Ratio, Rolling Z-Score, Signal Generation, Backtest PnL
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import yfinance as yf
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


# ── Parameters ────────────────────────────────────────────────────────────────
TICKER1 = "XOM"
TICKER2 = "GS"
START = "2018-01-01"
END = "2026-01-01"
Z_ENTRY = 2.0
Z_EXIT = 0.5
ROLL_WINDOW = 60   # rolling window (trading days) for z-score

# ── 1. Fetch Data ─────────────────────────────────────────────────────────────
print("Fetching data from Yahoo Finance...")
raw = yf.download([TICKER1, TICKER2], start=START, end=END, auto_adjust=True, progress=False)

if isinstance(raw.columns, pd.MultiIndex):
    prices = raw["Close"]
else:
    prices = raw[["Close"]].rename(columns={"Close": TICKER1})

prices = prices[[TICKER1, TICKER2]].dropna()
print(f"Data loaded: {len(prices)} trading days ({prices.index[0].date()} → {prices.index[-1].date()})\n")

p1, p2 = prices[TICKER1], prices[TICKER2]

# ── 2. Correlation ────────────────────────────────────────────────────────────
correlation = p1.corr(p2)

# ── 3. OLS Hedge Ratio ────────────────────────────────────────────────────────
X = add_constant(p2.values)
model = OLS(p1.values, X).fit()
hedge_ratio = model.params[1]
intercept   = model.params[0]

# ── 4. Spread ─────────────────────────────────────────────────────────────────
spread = p1 - hedge_ratio * p2 - intercept

# ── 5. ADF Test on Spread (stationarity) ─────────────────────────────────────
adf_stat, adf_pval, _, _, adf_crit, _ = adfuller(spread, autolag="AIC")

# ── 6. Cointegration Test ─────────────────────────────────────────────────────
coint_stat, coint_pval, coint_crit = coint(p1, p2)

# ── 7. Half-Life of Mean Reversion ───────────────────────────────────────────
spread_lag  = spread.shift(1).dropna()
spread_diff = spread.diff().dropna()
ols_hl      = OLS(spread_diff.values, add_constant(spread_lag.values)).fit()
lam         = ols_hl.params[1]
half_life   = -np.log(2) / lam if lam < 0 else np.nan

# ── 8. Rolling Z-Score ────────────────────────────────────────────────────────
roll_mean = spread.rolling(ROLL_WINDOW).mean()
roll_std  = spread.rolling(ROLL_WINDOW).std()
zscore    = (spread - roll_mean) / roll_std

# ── 9. Signal Generation ──────────────────────────────────────────────────────
signals  = pd.Series(0, index=zscore.index)
position = 0
for i, z in enumerate(zscore):
    if np.isnan(z):
        signals.iloc[i] = 0
        continue
    if position == 0:
        if z >  Z_ENTRY: position = -1
        elif z < -Z_ENTRY: position =  1
    elif position ==  1 and z > -Z_EXIT: position = 0
    elif position == -1 and z <  Z_EXIT: position = 0
    signals.iloc[i] = position

# ── 10. Simple PnL Backtest ───────────────────────────────────────────────────
spread_ret  = spread.diff()
strat_ret   = signals.shift(1) * spread_ret
cum_pnl     = strat_ret.cumsum()
total_trades = (signals.diff().abs() > 0).sum()
sharpe = (strat_ret.mean() / strat_ret.std()) * np.sqrt(252) if strat_ret.std() != 0 else 0

# ── 11. Verdict ───────────────────────────────────────────────────────────────
CORR_OK   = correlation > 0.6
COINT_OK  = coint_pval  < 0.05
ADF_OK    = adf_pval    < 0.05
HL_OK     = not np.isnan(half_life) and 5 <= half_life <= 126
SHARPE_OK = sharpe > 0.5

score   = sum([CORR_OK, COINT_OK, ADF_OK, HL_OK, SHARPE_OK])
verdict = (
    "✅ STRONG PAIR — suitable for pairs trading"  if score >= 4 else
    "⚠️  MODERATE PAIR — use with caution"          if score == 3 else
    "❌ WEAK PAIR — not recommended for pairs trading"
)

# ── 12. Print Report ──────────────────────────────────────────────────────────
SEP = "=" * 58
print(SEP)
print(f"  PAIRS TRADING ANALYSIS: {TICKER1} vs {TICKER2}")
print(SEP)

def chk(ok): return "✅ PASS" if ok else "❌ FAIL"

print(f"\n{'METRIC':<35} {'VALUE':>10}   {'STATUS'}")
print("-" * 58)
print(f"{'Pearson Correlation':<35} {correlation:>10.4f}   {chk(CORR_OK)}  (threshold > 0.60)")
print(f"{'Cointegration p-value':<35} {coint_pval:>10.4f}   {chk(COINT_OK)}  (threshold < 0.05)")
print(f"{'ADF p-value (spread)':<35} {adf_pval:>10.4f}   {chk(ADF_OK)}  (threshold < 0.05)")
hl_str = f"{half_life:.1f} days" if not np.isnan(half_life) else "N/A"
print(f"{'Half-Life of Mean Reversion':<35} {hl_str:>10}   {chk(HL_OK)}  (5–126 days ideal)")
print(f"{'Annualised Sharpe (backtest)':<35} {sharpe:>10.4f}   {chk(SHARPE_OK)}  (threshold > 0.50)")
print(f"{'OLS Hedge Ratio':<35} {hedge_ratio:>10.4f}")
print(f"{'Total Signals Generated':<35} {total_trades:>10}")
print(f"{'Score':<35} {score}/5")
print("-" * 58)
print(f"\n  VERDICT: {verdict}")
print(f"\n{SEP}\n")

# ── 13. Plots ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 14))
fig.suptitle(f"Pairs Trading Analysis: {TICKER1} vs {TICKER2}", fontsize=15, fontweight="bold")
gs_layout = gridspec.GridSpec(4, 1, figure=fig, hspace=0.45)

# — Price history
ax1 = fig.add_subplot(gs_layout[0])
ax1b = ax1.twinx()
ax1.plot(p1.index, p1, color="steelblue",  label=TICKER1)
ax1b.plot(p2.index, p2, color="darkorange", label=TICKER2, alpha=0.8)
ax1.set_ylabel(TICKER1, color="steelblue")
ax1b.set_ylabel(TICKER2, color="darkorange")
ax1.set_title("Normalised Price History")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax1b.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

# — Spread
ax2 = fig.add_subplot(gs_layout[1])
ax2.plot(spread.index, spread, color="purple", linewidth=0.8)
ax2.axhline(spread.mean(), color="black", linestyle="--", linewidth=0.8, label="Mean")
ax2.fill_between(spread.index, spread.mean() - spread.std(),
                 spread.mean() + spread.std(), alpha=0.15, color="purple")
ax2.set_title(f"Spread  ({TICKER1} − {hedge_ratio:.3f}×{TICKER2} − {intercept:.2f})")
ax2.legend()

# — Rolling Z-Score + signals
ax3 = fig.add_subplot(gs_layout[2])
ax3.plot(zscore.index, zscore, color="teal", linewidth=0.8, label="Z-Score")
ax3.axhline( Z_ENTRY, color="red",    linestyle="--", linewidth=1, label=f"Entry ±{Z_ENTRY}")
ax3.axhline(-Z_ENTRY, color="red",    linestyle="--", linewidth=1)
ax3.axhline( Z_EXIT,  color="orange", linestyle=":",  linewidth=1, label=f"Exit ±{Z_EXIT}")
ax3.axhline(-Z_EXIT,  color="orange", linestyle=":",  linewidth=1)
ax3.axhline(0, color="black", linewidth=0.5)

long_mask  = signals ==  1
short_mask = signals == -1
ax3.fill_between(zscore.index, -Z_ENTRY - 1, Z_ENTRY + 1,
                 where=long_mask,  alpha=0.12, color="green", label="Long spread")
ax3.fill_between(zscore.index, -Z_ENTRY - 1, Z_ENTRY + 1,
                 where=short_mask, alpha=0.12, color="red",   label="Short spread")
ax3.set_title(f"Rolling Z-Score ({ROLL_WINDOW}-day window)")
ax3.set_ylim(-Z_ENTRY - 1, Z_ENTRY + 1)
ax3.legend(loc="upper left", fontsize=8)

# — Cumulative PnL
ax4 = fig.add_subplot(gs_layout[3])
ax4.plot(cum_pnl.index, cum_pnl, color="darkgreen", linewidth=1)
ax4.axhline(0, color="black", linewidth=0.6)
ax4.fill_between(cum_pnl.index, 0, cum_pnl,
                 where=(cum_pnl >= 0), alpha=0.2, color="green")
ax4.fill_between(cum_pnl.index, 0, cum_pnl,
                 where=(cum_pnl <  0), alpha=0.2, color="red")
ax4.set_title(f"Cumulative Strategy PnL  (Sharpe: {sharpe:.2f})")
ax4.set_ylabel("Cumulative Spread PnL ($)")

plt.savefig("pairs_trading_XOM_GS.png", dpi=150, bbox_inches="tight")
print("Chart saved → pairs_trading_XOM_GS.png")
plt.show()
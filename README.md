# Pairs Trading: Cointegration Analysis & Backtest

A Python tool that tests whether two stocks are suitable for a **pairs trading** (statistical arbitrage) strategy, then backtests a z-score mean-reversion strategy on them, both in-sample and with a **walk-forward out-of-sample** test net of transaction costs.

By default it compares two pairs side by side:

| Pair | Why it was chosen |
|---|---|
| **XOM / GS** (ExxonMobil / Goldman Sachs) | Energy vs. banking: the prices are 76% correlated, but there is no economic reason for them to stay together |
| **V / MA** (Visa / Mastercard) | Two card networks with the same business model: a textbook economic link |

![Comparison of XOM/GS and V/MA](images/comparison_xom_gs_vs_v_ma.png)

## Key findings (Jan 2018 – Dec 2025)

**1. Correlation is not cointegration.** Both pairs look like they "move together" (top row), but only V/MA is cointegrated. The XOM/GS spread drifts away for years at a time; the V/MA spread keeps returning to its mean within weeks (second row).

**2. Look-ahead bias flatters the backtest.** Fitting the hedge ratio on the full period and then backtesting over that same period gives V/MA a Sharpe of 0.46. When every trade uses only a hedge ratio estimated from *past* data (walk-forward), it falls to 0.33.

**3. Costs matter.** At 5 bps per trade, costs take V/MA's out-of-sample Sharpe from 0.47 to 0.33, roughly 30% of the edge.

**4. A real relationship is stable; a spurious one is not.** Across 12 re-fits, V/MA's hedge ratio stays between 0.49 and 0.65 and 9 of 12 six-month windows are profitable. XOM/GS's hedge ratio changes sign (−0.29 to 0.21) and only 4 of 12 windows are profitable.

```
                                        XOM / GS            V / MA
------------------------------------------------------------------
Pearson Correlation                     0.7583 ✓          0.9932 ✓
Cointegration p-value                   0.8797 ✗          0.0014 ✓
ADF p-value (spread)                    0.7119 ✗          0.0002 ✓
Half-Life (days)                         363.0 ✗            33.5 ✓
OLS Hedge Ratio                           0.1263            0.5652

In-sample backtest (look-ahead)
  Sharpe (net of costs)                  -0.0770            0.4589
  Round-Trip Trades                           34                41

Walk-forward backtest (out-of-sample)
  Sharpe (net of costs)                -0.1559 ✗          0.3327 ✗
  Sharpe (before costs)                  -0.1212            0.4660
  Profitable Windows                        4/12              9/12
  Hedge Ratio Range                 -0.29 – 0.21       0.49 – 0.65
  Transaction Costs ($)                     2.87             13.39
  Round-Trip Trades                           25                30
------------------------------------------------------------------
Score                                        1/5               4/5
Verdict                                     WEAK            STRONG
```

V/MA passes every statistical test, but its out-of-sample Sharpe after costs (0.33) is below the 0.5 threshold. A genuinely cointegrated pair still gives a modest edge, not free money.

> Prices come from Yahoo Finance at run time, so re-running may give slightly different numbers as adjusted prices are revised.

## Method

| Step | What it does | Pass threshold |
|---|---|---|
| **Correlation** | Pearson correlation of prices | > 0.60 |
| **Hedge ratio** | OLS regression `P₁ = α + β·P₂`; the spread is `P₁ − β·P₂ − α` | n/a |
| **Cointegration** | Engle-Granger test on the two price series | p < 0.05 |
| **Stationarity** | Augmented Dickey-Fuller test on the spread | p < 0.05 |
| **Half-life** | From an AR(1) fit of Δspread on lagged spread: `−ln(2) / λ` | 5–126 days |
| **Signals** | Rolling 60-day z-score of the spread. Short the spread when z > +2, long when z < −2, exit when \|z\| < 0.5 | n/a |
| **Costs** | 5 bps of the dollar value of both legs, paid on every entry and exit | n/a |
| **Walk-forward backtest** | Fit the hedge ratio on the trailing 504 days (~2 yrs), trade the next 126 days (~6 months), roll forward and repeat | Sharpe > 0.5 |

Each pair is scored out of 5 (one point per threshold): 4–5 is **STRONG**, 3 is **MODERATE**, 0–2 is **WEAK**. The Sharpe point uses the walk-forward result, not the in-sample one.

A note on the ADF test: because the spread comes from an estimated regression, standard ADF critical values are somewhat too lenient. The Engle-Granger test applies the correct critical values, so treat it as the primary test.

### Per-pair detail

Each pair also gets its own chart showing the price history, spread, z-score with the periods a position was held, and PnL before and after costs:

![V/MA detailed analysis](images/analysis_v_ma.png)

## Quick start

```bash
git clone https://github.com/Kostub17/Pair-Trading-Algorithm.git
cd Pair-Trading-Algorithm
pip install -r requirements.txt

python Pair_Trading_Algorithm.py
```

This prints a report for each pair plus the comparison table, and saves the charts as PNG files in the current folder.

### Options

```bash
# Analyse any pair (repeat --pair to compare several)
python Pair_Trading_Algorithm.py --pair KO PEP
python Pair_Trading_Algorithm.py --pair XOM GS --pair V MA --pair KO PEP

# Change the period, thresholds, costs or walk-forward windows
python Pair_Trading_Algorithm.py --start 2015-01-01 --z-entry 1.5 --cost-bps 10
python Pair_Trading_Algorithm.py --train-days 252 --test-days 63

# Save charts without opening a window
python Pair_Trading_Algorithm.py --no-show
```

Run `python Pair_Trading_Algorithm.py --help` for every option.

Try `--pair KO PEP`: Coca-Cola / PepsiCo is a classic textbook pair, but over this period it is **not** cointegrated (p ≈ 0.95).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The test suite uses synthetic price series with known properties, so it runs offline in about 2 seconds. Among other things, it checks that:

- the hedge ratio and half-life match their known true values
- entry and exit signals fire at the right thresholds, and a position only earns PnL from the day after its signal
- transaction costs are charged on every entry and exit
- **the walk-forward backtest has no look-ahead bias**: scrambling all prices after a given day leaves every earlier PnL value unchanged
- the analysis tells a cointegrated pair apart from two unrelated random walks

## Project structure

```
Pair_Trading_Algorithm.py   # analysis, backtests, report, charts, CLI
tests/
  test_pair_trading.py      # pytest suite (synthetic data, no network)
images/                     # charts used in this README
requirements.txt            # runtime dependencies
requirements-dev.txt        # + pytest
```

## Limitations

- **Simplified position sizing.** PnL is measured per unit of spread (1 share of the first stock against β shares of the second), with no capital allocation, leverage or margin. The Sharpe ratio is computed on that daily dollar PnL.
- **Simple cost model.** A flat basis-point cost per trade; no market impact, short-borrow fees or financing costs.
- **Same-close execution.** A signal computed from a day's closing prices is assumed to fill at that same close. In practice you could only trade slightly later, so results are mildly optimistic.
- **The statistical tests use the full period.** The backtest is walk-forward, but the cointegration, ADF and half-life results describe the whole sample.
- **One pair at a time.** There is no portfolio of pairs and no pair-selection search.

## Possible extensions

- Kalman filter for a continuously updated hedge ratio
- Johansen test for baskets of more than two assets
- Screening a universe of stocks for cointegrated pairs, with multiple-testing correction
- Volatility-based position sizing and a portfolio of pairs

## License

[MIT](LICENSE)

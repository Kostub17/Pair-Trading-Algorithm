"""Tests for the pairs trading analysis.

All tests use synthetic price series with known properties, so they run
offline and deterministically (no Yahoo Finance calls).
"""

import numpy as np
import pandas as pd
import pytest

import Pair_Trading_Algorithm as pt


# ── Synthetic data ────────────────────────────────────────────────────────────
def random_walk(n, seed, start=100.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(start + rng.normal(0, 1, n).cumsum(), index=idx)


def ar1(n, phi, seed, sigma=1.0):
    """Mean-reverting AR(1) process: x_t = phi * x_{t-1} + noise."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0, sigma)
    return x


@pytest.fixture
def cointegrated_pair():
    """p1 = 10 + 2 * p2 + stationary noise, so the true hedge ratio is 2."""
    n = 1500
    p2 = random_walk(n, seed=1)
    p1 = 10 + 2.0 * p2 + ar1(n, phi=0.9, seed=2)
    return p1, p2


@pytest.fixture
def independent_pair():
    """Two unrelated random walks: not cointegrated."""
    n = 1500
    return random_walk(n, seed=3), random_walk(n, seed=4)


# ── Hedge ratio & spread ──────────────────────────────────────────────────────
def test_hedge_ratio_recovers_known_coefficients(cointegrated_pair):
    p1, p2 = cointegrated_pair
    hedge_ratio, intercept = pt.hedge_ratio_ols(p1, p2)
    assert hedge_ratio == pytest.approx(2.0, abs=0.05)
    assert intercept == pytest.approx(10.0, abs=5.0)


def test_spread_removes_the_hedged_leg():
    p1 = pd.Series([12.0, 14.0, 16.0])
    p2 = pd.Series([1.0, 2.0, 3.0])
    spread = pt.compute_spread(p1, p2, hedge_ratio=2.0, intercept=10.0)
    assert spread.tolist() == [0.0, 0.0, 0.0]


# ── Half-life ─────────────────────────────────────────────────────────────────
def test_half_life_matches_ar1_theory():
    # For x_t = phi * x_{t-1} + e, the regression of Δx on x_{t-1} has slope
    # lambda = phi - 1, so half-life = -ln(2) / (phi - 1).
    phi = 0.9
    spread = pd.Series(ar1(5000, phi=phi, seed=5))
    expected = -np.log(2) / (phi - 1)
    assert pt.half_life(spread) == pytest.approx(expected, rel=0.15)


def test_half_life_is_nan_without_mean_reversion():
    rng = np.random.default_rng(6)
    x = np.zeros(300)
    for t in range(1, 300):
        x[t] = 1.01 * x[t - 1] + rng.normal()   # explosive: moves away from its mean
    assert np.isnan(pt.half_life(pd.Series(x)))


# ── Z-score ───────────────────────────────────────────────────────────────────
def test_rolling_zscore_values():
    z = pt.rolling_zscore(pd.Series([1.0, 2.0, 3.0, 5.0]), window=3)
    assert z.iloc[:2].isna().all()                # not enough history yet
    assert z.iloc[2] == pytest.approx(1.0)        # (3 - 2) / 1
    assert z.iloc[3] == pytest.approx((5 - 10 / 3) / np.std([2, 3, 5], ddof=1))


# ── Signals ───────────────────────────────────────────────────────────────────
def test_signals_enter_and_exit_at_thresholds():
    z = pd.Series([np.nan, 0.0, 2.5, 1.0, 0.4, -2.5, -1.0, -0.4, 0.0])
    signals = pt.generate_signals(z, z_entry=2.0, z_exit=0.5)
    #                         nan  0  2.5  1.0  0.4 -2.5 -1.0 -0.4  0
    assert signals.tolist() == [0,  0,  -1,  -1,   0,   1,   1,   0,  0]


def test_signals_exit_before_reversing():
    # A jump from +2.5 to -2.5 closes the short; it does not flip straight to long.
    z = pd.Series([2.5, -2.5, -2.5])
    assert pt.generate_signals(z, 2.0, 0.5).tolist() == [-1, 0, 1]


# ── Backtest ──────────────────────────────────────────────────────────────────
def test_backtest_trades_on_the_next_day():
    spread  = pd.Series([0.0, 1.0, 3.0, 2.0])
    signals = pd.Series([1, 1, 0, 0])
    bt = pt.backtest(spread, signals)
    # Long from day 0's close: earns +1 on day 1 and +2 on day 2, flat for day 3's -1
    assert bt["strat_ret"].tolist() == pytest.approx([0.0, 1.0, 2.0, 0.0])
    assert bt["num_trades"] == 1


def test_backtest_charges_costs_on_entry_and_exit():
    spread   = pd.Series([0.0, 1.0, 3.0, 2.0])
    signals  = pd.Series([1, 1, 0, 0])
    notional = pd.Series(100.0, index=spread.index)
    bt = pt.backtest(spread, signals, notional=notional, cost_bps=10)
    # Two position changes × $100 traded × 10 bps = $0.20
    assert bt["total_costs"] == pytest.approx(0.2)
    assert bt["strat_ret"].sum() == pytest.approx(3.0 - 0.2)
    assert bt["cum_pnl"].iloc[-1] == pytest.approx(bt["cum_pnl_gross"].iloc[-1] - 0.2)


# ── Walk-forward ──────────────────────────────────────────────────────────────
def test_walk_forward_windows_and_hedge_ratio(cointegrated_pair):
    p1, p2 = cointegrated_pair
    wf = pt.walk_forward(p1, p2, train_days=500, test_days=250,
                         z_entry=2.0, z_exit=0.5, roll_window=60)
    assert len(wf["windows"]) == 4                  # (1500 - 500) / 250
    assert len(wf["strat_ret"]) == 1000             # every out-of-sample day, once
    for w in wf["windows"]:
        # each fit sees only 500 noisy days, so allow some estimation error
        assert w["hedge_ratio"] == pytest.approx(2.0, abs=0.25)


def test_walk_forward_needs_enough_history(cointegrated_pair):
    p1, p2 = cointegrated_pair
    assert pt.walk_forward(p1, p2, train_days=len(p1), test_days=100,
                           z_entry=2.0, z_exit=0.5, roll_window=60) is None


def test_walk_forward_has_no_look_ahead(cointegrated_pair):
    """Changing prices after day k must not change any PnL before day k."""
    p1, p2 = cointegrated_pair
    k = 900   # in the middle of a test window
    kwargs = dict(train_days=500, test_days=250, z_entry=2.0, z_exit=0.5, roll_window=60)

    original = pt.walk_forward(p1, p2, **kwargs)["strat_ret"]

    shocked_p1 = p1.copy()
    shocked_p1.iloc[k:] *= np.random.default_rng(7).uniform(0.5, 1.5, len(p1) - k)
    shocked = pt.walk_forward(shocked_p1, p2, **kwargs)["strat_ret"]

    before_k = p1.index[k - 1]
    pd.testing.assert_series_equal(original.loc[:before_k], shocked.loc[:before_k])
    assert not original.equals(shocked)   # the shock did change later PnL


# ── End to end ────────────────────────────────────────────────────────────────
def analyse(p1, p2):
    prices = pd.DataFrame({"A": p1, "B": p2})
    return pt.analyze_pair(prices, "A", "B", z_entry=2.0, z_exit=0.5, roll_window=60,
                           cost_bps=5, train_days=500, test_days=250)


def test_analysis_tells_cointegrated_from_independent(cointegrated_pair, independent_pair):
    good = analyse(*cointegrated_pair)
    bad  = analyse(*independent_pair)

    assert good["coint_pval"] < 0.05
    assert bad["coint_pval"]  > 0.05
    assert good["half_life"] < bad["half_life"] or np.isnan(bad["half_life"])
    assert pt.score_pair(good)[1] > pt.score_pair(bad)[1]


# ── Scoring ───────────────────────────────────────────────────────────────────
def fake_result(sharpe, wf_sharpe):
    return {
        "correlation": 0.9, "coint_pval": 0.01, "adf_pval": 0.01, "half_life": 30.0,
        "sharpe": sharpe,
        "wf": None if wf_sharpe is None else {"sharpe": wf_sharpe},
    }


def test_score_uses_out_of_sample_sharpe():
    # A great in-sample Sharpe must not rescue a poor out-of-sample one
    checks, score, _ = pt.score_pair(fake_result(sharpe=2.0, wf_sharpe=0.1))
    assert not checks["sharpe"]
    assert score == 4


def test_score_falls_back_to_in_sample_without_walk_forward():
    checks, score, verdict = pt.score_pair(fake_result(sharpe=0.8, wf_sharpe=None))
    assert checks["sharpe"]
    assert score == 5
    assert "STRONG" in verdict


# ── Command line ──────────────────────────────────────────────────────────────
def test_parse_args_defaults_and_uppercasing():
    assert pt.parse_args([]).pair == pt.DEFAULT_PAIRS
    assert pt.parse_args(["--pair", "ko", "pep"]).pair == [("KO", "PEP")]


@pytest.mark.parametrize("argv", [
    ["--train-days", "50", "--window", "60"],
    ["--test-days", "0"],
])
def test_parse_args_rejects_invalid_walk_forward_settings(argv):
    with pytest.raises(SystemExit):
        pt.parse_args(argv)

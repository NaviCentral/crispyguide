"""The significance tools on made-up returns where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from crispyguide.research import significance

DAYS = pd.bdate_range("2010-01-01", periods=2520)  # ten years


def market(seed=1):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0004, 0.01, len(DAYS)), index=DAYS)


def daily(strategy, benchmark):
    return pd.DataFrame({"strategy": strategy, "benchmark": benchmark, "risk_free": 0.0001})


def test_reshuffles_keep_runs_of_about_the_block_length():
    rows = significance.blocks(1000, 200, 20, np.random.default_rng(0))
    assert rows.shape == (200, 1000) and rows.min() >= 0 and rows.max() < 1000
    continues = (np.diff(rows, axis=1) % 1000 == 1).mean()
    assert continues == pytest.approx(1 - 1 / 20, abs=0.01)


def test_a_real_edge_is_told_from_luck():
    spy = market()
    rng = np.random.default_rng(2)
    # 8% a year more than SPY with little noise around it: unmistakable.
    edge = significance.bootstrap(daily(spy + 0.08 / 252 + rng.normal(0, 0.001, len(DAYS)), spy),
                                  resamples=400)
    assert edge.beats_spy_return > 0.99 and edge.intervals["CAGR over SPY"][0] > 0
    assert edge.alpha == pytest.approx(0.08, abs=0.02) and edge.alpha_t > 3
    assert edge.beta == pytest.approx(1.0, abs=0.02)
    # The same market plus noise that averages exactly nothing: no edge to find.
    wobble = rng.normal(0, 0.006, len(DAYS))
    noise = significance.bootstrap(daily(spy + wobble - wobble.mean(), spy), resamples=400)
    low, high = noise.intervals["CAGR over SPY"]
    assert low < 0 < high and 0.1 < noise.beats_spy_return < 0.9 and abs(noise.alpha_t) < 2
    low, high = noise.intervals["Max drawdown"]
    assert -1 < low < high < 0


def test_leverage_is_not_alpha():
    spy = market()
    geared = significance.bootstrap(daily(1.5 * spy - 0.5 * 0.0001, spy), resamples=200)
    assert geared.beta == pytest.approx(1.5, abs=0.01)
    assert geared.alpha == pytest.approx(0.0, abs=0.001)  # more return, all of it from beta


def test_the_best_of_many_lucky_variants_is_not_significant():
    rng = np.random.default_rng(3)
    months = pd.date_range("2001-01-31", periods=300, freq="ME")
    luck = pd.DataFrame(rng.normal(0, 0.03, (300, 200)), index=months,
                        columns=[f"v{k}" for k in range(200)])
    table = significance.best_of_many(luck, resamples=500)
    best = table["t"].idxmax()
    assert table.loc[best, "p_alone"] < 0.05  # looks significant taken alone
    assert table.loc[best, "adjusted_p"] > 0.2  # but it's the best of 200 with no edge

    luck["real"] = luck["v0"] + 0.012  # one variant with a true 1.2% a month
    table = significance.best_of_many(luck, resamples=500)
    assert table["t"].idxmax() == "real" and table.loc["real", "adjusted_p"] < 0.05
    assert (table.drop(index="real")["adjusted_p"] > 0.05).all()


def test_market_adjusted_returns_remove_beta():
    spy = market()
    risk_free = pd.Series(0.0001, index=DAYS)
    rng = np.random.default_rng(4)
    variants = pd.DataFrame({"geared": 1.5 * spy - 0.5 * 0.0001,
                             "skilled": 0.5 * spy + 0.0003 + rng.normal(0, 0.002, len(DAYS))})
    edge = significance.market_adjusted(variants, spy, risk_free).mean() * 252
    assert edge["geared"] == pytest.approx(0.0, abs=0.002)
    assert edge["skilled"] == pytest.approx(0.0003 * 252 - 0.5 * 0.0001 * 252, abs=0.02)

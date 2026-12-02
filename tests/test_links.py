"""Connections: which stocks move together, and what each responds to."""

import numpy as np
import pandas as pd
import pytest
from synthetic import build_lake

from crispyguide import cli
from crispyguide.observatory import links

DAYS = pd.bdate_range("2024-01-01", periods=260)


def moves(seed: int = 3):
    """Daily returns of 30 stocks: ten each move with their sector's own factor on top of
    the market, except the last stock of sector A, which moves with sector B's."""
    rng = np.random.default_rng(seed)
    market = pd.Series(rng.normal(0, 0.01, len(DAYS)), index=DAYS)
    factors = {s: rng.normal(0, 0.01, len(DAYS)) for s in "ABC"}
    returns, sectors = {}, {}
    for k in range(30):
        sector = "ABC"[k // 10]
        moved_by = "B" if k == 9 else sector
        returns[f"T{k:02d}"] = (1.2 * market + factors[moved_by]
                                + rng.normal(0, 0.006, len(DAYS)))
        sectors[f"T{k:02d}"] = sector
    return pd.DataFrame(returns, index=DAYS), market, pd.Series(sectors)


def test_what_is_left_after_the_market_says_which_sector_a_stock_trades_like():
    returns, market, sectors = moves()
    z = links.residuals(returns, market)
    assert z.shape == (30, 260) and np.allclose((z ** 2).sum(axis=1), 1.0)
    # Two stocks of one sector share its factor; two of different sectors share nothing.
    assert float(z.loc["T00"] @ z.loc["T01"]) > 0.6
    assert abs(float(z.loc["T00"] @ z.loc["T15"])) < 0.2
    fit = links.sector_fit(z, sectors)
    likes = links._likes(fit, sectors)
    assert (likes["like"].drop("T09") == sectors.drop("T09")).all()
    assert likes.loc["T09", "like"] == "B" and likes.loc["T09", "own_fit"] < 0.2
    assert likes.loc["T09", "like_fit"] > 0.6 and likes.loc["T00", "own_fit"] > 0.6
    # A stock with too few days is left out; one that never moved is too.
    returns.iloc[:100, 0] = np.nan
    returns["T05"] = 0.0
    assert set(returns.columns) - set(links.residuals(returns, market).index) == {"T00", "T05"}


def test_responses_are_measured_with_the_other_drivers_held_still(monkeypatch):
    rng = np.random.default_rng(5)
    weeks = pd.date_range("2022-01-07", periods=150, freq="W-FRI")
    drivers = pd.DataFrame({"market": rng.normal(0, 0.02, 150), "rates": rng.normal(0, 0.1, 150),
                            "oil": rng.normal(0, 0.04, 150)}, index=weeks)
    drivers["oil"] += 0.5 * drivers["market"]  # oil and the market move together
    weekly = pd.DataFrame({
        "driller": 1.0 * drivers["market"] + 0.5 * drivers["oil"] + rng.normal(0, 0.01, 150),
        "utility": 0.5 * drivers["market"] - 0.2 * drivers["rates"] + rng.normal(0, 0.01, 150),
        "short": pd.Series(rng.normal(0, 0.01, 150), index=weeks).where(weeks > weeks[80])})
    found = links.respond(weekly, drivers).set_index(["name", "driver"])
    assert set(found.index.get_level_values("name")) == {"driller", "utility"}  # 69 weeks: too few
    assert found.loc[("driller", "oil"), "beta"] == pytest.approx(0.5, abs=0.06)
    assert found.loc[("driller", "market"), "beta"] == pytest.approx(1.0, abs=0.12)
    assert found.loc[("driller", "oil"), "t"] > 10 and abs(found.loc[("driller", "rates"), "t"]) < 3
    assert found.loc[("utility", "rates"), "beta"] == pytest.approx(-0.2, abs=0.03)
    # The effect is the beta times a typical week's move in the driver.
    assert found.loc[("utility", "rates"), "effect"] == pytest.approx(
        found.loc[("utility", "rates"), "beta"] * drivers["rates"].std())
    assert found["weeks"].eq(150).all()
    assert links.respond(weekly, drivers[[]]).empty


class Prices:
    """Stands in for the lake: the prices of a few holdings and of the market."""

    def __init__(self, returns: pd.DataFrame, market: pd.Series):
        self.wide = (1 + returns).cumprod()
        self.market = (1 + market).cumprod()

    def prices(self, symbols, column="closeadj"):
        return self.wide.reindex(columns=sorted(symbols))

    def fund_prices(self, symbols):
        return pd.DataFrame({"SPY": self.market})


def test_holdings_that_move_together_are_one_bet():
    returns, market, _ = moves()
    data = Prices(returns, market)
    # Five stocks of one sector: nearly one bet, all joined.
    same = links.bets(data, pd.Series(0.2, index=[f"T{k:02d}" for k in range(5)]))
    assert same["holdings"] == 5 and 1.0 <= same["bets"] < 1.5
    assert same["together"] == [[f"T{k:02d}" for k in range(5)]]
    assert same["weight_together"] == [pytest.approx(1.0)]
    # Two each from three sectors: three bets, three pairs.
    spread = links.bets(data, pd.Series(1 / 6, index=["T00", "T01", "T10", "T11", "T20", "T21"]))
    assert 3.0 < spread["bets"] < 4.0 and len(spread["together"]) == 3
    # Six unrelated holdings would be six bets.
    alone = pd.DataFrame(np.random.default_rng(9).normal(0, 0.01, (260, 6)), index=DAYS,
                         columns=list("abcdef"))
    assert links.bets(Prices(alone, market), pd.Series(1 / 6, index=list("abcdef")))[
        "bets"] == pytest.approx(6.0, abs=0.6)
    # The stock that trades like another sector joins that sector's holdings.
    mixed = links.bets(data, pd.Series({"T09": 0.5, "T10": 0.3, "T00": 0.2}))
    assert mixed["together"] == [["T09", "T10"]]
    assert mixed["weight_together"] == [pytest.approx(0.8)]
    assert links.bets(data, pd.Series({"T00": 1.0})) is None


def test_connections_are_built_kept_and_read_from_every_side(tmp_path, monkeypatch, capsys):
    from crispyguide.ask.tools import DEFINITIONS, Toolbox

    monkeypatch.setattr(links, "MIN_WEEKS", 40)  # the test lake is 84 weeks long
    data = build_lake(tmp_path / "lake")
    assert not links.ready(data, tmp_path)
    assert links.refresh(data, tmp_path) is True and links.refresh(data, tmp_path) is False
    held = links.load(data, tmp_path)
    assert links.ready(data, tmp_path) and len(held.stocks) == len(held.z) > 20
    assert np.allclose((held.z ** 2).sum(axis=1), 1.0, atol=1e-4)
    grouped = held.stocks[held.stocks["group"] != links.LONER]
    assert grouped["group"].nunique() == len(held.groups)
    assert held.groups["stocks"].sum() == len(grouped) and (grouped["group_fit"] >= 0.3).all()
    assert set(held.meta["typical"]) == {"market", "gold"}  # what this lake has
    assert set(held.responds["kind"]) == {"sector", "stock"}
    near = links.peers(held, "S01", 4)
    assert len(near) == 4 and "S01" not in set(near["ticker"])
    assert near["correlation"].is_monotonic_decreasing
    lines = " ".join(links.describe(held, "s01"))
    assert lines.startswith("S01 (Stock 1, Healthcare): over the past 252 trading days")
    assert "Closest company:" in lines and ("It sits in a group of" in lines
                                            or "It moves with no group" in lines)
    table = links.sector_responses(held)
    assert list(table.columns) == ["sector", "market", "gold", "t_market", "t_gold"]
    up, down = links.most(held, "gold", 5)
    assert (up["effect"] > 0).all() and (down["effect"] < 0).all()
    assert (up["t"] >= 2).all() and (down["t"] <= -2).all()
    with pytest.raises(ValueError, match="XYZ isn't among"):
        links.one(held, "xyz")
    with pytest.raises(ValueError, match="the drivers are"):
        links.most(held, "copper")

    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")

    def cg(*args) -> tuple[int, str]:
        code = cli.main(list(args))
        return code, capsys.readouterr().out

    code, out = cg("links")
    assert code == 0 and "Trading unlike their own sector" in out
    assert "Groups that move as one" in out and "What went with a typical week's rise" in out
    code, out = cg("links", "show", "S01")
    assert code == 0 and "closest company" in out and "Stock 1" in out
    code, out = cg("links", "driver", "gold")
    assert code == 0 and "Rose with it most" in out and "Fell with it most" in out
    assert cg("links", "show")[0] == 2 and cg("links", "show", "XYZ")[0] == 2

    box = Toolbox(data, tmp_path)
    assert "connections" in {d["name"] for d in DEFINITIONS}
    out = box.run("connections", {})
    assert not out.is_error and "Groups that move as one" in out.text and len(out.tables) == 3
    out = box.run("connections", {"ticker": "S01"})
    assert not out.is_error and "Closest company" in out.text and len(out.tables) == 2
    out = box.run("connections", {"driver": "gold"})
    assert "Rose with it most" in out.text
    assert box.run("connections", {"ticker": "XYZ"}).is_error


def test_the_connections_tab_shows_groups_and_a_stock(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from test_web import APP

    monkeypatch.setattr(links, "MIN_WEEKS", 40)
    build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("connections haven't been worked out" in i.value for i in at.info)
    assert not (tmp_path / "observatory").exists()  # opening the page builds nothing

    at.button(key="links.prepare.button").click().run()
    assert not at.exception
    assert (tmp_path / "observatory" / "links-stocks.parquet").exists()
    groups = next(t.value for t in at.dataframe if "sector_share" in t.value.columns)
    assert groups["stocks"].sum() <= 30
    assert any("Weekly returns over" in c.value for c in at.caption)
    at.text_input(key="links.ticker").set_value("S01").run()
    assert not at.exception
    assert any(m.value.startswith("**S01 (Stock 1, Healthcare)") for m in at.markdown)
    at.text_input(key="links.ticker").set_value("XYZ").run()
    assert any("XYZ isn't among" in e.value for e in at.error)

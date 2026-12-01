import math
import os

import pandas as pd
import pytest
from synthetic import DATES, RENAME, SPLIT, build_lake

from crispyguide.portfolio import db, holdings, importers, trades
from crispyguide.research import strategies
from crispyguide.research.data import to_returns


def webull_time(day) -> str:
    return pd.Timestamp(day).strftime("%m/%d/%Y") + " 10:00:00 EST"


DESKTOP_EXPORT = (
    "Name,Symbol,Side,Status,Filled,Total Qty,Price,Avg Price,Time-in-Force,"
    "Placed Time,Filled Time\n"
    f"Stock 1,S01,Buy,Filled,10,10,@12.00,11.95,DAY,{webull_time(DATES[10])},{webull_time(DATES[10])}\n"
    f"Option,S01250117C00010000,Buy,Filled,1,1,@1.00,1.00,DAY,{webull_time(DATES[11])},{webull_time(DATES[11])}\n"
    f"Stock 1,S01,Sell,Cancelled,0,5,@20.00,,GTC,{webull_time(DATES[12])},\n"
    f'Stock 3,S03,Buy,Partially Filled,"1,000",2000,@5.00,4.99,GTC,{webull_time(DATES[13])},{webull_time(DATES[13])}\n'
)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return build_lake(tmp_path_factory.mktemp("lake"))


@pytest.mark.skipif(os.name != "posix", reason="file modes are a POSIX feature")
def test_database_is_readable_by_its_owner_only(tmp_path):
    db.create_account(tmp_path, "Webull")
    assert db.path(tmp_path).stat().st_mode & 0o777 == 0o600
    db.path(tmp_path).chmod(0o644)  # an older file, or a different umask
    db.accounts(tmp_path)
    assert db.path(tmp_path).stat().st_mode & 0o777 == 0o600


# ---------------------------------------------------------------- importers


def test_webull_export_variants_are_read():
    parsed, skipped = importers.parse_webull_orders(DESKTOP_EXPORT.encode("utf-8-sig"))
    assert parsed[["symbol", "side", "quantity", "price"]].values.tolist() == [
        ["S01", "buy", 10.0, 11.95], ["S03", "buy", 1000.0, 4.99]]
    assert parsed["executed_at"].iloc[0] == pd.Timestamp(DATES[10]) + pd.Timedelta(hours=10)
    assert skipped == {"not a stock or ETF": 1, "not filled": 1}

    other = "Time,Symbol,Side,Qty,Average Fill Price,Status\n2024-03-01 10:00:00,XLE,SELL,3,$90.10,Filled\n"
    parsed, _ = importers.parse_webull_orders(other)
    assert parsed[["symbol", "side", "quantity", "price"]].values.tolist() == [
        ["XLE", "sell", 3.0, 90.10]]


def test_unrecognised_file_names_its_columns():
    with pytest.raises(importers.FormatError, match="Columns found: Date, Description, Amount"):
        importers.parse_webull_orders("Date,Description,Amount\n2024-01-02,Deposit,100\n")


def test_reimports_and_overlapping_exports_add_only_new_trades(tmp_path):
    account = db.create_account(tmp_path, "Webull")
    parsed, _ = importers.parse_webull_orders(DESKTOP_EXPORT)
    assert db.add_trades(tmp_path, account, parsed, "webull") == (2, 0)
    assert db.add_trades(tmp_path, account, parsed, "webull") == (0, 2)
    later = DESKTOP_EXPORT + (
        f"Stock 4,S04,Sell,Filled,2,2,@30,30.5,DAY,{webull_time(DATES[20])},{webull_time(DATES[20])}\n")
    added, existing = db.add_trades(tmp_path, account, importers.parse_webull_orders(later)[0],
                                    "webull")
    assert (added, existing) == (1, 2)


def test_holdings_csv_combines_lots_at_average_cost():
    parsed = importers.parse_holdings("Symbol,Shares,Avg Cost\nAAPL,10,$100\naapl,30,200\nXLE,5,\n")
    rows = parsed.set_index("symbol")
    assert rows.loc["AAPL", "quantity"] == 40
    assert rows.loc["AAPL", "cost_basis"] == pytest.approx(175.0)
    assert math.isnan(rows.loc["XLE", "cost_basis"])


# ---------------------------------------------------------------- holdings


def test_adjuster_follows_splits_and_renames_without_mixing_up_reused_tickers():
    actions = pd.DataFrame([
        {"date": pd.Timestamp("2022-01-31"), "action": "tickerchangefrom", "ticker": "METV",
         "contraticker": "META", "value": None},
        {"date": pd.Timestamp("2022-06-09"), "action": "tickerchangefrom", "ticker": "META",
         "contraticker": "FB", "value": None},
        {"date": pd.Timestamp("2023-01-03"), "action": "split", "ticker": "META",
         "contraticker": None, "value": 2.0},
    ])
    adjuster = holdings.Adjuster(actions)
    assert adjuster.resolve("FB", "2021-06-01") == ("META", 2.0)
    assert adjuster.resolve("META", "2021-06-01") == ("METV", 1.0)  # the ETF, before FB took it
    assert adjuster.resolve("META", "2023-01-03") == ("META", 1.0)  # already split


def test_holdings_replay_trades_from_the_latest_snapshot(tmp_path, dataset):
    account = db.create_account(tmp_path, "Webull")
    db.save_snapshot(tmp_path, account, DATES[150], pd.DataFrame(
        {"symbol": ["S01", RENAME[0]], "quantity": [100, 50], "cost_basis": [10.0, 20.0]}))
    fills = pd.DataFrame([
        # Before the snapshot, so already part of it.
        {"executed_at": DATES[100], "symbol": "S05", "side": "buy", "quantity": 5, "price": 9.0},
        {"executed_at": DATES[200], "symbol": "S01", "side": "buy", "quantity": 10, "price": 12.0},
        # After the 2-for-1 split, in post-split shares.
        {"executed_at": DATES[360], "symbol": "S01", "side": "sell", "quantity": 50, "price": 15.0},
    ]).assign(fees=0.0)
    fills["source_key"] = [f"test:{i}" for i in range(len(fills))]
    db.add_trades(tmp_path, account, fills, "test")

    now = holdings.holdings(dataset, tmp_path, account)
    rows = now.table.set_index("symbol")
    average = (100 * 10 + 10 * 12) / 110 / SPLIT[2]
    assert sorted(rows.index) == ["S01", RENAME[1]]
    assert rows.loc["S01", "quantity"] == pytest.approx(110 * SPLIT[2] - 50)
    assert rows.loc["S01", "avg_cost"] == pytest.approx(average)
    assert rows.loc[RENAME[1], "quantity"] == 50
    assert now.realized == pytest.approx(50 * (15 - average))
    assert now.trades_applied == 2

    before_split = holdings.holdings(dataset, tmp_path, account, as_of=DATES[250])
    assert before_split.table.set_index("symbol").loc["S01", "quantity"] == 110 * SPLIT[2]
    assert before_split.realized == 0


def test_a_snapshot_with_no_positions_still_counts(tmp_path, dataset):
    """All cash, or everything sold: the snapshot still resets holdings and carries cash."""
    account = db.create_account(tmp_path, "Webull")
    db.save_snapshot(tmp_path, account, DATES[300],
                     pd.DataFrame({"symbol": ["S03"], "quantity": [10]}), cash=50.0)
    db.save_snapshot(tmp_path, account, DATES[350],
                     pd.DataFrame(columns=["symbol", "quantity"]), cash=400.0)
    now = holdings.holdings(dataset, tmp_path, account)
    assert now.table.empty and now.since == DATES[350] and now.cash == 400.0

    held = holdings.daily_quantities(dataset, tmp_path, account)
    assert held.loc[DATES[340], "S03"] == 10 and held.loc[DATES[360]].sum() == 0

    tl = trades.trade_list(strategies.make("etf-rotation"), dataset, now, cash=now.cash)
    assert tl.capital == 400.0 and len(tl.orders) > 0
    # Each order carries its own symbol's price, whatever order the strategy ranked them in.
    close = dataset.prices(tl.orders["symbol"], "close").ffill().loc[tl.signal_date]
    assert tl.orders.set_index("symbol")["price"].to_dict() == pytest.approx(close.to_dict())
    assert (tl.orders["value"] == tl.orders["quantity"] * tl.orders["price"]).all()


def test_cash_follows_trades_after_the_snapshot(tmp_path, dataset):
    account = db.create_account(tmp_path, "Webull")
    db.save_snapshot(tmp_path, account, DATES[300],
                     pd.DataFrame({"symbol": ["S03"], "quantity": [10]}), cash=1000.0)
    fills = pd.DataFrame([
        {"executed_at": DATES[310], "symbol": "S04", "side": "buy", "quantity": 10,
         "price": 20.0, "fees": 1.0, "source_key": "a"},
        {"executed_at": DATES[311], "symbol": "S03", "side": "sell", "quantity": 4,
         "price": 25.0, "fees": 0.0, "source_key": "b"},
    ])
    db.add_trades(tmp_path, account, fills, "test")
    assert holdings.holdings(dataset, tmp_path, account).cash == pytest.approx(1000 - 201 + 100)
    no_cash = db.create_account(tmp_path, "Other")
    db.save_snapshot(tmp_path, no_cash, DATES[300], pd.DataFrame({"symbol": ["S03"], "quantity": [1]}))
    assert holdings.holdings(dataset, tmp_path, no_cash).cash is None


def test_performance_weights_each_day_by_the_previous_close(tmp_path, dataset):
    account = db.create_account(tmp_path, "Webull")
    db.save_snapshot(tmp_path, account, DATES[300], pd.DataFrame(
        {"symbol": ["S03", "S04"], "quantity": [10, 20]}))
    perf = holdings.performance(dataset, tmp_path, account)
    assert perf.index[0] == DATES[300] and perf["portfolio"].iloc[0] == 0

    close = dataset.prices(["S03", "S04"], "close")
    returns = to_returns(dataset.prices(["S03", "S04"], "closeadj"))
    values = close.loc[DATES[300]] * pd.Series({"S03": 10, "S04": 20})
    expected = (values * returns.loc[DATES[301]]).sum() / values.sum()
    assert perf.loc[DATES[301], "portfolio"] == pytest.approx(expected)


# ---------------------------------------------------------------- trade lists and plans


def test_trade_list_manages_only_what_the_strategy_can_hold(tmp_path, dataset):
    account = db.create_account(tmp_path, "Webull")
    strategy = strategies.make("stock-factors",
                               {"exclude_sectors": "", "top_n": "5", "keep_rank": "10"})
    ranked = strategy.rank(dataset, [dataset.calendar[-1]])[dataset.calendar[-1]]
    assert len(ranked) > 10
    kept, dropped = ranked.index[7], ranked.index[-1]  # rank 8 stays; the last one goes
    db.save_snapshot(tmp_path, account, dataset.calendar[-1], pd.DataFrame(
        {"symbol": ["SPY", kept, dropped], "quantity": [10, 3, 4]}))
    current = holdings.holdings(dataset, tmp_path, account)

    tl = trades.trade_list(strategy, dataset, current, cash=10_000)
    orders = tl.orders.set_index("symbol")
    assert "SPY" not in orders.index and tl.unmanaged["symbol"].tolist() == ["SPY"]
    assert orders.loc[dropped, "side"] == "sell" and orders.loc[dropped, "target"] == 0
    # Ranked within keep_rank, so it stays (no order at all if 3 shares is already the target).
    assert kept not in orders.index or orders.loc[kept, "target"] > 0
    assert all(float(t).is_integer() for t in orders["target"])
    assert tl.orders["side"].tolist() == sorted(tl.orders["side"], reverse=True)  # sells first
    assert 0 <= tl.cash_after < tl.capital * 0.2


def test_plan_review_matches_trades_to_orders(tmp_path, dataset):
    account = db.create_account(tmp_path, "Webull")
    orders = pd.DataFrame({"symbol": ["S01", "S02"], "side": ["buy", "sell"],
                           "quantity": [10, 5], "price": [20.0, 30.0]})
    db.save_plan(tmp_path, account, "stock-factors", {}, DATES[-1], 1000, orders)
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).floor("s")
    fills = pd.DataFrame([
        {"executed_at": today, "symbol": "S01", "side": "buy", "quantity": 10, "price": 20.2},
        {"executed_at": today, "symbol": "S07", "side": "buy", "quantity": 3, "price": 8.0},
    ]).assign(fees=0.0, source_key=["a", "b"])
    db.add_trades(tmp_path, account, fills, "test")

    plan = db.plans(tmp_path, account).iloc[0]
    review = trades.review(tmp_path, account, plan).set_index("symbol")
    assert review["status"].to_dict() == {"S01": "done", "S02": "not done", "S07": "not in plan"}
    assert review.loc["S01", "slippage"] == pytest.approx(0.01)

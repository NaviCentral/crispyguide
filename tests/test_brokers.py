"""Broker sync, tested against a fake Webull client that behaves like the SDK."""

import sqlite3
import sys
import types
from datetime import datetime, timezone

import pandas as pd
import pytest

from crispyguide.portfolio import db, sync
from crispyguide.portfolio.brokers import AuthorizationRequired, BrokerError, webull

NOW = datetime(2026, 11, 30, 21, 0, tzinfo=timezone.utc)  # Monday 4 pm in New York


def ms(local: str) -> str:
    """A New York wall-clock time as the epoch milliseconds Webull returns."""
    return str(int(pd.Timestamp(local, tz="America/New_York").timestamp() * 1000))


class Response:
    def __init__(self, payload, status_code=200):
        self.payload, self.status_code = payload, status_code

    def json(self):
        return self.payload


def order(order_id, symbol, side, status, filled, price, when, kind="STOCK", **extra):
    return {"order_id": order_id, "client_order_id": f"c-{order_id}", "symbol": symbol,
            "side": side, "status": status, "instrument_type": kind, "total_quantity": "5",
            "filled_quantity": filled, "filled_price": price, "filled_time": ms(when), **extra}


class FakeWebull:
    """account_v2 and order_v3 as the SDK exposes them; history is paged one order at a time."""

    def __init__(self, orders):
        self.orders = orders
        self.history_calls = []
        fake = self

        class Accounts:
            def get_account_list(self):
                return Response({"data": [
                    {"account_id": "A1", "account_number": "5551234", "account_type": "MARGIN",
                     "account_class": "INDIVIDUAL"},
                    {"account_id": "F1", "account_number": "9999", "account_type": "MARGIN",
                     "account_class": "FUTURES"},
                ]})

            def get_account_position(self, account_id):
                assert account_id == "A1"
                return Response([
                    {"symbol": "AAPL", "quantity": "10", "cost_price": "150.5",
                     "instrument_type": "STOCK"},
                    {"symbol": "SPY", "quantity": "3", "cost_price": "500", "instrument_type": "ETF"},
                    {"symbol": "AAPL", "quantity": "1", "instrument_type": "OPTION",
                     "legs": [{"symbol": "AAPL", "option_type": "CALL"}]},
                    {"symbol": "XYZW", "quantity": "5", "instrument_type": "WARRANT"},
                ])

            def get_account_balance(self, account_id):
                return Response({"total_cash_balance": "1,234.50"})

        class Orders:
            def list_order_history(self, account_id, start_time=None, end_time=None,
                                   pagination_key=None):
                fake.history_calls.append((start_time, end_time, pagination_key))
                start, end = pd.Timestamp(start_time), pd.Timestamp(end_time)
                inside = [o for o in fake.orders
                          if start <= pd.Timestamp(int(o["filled_time"]), unit="ms", tz="UTC") < end]
                page = int(pagination_key or 0)
                result = {"data": [{"client_order_id": "group", "orders": inside[page:page + 1]}]
                          if inside else []}
                if page + 1 < len(inside):
                    result["next_pagination_key"] = str(page + 1)
                return Response(result)

        self.account_v2 = Accounts()
        self.order_v3 = Orders()


ORDERS = [
    order("o1", "AAPL", "BUY", "FILLED", "10", "150.5", "2026-11-20 10:00"),
    order("o2", "TSLA", "SHORT", "PARTIAL_FILLED", "2", "300", "2026-11-25 11:00"),
    order("o3", "MSFT", "BUY", "CANCELLED", "0", "", "2026-11-26 11:00"),
    order("o4", "AAPL", "BUY", "FILLED", "1", "2.5", "2026-11-27 11:00", kind="CALL_OPTION"),
    order("o5", "NVDA", "SELL", "FILLED", "4", "150", "2026-11-27 12:00"),
]


def connector(orders=ORDERS):
    return webull.WebullConnector(FakeWebull(orders), pause=0)


def test_connector_reads_share_accounts_holdings_and_fills():
    c = connector()
    accounts = c.accounts()
    assert [(a.external_id, a.name) for a in accounts] == [("A1", "Webull margin 1234")]

    positions, cash = c.holdings(accounts[0])
    assert positions.values.tolist() == [["AAPL", 10.0, 150.5], ["SPY", 3.0, 500.0]]
    assert cash == 1234.5
    assert c.skipped == {"OPTION": 1, "WARRANT": 1}

    fills = c.fills(accounts[0], datetime(2026, 9, 1, tzinfo=timezone.utc), NOW)
    assert fills[["symbol", "side", "quantity", "price"]].values.tolist() == [
        ["AAPL", "buy", 10.0, 150.5], ["TSLA", "sell", 2.0, 300.0], ["NVDA", "sell", 4.0, 150.0]]
    assert fills["executed_at"].iloc[0] == pd.Timestamp("2026-11-20 10:00")  # New York time
    assert fills["source_key"].tolist() == ["webull:o1", "webull:o2", "webull:o5"]
    # A week per request, and every page of a busy week.
    assert len(c._client.history_calls) >= 13
    assert all(call[0].endswith("Z") and "." in call[0] for call in c._client.history_calls)


def test_rate_limited_requests_wait_and_retry():
    class TooManyRequests(Exception):
        pass

    fake = FakeWebull(ORDERS)
    real_history = fake.order_v3.list_order_history
    refusals = {"left": 2}

    def sometimes_refuse(*args, **kwargs):
        if refusals["left"]:
            refusals["left"] -= 1
            raise TooManyRequests("HTTP Status: 429, Code: TOO_MANY_REQUESTS, Msg: Too many requests")
        return real_history(*args, **kwargs)

    fake.order_v3.list_order_history = sometimes_refuse
    sleeps = []
    c = webull.WebullConnector(fake, pause=0, sleep=sleeps.append)
    account = c.accounts()[0]
    fills = c.fills(account, datetime(2026, 9, 1, tzinfo=timezone.utc), NOW)
    assert len(fills) == 3
    assert sleeps[:2] == [2, 4]  # backed off twice, then carried on

    refusals["left"] = 99
    with pytest.raises(BrokerError, match="too many requests"):
        c.fills(account, datetime(2026, 11, 1, tzinfo=timezone.utc), NOW)


def test_snapshot_date_is_the_close_the_holdings_reflect():
    def at(local):
        return pd.Timestamp(local, tz="America/New_York").to_pydatetime()

    assert sync.snapshot_date(at("2026-11-30 06:30")) == pd.Timestamp("2026-11-27")  # Mon early
    assert sync.snapshot_date(at("2026-11-30 10:00")) == pd.Timestamp("2026-11-30")
    assert sync.snapshot_date(at("2026-12-05 12:00")) == pd.Timestamp("2026-12-04")  # Saturday


def test_sync_links_accounts_and_updates_orders_that_fill_further(tmp_path):
    db.create_account(tmp_path, "Webull margin 1234")  # made by hand earlier: adopted
    first = sync.sync(connector(), tmp_path, now=NOW)
    assert [(r.account, r.positions, r.cash, r.trades_added) for r in first] == [
        ("Webull margin 1234", 2, 1234.5, 3)]
    account = db.account_id(tmp_path, "Webull margin 1234")
    assert db.accounts(tmp_path)["name"].tolist() == ["Webull margin 1234"]
    snaps = db.snapshots(tmp_path, account)
    assert snaps[["as_of", "cash", "positions"]].values.tolist() == [["2026-11-30", 1234.5, 2]]

    later = [o if o["order_id"] != "o2" else
             order("o2", "TSLA", "SHORT", "FILLED", "5", "301", "2026-11-25 11:00")
             for o in ORDERS]
    second = sync.sync(connector(later), tmp_path, now=NOW, days=10)
    assert (second[0].trades_added, second[0].trades_updated) == (0, 1)
    trades = db.trades(tmp_path, account).set_index("symbol")
    assert trades.loc["TSLA", ["quantity", "price"]].tolist() == [5.0, 301.0]
    assert db.snapshots(tmp_path, account)["as_of"].tolist() == ["2026-11-30"]  # replaced


def test_failed_sync_is_recorded_for_the_web_page(tmp_path, monkeypatch):
    def refuse(data_dir, wait_seconds=10):
        raise AuthorizationRequired("Webull API access needs approval.")

    monkeypatch.setattr(webull.WebullConnector, "from_env", staticmethod(refuse))
    with pytest.raises(AuthorizationRequired):
        sync.sync_broker(tmp_path, "webull")
    status = db.broker_status(tmp_path, "webull")
    assert status["ok"] is False and "approval" in status["message"]


def test_sdk_token_errors_mean_the_holder_must_approve(tmp_path, monkeypatch):
    """Without the real SDK: fake its modules and the errors it raises."""

    class ClientException(Exception):
        pass

    class ServerException(Exception):
        def __init__(self, code):
            super().__init__(code)
            self.error_code = code

    class ApiClient:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        def set_token_dir(self, path):
            pass

        def set_stream_logger(self, **kwargs):
            pass

    failure = {}

    class TradeClient:
        def __init__(self, api):
            raise failure["error"]

    modules = {
        "webull": {}, "webull.core": {}, "webull.trade": {}, "webull.core.exception": {},
        "webull.core.client": {"ApiClient": ApiClient},
        "webull.core.exception.exceptions": {"ClientException": ClientException,
                                              "ServerException": ServerException},
        "webull.trade.trade_client": {"TradeClient": TradeClient},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    failure["error"] = ClientException("ERROR_INIT_TOKEN init_token status not verified")
    with pytest.raises(AuthorizationRequired, match="Approve the request"):
        webull._sdk_client("key", "secret", tmp_path, 10)
    failure["error"] = ServerException("NO_AVAILABLE_DEVICE")
    with pytest.raises(AuthorizationRequired, match="no device registered"):
        webull._sdk_client("key", "secret", tmp_path, 10)
    failure["error"] = ServerException("SOMETHING_ELSE")
    with pytest.raises(BrokerError):
        webull._sdk_client("key", "secret", tmp_path, 10)


def test_a_version_1_database_is_upgraded_in_place(tmp_path):
    con = sqlite3.connect(db.path(tmp_path))
    con.executescript("""
        CREATE TABLE accounts (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
                               broker TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TABLE snapshots (id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL,
                                as_of TEXT NOT NULL, created_at TEXT NOT NULL, note TEXT,
                                UNIQUE (account_id, as_of));
        PRAGMA user_version = 1;
    """)
    con.close()
    account = db.create_account(tmp_path, "Webull")
    db.save_snapshot(tmp_path, account, "2026-11-30",
                     pd.DataFrame({"symbol": ["SPY"], "quantity": [1]}), cash=5.0)
    assert db.snapshots(tmp_path, account)["cash"].tolist() == [5.0]
    assert db.broker_status(tmp_path, "webull") is None

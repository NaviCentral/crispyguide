"""Webull, through its official OpenAPI and Python SDK (US region).

Install with the `webull` extra. Credentials are WEBULL_APP_KEY and
WEBULL_APP_SECRET in .env. Webull keys can always trade; this connector only
calls read endpoints: account list, positions, balance and order history.

Access also needs a token that the account holder approves once in the Webull
app (Menu > Messages > OpenAPI Notifications). The SDK keeps it in
<data dir>/webull/, and Webull drops it after 15 days without any request, so
the daily sync keeps it alive. If it lapses, the next attempt sends a fresh
approval request to the phone.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ..importers import EQUITY_SYMBOL
from . import AuthorizationRequired, BrokerAccount, BrokerError

BROKER = "webull"
REGION = "us"
# Instrument types that aren't plain stock or ETF shares. Anything else with an
# ordinary ticker counts as a share, so a renamed type doesn't hide holdings;
# skipped types are counted in WebullConnector.skipped.
NON_EQUITY = ("OPTION", "WARRANT", "RIGHT", "UNIT", "FUTURE", "CRYPTO", "BOND")
SIDES = {"BUY": "buy", "SELL": "sell", "SHORT": "sell"}
# Seconds between calls. Webull documents 2 calls per 2 s for positions, balance
# and order history, but answered 1.1 s spacing with 429 Too Many Requests.
CALL_SPACING = 2.1
RATE_LIMIT_BACKOFF = (2, 4, 8, 16, 30)  # seconds to wait before each retry after a 429
HISTORY_WINDOW_DAYS = 7  # order history is asked for a week at a time
APPROVE_HINT = ("Approve the request in the Webull app (Menu > Messages > OpenAPI "
                "Notifications) within 5 minutes, then sync again.")


def configured() -> bool:
    return bool(os.environ.get("WEBULL_APP_KEY") and os.environ.get("WEBULL_APP_SECRET"))


def token_dir(data_dir: Path) -> Path:
    path = data_dir / "webull"
    path.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        path.chmod(0o700)  # the token in here grants account access
    return path


def _sdk_client(app_key: str, app_secret: str, tokens: Path, wait_seconds: int):
    """The SDK's TradeClient. Creating it checks the 2FA token, waiting up to
    `wait_seconds` for the holder to approve a new one."""
    try:
        from webull.core.client import ApiClient
        from webull.core.exception.exceptions import ClientException, ServerException
        from webull.trade.trade_client import TradeClient
    except ImportError:
        raise BrokerError(
            "the Webull SDK isn't installed; install crispyguide with the webull extra"
        ) from None
    api = ApiClient(app_key, app_secret, REGION,
                    token_check_duration_seconds=max(int(wait_seconds), 1),
                    token_check_interval_seconds=max(min(5, int(wait_seconds)), 1))
    api.set_token_dir(str(tokens))
    # Without this the SDK also logs to webull_trade_sdk.log in the working directory.
    # Errors only: it warns on every run that its token file exists. It masks keys,
    # tokens and signatures in what it logs.
    api.set_stream_logger(log_level=logging.ERROR, stream=sys.stderr)
    logging.getLogger("webull").propagate = False  # it has its own handler; don't log twice
    try:
        return TradeClient(api)
    except ServerException as exc:
        if getattr(exc, "error_code", None) == "NO_AVAILABLE_DEVICE":
            raise AuthorizationRequired(
                "Webull has no device registered for approving API access. Log in to the "
                "Webull mobile app with this account, then try again."
            ) from None
        raise BrokerError(f"Webull refused the connection: {exc}") from None
    except ClientException as exc:
        if "ERROR_INIT_TOKEN" in str(exc) or "ERROR_CHECK_TOKEN" in str(exc):
            raise AuthorizationRequired(f"Webull API access needs approval. {APPROVE_HINT}") from None
        raise BrokerError(f"Webull refused the connection: {exc}") from None


def _number(value) -> float:
    if value is None or value == "":
        return float("nan")
    return float(str(value).replace(",", ""))


def _utc_millis(ts: datetime) -> str:
    """The order history API wants milliseconds: 2026-10-01T00:00:00.000Z."""
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _rows(payload, *names) -> list[dict]:
    if isinstance(payload, dict):
        for name in names:
            if isinstance(payload.get(name), list):
                return payload[name]
        return []
    return payload or []


def _fill_time(order: dict) -> pd.Timestamp | None:
    """When an order filled, in New York time without a timezone."""
    stamp = order.get("filled_time") or order.get("place_time")
    if stamp not in (None, "") and str(stamp).isdigit():
        when = pd.Timestamp(int(stamp), unit="ms", tz="UTC")
    else:
        text = order.get("filled_time_at") or order.get("place_time_at")
        if not text:
            return None
        when = pd.Timestamp(text)
        if when.tzinfo is None:
            when = when.tz_localize("America/New_York")
    return when.tz_convert("America/New_York").tz_localize(None)


def _order_rows(page) -> tuple[list[dict], str | None]:
    """Orders from a page of history: groups hold their orders under "orders"."""
    if isinstance(page, dict):
        key = page.get("pagination_key") or page.get("next_pagination_key")
        for name in ("data", "items", "orders", "result"):
            if isinstance(page.get(name), list):
                groups = page[name]
                break
        else:
            groups = [page]
    else:
        key, groups = None, page or []
    orders = []
    for group in groups:
        if isinstance(group, dict) and isinstance(group.get("orders"), list):
            orders.extend(group["orders"])
        elif isinstance(group, dict):
            orders.append(group)
    return orders, key


class WebullConnector:
    broker = BROKER

    def __init__(self, client, pause: float = CALL_SPACING, sleep=time.sleep):
        self._client = client
        self._pause = pause
        self._sleep = sleep
        self._last_call = 0.0
        self.skipped: dict[str, int] = {}  # instrument types left out, by type

    def _is_share(self, item: dict) -> bool:
        kind = str(item.get("instrument_type") or "").upper()
        if item.get("legs") or any(word in kind for word in NON_EQUITY) \
                or not EQUITY_SYMBOL.match(str(item.get("symbol") or "").upper()):
            label = kind or "unknown"
            self.skipped[label] = self.skipped.get(label, 0) + 1
            return False
        return True

    @classmethod
    def from_env(cls, data_dir: Path, wait_seconds: int = 10) -> WebullConnector:
        if not configured():
            raise BrokerError("set WEBULL_APP_KEY and WEBULL_APP_SECRET in .env first")
        client = _sdk_client(os.environ["WEBULL_APP_KEY"], os.environ["WEBULL_APP_SECRET"],
                             token_dir(data_dir), wait_seconds)
        return cls(client)

    def _call(self, what: str, fn, *args, **kwargs):
        """One read request, spaced from the last and retried while rate limited."""
        for backoff in (*RATE_LIMIT_BACKOFF, None):
            wait = self._pause - (time.monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)
            try:
                response = fn(*args, **kwargs)
                status = getattr(response, "status_code", 200)
                limited = status == 429
            except Exception as exc:  # the SDK raises its own exception types
                limited = "429" in str(exc) or "TOO_MANY_REQUESTS" in str(exc)
                if not limited:
                    raise BrokerError(f"Webull {what} failed: {exc}") from None
            finally:
                self._last_call = time.monotonic()
            if limited:
                if backoff is None:
                    break
                self._sleep(backoff)
                continue
            if status != 200:
                raise BrokerError(f"Webull {what} returned HTTP {status}")
            return response.json() if hasattr(response, "json") else response
        raise BrokerError(f"Webull kept answering {what} requests with 'too many requests'; "
                          "try again in a few minutes")

    def accounts(self) -> list[BrokerAccount]:
        rows = _rows(self._call("account list", self._client.account_v2.get_account_list),
                     "data", "accounts")
        accounts = []
        for row in rows:
            kind = " ".join(str(row.get(k) or "") for k in ("account_type", "account_class"))
            if any(word in kind.upper() for word in ("FUTURE", "CRYPTO")):
                continue  # stocks and ETFs only
            number = str(row.get("account_number") or row.get("account_id"))
            label = str(row.get("account_type") or "account").lower()
            accounts.append(BrokerAccount(str(row["account_id"]), f"Webull {label} {number[-4:]}"))
        return accounts

    def holdings(self, account: BrokerAccount) -> tuple[pd.DataFrame, float | None]:
        rows = _rows(self._call("positions", self._client.account_v2.get_account_position,
                                account.external_id), "data", "positions")
        positions = pd.DataFrame(
            [
                {"symbol": str(p["symbol"]).upper(), "quantity": _number(p.get("quantity")),
                 "cost_basis": _number(p.get("cost_price"))}
                for p in rows
                if self._is_share(p)
            ],
            columns=["symbol", "quantity", "cost_basis"],
        )
        positions = positions[positions["quantity"].fillna(0) != 0]
        balance = self._call("balance", self._client.account_v2.get_account_balance,
                             account.external_id) or {}
        cash = _number(balance.get("total_cash_balance"))
        if pd.isna(cash):
            usd = [a for a in balance.get("account_currency_assets", [])
                   if str(a.get("currency", "")).upper() == "USD"]
            cash = _number(usd[0].get("cash_balance")) if usd else float("nan")
        return positions.reset_index(drop=True), None if pd.isna(cash) else cash

    def fills(self, account: BrokerAccount, since: datetime,
              until: datetime | None = None) -> pd.DataFrame:
        until = until or datetime.now(timezone.utc)
        start = since if since.tzinfo else since.replace(tzinfo=timezone.utc)
        rows = []
        while start < until:
            end = min(start + timedelta(days=HISTORY_WINDOW_DAYS), until)
            key = None
            while True:
                kwargs = {"start_time": _utc_millis(start), "end_time": _utc_millis(end)}
                if key:
                    kwargs["pagination_key"] = key
                page = self._call("order history", self._client.order_v3.list_order_history,
                                  account.external_id, **kwargs)
                orders, key = _order_rows(page)
                rows.extend(orders)
                if not key:
                    break
            start = end
        return self._fills_from_orders(rows)

    def _fills_from_orders(self, orders: list[dict]) -> pd.DataFrame:
        fills = {}
        for order in orders:
            if not self._is_share(order):
                continue
            side = SIDES.get(str(order.get("side", "")).upper())
            quantity = _number(order.get("filled_quantity"))
            price = _number(order.get("filled_price"))
            when = _fill_time(order)
            if side is None or not quantity > 0 or not price >= 0 or when is None:
                continue
            order_id = order.get("order_id") or order.get("client_order_id")
            fills[order_id] = {
                "executed_at": when, "symbol": str(order["symbol"]).upper(), "side": side,
                "quantity": quantity, "price": price, "fees": 0.0,
                "source_key": f"webull:{order_id}",
            }
        return pd.DataFrame(list(fills.values()),
                            columns=["executed_at", "symbol", "side", "quantity", "price",
                                     "fees", "source_key"])

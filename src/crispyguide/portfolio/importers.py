"""Reading broker files into trades and holdings.

Webull's orders export (Account > Orders > Export, emailed as
Webull_Orders_Records.csv) has no published format, so columns are matched by
name from a list of known variants. A file that doesn't match fails with the
headers it does have, which contain nothing personal and are enough to add the
variant here.
"""

from __future__ import annotations

import hashlib
import io
import re

import pandas as pd

# Preferred names first: a filled quantity beats the order quantity, an average
# fill price beats the limit price, a fill time beats the time the order was placed.
WEBULL_COLUMNS = {
    "symbol": ("symbol", "ticker"),
    "side": ("side", "action", "buy/sell"),
    "status": ("status",),
    "quantity": ("filled", "filled qty", "filled quantity", "qty", "quantity", "total qty"),
    "price": ("avg price", "average fill price", "avg. price", "filled price", "fill price",
              "average price", "price"),
    "time": ("filled time", "fill time", "time", "date", "placed time"),
    "fees": ("fees", "fee", "commission"),
}
REQUIRED = ("symbol", "side", "quantity", "price", "time")
SIDES = {"buy": "buy", "buy to cover": "buy", "cover": "buy", "sell": "sell",
         "short": "sell", "sell short": "sell", "short sell": "sell"}
# Stocks and ETFs only: option symbols (AAPL250117C00200000) and crypto pairs are skipped.
EQUITY_SYMBOL = re.compile(r"^[A-Z][A-Z0-9]{0,5}([.\-][A-Z0-9]{1,2})?$")
TIMEZONE_SUFFIX = re.compile(r"\s+[A-Z]{2,4}$")  # "EST", "EDT"


class FormatError(ValueError):
    pass


def _read_csv(data: bytes | str) -> pd.DataFrame:
    text = data.decode("utf-8-sig") if isinstance(data, bytes) else data
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def _normalise(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def _match_columns(frame: pd.DataFrame, wanted: dict[str, tuple[str, ...]]) -> dict[str, str]:
    by_name = {_normalise(c): c for c in frame.columns}
    found = {}
    for field, aliases in wanted.items():
        for alias in aliases:
            if alias in by_name and by_name[alias] not in found.values():
                found[field] = by_name[alias]
                break
    return found


def _number(text: str) -> float:
    """'@1,234.50', '$12.30', '(5)' and '12' all parse; '' and '--' are missing."""
    cleaned = str(text).strip().replace(",", "").replace("$", "").lstrip("@")
    negative = cleaned.startswith("(") and cleaned.endswith(")")
    cleaned = cleaned.strip("()")
    if cleaned in {"", "--", "-"}:
        return float("nan")
    value = float(cleaned)
    return -value if negative else value


def parse_webull_orders(data: bytes | str) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filled stock and ETF orders from a Webull orders export.

    Returns the trades (executed_at, symbol, side, quantity, price, fees,
    source_key) and a count of skipped rows by reason.
    """
    raw = _read_csv(data)
    columns = _match_columns(raw, WEBULL_COLUMNS)
    missing = [f for f in REQUIRED if f not in columns]
    if missing:
        raise FormatError(
            f"this doesn't look like a Webull orders export: no column for "
            f"{', '.join(missing)}. Columns found: {', '.join(raw.columns)}"
        )

    skipped: dict[str, int] = {}

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    rows = []
    for _, row in raw.iterrows():
        status = row[columns["status"]].strip().lower() if "status" in columns else "filled"
        if "fill" not in status:
            skip("not filled")
            continue
        symbol = row[columns["symbol"]].strip().upper()
        if not EQUITY_SYMBOL.match(symbol):
            skip("not a stock or ETF")
            continue
        side = SIDES.get(_normalise(row[columns["side"]]))
        if side is None:
            skip(f"unknown side {row[columns['side']]!r}")
            continue
        try:
            quantity = _number(row[columns["quantity"]])
            price = _number(row[columns["price"]])
            fees = _number(row[columns["fees"]]) if "fees" in columns else 0.0
            when = pd.to_datetime(TIMEZONE_SUFFIX.sub("", row[columns["time"]].strip()))
        except (ValueError, TypeError):
            skip("unreadable number or time")
            continue
        if not quantity > 0 or not price >= 0 or pd.isna(when):
            skip("no filled quantity or price")
            continue
        rows.append({"executed_at": when, "symbol": symbol, "side": side, "quantity": quantity,
                     "price": price, "fees": 0.0 if pd.isna(fees) else abs(fees)})

    trades = pd.DataFrame(rows, columns=["executed_at", "symbol", "side", "quantity", "price",
                                         "fees"])
    trades = trades.sort_values("executed_at", kind="stable").reset_index(drop=True)
    # The same fill appears in every export that covers its date, so its key is
    # built from its contents. Identical fills in one file are told apart by order.
    base = trades.apply(
        lambda t: f"{t.executed_at.isoformat()}|{t.symbol}|{t.side}|{t.quantity:g}|{t.price:g}",
        axis=1,
    ) if len(trades) else pd.Series(dtype=str)
    occurrence = base.groupby(base).cumcount() if len(trades) else base
    trades["source_key"] = [
        "webull:" + hashlib.sha256(f"{b}|{n}".encode()).hexdigest()[:24]
        for b, n in zip(base, occurrence)
    ]
    return trades, skipped


HOLDINGS_COLUMNS = {
    "symbol": ("symbol", "ticker"),
    "quantity": ("quantity", "qty", "shares", "position"),
    "cost_basis": ("cost", "cost basis", "avg cost", "average cost", "avg price",
                   "cost per share", "average price"),
}


def parse_holdings(data: bytes | str) -> pd.DataFrame:
    """A holdings list: symbol, quantity and optionally average cost per share."""
    raw = _read_csv(data)
    columns = _match_columns(raw, HOLDINGS_COLUMNS)
    missing = [f for f in ("symbol", "quantity") if f not in columns]
    if missing:
        raise FormatError(
            f"a holdings file needs symbol and quantity columns; no column for "
            f"{', '.join(missing)}. Columns found: {', '.join(raw.columns)}"
        )
    holdings = pd.DataFrame({
        "symbol": raw[columns["symbol"]].str.strip().str.upper(),
        "quantity": raw[columns["quantity"]].map(_number),
        "cost_basis": raw[columns["cost_basis"]].map(_number) if "cost_basis" in columns
        else float("nan"),
    })
    holdings = holdings[(holdings["symbol"] != "") & holdings["quantity"].notna()]
    # Several lots of one symbol combine into one position at their average cost.
    holdings["cost_total"] = holdings["quantity"] * holdings["cost_basis"]
    combined = holdings.groupby("symbol", as_index=False).agg(
        quantity=("quantity", "sum"), cost_total=("cost_total", lambda s: s.sum(min_count=len(s))))
    combined["cost_basis"] = combined["cost_total"] / combined["quantity"]
    return combined[["symbol", "quantity", "cost_basis"]]

"""The language conditions are written in.

A condition compares measures and joins the comparisons with and, or and not:

    shi_ratio > 0.2 and pct(mom_12_1) < 0.2
    flg_auditor > 0
    sector == "Energy" and change(leverage, 12) > 10%

The text is never executed. It is parsed into a tree, and only the kinds of node
handled below are evaluated: names of measures, numbers, sector names, arithmetic,
comparisons and the functions in FUNCTIONS. Anything else is refused.

A comparison with a missing value is neither true nor false, and stays so through
and, or and not (so `not shi_ratio > 0.2` doesn't count stocks with no figure).
At the end, only stocks for which the condition is known to be true meet it.
"""

from __future__ import annotations

import ast
import difflib
import re

import numpy as np
import pandas as pd

MAX_LENGTH = 600  # characters in a condition
MAX_MONTHS = 60  # how far back prev, change and growth may look
FUNCTIONS = {
    "pct": "pct(x): where the stock stands on x among that month's ranked stocks, from 0 "
           "(lowest) to 1 (highest). pct(x, sector) ranks within its sector",
    "prev": "prev(x, n): x as it was n months earlier",
    "change": "change(x, n): x less what it was n months earlier",
    "growth": "growth(x, n): x over what it was n months earlier, less 1 (1 = doubled)",
    "sector_avg": "sector_avg(x): the average of x over the stock's sector that month; of a "
                  "comparison, the share of the sector's stocks meeting it",
    "market_avg": "market_avg(x): the same over every ranked stock that month",
    "abs": "abs(x): x without its sign",
}
_PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
_WORDS = re.compile(r"\b(AND|OR|NOT|IN)\b")
_COMPARE = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq",
            ast.NotEq: "ne"}
_ARITHMETIC = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "truediv"}


def parse(text: str) -> ast.Expression:
    """The condition as a tree, or a ValueError saying what is wrong with it."""
    text = (text or "").strip()
    if not text:
        raise ValueError("write a condition, such as: shi_ratio > 0.2")
    if len(text) > MAX_LENGTH:
        raise ValueError(f"a condition can be at most {MAX_LENGTH} characters")
    tidy = _WORDS.sub(lambda m: m.group(1).lower(), _PERCENT.sub(r"(\1/100)", text))
    try:
        return ast.parse(tidy, mode="eval")
    except SyntaxError as exc:
        hint = " (use == for equals)" if re.search(r"[^=!<>]=[^=]", text) else ""
        raise ValueError(f"couldn't read the condition near column {exc.offset}{hint}") from None


def names(text: str) -> set[str]:
    """The measures a condition refers to."""
    tree = parse(text)
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    return {node.id for node in ast.walk(tree)
            if isinstance(node, ast.Name) and id(node) not in called}


def normalise(text: str) -> str:
    """One spelling for conditions that mean the same, so each is counted once."""
    return ast.unparse(parse(text))


class Table:
    """What a condition is evaluated on: one row per stock and month.

    `column(name)` gives a measure as a series on the table's rows; `date` and
    `ticker` say which stock and month each row is. Measures in `text` hold words
    (the sector), the rest numbers.
    """

    def __init__(self, date: pd.Series, ticker: pd.Series, column, known, text=("sector",)):
        self.date, self.ticker = date, ticker
        self.column, self.known, self.text = column, list(known), tuple(text)
        self._month = None

    def month(self) -> pd.Series:
        """Each row's month, numbered from the first."""
        if self._month is None:
            order = {d: k for k, d in enumerate(sorted(self.date.unique()))}
            self._month = self.date.map(order).astype(int)
        return self._month


def earlier(table: Table, x: pd.Series, months: int) -> pd.Series:
    """Each row's value of x for the same stock `months` months before: missing where
    the stock wasn't ranked then."""
    month = table.month()
    held = pd.Series(x.to_numpy(), index=pd.MultiIndex.from_arrays([table.ticker, month]))
    wanted = pd.MultiIndex.from_arrays([table.ticker, month - months])
    return pd.Series(held.reindex(wanted).to_numpy(), index=x.index)


def evaluate(text: str, table: Table) -> pd.Series:
    """Whether each row of the table meets the condition."""
    result = _Evaluator(table).visit(parse(text).body)
    if not _is_truth(result):
        raise ValueError("a condition has to be a comparison, such as: " + (
            f"{text.strip()} > 0" if len(text.strip()) < 40 else "x > 0"))
    return result.fillna(False).astype(bool)


def _is_truth(value) -> bool:
    return isinstance(value, pd.Series) and str(value.dtype) == "boolean"


class _Evaluator:
    def __init__(self, table: Table):
        self.table = table

    def visit(self, node):
        handler = getattr(self, f"_{type(node).__name__}", None)
        if handler is None:
            raise ValueError(f"a condition can't use {_describe(node)}")
        return handler(node)

    # ------------------------------------------------------------ leaves

    def _Constant(self, node):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float, str)):
            raise ValueError(f"a condition can't use {node.value!r}")
        return node.value

    def _Name(self, node):
        if node.id in FUNCTIONS:
            raise ValueError(f"{node.id} is a function: write {node.id}(...)")
        if node.id not in self.table.known:
            close = difflib.get_close_matches(node.id, self.table.known, n=3)
            hint = f" Did you mean {' or '.join(close)}?" if close else ""
            raise ValueError(f"no measure called {node.id!r}.{hint}")
        return self.table.column(node.id)

    def _Tuple(self, node):
        return [self._Constant(e) if isinstance(e, ast.Constant) else self._refuse(e)
                for e in node.elts]

    _List = _Tuple

    def _refuse(self, node):
        raise ValueError(f"a list can only hold names in quotes or numbers, not {_describe(node)}")

    # ------------------------------------------------------------ arithmetic

    def _UnaryOp(self, node):
        value = self.visit(node.operand)
        if isinstance(node.op, ast.Not):
            self._want_truth(value, "not")
            return ~value
        if isinstance(node.op, (ast.USub, ast.UAdd)):
            self._want_number(value, "a sign")
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError(f"a condition can't use {_describe(node)}")

    def _BinOp(self, node):
        op = _ARITHMETIC.get(type(node.op))
        if op is None:
            raise ValueError("arithmetic is limited to + - * /")
        left, right = self.visit(node.left), self.visit(node.right)
        for side in (left, right):
            self._want_number(side, "arithmetic")
        if not isinstance(left, pd.Series) and not isinstance(right, pd.Series):
            if op == "truediv" and right == 0:
                raise ValueError("division by zero")
            return getattr(float(left), f"__{op}__")(float(right))
        if isinstance(left, pd.Series):
            out = getattr(left, op)(right)
        else:
            out = getattr(right, "r" + op)(left)
        return out.replace([np.inf, -np.inf], np.nan)

    # ------------------------------------------------------------ comparisons

    def _Compare(self, node):
        result = None
        left = self.visit(node.left)
        for op, right_node in zip(node.ops, node.comparators):
            right = self.visit(right_node)
            one = self._compare(op, left, right)
            result = one if result is None else result & one
            left = right
        return result

    def _compare(self, op, left, right) -> pd.Series:
        if isinstance(op, (ast.In, ast.NotIn)):
            if not isinstance(right, list) or not isinstance(left, pd.Series):
                raise ValueError('"in" needs a measure and a list: sector in ("Energy", '
                                 '"Utilities")')
            self._check_words(left, right)
            inside = pd.array(left.isin(right), dtype="boolean")
            inside[left.isna().to_numpy()] = pd.NA
            out = pd.Series(inside, index=left.index)
            return ~out if isinstance(op, ast.NotIn) else out
        name = _COMPARE.get(type(op))
        if name is None:
            raise ValueError("comparisons are limited to < <= > >= == !=")
        series = left if isinstance(left, pd.Series) else right
        if not isinstance(series, pd.Series):
            raise ValueError("a comparison needs a measure on at least one side")
        for side in (left, right):
            if _is_truth(side) or isinstance(side, list):
                raise ValueError("compare measures and numbers, not comparisons: join "
                                 "comparisons with and / or")
        words = [s for s in (left, right) if isinstance(s, str)]
        if words:
            if name not in ("eq", "ne"):
                raise ValueError("a name in quotes can only be compared with == or !=")
            self._check_words(series, words)
        elif any(self._is_text(s) for s in (left, right)):
            raise ValueError('sector holds names: compare it with a name in quotes, as in '
                             'sector == "Energy"')
        if isinstance(left, pd.Series):
            raw = getattr(left, name)(right)
        else:
            flipped = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}.get(name, name)
            raw = getattr(right, flipped)(left)
        out = pd.array(raw.to_numpy(dtype=bool), dtype="boolean")
        missing = np.zeros(len(raw), dtype=bool)
        for side in (left, right):
            if isinstance(side, pd.Series):
                missing |= side.isna().to_numpy()
        out[missing] = pd.NA
        return pd.Series(out, index=raw.index)

    def _is_text(self, value) -> bool:
        return isinstance(value, pd.Series) and not _is_truth(value) and (
            value.dtype == object or isinstance(value.dtype, (pd.CategoricalDtype,
                                                              pd.StringDtype)))

    def _check_words(self, series, words) -> None:
        if not self._is_text(series):
            if any(isinstance(w, str) for w in words):
                raise ValueError("only sector can be compared with a name in quotes")
            return
        known = sorted(str(v) for v in series.dropna().unique())
        for word in words:
            if not isinstance(word, str):
                raise ValueError('sector holds names: compare it with a name in quotes')
            if word not in known:
                close = difflib.get_close_matches(word, known, n=2)
                raise ValueError(f"no sector called {word!r}. " + (
                    f"Did you mean {' or '.join(close)}?" if close
                    else f"Sectors: {', '.join(known)}"))

    def _BoolOp(self, node):
        word = "and" if isinstance(node.op, ast.And) else "or"
        values = [self.visit(v) for v in node.values]
        for value in values:
            self._want_truth(value, word)
        out = values[0]
        for value in values[1:]:
            out = out & value if word == "and" else out | value
        return out

    def _want_truth(self, value, word: str) -> None:
        if not _is_truth(value):
            raise ValueError(f'"{word}" works on comparisons: write x > 0 {word} y > 0'
                             if word != "not" else '"not" works on a comparison: not x > 0')

    def _want_number(self, value, what: str) -> None:
        if _is_truth(value) or isinstance(value, (str, list)) or self._is_text(value):
            raise ValueError(f"{what} needs numbers")

    # ------------------------------------------------------------ functions

    def _Call(self, node):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            raise ValueError("functions a condition can use: " + ", ".join(FUNCTIONS))
        if node.keywords:
            raise ValueError(f"{node.func.id} takes its inputs in order, without names")
        return getattr(self, f"_fn_{node.func.id}")(node.args)

    def _series(self, node, function: str, truth: bool = False) -> pd.Series:
        value = self.visit(node)
        if _is_truth(value) and truth:
            return value.astype("Float64").astype(float)
        if not isinstance(value, pd.Series) or _is_truth(value) or self._is_text(value):
            raise ValueError(f"{function} needs a measure: {FUNCTIONS[function]}")
        return value

    def _months(self, args, function: str) -> int:
        if len(args) != 2:
            raise ValueError(FUNCTIONS[function])
        months = self.visit(args[1])
        if isinstance(months, bool) or not isinstance(months, int) or not 1 <= months <= MAX_MONTHS:
            raise ValueError(f"{function} looks back a whole number of months, 1 to {MAX_MONTHS}")
        return months

    def _earlier(self, x: pd.Series, months: int) -> pd.Series:
        return earlier(self.table, x, months)

    def _fn_prev(self, args):
        months = self._months(args, "prev")
        return self._earlier(self._series(args[0], "prev"), months)

    def _fn_change(self, args):
        months = self._months(args, "change")
        x = self._series(args[0], "change")
        return x - self._earlier(x, months)

    def _fn_growth(self, args):
        months = self._months(args, "growth")
        x = self._series(args[0], "growth")
        before = self._earlier(x, months)
        return (x / before.where(before > 0) - 1).replace([np.inf, -np.inf], np.nan)

    def _fn_abs(self, args):
        if len(args) != 1:
            raise ValueError(FUNCTIONS["abs"])
        value = self.visit(args[0])
        self._want_number(value, "abs")
        return abs(value)

    def _fn_pct(self, args):
        if len(args) not in (1, 2):
            raise ValueError(FUNCTIONS["pct"])
        x = self._series(args[0], "pct")
        keys = [self.table.date]
        if len(args) == 2:
            if not isinstance(args[1], ast.Name) or args[1].id != "sector":
                raise ValueError("pct ranks among all stocks, or within the sector: "
                                 "pct(x, sector)")
            keys.append(self.table.column("sector"))
        return x.groupby(keys, observed=True).rank(pct=True)

    def _average(self, args, function: str, by_sector: bool) -> pd.Series:
        if len(args) != 1:
            raise ValueError(FUNCTIONS[function])
        x = self._series(args[0], function, truth=True)
        keys = [self.table.date] + ([self.table.column("sector")] if by_sector else [])
        return x.groupby(keys, observed=True).transform("mean")

    def _fn_sector_avg(self, args):
        return self._average(args, "sector_avg", by_sector=True)

    def _fn_market_avg(self, args):
        return self._average(args, "market_avg", by_sector=False)


def _describe(node) -> str:
    kinds = {ast.Attribute: "a dot (measure names have none)", ast.Subscript: "square brackets",
             ast.Lambda: "lambda", ast.IfExp: "if ... else", ast.Dict: "braces",
             ast.JoinedStr: "f-strings", ast.Starred: "a star", ast.NamedExpr: ":="}
    return kinds.get(type(node), type(node).__name__)

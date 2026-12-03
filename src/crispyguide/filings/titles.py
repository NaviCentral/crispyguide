"""Names for the report themes, written by Claude from their passages.

The themes (trends.build_themes) are named at first by the words that set their
passages apart: "tariffs, trade policies, retaliatory, trade policy". Here each is
given a title a person would use ("Tariffs and trade policy") and a sentence on what
the companies say could go wrong, by sending Claude the theme's distinctive words and
its most typical passages.

This costs money, so names are remembered. A theme whose centre lies close to one
named before (they barely move from month to month as reports are added) keeps that
name, and only the new or moved themes are asked about. A run stops asking once it
has spent its budget, and the themes left keep their words.

The names are Claude's reading of a sample of passages: a theme the computer put
together may hold more than one subject, and its title will say only the main one.

Kept under <data dir>/filings/themes/ (this set of themes' titles) and
<data dir>/filings/theme-names/ (every name given, with its theme's centre).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import trends

MODEL = "claude-opus-5-5"
EFFORT = "low"  # a title from a dozen passages needs little deliberation
MAX_TOKENS = 4000  # the model's thinking and its answer
WORKERS = 4  # requests at once
REUSE = 0.97  # a centre at least this close to one named before keeps that name
BUDGET_USD = 10.0  # per run, unless CG_THEME_BUDGET_USD says otherwise
PRICES = {  # USD per million tokens: input, output
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.0, 40.0),
}
COLUMNS = ["theme", "title", "summary", "source", "model"]

SYSTEM = """You name themes found in the risk factors of US companies' annual reports \
(10-K filings). A theme is a group of passages that companies newly added to their risk \
factors, sorted together by meaning. You get the words that set the theme apart from the \
others, and some of its most typical passages with the year each was filed.

Give it:
- title: what the passages are about, in two to six plain words, as a reader would put it \
("Tariffs and trade policy", "Flawed or biased AI output"). No company names. Don't begin \
with "Risks of" or "Risk related to": every theme is a risk.
- summary: one sentence of at most 30 words saying what the companies say could go wrong.

If the passages don't share one subject, name the one most of them share."""

SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["title", "summary"],
    "additionalProperties": False,
}


def memory_folder(data_dir: Path) -> Path:
    return trends.folder(data_dir) / "theme-names"


def _memory(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Every name given before, and the centre of the theme it was given to."""
    out = memory_folder(data_dir)
    try:
        names = pd.read_parquet(out / "names.parquet")
        centres = np.load(out / "centres.npy")
    except (OSError, ValueError):
        return pd.DataFrame(columns=["title", "summary", "words", "model", "named_at"]), \
            np.zeros((0, 0), dtype=np.float32)
    if len(names) != len(centres):
        raise ValueError(f"the remembered theme names in {out} don't match their centres: "
                         "remove the folder to start again")
    return names, centres


def _remember(data_dir: Path, names: pd.DataFrame, centres: np.ndarray) -> None:
    out = memory_folder(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    trends._write(names.reset_index(drop=True), out / "names.parquet")
    tmp = out / f"centres.{os.getpid()}.tmp.npy"
    np.save(tmp, centres.astype(np.float32))
    os.replace(tmp, out / "centres.npy")


def cost(model: str, usage) -> float:
    """What a response cost, in USD, from its usage. An unknown model is priced as the
    dearest, so that the budget errs on the safe side."""
    price_in, price_out = PRICES.get(model, max(PRICES.values()))
    tokens_in = (getattr(usage, "input_tokens", 0) or 0) \
        + 1.25 * (getattr(usage, "cache_creation_input_tokens", 0) or 0) \
        + 0.1 * (getattr(usage, "cache_read_input_tokens", 0) or 0)
    return (tokens_in * price_in + (getattr(usage, "output_tokens", 0) or 0) * price_out) / 1e6


def message(words: str, passages: list[dict]) -> str:
    """What Claude is sent about one theme."""
    lines = [f"Distinctive words: {words}", "", "Passages:"]
    lines += [f"[{k}] ({p['year']}) {p['text']}" for k, p in enumerate(passages, start=1)]
    return "\n".join(lines)


def ask(client, model: str, words: str, passages: list[dict]) -> tuple[dict | None, float, str]:
    """One theme's title and summary from Claude, what it cost, and what went wrong if
    there is no answer."""
    response = client.messages.create(
        model=model, max_tokens=MAX_TOKENS, system=SYSTEM,
        messages=[{"role": "user", "content": message(words, passages)}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}})
    spent = cost(model, response.usage)
    if response.stop_reason == "refusal":
        return None, spent, "Claude declined to name it"
    if response.stop_reason == "max_tokens":
        return None, spent, "the answer was cut off"
    text = next((b.text for b in response.content if getattr(b, "type", "") == "text"), "")
    try:
        answer = json.loads(text)
        title, summary = str(answer["title"]).strip(), str(answer["summary"]).strip()
    except (ValueError, KeyError, TypeError):
        return None, spent, f"the answer wasn't the form asked for: {text[:80]!r}"
    if not title:
        return None, spent, "the title was empty"
    return {"title": title[:80], "summary": summary[:400]}, spent, ""


def client_from_env():
    """The Anthropic client, from ANTHROPIC_API_KEY. A ValueError if there is none."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ValueError("naming the themes needs ANTHROPIC_API_KEY in .env on the server")
    try:
        import anthropic
    except ImportError:
        raise ValueError("the Anthropic SDK isn't installed; install crispyguide with the ask "
                         "extra") from None
    return anthropic.Anthropic(max_retries=4)


def budget_from_env() -> float:
    try:
        return float(os.environ.get("CG_THEME_BUDGET_USD") or BUDGET_USD)
    except ValueError:
        return BUDGET_USD


def name(data_dir: Path, client=None, model: str | None = None, budget: float | None = None,
         progress=None) -> dict:
    """Give every theme of the current set a title and a summary. Names given before
    are kept for themes that haven't moved; the rest are asked of Claude, until the
    budget is spent. `client` is made from ANTHROPIC_API_KEY when it is needed and
    not given. Returns what was done: asked, kept, unnamed, spent_usd, problems."""
    held = trends.themes(data_dir)
    model = model or os.environ.get("CG_THEME_MODEL") or MODEL
    budget = budget_from_env() if budget is None else budget
    out = trends.folder(data_dir) / "themes"
    centres = np.load(out / "centres.npy").astype(np.float32)
    table = held.table.set_index("theme")
    memory, remembered = _memory(data_dir)
    rows, todo = {}, []
    for theme in table.index:
        centre = centres[theme]
        if len(memory) and remembered.shape[1] == centre.shape[0]:
            close = remembered @ centre
            best = int(np.argmax(close))
            if close[best] >= REUSE:
                was = memory.iloc[best]
                rows[theme] = {"theme": int(theme), "title": was["title"],
                               "summary": was["summary"], "source": "kept",
                               "model": was["model"]}
                continue
        todo.append(theme)

    problems, spent, new_names, new_centres = [], 0.0, [], []
    if todo:
        try:
            client = client or client_from_env()
        except ValueError as exc:
            problems.append(str(exc))
            client = None
    if todo and client is not None:
        def one(theme):
            sample = json.loads(table.loc[theme, "sample"] or "[]") \
                if "sample" in table else []
            if not sample:  # themes built before samples were kept: their examples
                sample = [{"year": int(e["filed"][:4]), "text": e["text"][:800]}
                          for e in json.loads(table.loc[theme, "examples"])]
            return theme, ask(client, model, table.loc[theme, "name"], sample)

        done = 0
        with ThreadPoolExecutor(WORKERS) as pool:
            pending = list(todo)
            while pending and spent < budget:
                batch, pending = pending[:WORKERS], pending[WORKERS:]
                for theme, (answer, paid, problem) in pool.map(one, batch):
                    spent += paid
                    done += 1
                    if answer is None:
                        problems.append(f"theme {theme}: {problem}")
                        continue
                    rows[theme] = {"theme": int(theme), **answer, "source": "claude",
                                   "model": model}
                    new_names.append({**answer, "words": table.loc[theme, "name"],
                                      "model": model,
                                      "named_at": datetime.now(timezone.utc).isoformat(
                                          timespec="seconds")})
                    new_centres.append(centres[theme])
                if progress:
                    progress(done, len(todo), spent)
            if pending:
                problems.append(f"the budget of ${budget:.2f} was spent with {len(pending)} "
                                "themes still to name: they keep their words")
    for theme in table.index:
        rows.setdefault(theme, {"theme": int(theme), "title": None, "summary": None,
                                "source": "words", "model": None})
    titles = pd.DataFrame([rows[t] for t in table.index], columns=COLUMNS)
    if new_names:
        stacked = np.vstack([remembered, np.vstack(new_centres)]) \
            if len(memory) and remembered.shape[1] == centres.shape[1] else np.vstack(new_centres)
        kept = memory if len(memory) and remembered.shape[1] == centres.shape[1] \
            else memory.head(0)
        _remember(data_dir, pd.concat([kept, pd.DataFrame(new_names)], ignore_index=True),
                  stacked)
    trends._write(titles, out / "titles.parquet")
    summary = {"themes": held.meta.get("id") or held.meta["built_at"], "model": model,
               "asked": int((titles["source"] == "claude").sum()),
               "kept": int((titles["source"] == "kept").sum()),
               "unnamed": int((titles["source"] == "words").sum()),
               "spent_usd": round(spent, 4), "budget_usd": budget, "problems": problems,
               "named_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "titles.json").write_text(json.dumps(summary, indent=1))
    return summary


def load(data_dir: Path, themes: str) -> pd.DataFrame | None:
    """The titles given to the set of themes whose id is `themes`, or None if that set
    hasn't been named."""
    out = trends.folder(data_dir) / "themes"
    try:
        meta = json.loads((out / "titles.json").read_text())
        if meta.get("themes") != themes:
            return None
        return pd.read_parquet(out / "titles.parquet")
    except (OSError, ValueError):
        return None


def status(data_dir: Path) -> dict | None:
    try:
        return json.loads((trends.folder(data_dir) / "themes" / "titles.json").read_text())
    except (OSError, ValueError):
        return None

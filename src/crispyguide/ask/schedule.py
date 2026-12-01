"""Favourite questions the scheduler asks by itself.

`cg schedule` wakes once each morning: it updates the lake, syncs brokers, then
asks every favourite whose day it is. A favourite is only asked once there's a
close it hasn't been answered from, so a market holiday or a failed update holds
it until the next new close rather than answering from stale data. Each answer is
a fresh conversation under the usual cap, and lands in the history like any other.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta

from . import history

log = logging.getLogger(__name__)

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday")
SCHEDULES = {
    "daily": "Every trading day",
    **{day[:3]: f"Every {day.capitalize()}" for day in WEEKDAYS},
    "monthly": "First trading day of each month",
}


def describe(schedule: str | None) -> str:
    return SCHEDULES.get(schedule or "", "Never")


def parse(text: str) -> str | None:
    """A schedule from the command line: daily, monthly, a weekday, or off."""
    word = text.strip().lower()
    if word in ("off", "never", "none"):
        return None
    if word in ("daily", "monthly"):
        return word
    for day in WEEKDAYS:
        if len(word) >= 3 and day.startswith(word):
            return day[:3]
    raise ValueError(f"unknown schedule {text!r}: use daily, monthly, a weekday such as "
                     "monday, or off")


def occurs(schedule: str, day: date) -> bool:
    """Whether a favourite on this schedule falls due on this (local) day."""
    if day.weekday() >= 5:
        return False
    if schedule == "daily":
        return True
    if schedule == "monthly":
        first = day.replace(day=1)
        while first.weekday() >= 5:
            first += timedelta(days=1)
        return day == first
    return WEEKDAYS[day.weekday()][:3] == schedule


@dataclass
class Outcome:
    favorite: dict
    status: str  # asked, waiting (no new close yet), failed (tried again next morning)
    detail: str = ""
    answer: object = None


def run_due(data_dir, latest_close: date, ask, today: date) -> list[Outcome]:
    """Ask every scheduled favourite that's due. `ask(question)` returns an Answer."""
    close, day = latest_close.isoformat(), today.isoformat()
    outcomes = []
    for fav in history.favorites(data_dir, scheduled_only=True):
        due_on = fav["due_on"]
        if occurs(fav["schedule"], today) and due_on != day:
            history.mark_due(data_dir, fav["id"], day)
            due_on = day
        if due_on is None or due_on == fav["done_on"]:  # not due, or already answered
            continue
        if fav["answered_close"] and fav["answered_close"] >= close:
            outcomes.append(Outcome(fav, "waiting", f"already answered from the {close} close"))
            continue
        try:
            answer = ask(fav["question"])
        except Exception as exc:  # stays due, so the next morning tries again
            outcomes.append(Outcome(fav, "failed", str(exc)))
            continue
        history.mark_answered(data_dir, fav["id"], close)
        outcomes.append(Outcome(fav, "asked", answer.stop_reason, answer))
    return outcomes


def run(settings, today: date | None = None) -> list[Outcome]:
    """The scheduler's step: ask whatever is due against the latest data, and log it."""
    from ..research.data import Dataset
    from . import session
    from .tools import Toolbox

    data_dir = settings.data_dir
    if not history.path(data_dir).exists() or not history.favorites(data_dir, scheduled_only=True):
        return []
    if not session.configured():
        log.warning("favourites are scheduled but ANTHROPIC_API_KEY isn't set; skipping them")
        return []
    data = Dataset(settings.lake)
    asker = None

    def ask(question):
        nonlocal asker
        if asker is None:
            asker = session.Asker(session.client_from_env(), Toolbox(data, data_dir), data_dir)
        return asker.ask(question, scheduled=True)

    outcomes = run_due(data_dir, data.calendar[-1].date(), ask, today or date.today())
    for o in outcomes:
        name = o.favorite["title"] or o.favorite["question"]
        if o.status == "asked":
            cost = o.answer.cost_cents
            log.info("asked favourite %r: %s, $%s", name, o.detail,
                     "?" if cost is None else f"{cost / 100:.2f}")
        elif o.status == "failed":
            log.error("couldn't ask favourite %r (will try again tomorrow): %s", name, o.detail)
        else:
            log.info("favourite %r waits for a new close: %s", name, o.detail)
    return outcomes

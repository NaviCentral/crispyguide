"""The Ask tools against a synthetic lake, and the conversation loop against a fake
Managed Agents client that plays back event streams."""

import json
import os
from datetime import date
from types import SimpleNamespace as NS

import pandas as pd
import pytest
from synthetic import build_lake

from crispyguide.ask import agent, history, schedule, session, tools
from crispyguide.ask.tools import Toolbox
from crispyguide.portfolio import db
from crispyguide.research import runs


@pytest.fixture
def toolbox(tmp_path):
    data = build_lake(tmp_path / "lake")
    return Toolbox(data, tmp_path)


# ---------------------------------------------------------------- tools


def test_sql_returns_rows_and_refuses_anything_but_one_select(toolbox, tmp_path):
    out = toolbox.run("run_sql", {"sql": "SELECT ticker, count(*) AS days FROM stocks "
                                         "GROUP BY ticker ORDER BY ticker", "max_rows": 5})
    assert not out.is_error
    assert out.text.startswith("5 rows (more exist")
    assert len(out.tables[0][1]) == 5

    outside = tmp_path / "secret.csv"
    outside.write_text("a\n1\n")
    for sql in ("DELETE FROM stocks", "SELECT 1; SELECT 2",
                f"SELECT * FROM read_csv('{outside.as_posix()}')",
                "COPY stocks TO 'out.csv'"):
        result = toolbox.run("run_sql", {"sql": sql})
        assert result.is_error, sql


def test_sql_time_limit_stops_a_runaway_query(toolbox, monkeypatch):
    monkeypatch.setattr(tools, "SQL_TIMEOUT_SECONDS", 0.3)
    out = toolbox.run("run_sql", {"sql": "SELECT sum(a.range * b.range) FROM range(100000000) a, "
                                         "range(1000) b"})
    assert out.is_error and "ran past" in out.text


def test_research_and_portfolio_tools(toolbox, tmp_path):
    assert "top_n" in toolbox.run("list_strategies", {}).text
    assert "stocks (" in toolbox.run("describe_tables", {}).text

    screen = toolbox.run("screen", {"strategy": "etf-rotation", "params": {"top_n": 2}})
    assert not screen.is_error and [t for t, _ in screen.tables] == ["Ranking", "Target portfolio"]

    test = toolbox.run("backtest", {"strategy": "stock-factors",
                                    "params": {"exclude_sectors": []}})
    assert not test.is_error and "Saved as run" in test.text
    assert len(runs.list_runs(tmp_path)) == 1
    assert "stock-factors" in toolbox.run("list_backtests", {}).text

    bad = toolbox.run("screen", {"strategy": "etf-rotation", "params": {"top_n": "lots"}})
    assert bad.is_error and "top_n" in bad.text
    assert toolbox.run("not_a_tool", {}).is_error

    assert "no portfolio accounts" in toolbox.run("holdings", {}).text
    account = db.create_account(tmp_path, "Webull cash 6187")
    db.save_snapshot(tmp_path, account, toolbox.data.calendar[-1],
                     pd.DataFrame({"symbol": ["SPY", "S03"], "quantity": [10, 40],
                                   "cost_basis": [90.0, 15.0]}), cash=500.0)
    held = toolbox.run("holdings", {})
    assert not held.is_error and "S03" in held.text and "cash 500.00" in held.text
    assert not toolbox.run("portfolio_risk", {"account": "webull cash 6187"}).is_error
    trades = toolbox.run("trade_list", {"strategy": "etf-rotation"})
    assert not trades.is_error and "Not traded or saved" in trades.text
    assert "no account" in toolbox.run("holdings", {"account": "IRA"}).text


# ---------------------------------------------------------------- the agent


class FakeAgents:
    def __init__(self):
        self.created, self.updated = [], []

    def create(self, **kwargs):
        self.created.append(kwargs)
        return NS(id="agent_1", version=1)

    def update(self, agent_id, **kwargs):
        self.updated.append((agent_id, kwargs))
        return NS(id=agent_id, version=1 + len(self.updated))


class FakeEnvironments:
    def __init__(self):
        self.created = []

    def create(self, **kwargs):
        self.created.append(kwargs)
        return NS(id="env_1")


def test_agent_is_created_once_and_updated_when_its_definition_changes(tmp_path, monkeypatch):
    client = NS(beta=NS(agents=FakeAgents(), environments=FakeEnvironments()))
    first = agent.ensure(client, tmp_path)
    assert (first["agent_id"], first["agent_version"], first["environment_id"]) == (
        "agent_1", 1, "env_1")
    created = client.beta.agents.created[0]
    assert created["model"] == {"id": "claude-opus-5-5", "effort": "high"}
    assert {t["type"] for t in created["tools"]} == {"custom"}  # nothing runs in the container
    assert client.beta.environments.created[0]["config"]["networking"] == {"type": "limited"}

    agent.ensure(client, tmp_path)
    assert len(client.beta.agents.created) == 1 and not client.beta.agents.updated

    monkeypatch.setattr(agent, "SYSTEM", agent.SYSTEM + "\nA new instruction.")
    updated = agent.ensure(client, tmp_path)
    assert client.beta.agents.updated[0][0] == "agent_1" and updated["agent_version"] == 2
    assert len(client.beta.environments.created) == 1


# ---------------------------------------------------------------- conversations


def event(kind, event_id, **fields):
    return NS(type=kind, id=event_id, **fields)


def idle(event_id, reason):
    return event("session.status_idle", event_id, stop_reason=NS(type=reason))


def usage(event_id, cents):
    return event("session.usage", event_id,
                 usage=NS(list_cost=NS(amount=str(cents), currency="USD")))


def message(event_id, text):
    return event("agent.message", event_id, content=[NS(type="text", text=text)])


SQL_CALL = event("agent.custom_tool_use", "t1", name="run_sql",
                 input={"sql": "SELECT count(*) AS n FROM stocks"})


class FakeStream:
    def __init__(self, events, fail_at=None):
        self.events, self.fail_at = events, fail_at

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def __iter__(self):
        for i, e in enumerate(self.events):
            if i == self.fail_at:
                raise ConnectionError("stream dropped")
            yield e
        # A real stream stays open after the last event and would wait here forever.
        raise AssertionError("the client asked for an event after the last one")


class FakeEvents:
    def __init__(self, streams, history=()):
        self.streams, self.history, self.sent = list(streams), list(history), []

    def stream(self, session_id):
        return self.streams.pop(0)

    def send(self, session_id, events):
        self.sent.extend(events)

    def list(self, session_id, created_at_gte=None, order=None):
        return iter(self.history)


class FakeSessions:
    def __init__(self, events):
        self.events, self.created = events, []

    def create(self, **kwargs):
        self.created.append(kwargs)
        return NS(id="sesn_1")

    def retrieve(self, session_id):
        return NS(usage=NS(list_cost=NS(amount="9", currency="USD")))


def fake_client(streams, history=()):
    sessions = FakeSessions(FakeEvents(streams, history))
    return NS(beta=NS(sessions=sessions, agents=FakeAgents(), environments=FakeEnvironments()))


def test_a_question_runs_its_tools_here_and_returns_the_answer(toolbox, tmp_path):
    client = fake_client([FakeStream([
        event("user.message", "u1"), SQL_CALL, idle("i1", "requires_action"),
        message("m1", "The stocks table has 11,900 rows."), usage("s1", 12),
        idle("i2", "end_turn"),
    ])])
    progress = []
    answer = session.Asker(client, toolbox, tmp_path).ask(
        "How many rows are in stocks?", progress=lambda kind, detail: progress.append(kind))

    created = client.beta.sessions.created[0]
    assert created["agent"] == {"type": "agent", "id": "agent_1", "version": 1}
    assert created["budget"]["max_list_cost"] == {"amount": "200", "currency": "USD"}
    sent = client.beta.sessions.events.sent
    assert sent[0]["type"] == "user.message"
    result = sent[1]
    assert result["type"] == "user.custom_tool_result" and result["custom_tool_use_id"] == "t1"
    assert result["is_error"] is False and result["content"][0]["text"].startswith("1 rows")
    assert answer.text == "The stocks table has 11,900 rows."
    assert (answer.stop_reason, answer.cost_cents) == ("end_turn", 12)
    assert [c.name for c in answer.calls] == ["run_sql"] and "tool" in progress

    logged = history.entries(tmp_path)
    assert [(e["id"], e["question"], e["cost_cents"]) for e in logged] == [
        (answer.ask_id, "How many rows are in stocks?", 12)]
    if os.name == "posix":
        assert history.path(tmp_path).stat().st_mode & 0o777 == 0o600


def test_a_dropped_stream_catches_up_without_running_a_tool_twice(toolbox, tmp_path):
    client = fake_client(
        streams=[FakeStream([SQL_CALL, idle("i1", "requires_action")], fail_at=1),
                 FakeStream([])],
        history=[SQL_CALL, message("m1", "Done."), idle("i2", "end_turn")],
    )
    answer = session.Asker(client, toolbox, tmp_path).ask("Count stocks")
    results = [e for e in client.beta.sessions.events.sent
               if e["type"] == "user.custom_tool_result"]
    assert len(results) == 1
    assert answer.text == "Done." and answer.stop_reason == "end_turn"
    assert answer.cost_cents == 9  # read from the session, as no usage event arrived


def test_a_question_that_runs_too_long_is_interrupted(toolbox, tmp_path):
    class Endless(FakeStream):
        def __iter__(self):
            n = 0
            while True:
                n += 1
                yield event("agent.thinking", f"th{n}")

    ticks = iter(range(0, 100_000, 100))  # every look at the clock moves it on 100 s
    client = fake_client([Endless([])])
    answer = session.Asker(client, toolbox, tmp_path, clock=lambda: next(ticks)).ask("Slow one")
    assert answer.stop_reason == "timeout"
    assert {"type": "user.interrupt"} in client.beta.sessions.events.sent


def test_follow_ups_reuse_the_conversation_and_report_the_cap(toolbox, tmp_path):
    client = fake_client([FakeStream([usage("s1", 201), idle("i1", "budget_reached")])])
    answer = session.Asker(client, toolbox, tmp_path).ask("And since 2023?", session_id="sesn_9")
    assert client.beta.sessions.created == []
    assert answer.session_id == "sesn_9" and answer.stop_reason == "budget_reached"
    assert history.entries(tmp_path)[0]["session_id"] == "sesn_9"


# ---------------------------------------------------------------- history and favourites


def test_history_keeps_whole_answers_and_what_each_question_cost(toolbox, tmp_path):
    first = session.Asker(fake_client([FakeStream([
        SQL_CALL, idle("i1", "requires_action"), message("m1", "11,900 rows."),
        usage("s1", 12), idle("i2", "end_turn")])]), toolbox, tmp_path).ask("Count stocks")
    second = session.Asker(fake_client([FakeStream([
        message("m2", "And 4,000 fund rows."), usage("s2", 20), idle("i3", "end_turn")])]),
        toolbox, tmp_path).ask("And funds?", session_id=first.session_id)

    row, again = history.load(tmp_path, first.ask_id)
    assert again.text == "11,900 rows." and again.session_id == first.session_id
    (title, table), = again.calls[0].output.tables
    original = first.calls[0].output.tables[0][1]
    assert title == "Query result" and table.values.tolist() == original.values.tolist()
    assert again.calls[0].input == SQL_CALL.input

    costs = {e["id"]: (e["cost_cents"], e["question_cost_cents"])
             for e in history.entries(tmp_path)}
    assert costs == {first.ask_id: (12, 12), second.ask_id: (20, 8)}
    assert [q for q, _ in history.conversation(tmp_path, first.session_id)] == [
        "Count stocks", "And funds?"]
    assert [e["id"] for e in history.entries(tmp_path, search="fund rows")] == [second.ask_id]


def test_the_old_log_is_imported_once(tmp_path):
    old = tmp_path / "ask" / "history.jsonl"
    old.parent.mkdir(parents=True)
    old.write_text("".join(json.dumps({
        "asked_at": f"2026-12-01T05:{minute}:31+00:00", "session_id": "sesn_old",
        "question": question, "answer": "Health Care.",
        "tools": [{"name": "run_sql", "input": {"sql": "SELECT 1"}, "error": False}],
        "stop_reason": "end_turn", "cost_cents": cost}) + "\n"
        for minute, question, cost in ((29, "Which sector did best?", 6), (31, "And worst?", 9))))
    entries = history.entries(tmp_path)
    # Only the conversation's running total was logged; each question's share is worked out.
    assert [(e["question"], e["cost_cents"], e["question_cost_cents"]) for e in entries] == [
        ("And worst?", 9, 3), ("Which sector did best?", 6, 6)]
    assert not old.exists() and (old.parent / "history.jsonl.imported").exists()
    assert history.load(tmp_path, entries[0]["id"])[1].calls[0].name == "run_sql"
    assert len(history.entries(tmp_path)) == 2


def test_favourites_can_be_saved_renamed_and_asked_again(toolbox, tmp_path):
    fid = history.add_favorite(tmp_path, "  Which sector ETF led over 6 months? ")
    assert history.add_favorite(tmp_path, "Which sector ETF led over 6 months?") == fid
    assert history.is_favorite(tmp_path, "Which sector ETF led over 6 months?")
    history.rename_favorite(tmp_path, fid, "Sector leaders")
    (fav,) = history.favorites(tmp_path)
    assert (fav["title"], fav["last_asked_at"]) == ("Sector leaders", None)

    answer = session.Asker(fake_client([FakeStream([
        message("m1", "Health Care."), idle("i1", "end_turn")])]), toolbox, tmp_path).ask(
        history.favorite(tmp_path, fid)["question"])
    (fav,) = history.favorites(tmp_path)
    assert fav["last_ask_id"] == answer.ask_id and fav["last_asked_at"]

    history.remove_favorite(tmp_path, fid)
    assert history.favorites(tmp_path) == [] and len(history.entries(tmp_path)) == 1
    with pytest.raises(ValueError):
        history.add_favorite(tmp_path, "   ")


# ---------------------------------------------------------------- scheduled favourites


def test_schedules_read_from_the_command_line_and_fall_on_the_right_days():
    assert [schedule.parse(w) for w in ("Monday", "fri", "daily", "monthly", "off")] == [
        "mon", "fri", "daily", "monthly", None]
    with pytest.raises(ValueError):
        schedule.parse("weekly")
    sunday, monday, tuesday = date(2026, 11, 29), date(2026, 11, 30), date(2026, 12, 1)
    assert schedule.occurs("daily", monday) and not schedule.occurs("daily", sunday)
    assert schedule.occurs("mon", monday) and not schedule.occurs("mon", tuesday)
    # November 2026 starts on a Sunday, so its first trading day is Monday the 2nd.
    assert [d for d in range(1, 8) if schedule.occurs("monthly", date(2026, 11, d))] == [2]


def test_a_scheduled_favourite_is_asked_once_each_due_day_from_a_new_close(toolbox, tmp_path):
    fid = history.add_favorite(tmp_path, "Which sector ETF led this week?")
    history.set_schedule(tmp_path, fid, "mon")
    fail = []

    def ask(question):
        if fail:
            raise session.AskError(fail.pop())
        return session.Asker(fake_client([FakeStream([
            message("m1", "Health Care."), usage("s1", 7), idle("i1", "end_turn")])]),
            toolbox, tmp_path).ask(question, scheduled=True)

    def run(day, close):
        return [o.status for o in schedule.run_due(
            tmp_path, date.fromisoformat(close), ask, date.fromisoformat(day))]

    assert run("2026-11-29", "2026-11-27") == []  # Sunday: not its day
    assert run("2026-11-30", "2026-11-27") == ["asked"]  # Monday
    assert run("2026-11-30", "2026-11-27") == []  # the same morning again: already answered
    assert run("2026-12-01", "2026-11-30") == []  # Tuesday
    # The next Monday's update failed, so there's no new close: it waits a day.
    assert run("2026-12-07", "2026-11-27") == ["waiting"]
    assert run("2026-12-08", "2026-12-07") == ["asked"]
    assert run("2026-12-09", "2026-12-08") == []
    # A failure is tried again the next morning.
    fail.append("the API is down")
    assert run("2026-12-14", "2026-12-11") == ["failed"]
    assert run("2026-12-15", "2026-12-14") == ["asked"]

    asked = history.entries(tmp_path)
    assert len(asked) == 3 and all(e["scheduled"] for e in asked)
    (fav,) = history.favorites(tmp_path)
    assert fav["last_scheduled"] == 1 and fav["schedule"] == "mon"

    # Turning the schedule off drops anything still waiting.
    assert run("2026-12-21", "2026-12-14") == ["waiting"]
    history.set_schedule(tmp_path, fid, None)
    assert run("2026-12-22", "2026-12-21") == []
    history.set_schedule(tmp_path, fid, "daily")
    assert run("2026-12-22", "2026-12-21") == ["asked"]


def test_a_version_2_history_gains_schedules(tmp_path):
    import sqlite3

    history.path(tmp_path).parent.mkdir(parents=True)
    con = sqlite3.connect(history.path(tmp_path))
    con.executescript("""
        CREATE TABLE asks (id INTEGER PRIMARY KEY, asked_at TEXT NOT NULL,
            session_id TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL,
            stop_reason TEXT NOT NULL, cost_cents INTEGER, question_cost_cents INTEGER,
            calls TEXT NOT NULL);
        CREATE INDEX asks_by_session ON asks (session_id, id);
        CREATE TABLE favorites (id INTEGER PRIMARY KEY, title TEXT,
            question TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);
        INSERT INTO asks VALUES (1, '2026-12-01T05:29:31+00:00', 's', 'Q?', 'A.', 'end_turn',
            6, 6, '[]');
        INSERT INTO favorites VALUES (1, NULL, 'Q?', '2026-12-01T06:00:00+00:00');
        PRAGMA user_version = 2;
    """)
    con.close()
    assert history.entries(tmp_path)[0]["scheduled"] == 0
    history.set_schedule(tmp_path, 1, "fri")
    assert history.favorites(tmp_path)[0]["schedule"] == "fri"


def test_favourites_are_scheduled_from_the_command_line(tmp_path, monkeypatch):
    from crispyguide import cli

    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    fid = history.add_favorite(tmp_path, "How did my holdings do this week?")
    assert cli.main(["ask", "--schedule", str(fid), "Friday"]) == 0
    assert history.favorite(tmp_path, fid)["schedule"] == "fri"
    assert cli.main(["ask", "--schedule", str(fid), "fortnightly"]) == 2
    assert cli.main(["ask", "--schedule", str(fid), "off"]) == 0
    assert history.favorite(tmp_path, fid)["schedule"] is None

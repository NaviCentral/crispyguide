"""The Ask tools against a synthetic lake, and the conversation loop against a fake
Managed Agents client that plays back event streams."""

import json
import os
from types import SimpleNamespace as NS

import pandas as pd
import pytest
from synthetic import build_lake

from crispyguide.ask import agent, session, tools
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

    logged = session.history(tmp_path)
    assert logged[0]["question"] == "How many rows are in stocks?"
    assert logged[0]["cost_cents"] == 12
    if os.name == "posix":
        assert (tmp_path / "ask" / "history.jsonl").stat().st_mode & 0o777 == 0o600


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
    assert json.loads((tmp_path / "ask" / "history.jsonl").read_text())["session_id"] == "sesn_9"

"""One conversation with the Ask agent, driven from this machine.

The question goes to a Managed Agents session; whenever the agent calls a tool,
the call runs here and its result goes back. A conversation can carry on over
several questions, and each one has a dollar cap (CG_ASK_BUDGET_USD, default 2).
Every question is logged with its answer and cost in <data dir>/ask/history.jsonl.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import agent
from .tools import MAX_RESULT_CHARS, ToolOutput, Toolbox

DEFAULT_BUDGET_USD = 2.0
DEADLINE_SECONDS = 600  # stop waiting on one question after this long
RECONNECTS = 3


class AskError(RuntimeError):
    pass


@dataclass
class ToolCall:
    name: str
    input: dict
    output: ToolOutput
    seconds: float


@dataclass
class Answer:
    session_id: str
    text: str
    calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"  # end_turn, budget_reached, retries_exhausted, terminated, timeout
    cost_cents: int | None = None  # the conversation so far, at list prices
    errors: list[str] = field(default_factory=list)


def configured() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def client_from_env():
    if not configured():
        raise AskError("set ANTHROPIC_API_KEY in .env on the server first")
    try:
        import anthropic
    except ImportError:
        raise AskError("the Anthropic SDK isn't installed; install crispyguide with the ask "
                       "extra") from None
    return anthropic.Anthropic()


def budget_cents() -> int:
    dollars = float(os.environ.get("CG_ASK_BUDGET_USD") or DEFAULT_BUDGET_USD)
    return max(1, round(dollars * 100))


def trace_url(session_id: str) -> str:
    workspace = os.environ.get("CG_ANTHROPIC_WORKSPACE") or "default"
    return f"https://platform.claude.com/workspaces/{workspace}/sessions/{session_id}"


def _log(data_dir: Path, question: str, answer: Answer) -> None:
    path = data_dir / "ask" / "history.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and os.name == "posix":
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))  # questions may name holdings
    record = {
        "asked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": answer.session_id,
        "question": question,
        "answer": answer.text,
        "tools": [{"name": c.name, "input": c.input, "error": c.output.is_error}
                  for c in answer.calls],
        "stop_reason": answer.stop_reason,
        "cost_cents": answer.cost_cents,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def history(data_dir: Path, limit: int = 50) -> list[dict]:
    path = data_dir / "ask" / "history.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(line) for line in reversed(lines) if line.strip()]


def _cents(usage) -> int | None:
    cost = getattr(usage, "list_cost", None) if usage is not None else None
    try:
        return int(cost.amount) if cost is not None else None
    except (TypeError, ValueError):
        return None


class Asker:
    def __init__(self, client, toolbox: Toolbox, data_dir: Path,
                 budget: int | None = None, clock=time.monotonic):
        self.client = client
        self.toolbox = toolbox
        self.data_dir = data_dir
        self.budget = budget if budget is not None else budget_cents()
        self._clock = clock

    def _new_session(self, question: str) -> str:
        state = agent.ensure(self.client, self.data_dir)
        session = self.client.beta.sessions.create(
            agent={"type": "agent", "id": state["agent_id"], "version": state["agent_version"]},
            environment_id=state["environment_id"],
            title=question[:120],
            budget={"type": "limit",
                    "max_list_cost": {"amount": str(self.budget), "currency": "USD"}},
            metadata={"app": "crispyguide"},
        )
        return session.id

    def ask(self, question: str, session_id: str | None = None, progress=None) -> Answer:
        """Ask a question, in a new conversation or one already open.

        `progress(kind, detail)` is called as the agent works: ("tool", name),
        ("text", chunk), ("error", message).
        """
        session_id = session_id or self._new_session(question)
        answer = Answer(session_id=session_id, text="")
        texts: list[str] = []
        seen: set[str] = set()
        answered: set[str] = set()
        sessions = self.client.beta.sessions
        sent_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        deadline = self._clock() + DEADLINE_SECONDS
        notify = progress or (lambda kind, detail: None)

        def handle(event) -> bool:
            """Act on one event; True when this question is finished."""
            kind = event.type
            if kind == "agent.message":
                for block in event.content or []:
                    if getattr(block, "type", None) == "text":
                        texts.append(block.text)
                        notify("text", block.text)
            elif kind == "agent.custom_tool_use" and event.id not in answered:
                answered.add(event.id)
                notify("tool", event.name)
                started = self._clock()
                output = self.toolbox.run(event.name, dict(event.input or {}))
                answer.calls.append(ToolCall(event.name, dict(event.input or {}), output,
                                             self._clock() - started))
                sessions.events.send(session_id=session_id, events=[{
                    "type": "user.custom_tool_result",
                    "custom_tool_use_id": event.id,
                    "content": [{"type": "text", "text": output.text[:MAX_RESULT_CHARS]}],
                    "is_error": output.is_error,
                }])
            elif kind == "session.usage":
                answer.cost_cents = _cents(event.usage)
            elif kind == "session.error":
                message = str(getattr(event, "error", "") or "session error")
                answer.errors.append(message)
                notify("error", message)
            elif kind == "session.status_idle":
                reason = getattr(event.stop_reason, "type", None) or "end_turn"
                if reason != "requires_action":
                    answer.stop_reason = reason
                    return True
            elif kind == "session.status_terminated":
                answer.stop_reason = "terminated"
                return True
            return False

        def time_out() -> None:
            try:
                sessions.events.send(session_id=session_id, events=[{"type": "user.interrupt"}])
            except Exception:
                pass
            answer.stop_reason = "timeout"

        finished = False
        first = True
        for _ in range(RECONNECTS + 1):
            if self._clock() > deadline:
                time_out()
                break
            try:
                with sessions.events.stream(session_id=session_id) as stream:
                    # The stream can sit quiet for a long time, so the deadline closes it
                    # rather than waiting for the next event to arrive.
                    close = getattr(stream, "close", None)
                    watchdog = threading.Timer(max(deadline - self._clock(), 0.0),
                                               close or (lambda: None))
                    watchdog.daemon = True
                    watchdog.start()
                    try:
                        if first:  # stream first, then send, so no early event is missed
                            sessions.events.send(session_id=session_id, events=[{
                                "type": "user.message",
                                "content": [{"type": "text", "text": question}],
                            }])
                            first = False
                        else:  # reconnected: replay whatever arrived while the stream was down
                            for event in sessions.events.list(
                                    session_id=session_id, created_at_gte=sent_at, order="asc"):
                                if event.id not in seen:
                                    seen.add(event.id)
                                    finished = handle(event) or finished
                        if not finished:
                            # Stop at the event that finishes the question: nothing more
                            # arrives after it, so asking for the next one would wait forever.
                            for event in stream:
                                if event.id not in seen:
                                    seen.add(event.id)
                                    if handle(event):
                                        finished = True
                                        break
                                if self._clock() > deadline:
                                    break
                    finally:
                        watchdog.cancel()
                if finished:
                    break
            except AskError:
                raise
            except Exception as exc:  # a dropped stream: reconnect and catch up
                if first:
                    raise AskError(f"couldn't start the question: {exc}") from None
                if self._clock() <= deadline:
                    notify("error", f"connection dropped ({type(exc).__name__}); reconnecting")
        else:
            answer.stop_reason = "disconnected"

        answer.text = "\n\n".join(t.strip() for t in texts if t.strip())
        if answer.cost_cents is None:
            try:
                answer.cost_cents = _cents(sessions.retrieve(session_id=session_id).usage)
            except Exception:
                pass
        _log(self.data_dir, question, answer)
        return answer

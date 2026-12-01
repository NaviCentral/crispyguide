"""The Ask tab: plain-English questions, answered with the tools behind them shown."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from crispyguide.ask import session
from crispyguide.ask.tools import Toolbox

TOOL_LABELS = {
    "describe_tables": "looking up tables",
    "run_sql": "running SQL",
    "list_strategies": "reading strategy settings",
    "screen": "running a screen",
    "backtest": "running a backtest",
    "list_backtests": "reading saved backtests",
    "holdings": "reading holdings",
    "portfolio_risk": "measuring portfolio risk",
    "trade_list": "building a trade list",
}
STOPS = {
    "budget_reached": "This conversation reached its spending cap. Start a new conversation "
                      "to keep going.",
    "timeout": "This question ran past 10 minutes and was stopped.",
    "retries_exhausted": "The agent failed after several retries.",
    "terminated": "The conversation ended unexpectedly.",
    "disconnected": "The connection kept dropping; the answer may be incomplete.",
}


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]  # str.capitalize() would lowercase "SQL"


def _call_title(call) -> str:
    label = _sentence(TOOL_LABELS.get(call.name, call.name))
    detail = ""
    if call.name in ("screen", "backtest", "trade_list"):
        detail = call.input.get("strategy", "")
    elif call.name == "run_sql":
        detail = call.output.text.splitlines()[0] if call.output.text else ""
    status = " (failed)" if call.output.is_error else ""
    return f"{label}{': ' + detail if detail else ''}{status} · {call.seconds:.1f}s"


def _render_answer(answer) -> None:
    st.markdown(answer.text or "_No answer._")
    if answer.stop_reason in STOPS:
        st.warning(STOPS[answer.stop_reason])
    for message in answer.errors:
        st.caption(f"Error reported: {message}")
    for call in answer.calls:
        with st.expander(_call_title(call)):
            if call.name == "run_sql":
                st.code(call.input.get("sql", ""), language="sql")
            elif call.input:
                st.json(call.input, expanded=False)
            if call.output.is_error:
                st.error(call.output.text)
            for title, table in call.output.tables:
                st.caption(title)
                st.dataframe(table, hide_index=True)
            if not call.output.tables and not call.output.is_error:
                st.text(call.output.text[:3000])
    cost = "unknown" if answer.cost_cents is None else f"${answer.cost_cents / 100:.2f}"
    st.caption(f"Conversation cost so far: {cost} · [trace in the Claude Console]"
               f"({session.trace_url(answer.session_id)})")


def ask_tab(settings, data) -> None:
    if not session.configured():
        st.info("Ask needs an Anthropic API key: set ANTHROPIC_API_KEY in .env on the server, "
                "then restart the services.")
        return
    turns = st.session_state.setdefault("ask.turns", [])
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    c1.caption(
        "Ask about prices, fundamentals, your strategies or your portfolio. Claude answers "
        "with read-only tools that run on this server; each answer shows the SQL and tables "
        f"behind it. Each conversation is capped at ${session.budget_cents() / 100:.2f}."
    )
    if c2.button("New conversation", disabled=not turns, width="stretch"):
        turns.clear()
        st.session_state.pop("ask.session", None)
        st.rerun()

    for turn in turns:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            _render_answer(turn["answer"])

    question = st.chat_input("Ask about the data, a strategy or your portfolio", key="ask.input")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            status = st.status("Thinking…")

            def progress(kind, detail):
                if kind == "tool":
                    label = _sentence(TOOL_LABELS.get(detail, detail))
                    status.update(label=f"{label}…")
                    status.write(label)
                elif kind == "error":
                    status.write(f"Note: {detail}")

            try:
                asker = session.Asker(session.client_from_env(), Toolbox(data, settings.data_dir),
                                      settings.data_dir)
                answer = asker.ask(question, st.session_state.get("ask.session"), progress)
            except session.AskError as exc:
                status.update(label="Couldn't ask", state="error")
                st.error(str(exc))
                return
            status.update(label=f"Done: {len(answer.calls)} tool calls", state="complete")
        st.session_state["ask.session"] = answer.session_id
        turns.append({"question": question, "answer": answer})
        st.rerun()

    earlier = session.history(settings.data_dir, limit=25)
    if earlier and not turns:
        with st.expander("Earlier questions"):
            st.dataframe(
                pd.DataFrame(
                    {
                        "asked (UTC)": e["asked_at"].replace("T", " ")[:16],
                        "question": e["question"],
                        "cost": None if e.get("cost_cents") is None else e["cost_cents"] / 100,
                    }
                    for e in earlier
                ),
                hide_index=True,
                column_config={"cost": st.column_config.NumberColumn("Cost", format="dollar")},
            )

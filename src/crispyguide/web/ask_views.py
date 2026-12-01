"""The Ask tab: a conversation, favourite questions to ask again at any time, and the
history of every question with its full answer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from crispyguide.ask import history, schedule, session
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


def _when(stamp: str | None) -> str:
    if not stamp:
        return ""
    return pd.Timestamp(stamp).tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M")


def _dollars(cents) -> str:
    return "unknown" if cents is None or pd.isna(cents) else f"${cents / 100:.2f}"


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
            if not call.output.tables and not call.output.is_error and call.output.text:
                st.text(call.output.text[:3000])
    st.caption(f"Conversation cost so far: {_dollars(answer.cost_cents)} · [trace in the "
               f"Claude Console]({session.trace_url(answer.session_id)})")


def _run(settings, data, question: str, session_id: str | None = None):
    """Ask, showing progress; None if it couldn't start."""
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
        answer = asker.ask(question, session_id, progress)
    except session.AskError as exc:
        status.update(label="Couldn't ask", state="error")
        st.error(str(exc))
        return None
    status.update(label=f"Done: {len(answer.calls)} tool calls", state="complete")
    return answer


def _load_conversation(data_dir, session_id: str) -> None:
    """Make an earlier conversation the current one, to carry it on."""
    st.session_state["ask.turns"] = [
        {"question": q, "answer": a} for q, a in history.conversation(data_dir, session_id)]
    st.session_state["ask.session"] = session_id
    st.session_state["ask.flash"] = ("Loaded into the Conversation tab: open it to carry on "
                                     "where it left off.")


def ask_tab(settings, data) -> None:
    if not session.configured():
        st.info("Ask needs an Anthropic API key: set ANTHROPIC_API_KEY in .env on the server, "
                "then restart the services.")
        return
    flash = st.session_state.pop("ask.flash", None)
    if flash:
        st.success(flash)
    conversation, favorites, past = st.tabs(["Conversation", "Favorites", "History"])
    with conversation:
        _conversation(settings, data)
    with favorites:
        _favorites(settings, data)
    with past:
        _history(settings, data)


# ---------------------------------------------------------------- conversation


def _conversation(settings, data) -> None:
    data_dir = settings.data_dir
    turns = st.session_state.setdefault("ask.turns", [])
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    c1.caption(
        "Ask about prices, fundamentals, your strategies or your portfolio. Claude answers "
        "with read-only tools that run on this server; each answer shows the SQL and tables "
        f"behind it. Each conversation is capped at ${session.budget_cents() / 100:.2f}. "
        "Star a question to keep it in Favorites."
    )
    if c2.button("New conversation", disabled=not turns, width="stretch"):
        turns.clear()
        st.session_state.pop("ask.session", None)
        st.rerun()

    for i, turn in enumerate(turns):
        with st.chat_message("user"):
            q1, q2 = st.columns([12, 1], vertical_alignment="center")
            q1.markdown(turn["question"])
            saved = history.is_favorite(data_dir, turn["question"])
            if q2.button("★" if saved else "☆", key=f"ask.star.{i}", disabled=saved,
                         help="In Favorites" if saved else "Save to Favorites"):
                history.add_favorite(data_dir, turn["question"])
                st.session_state["ask.flash"] = "Saved to Favorites."
                st.rerun()
        with st.chat_message("assistant"):
            _render_answer(turn["answer"])

    question = st.chat_input("Ask about the data, a strategy or your portfolio", key="ask.input")
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            answer = _run(settings, data, question, st.session_state.get("ask.session"))
        if answer is not None:
            st.session_state["ask.session"] = answer.session_id
            turns.append({"question": question, "answer": answer})
            st.rerun()


# ---------------------------------------------------------------- favourites


def _asked(row: dict) -> str:
    by = " by the scheduler" if row["scheduled"] else ""
    return f"Asked {_when(row['asked_at'])}{by} · this question {_dollars(row['question_cost_cents'])}"


def _show_stored(settings, ask_id: int, key: str) -> None:
    row, answer = history.load(settings.data_dir, ask_id)
    st.caption(_asked(row))
    _render_answer(answer)
    if st.button("Continue this conversation", key=f"{key}.continue.{ask_id}"):
        _load_conversation(settings.data_dir, row["session_id"])
        st.rerun()


def _favorites(settings, data) -> None:
    data_dir = settings.data_dir
    with st.form("ask.fav.add", clear_on_submit=True):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        text = c1.text_input("Save a question", placeholder="How did my holdings do this week?")
        if c2.form_submit_button("Save", width="stretch") and text.strip():
            history.add_favorite(data_dir, text)
            st.rerun()
    favs = history.favorites(data_dir)
    if not favs:
        st.caption("No favourites yet. Star a question in the conversation or the history, "
                   "or save one above. Each one can be asked again at any time, against the "
                   "latest data.")
        return
    shown = st.session_state.get("ask.fav.shown")
    for fav in favs:
        fid = fav["id"]
        with st.container(border=True):
            c1, c2, c3 = st.columns([6, 1.3, 1], vertical_alignment="center")
            if fav["title"]:
                c1.markdown(f"**{fav['title']}**  \n{fav['question']}")
            else:
                c1.markdown(f"**{fav['question']}**")
            every = schedule.describe(fav["schedule"])
            notes = [f"Scheduled: {every[:1].lower()}{every[1:]}"] if fav["schedule"] else []
            if fav["last_asked_at"]:
                by = " by the scheduler" if fav["last_scheduled"] else ""
                notes.append(f"Last asked {_when(fav['last_asked_at'])}{by}")
            else:
                notes.append("Not asked yet")
            c1.caption(" · ".join(notes))
            if c2.button("Ask now", key=f"ask.fav.run.{fid}", type="primary", width="stretch"):
                answer = _run(settings, data, fav["question"])  # a fresh conversation
                if answer is not None:
                    st.session_state["ask.fav.shown"] = (fid, answer.ask_id)
                    st.rerun()
            with c3.popover("Edit", width="stretch", key=f"ask.fav.edit.{fid}"):
                title = st.text_input("Title", value=fav["title"] or "",
                                      key=f"ask.fav.title.{fid}")
                choices = [None, *schedule.SCHEDULES]
                when = st.selectbox(
                    "Ask automatically", choices, index=choices.index(fav["schedule"]),
                    format_func=schedule.describe, key=f"ask.fav.when.{fid}",
                    help="Asked each morning after the data update, once there's a new close, "
                         "in a fresh conversation capped at "
                         f"${session.budget_cents() / 100:.2f}. Answers appear here and in "
                         "History.")
                if st.button("Save", key=f"ask.fav.save.{fid}"):
                    history.rename_favorite(data_dir, fid, title)
                    if when != fav["schedule"]:
                        history.set_schedule(data_dir, fid, when)
                    st.rerun()
                if st.button("Remove from Favorites", key=f"ask.fav.remove.{fid}",
                             help="Its past answers stay in the history."):
                    history.remove_favorite(data_dir, fid)
                    st.session_state.pop("ask.fav.shown", None)
                    st.rerun()
            if shown and shown[0] == fid:
                _show_stored(settings, shown[1], key=f"ask.fav.{fid}")
                if st.button("Hide answer", key=f"ask.fav.hide.{fid}"):
                    st.session_state.pop("ask.fav.shown", None)
                    st.rerun()
            elif fav["last_ask_id"] and st.button("Show last answer", key=f"ask.fav.last.{fid}"):
                st.session_state["ask.fav.shown"] = (fid, fav["last_ask_id"])
                st.rerun()


# ---------------------------------------------------------------- history


def _history(settings, data) -> None:
    data_dir = settings.data_dir
    if "ask.hist.next" in st.session_state:  # a widget's value can only be set before it's drawn
        st.session_state["ask.hist.pick"] = st.session_state.pop("ask.hist.next")
    search = st.text_input("Search questions and answers", key="ask.hist.search")
    items = history.entries(data_dir, search)
    if not items:
        st.caption("Nothing matches." if search else "No questions asked yet.")
        return
    labels = {e["id"]: f"{_when(e['asked_at'])} · {'scheduled · ' if e['scheduled'] else ''}"
                       f"{e['question'][:100]}" for e in items}
    if st.session_state.get("ask.hist.pick") not in labels:
        st.session_state.pop("ask.hist.pick", None)
    picked = st.selectbox(f"Question ({len(items)} shown, newest first)", list(labels),
                          format_func=labels.get, key="ask.hist.pick")
    row, answer = history.load(data_dir, picked)
    st.markdown(f"**{row['question']}**")
    st.caption(_asked(row))
    c1, c2, c3 = st.columns(3)
    if c1.button("Ask again", key="ask.hist.again", type="primary", width="stretch",
                 help="A fresh conversation, against the latest data."):
        again = _run(settings, data, row["question"])
        if again is not None:
            st.session_state["ask.hist.next"] = again.ask_id
            st.rerun()
    saved = history.is_favorite(data_dir, row["question"])
    if c2.button("★ In Favorites" if saved else "☆ Save to Favorites", key="ask.hist.star",
                 disabled=saved, width="stretch"):
        history.add_favorite(data_dir, row["question"])
        st.rerun()
    if c3.button("Continue this conversation", key="ask.hist.continue", width="stretch"):
        _load_conversation(data_dir, row["session_id"])
        st.rerun()
    _render_answer(answer)

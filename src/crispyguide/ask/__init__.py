"""Ask: questions in plain English, answered by Claude using read-only tools.

The agent loop runs on Anthropic's Managed Agents; every tool (SQL, screens,
backtests, holdings) runs here, on the server, against the lake and the
portfolio database. Nothing the agent can call changes holdings or trades.
"""

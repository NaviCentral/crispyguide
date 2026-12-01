"""Broker connectors: read-only access to accounts, holdings and filled orders.

A connector provides three calls, and the sync (portfolio/sync.py) does the
rest, so adding a broker means writing one module like webull.py:

- accounts() -> list of BrokerAccount
- holdings(account) -> (positions with symbol, quantity, cost_basis; cash or None)
- fills(account, since, until) -> filled stock and ETF orders between two times, with
  executed_at (New York time, no timezone), symbol, side (buy or sell),
  quantity, price, fees and a source_key that stays the same for an order
  across syncs

Connectors only ever read. They raise AuthorizationRequired when the account
holder has to approve access (a 2FA prompt in the broker's app), and
BrokerError for anything else the broker refuses.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BrokerAccount:
    external_id: str  # the broker's id for the account
    name: str  # what the account is called here, e.g. "Webull margin 1234"


class BrokerError(RuntimeError):
    pass


class AuthorizationRequired(BrokerError):
    """The account holder has to approve access before the broker will answer."""

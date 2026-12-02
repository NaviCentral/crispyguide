"""The observatory: what is changing, what is related to what, and which findings held up.

- measures.py: what a condition can refer to, and the panel of every ranked stock at
  every month end that conditions are evaluated on.
- expression.py: the small language conditions are written in, safely evaluated.
- study.py: what followed when a condition was met, against stocks that didn't meet it.
- findings.py: every condition looked at, the findings kept, and how each has done since.
- gauges.py: readings of the market, each set against its own history.
- links.py: which stocks move together, and what each responds to.

The danger in looking for patterns is finding them: with enough conditions tried,
some will look strong by chance. So every look is counted, every result is shown
for both halves of its history, and a finding is judged on the months after it
was recorded.
"""


def daily(settings) -> None:
    """The scheduler's step: the panel, then what is built from it, ready before anyone
    opens a page."""
    from ..research.data import Dataset
    from . import gauges, links

    data = Dataset(settings.lake, memoize=True)
    gauges.refresh(data, settings.data_dir)
    links.refresh(data, settings.data_dir)

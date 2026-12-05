"""What every test shares."""

import sys

import pytest


@pytest.fixture(autouse=True)
def _keep_main():
    """Put the test run's own __main__ back after each test.

    Streamlit's AppTest runs the app as __main__ and leaves it there. A process pool
    started later in the same run (the filings steps use them) starts its workers by
    spawning on Windows and macOS, and a spawned worker first runs __main__ again: the
    whole app, in every worker at once, racing to set up the same data folder."""
    main = sys.modules.get("__main__")
    yield
    if main is not None:
        sys.modules["__main__"] = main

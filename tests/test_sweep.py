"""Sweeps on the synthetic lake: grids expand to valid, distinct variants; each
variant's returns are exactly its own backtest's; and workers sharing the mapped
panels give the same answers as one process."""

import numpy as np
import pandas as pd
import pytest
from synthetic import build_lake

from crispyguide.research import backtest, strategies, sweep
from crispyguide.research.data import Dataset


def test_grids_expand_to_valid_distinct_variants():
    variants, invalid = sweep.expand("stock-factors", {
        "top_n": ["10", "20"], "keep_rank": ["1x", "2x"],
        "momentum_weight": ["0", "1"], "value_weight": ["0", "1"], "quality_weight": ["0", "1"]})
    assert len(variants) == 2 * 2 * 7 and invalid == 4  # all three weights zero: not a strategy
    assert {(v["top_n"], v["keep_rank"]) for v in variants} == {(10, 10), (10, 20), (20, 20),
                                                                (20, 40)}
    variants, invalid = sweep.expand("etf-rotation", {"lookback_months": ["3,6", "6,3", "12"]})
    assert [v["lookback_months"] for v in variants] == [[3, 6], [6, 3], [12]] and invalid == 0
    with pytest.raises(ValueError, match="unknown parameter"):
        sweep.expand("etf-rotation", {"top": ["1"]})
    assert sweep.parse_grid([["top_n", "1", "2"]]) == {"top_n": ["1", "2"]}


def test_each_variant_is_its_own_backtest(tmp_path):
    data = build_lake(tmp_path / "lake")
    grid = {"top_n": ["1", "3"], "lookback_months": ["3", "3,6,12"]}
    seen = []
    sweep_id = sweep.run(tmp_path / "lake", tmp_path, "etf-rotation", grid, workers=1,
                         progress=lambda done, total, stage: seen.append(stage))
    meta, table = sweep.load(tmp_path, sweep_id)
    assert meta["variants"] == 4 and len(table) == 4 and "running" in seen
    assert table["is_default"].sum() == 1  # top_n 3 with 3, 6 and 12 months is the default
    assert not (tmp_path / "sweeps" / sweep_id / "progress.json").exists()
    assert [m["id"] for m in sweep.list_sweeps(tmp_path)] == [sweep_id]

    returns = pd.read_parquet(tmp_path / "sweeps" / sweep_id / "returns.parquet")
    for variant, row in table.iterrows():
        strategy = strategies.make("etf-rotation", {
            "top_n": row["top_n"], "lookback_months": row["lookback_months"]})
        alone = backtest.run(strategy, data, start=meta["signals_from"]).daily["strategy"]
        np.testing.assert_allclose(returns[variant].loc[alone.index], alone, atol=1e-7)
        assert row["CAGR"] == pytest.approx(
            backtest.metrics(alone, alone * 0, alone)["CAGR"], abs=2e-3)

    summary = meta["summary"]
    assert summary["default"]["sharpe_rank"] in range(1, 5)
    assert {r["value"] for r in summary["effects"]["top_n"]} == {"1", "3"}
    assert 0 < summary["best"]["adjusted_p"] <= 1
    assert summary["best"]["adjusted_p"] >= summary["best"]["p_alone"] - 1e-9
    assert any("as the best of 4 tries" in line for line in sweep.describe(meta))


def test_workers_sharing_mapped_panels_match_one_process(tmp_path):
    build_lake(tmp_path / "lake")
    grid = {"top_n": ["5", "10"], "keep_rank": ["1x", "2x"], "min_mcap": ["300"]}
    one = sweep.run(tmp_path / "lake", tmp_path, "stock-factors", grid, workers=1)
    two = sweep.run(tmp_path / "lake", tmp_path, "stock-factors", grid, workers=2)
    meta, table = sweep.load(tmp_path, two)
    # Given as multiples of top_n, keep_rank is reported that way too.
    assert set(table["keep_rank"]) == {"1x", "2x"}
    assert {r["value"] for r in meta["summary"]["effects"]["keep_rank"]} == {"1x", "2x"}
    assert sweep.format_p(0.0004) == "<0.001" and sweep.format_p(0.0312) == "0.031"
    assert not (tmp_path / "sweeps" / two / "shared").exists()  # cleaned up afterwards
    a = pd.read_parquet(tmp_path / "sweeps" / one / "returns.parquet")
    b = pd.read_parquet(tmp_path / "sweeps" / two / "returns.parquet")
    pd.testing.assert_frame_equal(a, b)
    assert sweep.load(tmp_path, two)[0]["workers"] == 2


def test_mapped_panels_are_the_same_panels(tmp_path):
    data = build_lake(tmp_path / "lake")
    data.export_shared(tmp_path / "shared", [list(data.calendar[300:302])])
    mapped = Dataset(tmp_path / "lake", memoize=True, shared=tmp_path / "shared")
    pd.testing.assert_frame_equal(mapped.stock_prices(), data.stock_prices())
    pd.testing.assert_frame_equal(mapped.stock_returns(), data.stock_returns())
    pd.testing.assert_frame_equal(mapped.stock_prices_filled(), data.stock_prices_filled())
    pd.testing.assert_frame_equal(mapped.stock_snapshot(list(data.calendar[300:302])),
                                  data.stock_snapshot(list(data.calendar[300:302])))
    assert not mapped.stock_prices().to_numpy().flags.writeable  # mapped, not loaded


def test_the_command_line_runs_lists_and_shows_sweeps(tmp_path, monkeypatch, capsys):
    from crispyguide import cli

    build_lake(tmp_path / "lake")
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    assert cli.main(["sweep", "run", "etf-rotation", "--grid", "top_n", "1", "2",
                     "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert "2 variants" in out and "saved as sweep" in out
    sweep_id = out.strip().rsplit(" ", 1)[-1]
    assert cli.main(["sweep", "list"]) == 0 and sweep_id in capsys.readouterr().out
    assert cli.main(["sweep", "show", sweep_id]) == 0
    assert "Top 15 by alpha t-statistic" in capsys.readouterr().out
    assert cli.main(["sweep", "run", "etf-rotation", "--grid", "nope", "1"]) == 2


def test_ask_reads_sweeps_and_backtests_say_how_sure_they_are(tmp_path):
    from crispyguide.ask.tools import Toolbox

    data = build_lake(tmp_path / "lake")
    box = Toolbox(data, tmp_path)
    assert "No sweeps saved yet" in box.run("sweeps", {}).text
    sweep_id = sweep.run(tmp_path / "lake", tmp_path, "etf-rotation",
                         {"top_n": ["1", "2", "3"]}, workers=1)
    assert sweep_id in box.run("sweeps", {}).text
    shown = box.run("sweeps", {"id": sweep_id})
    assert not shown.is_error and "as the best of 3 tries" in shown.text
    assert box.run("sweeps", {"id": "nope"}).is_error

    tested = box.run("backtest", {"strategy": "etf-rotation"})
    assert "How sure the result is" in tested.text and "t-statistic" in tested.text


def test_the_backtest_tab_shows_confidence_and_sweeps(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from test_web import APP, by_label, chart_specs

    build_lake(tmp_path / "lake")
    sweep.run(tmp_path / "lake", tmp_path, "etf-rotation",
              {"top_n": ["1", "2", "3"], "cash_filter": ["true", "false"]}, workers=1)
    monkeypatch.setenv("CG_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHARADAR_YEARS", "5")
    monkeypatch.setenv("CG_WEB_PASSWORD", "")
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Default's rank" in labels and "Significant after all tries" in labels
    assert any("as the best of 6 tries" in m.value for m in at.markdown)
    marks = [[layer["mark"]["type"] for layer in spec.get("layer", [])]
             for spec in chart_specs(at)]
    assert ["bar", "rule", "text", "rule", "text"] in marks  # histogram, SPY and the default
    assert any(b.label.startswith("Run the standard sweep for Stock factors") for b in at.button)

    by_label(at.button, "Run backtest").click().run()
    assert not at.exception
    assert any("How sure is this?" in m.value for m in at.markdown)
    assert any("reshuffling the daily history" in c.value for c in at.caption)

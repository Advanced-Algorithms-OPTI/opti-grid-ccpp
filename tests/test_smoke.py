import csv
from pathlib import Path

import numpy as np

from src.algos import bastar
from src.api import SearchCounters
from src.runner.run import COLUMNS, run_config

ROOT = Path(__file__).resolve().parents[1]
PLANNERS = ["stc", "wavefront", "bastar", "boustrophedon", "greedy_nearest"]


def test_m1_five_planners_share_one_instance(tmp_path):
    path = run_config(ROOT / "configs/smoke.yaml", output=tmp_path / "smoke.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert tuple(reader.fieldnames) == COLUMNS
        rows = list(reader)
    assert [r["algo"] for r in rows] == PLANNERS
    assert len({(r["family"], r["resolution"], r["seed"], r["start"]) for r in rows}) == 1
    for row in rows:
        assert row["valid"] == "true" and row["timeout"] == "false" and not row["error"]
        assert row["start"] and row["start_in_free_coarse"] == "true"
        if row["algo"] != "boustrophedon":
            assert float(row["coverage"]) == 1
    assert rows[0]["length"] == "63" and rows[0]["overlap"] == "0"
    assert rows[2]["astar_calls"] == rows[2]["backtracks"] != ""
    assert rows[3]["nodes"] == rows[3]["astar_calls"] == ""


def test_bastar_reports_measured_zero_without_profiling():
    counters = SearchCounters()
    assert bastar.plan(np.ones((1, 1), dtype=bool), (0, 0), 0, counters=counters) == [(0, 0)]
    assert counters.backtracks == counters.astar_calls == 0

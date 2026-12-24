import csv
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from src.grid import random_obstacles, sample_start
from src.runner.run import COLUMNS, run_config

ROOT = Path(__file__).resolve().parents[1]


def test_stub_logs_one_row_per_seed(tmp_path: Path):
    first = tmp_path / "smoke.csv"
    second = tmp_path / "smoke-again.csv"
    config = _write_config(tmp_path, """
timeout_s: 30
seeds: [0, 1]
algos: [stub]
maps:
  - {family: random, kind: random, height: 8, width: 8, density: 0.0, resolution: 8, map_seed: 0}
""")
    run_config(config, output=first)
    run_config(config, output=second)
    rows = _rows(first)
    again = _rows(second)

    assert [row["seed"] for row in rows] == ["0", "1"]
    assert len(again) == 2
    grid = random_obstacles(8, 8, 0.0, 0)
    for row, repeat, seed in zip(rows, again, (0, 1)):
        start = sample_start(grid, seed)
        assert row["algo"] == "stub"
        assert row["family"] == "random"
        assert row["resolution"] == "8"
        assert row["start"] == f"{start[0]},{start[1]}"
        assert row["start"] == repeat["start"]
        assert row["start_in_free_coarse"] == "true"
        assert row["valid"] == "true"
        assert row["length"] == "1"
        assert row["turns90"] == "0"
        assert row["turns180"] == "0"
        assert row["overlap"] == "0"
        assert float(row["coverage"]) == pytest.approx(2 / 64)
        assert float(row["runtime_s"]) >= 0
        assert int(row["peak_memory_bytes"]) > 0
        assert row["nodes"] == ""
        assert row["backtracks"] == ""
        assert row["astar_calls"] == ""
        assert row["timeout"] == "false"
        assert row["error"] == ""
        assert row["python"] == platform.python_version()
        assert row["platform"] == platform.platform()
        assert "numpy==" in row["libraries"]
        assert "PyYAML==" in row["libraries"]
        assert row["coverage"] == repeat["coverage"]


def test_run_order_is_algo_then_map_then_seed_and_counters_stay_blank_until_set(tmp_path: Path):
    map_path = tmp_path / "room.map"
    map_path.write_text(
        "type octile\nheight 4\nwidth 4\nmap\n....\n....\n....\n....\n",
        encoding="utf-8",
    )
    config = _write_config(
        tmp_path,
        f"""
timeout_s: 30
seeds: [1, 2]
algos:
  - name: stub
  - name: counted
    entry: src.runner.stub:plan_counted
maps:
  - family: random
    kind: random
    height: 4
    width: 4
    density: 0.0
    resolution: 4
    map_seed: 0
  - family: room
    kind: file
    path: {map_path}
    resolution: 2
""",
    )
    rows = _rows(run_config(config, output=tmp_path / "order.csv"))
    assert [(row["algo"], row["family"], row["seed"]) for row in rows] == [
        ("stub", "random", "1"),
        ("stub", "random", "2"),
        ("stub", "room", "1"),
        ("stub", "room", "2"),
        ("counted", "random", "1"),
        ("counted", "random", "2"),
        ("counted", "room", "1"),
        ("counted", "room", "2"),
    ]
    for row in rows[:4]:
        assert row["nodes"] == ""
        assert row["backtracks"] == ""
        assert row["astar_calls"] == ""
    for row in rows[4:]:
        assert row["nodes"] == "4"
        assert row["backtracks"] == "1"
        assert row["astar_calls"] == "2"
    assert float(rows[0]["coverage"]) == pytest.approx(2 / 16)
    assert float(rows[2]["coverage"]) == pytest.approx(2 / 4)
    for left, right in zip(rows[:4], rows[4:]):
        assert left["start"] == right["start"]
        assert left["start_in_free_coarse"] == right["start_in_free_coarse"] == "true"


def test_timeout_writes_an_error_row_and_the_batch_continues(tmp_path: Path):
    config = _write_config(
        tmp_path,
        """
timeout_s: 0.5
seeds: [0]
algos:
  - name: block
    entry: src.runner.stub:plan_block
  - name: stub
maps:
  - family: random
    kind: random
    height: 4
    width: 4
    density: 0.0
    resolution: 4
    map_seed: 0
""",
    )
    rows = _rows(run_config(config, output=tmp_path / "timeout.csv"))
    assert len(rows) == 2
    blocked, kept = rows
    assert blocked["algo"] == "block"
    assert blocked["timeout"] == "true"
    assert blocked["error"] == "timeout"
    assert blocked["valid"] == ""
    assert blocked["coverage"] == ""
    assert blocked["length"] == ""
    assert blocked["runtime_s"] == ""
    assert blocked["nodes"] == ""
    assert blocked["peak_memory_bytes"] == ""
    assert blocked["start"] != ""
    assert kept["algo"] == "stub"
    assert kept["timeout"] == "false"
    assert kept["valid"] == "true"
    assert kept["error"] == ""


def test_planner_exception_writes_an_error_row_and_the_batch_continues(tmp_path: Path):
    config = _write_config(
        tmp_path,
        """
timeout_s: 30
seeds: [0]
algos:
  - name: boom
    entry: src.runner.stub:plan_fail
  - name: stub
maps:
  - family: random
    kind: random
    height: 4
    width: 4
    density: 0.0
    resolution: 4
    map_seed: 0
""",
    )
    rows = _rows(run_config(config, output=tmp_path / "fail.csv"))
    assert rows[0]["error"] == "RuntimeError: planner failed"
    assert rows[0]["timeout"] == "false"
    assert rows[0]["valid"] == ""
    assert rows[0]["coverage"] == ""
    assert rows[1]["valid"] == "true"
    assert rows[1]["timeout"] == "false"


def test_a_blocked_map_is_an_error_row_and_the_next_map_still_runs(tmp_path: Path):
    config = _write_config(
        tmp_path,
        """
timeout_s: 30
seeds: [0]
algos:
  - stub
maps:
  - family: blocked
    kind: random
    height: 3
    width: 3
    density: 1.0
    resolution: 3
  - family: open
    kind: random
    height: 4
    width: 4
    density: 0.0
    resolution: 4
    map_seed: 0
""",
    )
    rows = _rows(run_config(config, output=tmp_path / "blocked.csv"))
    assert rows[0]["family"] == "blocked"
    assert rows[0]["error"] == "ValueError: grid has no free cell"
    assert rows[0]["start"] == ""
    assert rows[0]["valid"] == ""
    assert rows[0]["timeout"] == "false"
    assert rows[1]["family"] == "open"
    assert rows[1]["valid"] == "true"


def test_a_bad_config_is_rejected_before_writing_the_csv(tmp_path: Path):
    config = _write_config(
        tmp_path,
        """
timeout_s: 30
seeds: [0]
algos:
  - name: missing
    entry: src.runner.stub:missing
maps:
  - family: random
    kind: random
    height: 4
    width: 4
    density: 0.0
    resolution: 4
""",
    )
    output = tmp_path / "nope.csv"
    with pytest.raises(ValueError, match="does not exist"):
        run_config(config, output=output)
    assert not output.exists()


def test_cli_runs_the_smoke_config(tmp_path: Path):
    output = tmp_path / "cli.csv"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.runner",
            "--config",
            "configs/smoke.yaml",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert Path(completed.stdout.strip()) == output
    rows = _rows(output)
    assert [row["seed"] for row in rows] == ["0"] * 5
    assert {row["valid"] for row in rows} == {"true"}


def test_cli_rejects_a_missing_config():
    completed = subprocess.run(
        [sys.executable, "-m", "src.runner", "--config", "configs/missing.yaml"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "config not found" in completed.stderr


def _write_config(directory: Path, text: str) -> Path:
    path = directory / "job.yaml"
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == COLUMNS
        return list(reader)


def _mutate_grid(grid, start, seed):
    grid[:] = False
    grid[start] = True
    return [start]


def test_runner_scores_original_grid():
    import numpy as np
    from src.runner.run import _execute

    outcome = _execute(f"{__name__}:_mutate_grid", np.ones((1, 2), dtype=bool), (0, 0), 0, 5)
    assert outcome["metrics"]["coverage"] == 0.5

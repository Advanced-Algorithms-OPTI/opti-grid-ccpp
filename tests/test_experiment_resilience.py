import csv
import json
import sys

import numpy as np

import experiments.e4c_bastar as e4c_bastar
import experiments.e4c_turn_astar as e4c_turn_astar
from src.algos.bastar import plan_with_stats as real_plan_with_stats


def _write_room_config(path):
    path.write_text(
        json.dumps(
            {
                "seed": 0,
                "instances": [
                    {
                        "id": "tiny_room",
                        "kind": "room",
                        "height": 1,
                        "width": 2,
                        "start": [0, 0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _read_rows(path):
    with path.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def test_e4c_batch_keeps_going_and_records_one_planner_exception(tmp_path, monkeypatch):
    config_path = tmp_path / "instances.json"
    output_path = tmp_path / "e4c.csv"
    _write_room_config(config_path)
    calls = 0

    def fail_once(grid, start, seed, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("synthetic failure")
        return real_plan_with_stats(grid, start, seed, **kwargs)

    monkeypatch.setattr(e4c_bastar, "plan_with_stats", fail_once)
    monkeypatch.setattr(
        sys,
        "argv",
        ["e4c_bastar.py", "--config", str(config_path), "--output", str(output_path)],
    )
    e4c_bastar.main()

    rows = _read_rows(output_path)
    assert len(rows) == 4
    assert rows[0]["error"].startswith("RuntimeError: synthetic failure")
    assert all(row["error"] == "" for row in rows[1:])
    assert len(_read_rows(tmp_path / "e4c_bastar_paired.csv")) == 6


def test_e4c_batch_uses_fresh_map_and_scores_against_original(tmp_path, monkeypatch):
    config_path = tmp_path / "instances.json"
    output_path = tmp_path / "e4c.csv"
    _write_room_config(config_path)
    seen_free_cells = []

    def mutating_planner(grid, start, seed, **kwargs):
        seen_free_cells.append(int(grid.sum()))
        grid[0, 1] = False
        return real_plan_with_stats(grid, start, seed, **kwargs)

    monkeypatch.setattr(e4c_bastar, "plan_with_stats", mutating_planner)
    monkeypatch.setattr(
        sys,
        "argv",
        ["e4c_bastar.py", "--config", str(config_path), "--output", str(output_path)],
    )
    e4c_bastar.main()

    rows = _read_rows(output_path)
    assert seen_free_cells == [2, 2, 2, 2]
    assert all(row["free_cells"] == "2" for row in rows)
    assert all(float(row["coverage"]) == 0.5 for row in rows)
    assert all(row["error"] == "coverage_incomplete" for row in rows)


def test_turn_penalty_batch_keeps_going_after_planner_exception(tmp_path, monkeypatch):
    config_path = tmp_path / "instances.json"
    output_path = tmp_path / "turns.csv"
    _write_room_config(config_path)
    calls = 0

    def fail_once(grid, start, seed, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("synthetic failure")
        return real_plan_with_stats(grid, start, seed, **kwargs)

    monkeypatch.setattr(e4c_turn_astar, "plan_with_stats", fail_once)
    monkeypatch.setattr(
        sys,
        "argv",
        ["e4c_turn_astar.py", "--config", str(config_path), "--output", str(output_path)],
    )
    e4c_turn_astar.main()

    rows = _read_rows(output_path)
    assert len(rows) == 5
    assert rows[0]["error"].startswith("RuntimeError: synthetic failure")
    assert all(row["error"] == "" for row in rows[1:])


def test_turn_penalty_batch_uses_fresh_map_and_scores_against_original(tmp_path, monkeypatch):
    config_path = tmp_path / "instances.json"
    output_path = tmp_path / "turns.csv"
    _write_room_config(config_path)
    seen_free_cells = []

    def mutating_planner(grid, start, seed, **kwargs):
        seen_free_cells.append(int(grid.sum()))
        grid[0, 1] = False
        return real_plan_with_stats(grid, start, seed, **kwargs)

    monkeypatch.setattr(e4c_turn_astar, "plan_with_stats", mutating_planner)
    monkeypatch.setattr(
        sys,
        "argv",
        ["e4c_turn_astar.py", "--config", str(config_path), "--output", str(output_path)],
    )
    e4c_turn_astar.main()

    rows = _read_rows(output_path)
    assert seen_free_cells == [2, 2, 2, 2, 2]
    assert len(rows) == 5
    assert all(float(row["coverage"]) == 0.5 for row in rows)
    assert all(row["error"] == "coverage_incomplete" for row in rows)

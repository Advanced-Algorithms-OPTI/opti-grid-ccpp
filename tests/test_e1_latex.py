import csv

import pytest

from experiments import benchmarks
from scripts.e1_latex import write_report
from scripts.e1_tables import PLANNERS


@pytest.fixture
def runs():
    bench = benchmarks.load()
    return [
        dict(family=m["family"], resolution=m["resolution"], seed=seed, algo=algo,
             start="0,0", valid=True, timeout=False, error="", coverage=1, overlap=0,
             length=500, turns90=(index + 1) * (seed - 2000), turns180=1, runtime_s=0.0125)
        for m in bench.runner_maps() for seed in bench.seeds["report"]
        for index, algo in enumerate(PLANNERS)
    ]


def render(rows, tmp_path):
    source = tmp_path / "e1.csv"
    with source.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_report(source, tmp_path)


def test_e1_latex_preserves_pair_direction_and_grouping_when_reordered(runs, tmp_path):
    render(runs[::-1], tmp_path)
    folder = tmp_path / "generated"
    tables = "".join((folder / f"e1_{part}.tex").read_text() for part in ("first", "second"))
    assert tables.count(" & STC & ") == 14
    assert tables.count(" & Greedy nearest & ") == 14
    assert "maze-64 & STC & 100 (0) & 500 (0) & 16,5 (14,5) & 0 (0) & 12,5 (0)" in tables
    pairs = (folder / "e1_pairs.tex").read_text()
    # Wavefront minus BA* gives -1 through -30. Holm includes all ten pairs.
    assert pairs.count(r"$-15{,}5$ & $1{,}86\times 10^{-8}$ & $-1$") == 4
    assert (folder / "e1_turns.png").stat().st_size > 0


def test_e1_latex_rejects_duplicate_replacing_missing_run(runs, tmp_path):
    runs[-1] = runs[-2]
    with pytest.raises(ValueError, match="one run"):
        render(runs, tmp_path)
    assert not (tmp_path / "generated").exists()


def test_e1_latex_rejects_incomplete_metric(runs, tmp_path):
    runs[0]["runtime_s"] = ""
    with pytest.raises(ValueError, match="30 valid"):
        render(runs, tmp_path)
    assert not (tmp_path / "generated").exists()

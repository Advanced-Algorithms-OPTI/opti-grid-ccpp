"""E2 scaling benchmark: runtime and explored work vs grid size N = side^2.

Measures median runtime and median nodes/cells traversed across 5 seeds for
square grids of side 32, 64, 128, and 256 (N from 32^2 to 256^2), fits
log-log slopes to compare quantitatively against O(N), records machine
configuration in the output CSVs, and saves one reproducible log-log plot per
algorithm under ``results/``.

Run from the repository root::

    python experiments/e2_scaling.py

Regenerate summary CSV, slope-fit CSV, and plots purely from an existing raw
runner CSV without re-running planners::

    python experiments/e2_scaling.py --from-csv results/e2_scaling_runs.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runner.run import load_entry, run_config

DEFAULT_SIDES: tuple[int, ...] = (32, 64, 128, 256)
DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
DEFAULT_DENSITY: float = 0.0
DEFAULT_TIMEOUT_S: float = 120.0
DEFAULT_FAMILY: str = "e2_open"
_DENSITY_FAMILY_PREFIX: str = "e2_random_density_"

# Planners available in M1 (checked dynamically so future planners can be added).
CANDIDATE_ALGOS: tuple[tuple[str, str], ...] = (
    ("stc", "src.algos.stc:plan"),
    ("bastar", "src.algos.bastar:plan"),
    ("wavefront", "src.algos.wavefront:plan"),
)


@dataclass(frozen=True)
class MachineInfo:
    """Host and runtime environment metadata written into output CSVs."""

    platform: str
    processor: str
    cpu_count: int | None
    python: str
    libraries: str


@dataclass(frozen=True)
class LogLogFit:
    """Ordinary least-squares fit of log10(y) = slope * log10(N) + intercept."""

    n_points: int
    slope: float
    intercept: float
    r_squared: float
    slope_se: float | None
    slope_minus_1: float


@dataclass(frozen=True)
class ScalingPoint:
    """Aggregated medians, quartiles, and IQRs for one ``(algo, side)`` point."""

    family: str
    algo: str
    side: int
    n_cells: int
    n_total: int
    n_valid: int
    n_invalid: int
    n_error: int
    n_timeout: int
    median_runtime_s: float | None
    q25_runtime_s: float | None
    q75_runtime_s: float | None
    iqr_runtime_s: float | None
    median_nodes: float | None
    q25_nodes: float | None
    q75_nodes: float | None
    iqr_nodes: float | None
    median_cells_traversed: float | None
    q25_cells_traversed: float | None
    q75_cells_traversed: float | None
    iqr_cells_traversed: float | None


@dataclass(frozen=True)
class ScalingFitRow:
    """Log-log slope fit summary for one ``(algo, metric)`` series."""

    family: str
    algo: str
    metric: str
    n_points: int
    n_min: int
    n_max: int
    slope: float
    intercept: float
    r_squared: float
    slope_se: float | None
    slope_minus_1: float
    vs_linear: str


def e2_family_name(density: float) -> str:
    """Return the E2 CSV family name encoding obstacle density."""
    value = float(density)
    if value == 0.0:
        return DEFAULT_FAMILY
    return f"{_DENSITY_FAMILY_PREFIX}{value}"


def is_e2_family(family: str) -> bool:
    """Return True if ``family`` follows the E2 naming convention."""
    return family == DEFAULT_FAMILY or family.startswith(_DENSITY_FAMILY_PREFIX)


def available_default_algos() -> list[tuple[str, str]]:
    """Return all candidate M1 planners that can currently be imported."""
    found: list[tuple[str, str]] = []
    for name, entry in CANDIDATE_ALGOS:
        try:
            load_entry(entry)
        except (ImportError, ValueError):
            continue
        found.append((name, entry))
    return found


def collect_machine_info(rows: Sequence[Mapping[str, Any]] | None = None) -> MachineInfo:
    """Collect machine configuration.

    When ``rows`` is provided (e.g. ``--from-csv``), metadata is read strictly
    from the recorded CSV rows so regenerating reports on another machine never
    attributes the host CPU to the benchmark machine. Legacy CSVs lacking
    ``processor`` or ``cpu_count`` resolve to ``"unknown"`` and ``None``.
    """
    if rows:
        recorded_platform = ""
        recorded_python = ""
        recorded_libs = ""
        for row in rows:
            if not recorded_platform and row.get("platform"):
                recorded_platform = str(row["platform"]).strip()
            if not recorded_python and row.get("python"):
                recorded_python = str(row["python"]).strip()
            if not recorded_libs and row.get("libraries"):
                recorded_libs = str(row["libraries"]).strip()
            if recorded_platform and recorded_python and recorded_libs:
                break

        cpu = {
            (
                str(r.get("processor") or "unknown").strip() or "unknown",
                str(r.get("cpu_count") or "").strip(),
            )
            for r in rows
        }
        if len(cpu) != 1:
            raise ValueError("Inconsistent CPU metadata in E2 CSV")
        proc, count = cpu.pop()
        return MachineInfo(
            platform=recorded_platform or "unknown",
            processor=proc or "unknown",
            cpu_count=int(count) if count else None,
            python=recorded_python or "unknown",
            libraries=recorded_libs,
        )

    proc = platform.processor().strip() or platform.machine().strip() or "unknown"
    return MachineInfo(
        platform=platform.platform(),
        processor=proc,
        cpu_count=os.cpu_count(),
        python=platform.python_version(),
        libraries="",
    )


def fit_log_log(ns: Sequence[float], values: Sequence[float]) -> LogLogFit:
    """Fit ``log10(y) = slope * log10(N) + intercept`` via OLS."""
    arr_n = np.asarray(ns, dtype=float)
    arr_y = np.asarray(values, dtype=float)
    if arr_n.ndim != 1 or arr_n.shape != arr_y.shape:
        raise ValueError("ns and values must be 1-D sequences of equal length")
    if arr_n.size < 2:
        raise ValueError("at least 2 points are required for a log-log fit")
    if not (np.all(np.isfinite(arr_n)) and np.all(np.isfinite(arr_y))):
        raise ValueError("ns and values must be finite")
    if np.any(arr_n <= 0.0) or np.any(arr_y <= 0.0):
        raise ValueError("ns and values must be strictly positive for log-log fit")
    if np.unique(arr_n).size < 2:
        raise ValueError("at least 2 distinct N values are required for a log-log fit")

    log_n = np.log10(arr_n)
    log_y = np.log10(arr_y)
    reg = linregress(log_n, log_y)
    slope = float(reg.slope)
    intercept = float(reg.intercept)
    r_squared = float(reg.rvalue ** 2)
    slope_se = None if arr_n.size < 3 or not math.isfinite(float(reg.stderr)) else float(reg.stderr)
    return LogLogFit(
        n_points=int(arr_n.size),
        slope=slope,
        intercept=intercept,
        r_squared=r_squared,
        slope_se=slope_se,
        slope_minus_1=slope - 1.0,
    )


def load_raw_csv(path: Path | str) -> list[dict[str, str]]:
    """Read a runner CSV file into a list of row dicts."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise ValueError(f"raw CSV not found: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"raw CSV has no header: {csv_path}")
        return [dict(row) for row in reader]


def summarize_scaling(rows: Sequence[Mapping[str, Any]]) -> list[ScalingPoint]:
    """Compute per-``(algo, side)`` medians, quartiles, and IQRs on valid E2 runs."""
    if not rows:
        return []
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    algo_order: list[str] = []
    seen_algos: set[str] = set()
    families: set[str] = set()

    for row in rows:
        family = str(row.get("family", "")).strip()
        if not is_e2_family(family):
            raise ValueError(
                f"Expected an E2 CSV with resolution equal to grid side, got family={family!r}"
            )
        families.add(family)

        algo = str(row.get("algo", "")).strip()
        if not algo:
            raise ValueError("missing algo value in row")
        if algo not in seen_algos:
            seen_algos.add(algo)
            algo_order.append(algo)
        side = int(str(row["resolution"]).strip())
        if side <= 0:
            raise ValueError(f"resolution must be positive, got {side}")
        grouped[(algo, side)].append(row)

    if len(families) > 1:
        raise ValueError(
            f"Mixed E2 map configurations in one CSV: {', '.join(sorted(families))}"
        )
    common_family = next(iter(families))

    points: list[ScalingPoint] = []
    for algo in algo_order:
        sides = sorted(side for a, side in grouped if a == algo)
        for side in sides:
            bucket = grouped[(algo, side)]
            n_total = len(bucket)
            n_valid = 0
            n_invalid = 0
            n_error = 0
            n_timeout = 0
            runtimes: list[float] = []
            nodes_vals: list[float] = []
            traversed_vals: list[float] = []

            for row in bucket:
                status = _classify_row(row)
                if status == "timeout":
                    n_timeout += 1
                    continue
                if status == "error":
                    n_error += 1
                    continue
                if status == "invalid":
                    n_invalid += 1
                    continue
                n_valid += 1
                rt = _optional_float(row.get("runtime_s"))
                if rt is not None:
                    runtimes.append(rt)
                nd = _optional_float(row.get("nodes"))
                if nd is not None:
                    nodes_vals.append(nd)
                length = _optional_float(row.get("length"))
                if length is not None:
                    traversed_vals.append(length + 1.0)

            med_rt, q25_rt, q75_rt, iqr_rt = _quartiles(runtimes)
            med_nd, q25_nd, q75_nd, iqr_nd = _quartiles(nodes_vals)
            med_tr, q25_tr, q75_tr, iqr_tr = _quartiles(traversed_vals)

            points.append(
                ScalingPoint(
                    family=common_family,
                    algo=algo,
                    side=side,
                    n_cells=side * side,
                    n_total=n_total,
                    n_valid=n_valid,
                    n_invalid=n_invalid,
                    n_error=n_error,
                    n_timeout=n_timeout,
                    median_runtime_s=med_rt,
                    q25_runtime_s=q25_rt,
                    q75_runtime_s=q75_rt,
                    iqr_runtime_s=iqr_rt,
                    median_nodes=med_nd,
                    q25_nodes=q25_nd,
                    q75_nodes=q75_nd,
                    iqr_nodes=iqr_nd,
                    median_cells_traversed=med_tr,
                    q25_cells_traversed=q25_tr,
                    q75_cells_traversed=q75_tr,
                    iqr_cells_traversed=iqr_tr,
                )
            )
    return points


def select_work_metric(points: Sequence[ScalingPoint]) -> str:
    """Return ``'nodes'`` if measured on at least 2 positive points, else ``'cells_traversed'``."""
    positive_nodes = sum(
        1 for p in points if p.median_nodes is not None and p.median_nodes > 0.0
    )
    return "nodes" if positive_nodes >= 2 else "cells_traversed"


def fit_scaling(points: Sequence[ScalingPoint]) -> list[ScalingFitRow]:
    """Fit log-log slopes for runtime and work metric per algorithm."""
    by_algo: dict[str, list[ScalingPoint]] = defaultdict(list)
    for point in points:
        by_algo[point.algo].append(point)

    fits: list[ScalingFitRow] = []
    for algo, algo_points in by_algo.items():
        ordered = sorted(algo_points, key=lambda p: p.n_cells)
        family = ordered[0].family
        work_metric = select_work_metric(ordered)

        rt_pairs = [
            (p.n_cells, p.median_runtime_s)
            for p in ordered
            if p.median_runtime_s is not None and p.median_runtime_s > 0.0
        ]
        if len(rt_pairs) >= 2:
            fits.append(_make_fit_row(family, algo, "runtime_s", rt_pairs))

        work_pairs: list[tuple[int, float]] = []
        for p in ordered:
            val = p.median_nodes if work_metric == "nodes" else p.median_cells_traversed
            if val is not None and val > 0.0:
                work_pairs.append((p.n_cells, val))
        if len(work_pairs) >= 2:
            fits.append(_make_fit_row(family, algo, work_metric, work_pairs))

    return fits


def write_summary_csv(
    points: Sequence[ScalingPoint],
    machine: MachineInfo,
    path: Path | str,
) -> Path:
    """Write per-``(algo, side)`` scaling summary with machine metadata."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "family",
        "algo",
        "side",
        "N",
        "n_total",
        "n_valid",
        "n_invalid",
        "n_error",
        "n_timeout",
        "median_runtime_s",
        "iqr_runtime_s",
        "median_nodes",
        "iqr_nodes",
        "median_cells_traversed",
        "iqr_cells_traversed",
        "platform",
        "processor",
        "cpu_count",
        "python",
        "libraries",
    ]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for p in points:
            writer.writerow(
                {
                    "family": p.family,
                    "algo": p.algo,
                    "side": str(p.side),
                    "N": str(p.n_cells),
                    "n_total": str(p.n_total),
                    "n_valid": str(p.n_valid),
                    "n_invalid": str(p.n_invalid),
                    "n_error": str(p.n_error),
                    "n_timeout": str(p.n_timeout),
                    "median_runtime_s": _fmt_opt(p.median_runtime_s),
                    "iqr_runtime_s": _fmt_opt(p.iqr_runtime_s),
                    "median_nodes": _fmt_opt(p.median_nodes),
                    "iqr_nodes": _fmt_opt(p.iqr_nodes),
                    "median_cells_traversed": _fmt_opt(p.median_cells_traversed),
                    "iqr_cells_traversed": _fmt_opt(p.iqr_cells_traversed),
                    "platform": machine.platform,
                    "processor": machine.processor,
                    "cpu_count": "" if machine.cpu_count is None else str(machine.cpu_count),
                    "python": machine.python,
                    "libraries": machine.libraries,
                }
            )
    return destination


def write_fits_csv(
    fits: Sequence[ScalingFitRow],
    machine: MachineInfo,
    path: Path | str,
) -> Path:
    """Write log-log slope fits and machine metadata to CSV."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "family",
        "algo",
        "metric",
        "n_points",
        "n_min",
        "n_max",
        "slope",
        "intercept",
        "r_squared",
        "slope_se",
        "slope_minus_1",
        "vs_linear",
        "platform",
        "processor",
        "cpu_count",
        "python",
        "libraries",
    ]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for f in fits:
            writer.writerow(
                {
                    "family": f.family,
                    "algo": f.algo,
                    "metric": f.metric,
                    "n_points": str(f.n_points),
                    "n_min": str(f.n_min),
                    "n_max": str(f.n_max),
                    "slope": format(f.slope, ".6f"),
                    "intercept": format(f.intercept, ".6f"),
                    "r_squared": format(f.r_squared, ".6f"),
                    "slope_se": "" if f.slope_se is None else format(f.slope_se, ".6f"),
                    "slope_minus_1": format(f.slope_minus_1, ".6f"),
                    "vs_linear": f.vs_linear,
                    "platform": machine.platform,
                    "processor": machine.processor,
                    "cpu_count": "" if machine.cpu_count is None else str(machine.cpu_count),
                    "python": machine.python,
                    "libraries": machine.libraries,
                }
            )
    return destination


def plot_algo_scaling(
    algo: str,
    points: Sequence[ScalingPoint],
    fits: Sequence[ScalingFitRow],
    out_path: Path | str,
    machine: MachineInfo,
) -> Path:
    """Render a two-panel log-log scaling figure (runtime and work vs N) for one algo."""
    destination = Path(out_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(points, key=lambda p: p.n_cells)
    work_metric = select_work_metric(ordered)
    fit_by_metric = {f.metric: f for f in fits if f.algo == algo}
    family = ordered[0].family if ordered else DEFAULT_FAMILY

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    try:
        rt_points = [p for p in ordered if p.median_runtime_s is not None and p.median_runtime_s > 0]
        _plot_panel(
            axes[0],
            ns=[p.n_cells for p in rt_points],
            ys=[p.median_runtime_s for p in rt_points],
            q25s=[p.q25_runtime_s for p in rt_points],
            q75s=[p.q75_runtime_s for p in rt_points],
            fit=fit_by_metric.get("runtime_s"),
            ylabel="Median runtime (s)",
            title=f"{algo}: Runtime vs N (log-log)",
            color="#1769aa",
        )

        if work_metric == "nodes":
            w_points = [p for p in ordered if p.median_nodes is not None and p.median_nodes > 0]
            w_ns = [p.n_cells for p in w_points]
            w_ys = [p.median_nodes for p in w_points]
            w_q25s = [p.q25_nodes for p in w_points]
            w_q75s = [p.q75_nodes for p in w_points]
            w_label = "Median coarse nodes explored"
            w_title = f"{algo}: Nodes explored vs N (log-log)"
        else:
            w_points = [
                p
                for p in ordered
                if p.median_cells_traversed is not None and p.median_cells_traversed > 0
            ]
            w_ns = [p.n_cells for p in w_points]
            w_ys = [p.median_cells_traversed for p in w_points]
            w_q25s = [p.q25_cells_traversed for p in w_points]
            w_q75s = [p.q75_cells_traversed for p in w_points]
            w_label = "Median cells traversed (length + 1)"
            w_title = f"{algo}: Cells traversed vs N (log-log)"

        _plot_panel(
            axes[1],
            ns=w_ns,
            ys=w_ys,
            q25s=w_q25s,
            q75s=w_q75s,
            fit=fit_by_metric.get(work_metric),
            ylabel=w_label,
            title=w_title,
            color="#2e7d32",
        )

        cpu_str = f"{machine.processor} ({machine.cpu_count} cores)" if machine.cpu_count else machine.processor
        fig.suptitle(f"E2 Scaling Analysis — {algo} ({family})", fontsize=12, fontweight="bold")
        fig.text(
            0.5,
            0.01,
            f"Machine: {machine.platform} | CPU: {cpu_str} | Python {machine.python}",
            ha="center",
            fontsize=8,
            color="#444444",
        )
        fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
        fig.savefig(destination, dpi=150)
    finally:
        plt.close(fig)

    return destination


def analyze_csv(
    raw_csv: Path | str,
    output_dir: Path | str,
    *,
    prefix: str = "e2_scaling_",
) -> dict[str, Path]:
    """Build summary CSV, slope-fit CSV, and per-algo log-log PNGs from ``raw_csv``."""
    rows = load_raw_csv(raw_csv)
    if not rows:
        raise ValueError(f"raw CSV has no data rows: {raw_csv}")

    machine = collect_machine_info(rows)
    points = summarize_scaling(rows)
    fits = fit_scaling(points)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {
        "raw_csv": Path(raw_csv),
        "summary_csv": write_summary_csv(points, machine, out_dir / f"{prefix}summary.csv"),
        "fits_csv": write_fits_csv(fits, machine, out_dir / f"{prefix}fits.csv"),
    }

    by_algo: dict[str, list[ScalingPoint]] = defaultdict(list)
    for point in points:
        by_algo[point.algo].append(point)
    for algo, algo_points in by_algo.items():
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in algo)
        fig_path = out_dir / f"{prefix}{safe_name}.png"
        written[f"plot_{algo}"] = plot_algo_scaling(algo, algo_points, fits, fig_path, machine)

    return written


def run_experiment(
    *,
    output_dir: Path | str = Path("results"),
    sides: Sequence[int] = DEFAULT_SIDES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    density: float = DEFAULT_DENSITY,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    algos: Sequence[tuple[str, str]] | None = None,
    prefix: str = "e2_scaling_",
) -> dict[str, Path]:
    """Run E2 scaling via ``src.runner.run_config``, then fit and plot results."""
    selected_algos = list(algos) if algos is not None else available_default_algos()
    if not selected_algos:
        raise ValueError("no runnable planners found for E2 scaling")
    names = [name.strip() for name, _ in selected_algos]
    if any(not name for name in names):
        raise ValueError("algo name must be non-empty")
    if len(names) != len(set(names)):
        raise ValueError("duplicate algo name; use distinct name=module:func aliases")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out_dir / f"{prefix}runs.csv"
    family_name = e2_family_name(density)

    config_payload = {
        "timeout_s": float(timeout_s),
        "output": str(raw_csv.resolve()),
        "seeds": [int(s) for s in seeds],
        "algos": [{"name": name, "entry": entry} for name, entry in selected_algos],
        "maps": [
            {
                "family": family_name,
                "kind": "random",
                "height": int(side),
                "width": int(side),
                "density": float(density),
                "resolution": int(side),
                "map_seed": 0,
            }
            for side in sides
        ],
    }

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        encoding="utf-8",
        delete=False,
    ) as tmp:
        yaml.safe_dump(config_payload, tmp, sort_keys=False)
        tmp_config_path = Path(tmp.name)

    try:
        machine = collect_machine_info()
        run_config(tmp_config_path, output=raw_csv.resolve())
        _stamp_cpu_metadata(raw_csv, machine, out_dir)
    finally:
        tmp_config_path.unlink(missing_ok=True)

    return analyze_csv(raw_csv, out_dir, prefix=prefix)


def _stamp_cpu_metadata(raw_csv: Path, machine: MachineInfo, out_dir: Path) -> None:
    """Attach measuring host CPU metadata to each row of ``raw_csv`` atomically."""
    rows = load_raw_csv(raw_csv)
    if not rows:
        return
    cpu_count_str = "" if machine.cpu_count is None else str(machine.cpu_count)
    for row in rows:
        row["processor"] = machine.processor
        row["cpu_count"] = cpu_count_str

    fieldnames = list(rows[0].keys())
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=out_dir,
            delete=False,
        ) as tmp_csv:
            tmp_path = Path(tmp_csv.name)
            writer = csv.DictWriter(tmp_csv, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp_path.replace(raw_csv)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _parse_algo_arg(raw: str) -> tuple[str, str]:
    if "=" in raw:
        name, entry = raw.split("=", 1)
        return name.strip(), entry.strip()
    lookup = dict(CANDIDATE_ALGOS)
    if raw in lookup:
        return raw, lookup[raw]
    if ":" in raw:
        known = {entry: name for name, entry in CANDIDATE_ALGOS}
        return known.get(raw, raw), raw
    raise ValueError(f"unknown algorithm {raw!r}; pass a known name or name=module:func")


def _compute_quartile_yerr(
    medians: np.ndarray,
    q25s: Sequence[float | None],
    q75s: Sequence[float | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute asymmetric ``(lower, upper)`` error bars for ``[Q1, Q3]`` on a log axis.

    When ``Q1 <= 0``, the lower bar is omitted (set to 0) instead of drawing a
    misleading positive substitute on the log scale.
    """
    lower = np.zeros(medians.size, dtype=float)
    upper = np.zeros(medians.size, dtype=float)
    for idx, med in enumerate(medians):
        q1 = q25s[idx] if idx < len(q25s) else None
        q3 = q75s[idx] if idx < len(q75s) else None
        if q1 is not None and q1 > 0.0:
            lower[idx] = max(0.0, float(med) - float(q1))
        if q3 is not None and q3 > 0.0:
            upper[idx] = max(0.0, float(q3) - float(med))
    return lower, upper


def _plot_panel(
    ax,
    *,
    ns: Sequence[int],
    ys: Sequence[float | None],
    q25s: Sequence[float | None],
    q75s: Sequence[float | None],
    fit: ScalingFitRow | None,
    ylabel: str,
    title: str,
    color: str,
) -> None:
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Grid size N = side² (cells)")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)

    clean_n = np.asarray(ns, dtype=float)
    clean_y = np.asarray([float(v) for v in ys if v is not None], dtype=float)
    if clean_n.size == 0 or clean_y.size == 0:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center", transform=ax.transAxes)
        return

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot(clean_n, clean_y, marker="o", linestyle="none", color=color, markersize=6, label="Median")

    lower, upper = _compute_quartile_yerr(clean_y, q25s, q75s)
    if np.any(lower > 0.0) or np.any(upper > 0.0):
        ax.errorbar(
            clean_n,
            clean_y,
            yerr=[lower, upper],
            fmt="none",
            ecolor=color,
            alpha=0.5,
            capsize=3,
        )

    n_line = np.geomspace(clean_n.min(), clean_n.max(), 64)
    if fit is not None:
        y_fit = (10.0 ** fit.intercept) * (n_line ** fit.slope)
        ax.plot(
            n_line,
            y_fit,
            color=color,
            linewidth=1.8,
            label=f"Fit: slope={fit.slope:.3f} (R²={fit.r_squared:.4f})",
        )

    # O(N) reference line anchored at the first point
    y_ref = clean_y[0] * (n_line / clean_n[0])
    ax.plot(n_line, y_ref, linestyle="--", color="#777777", linewidth=1.3, label="O(N) ref (slope=1.000)")
    ax.set_xlim(clean_n.min() / 1.5, clean_n.max() * 1.5)

    positive_bounds = [
        float(clean_y.min()),
        float(clean_y.max()),
        float(y_ref.min()),
        float(y_ref.max()),
    ]
    for q in (*q25s, *q75s):
        if q is not None and q > 0.0:
            positive_bounds.append(float(q))
    ax.set_ylim(min(positive_bounds) / 1.6, max(positive_bounds) * 1.6)
    ax.legend(fontsize=8, loc="upper left")


def _make_fit_row(
    family: str,
    algo: str,
    metric: str,
    pairs: Sequence[tuple[int, float]],
) -> ScalingFitRow:
    ns = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    fit = fit_log_log(ns, ys)
    vs_linear = _classify_vs_linear(fit)
    return ScalingFitRow(
        family=family,
        algo=algo,
        metric=metric,
        n_points=fit.n_points,
        n_min=min(ns),
        n_max=max(ns),
        slope=fit.slope,
        intercept=fit.intercept,
        r_squared=fit.r_squared,
        slope_se=fit.slope_se,
        slope_minus_1=fit.slope_minus_1,
        vs_linear=vs_linear,
    )


def _classify_vs_linear(fit: LogLogFit, tol: float = 0.1) -> str:
    threshold = max(tol, 2.0 * fit.slope_se) if fit.slope_se is not None else tol
    if abs(fit.slope_minus_1) <= threshold:
        return "near_O(N)"
    if fit.slope_minus_1 > threshold:
        return "superlinear_gt_O(N)"
    return "sublinear_lt_O(N)"


def _classify_row(row: Mapping[str, Any]) -> str:
    if str(row.get("timeout", "")).strip().lower() in ("true", "1", "yes"):
        return "timeout"
    if str(row.get("error", "")).strip() != "":
        return "error"
    if str(row.get("valid", "")).strip().lower() not in ("true", "1", "yes"):
        return "invalid"
    return "valid"


def _optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "":
        return None
    val = float(text)
    if not math.isfinite(val):
        return None
    return val


def _quartiles(
    values: Sequence[float],
) -> tuple[float | None, float | None, float | None, float | None]:
    if not values:
        return None, None, None, None
    arr = np.asarray(values, dtype=float)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(med), float(q25), float(q75), float(q75 - q25)


def _fmt_opt(value: float | None) -> str:
    if value is None:
        return ""
    return format(value, ".10g")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run E2 log-log scaling experiment or regenerate plots from CSV."
    )
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="Regenerate summary CSV, fit CSV, and log-log plots from an existing raw CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for output CSVs and PNG plots (default: results).",
    )
    parser.add_argument(
        "--sides",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIDES),
        help="Grid side lengths S with N = S^2 (default: 32 64 128 256).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Seeds repeated per grid size (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=DEFAULT_DENSITY,
        help="Obstacle density for random grid (default: 0.0).",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="Per-run timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        default=None,
        help="Algorithms to run (names like stc bastar, or name=module:func).",
    )
    parser.add_argument(
        "--prefix",
        default="e2_scaling_",
        help="Filename prefix for outputs (default: e2_scaling_).",
    )
    args = parser.parse_args(argv)

    try:
        if args.from_csv is not None:
            written = analyze_csv(args.from_csv, args.output_dir, prefix=args.prefix)
        else:
            parsed_algos = None if args.algos is None else [_parse_algo_arg(a) for a in args.algos]
            written = run_experiment(
                output_dir=args.output_dir,
                sides=args.sides,
                seeds=args.seeds,
                density=args.density,
                timeout_s=args.timeout_s,
                algos=parsed_algos,
                prefix=args.prefix,
            )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for key, path in written.items():
        print(f"{key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Statistical pipeline for runner CSV results.

Computes per-configuration descriptive statistics (median, IQR, plus separate
counts of invalid, error, and timeout runs) and paired Wilcoxon signed-rank
tests across algorithms on identical ``(map/family, resolution, seed)``
instances, with Holm-Bonferroni multiple-comparison adjustment and
matched-pairs rank-biserial effect size.

Holm-Bonferroni family definition
---------------------------------
Multiple-comparison adjustment is applied per statistical question ("family")
controlled by ``holm_scope`` in :func:`compare_pairs`:

- ``"per_config_metric"`` (default): all pairwise algorithm comparisons
  ``(algo_a, algo_b)`` within the same ``(config, metric)`` cell. Each family
  answers: *"On configuration C and metric M, which pairs of algorithms
  differ?"* (e.g. for 3 algorithms STC, Wavefront, BA*, each family has
  ``m = 3`` hypotheses).
- ``"per_metric"``: all ``(config, algo_a, algo_b)`` comparisons sharing the
  same ``metric`` across all configurations in the table.
- ``"all"``: all pairwise comparisons across every configuration and metric.

Instance pairing key
--------------------
The default pairing key is ``(family, resolution, seed)`` (or
``(map, resolution, seed)``). Because runner CSVs do not include a grid-size
column, configs that contain multiple grid sizes sharing the same ``family``
and ``resolution`` must encode the size in ``family`` (e.g. ``maze_64``,
``maze_128``); otherwise :func:`compare_pairs` rejects the duplicate key
with ``ValueError`` rather than silently mis-pairing instances.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon

DEFAULT_METRICS: tuple[str, ...] = (
    "coverage",
    "length",
    "turns90",
    "turns180",
    "overlap",
    "runtime_s",
    "nodes",
    "backtracks",
    "astar_calls",
    "peak_memory_bytes",
)

_METADATA_COLUMNS: frozenset[str] = frozenset(
    {
        "algo",
        "family",
        "map",
        "resolution",
        "seed",
        "start",
        "start_in_free_coarse",
        "valid",
        "timeout",
        "error",
        "python",
        "libraries",
        "platform",
    }
)

VALID_HOLM_SCOPES: frozenset[str] = frozenset({"per_config_metric", "per_metric", "all"})


@dataclass(frozen=True)
class SummaryRow:
    """Descriptive statistics for one ``(config, algo, metric)`` slice."""

    group: tuple[tuple[str, str], ...]
    algo: str
    metric: str
    n: int
    median: float | None
    q25: float | None
    q75: float | None
    iqr: float | None
    n_total: int
    n_valid: int
    n_invalid: int
    n_error: int
    n_timeout: int

    def group_dict(self) -> dict[str, str]:
        return dict(self.group)


@dataclass(frozen=True)
class PairwiseRow:
    """Paired Wilcoxon signed-rank comparison between two algorithms."""

    group: tuple[tuple[str, str], ...]
    metric: str
    algo_a: str
    algo_b: str
    n_instances: int
    n_paired: int
    n_excluded: int
    median_a: float | None
    median_b: float | None
    median_diff: float | None
    statistic: float | None
    p_value: float | None
    p_holm: float | None
    significant: bool | None
    rank_biserial: float | None
    holm_family: str
    holm_family_size: int

    def group_dict(self) -> dict[str, str]:
        return dict(self.group)


def load_results(path: Path | str) -> list[dict[str, str]]:
    """Load runner results from a UTF-8 CSV file."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise ValueError(f"results CSV not found: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"results CSV has no header: {csv_path}")
        rows = [dict(row) for row in reader]
    return rows


def resolve_schema(
    fieldnames: Sequence[str],
    *,
    algo_col: str = "algo",
    group_cols: Sequence[str] | None = None,
    instance_cols: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve ``(group_cols, instance_cols)`` from CSV header names.

    Runner CSVs use ``family`` for the map identifier; synthetic CSVs may use
    ``map`` instead. Both are supported automatically when ``group_cols`` or
    ``instance_cols`` are omitted.
    """
    fields = set(fieldnames)
    if algo_col not in fields:
        raise ValueError(f"missing required algorithm column: {algo_col!r}")

    map_col = "family" if "family" in fields else ("map" if "map" in fields else None)

    if group_cols is None:
        resolved_group: list[str] = []
        if map_col is not None:
            resolved_group.append(map_col)
        if "resolution" in fields:
            resolved_group.append("resolution")
        group_tuple = tuple(resolved_group)
    else:
        group_tuple = tuple(group_cols)
        missing_group = [col for col in group_tuple if col not in fields]
        if missing_group:
            raise ValueError(f"missing group column(s): {', '.join(missing_group)}")

    if instance_cols is None:
        if map_col is None:
            raise ValueError("missing map identifier column ('family' or 'map') for instance pairing")
        resolved_instance = (map_col, "resolution", "seed")
    else:
        resolved_instance = tuple(instance_cols)
        if not resolved_instance:
            raise ValueError("instance_cols must be non-empty")

    missing_inst = [col for col in resolved_instance if col not in fields]
    if missing_inst:
        raise ValueError(f"missing instance id column(s): {', '.join(missing_inst)}")

    return group_tuple, resolved_instance


def infer_metrics(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> tuple[str, ...]:
    """Select default metric columns present in the CSV.

    Uses the runner's standard metric columns when present; otherwise falls back
    to any non-metadata column containing numeric values.
    """
    fields = list(fieldnames)
    standard = tuple(col for col in DEFAULT_METRICS if col in fields)
    if standard:
        return standard
    inferred: list[str] = []
    for col in fields:
        if col in _METADATA_COLUMNS:
            continue
        has_number = False
        all_numeric_or_blank = True
        for row in rows:
            raw = row.get(col, "")
            if raw is None or str(raw).strip() == "":
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                all_numeric_or_blank = False
                break
            if not math.isfinite(val):
                all_numeric_or_blank = False
                break
            has_number = True
        if has_number and all_numeric_or_blank:
            inferred.append(col)
    if not inferred:
        raise ValueError("no numeric metric columns found in input CSV")
    return tuple(inferred)


def median_iqr(values: Sequence[float]) -> tuple[float | None, float | None, float | None, float | None]:
    """Return ``(median, q25, q75, iqr)`` for a sequence of finite numbers."""
    if not values:
        return None, None, None, None
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("median_iqr received non-finite values")
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(med), float(q25), float(q75), float(q75 - q25)


def rank_biserial_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute matched-pairs rank-biserial correlation for paired samples ``(a, b)``.

    Defined on paired differences ``d = a - b`` after dropping zero differences
    (consistent with ``wilcoxon(..., zero_method='wilcox')``):

    .. math::

        r_{\\text{rb}} = \\frac{W_+ - W_-}{W_+ + W_-}

    where ``W_+`` is the sum of ranks of ``|d_i|`` with ``d_i > 0`` and ``W_-``
    is the sum of ranks of ``|d_i|`` with ``d_i < 0``. Bounded in ``[-1, 1]``;
    positive values indicate ``a > b``, negative values indicate ``a < b``, and
    ``0.0`` is returned when all differences are zero.
    """
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError("a and b must be 1-D sequences of equal length")
    if arr_a.size == 0:
        raise ValueError("a and b must be non-empty")
    diffs = arr_a - arr_b
    nonzero = diffs[diffs != 0.0]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    w_plus = float(np.sum(ranks[nonzero > 0.0]))
    w_minus = float(np.sum(ranks[nonzero < 0.0]))
    total = w_plus + w_minus
    if total == 0.0:
        return 0.0
    return (w_plus - w_minus) / total


def holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Apply step-down Holm-Bonferroni adjustment to a family of p-values.

    ``None`` entries (untested hypotheses) are preserved as ``None`` and do not
    contribute to the family size ``m``. All non-``None`` p-values must lie in
    ``[0, 1]``.
    """
    indexed: list[tuple[int, float]] = []
    for idx, p in enumerate(p_values):
        if p is None:
            continue
        p_float = float(p)
        if not math.isfinite(p_float) or p_float < 0.0 or p_float > 1.0:
            raise ValueError(f"p-value out of [0, 1]: {p!r}")
        indexed.append((idx, p_float))

    adjusted: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return adjusted

    indexed.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        candidate = (m - rank) * p_val
        running_max = max(running_max, candidate)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def pair_by_instance(
    samples_a: Mapping[Hashable, float | None],
    samples_b: Mapping[Hashable, float | None],
) -> tuple[list[Hashable], list[float], list[float], int]:
    """Align two ``{instance_id: value}`` mappings strictly by instance ID.

    Raises ``ValueError`` if either mapping is empty or if the two mappings do
    not contain the exact same set of instance IDs. Instances where either
    sample has value ``None`` (e.g., due to invalid path, error, timeout, or
    unmeasured counter) are excluded from the returned numeric arrays and
    counted in ``n_excluded``.
    """
    keys_a = set(samples_a.keys())
    keys_b = set(samples_b.keys())
    if not keys_a or not keys_b:
        raise ValueError("cannot pair empty sample sets")
    if keys_a != keys_b:
        only_a = sorted((keys_a - keys_b), key=str)
        only_b = sorted((keys_b - keys_a), key=str)
        raise ValueError(
            "instance IDs do not match between samples "
            f"(only_in_a={only_a[:5]}, only_in_b={only_b[:5]})"
        )

    ordered_keys = sorted(keys_a, key=str)
    paired_ids: list[Hashable] = []
    vals_a: list[float] = []
    vals_b: list[float] = []
    n_excluded = 0
    for key in ordered_keys:
        va = samples_a[key]
        vb = samples_b[key]
        if va is None or vb is None:
            n_excluded += 1
            continue
        fa = float(va)
        fb = float(vb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            raise ValueError(f"non-finite value at instance {key!r}")
        paired_ids.append(key)
        vals_a.append(fa)
        vals_b.append(fb)

    return paired_ids, vals_a, vals_b, n_excluded


def wilcoxon_paired(
    samples_a: Mapping[Hashable, float | None],
    samples_b: Mapping[Hashable, float | None],
    *,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Run paired Wilcoxon signed-rank test and rank-biserial effect size.

    Refuses to run (raises ``ValueError``) if ``samples_a`` and ``samples_b``
    cannot be paired 1-to-1 by instance ID.
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"invalid alternative: {alternative!r}")

    paired_ids, vals_a, vals_b, n_excluded = pair_by_instance(samples_a, samples_b)
    n_instances = len(samples_a)
    n_paired = len(paired_ids)

    if n_paired == 0:
        return {
            "n_instances": n_instances,
            "n_paired": 0,
            "n_excluded": n_excluded,
            "median_a": None,
            "median_b": None,
            "median_diff": None,
            "statistic": None,
            "p_value": None,
            "rank_biserial": None,
        }

    arr_a = np.asarray(vals_a, dtype=float)
    arr_b = np.asarray(vals_b, dtype=float)
    diffs = arr_a - arr_b
    med_a = float(np.median(arr_a))
    med_b = float(np.median(arr_b))
    med_diff = float(np.median(diffs))

    if np.all(diffs == 0.0):
        stat = 0.0
        p_val = 1.0
        r_rb = 0.0
    else:
        res = wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative=alternative)
        stat = float(res.statistic)
        p_val = float(res.pvalue)
        r_rb = rank_biserial_paired(arr_a, arr_b)

    return {
        "n_instances": n_instances,
        "n_paired": n_paired,
        "n_excluded": n_excluded,
        "median_a": med_a,
        "median_b": med_b,
        "median_diff": med_diff,
        "statistic": stat,
        "p_value": p_val,
        "rank_biserial": r_rb,
    }


def summarize_runs(
    rows: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] | None = None,
    algo_col: str = "algo",
    group_cols: Sequence[str] | None = None,
) -> list[SummaryRow]:
    """Compute median and IQR per ``(config, algo, metric)`` on valid runs.

    Rows with ``timeout=true``, non-empty ``error``, or ``valid=false`` are
    excluded from metric aggregation and reported separately via ``n_timeout``,
    ``n_error``, and ``n_invalid``.
    """
    if not rows:
        return []
    fieldnames = list(rows[0].keys())
    fields = set(fieldnames)
    if algo_col not in fields:
        raise ValueError(f"missing required algorithm column: {algo_col!r}")

    if group_cols is None:
        map_col = "family" if "family" in fields else ("map" if "map" in fields else None)
        resolved_group: list[str] = []
        if map_col is not None:
            resolved_group.append(map_col)
        if "resolution" in fields:
            resolved_group.append("resolution")
        group_tuple = tuple(resolved_group)
    else:
        group_tuple = tuple(group_cols)
        missing_group = [col for col in group_tuple if col not in fields]
        if missing_group:
            raise ValueError(f"missing group column(s): {', '.join(missing_group)}")

    metric_cols = tuple(metrics) if metrics is not None else infer_metrics(rows, fieldnames)
    missing_metrics = [col for col in metric_cols if col not in fields]
    if missing_metrics:
        raise ValueError(f"missing metric column(s): {', '.join(missing_metrics)}")

    buckets: dict[tuple[tuple[tuple[str, str], ...], str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        group_key = tuple((col, str(row.get(col, ""))) for col in group_tuple)
        algo = str(row.get(algo_col, "")).strip()
        if not algo:
            raise ValueError(f"empty {algo_col!r} value in row")
        buckets[(group_key, algo)].append(row)

    summary: list[SummaryRow] = []
    for (group_key, algo), group_rows in buckets.items():
        n_total = len(group_rows)
        n_valid = 0
        n_invalid = 0
        n_error = 0
        n_timeout = 0
        valid_rows: list[Mapping[str, Any]] = []
        for row in group_rows:
            status = _classify_row(row, fields)
            if status == "timeout":
                n_timeout += 1
            elif status == "error":
                n_error += 1
            elif status == "invalid":
                n_invalid += 1
            else:
                n_valid += 1
                valid_rows.append(row)

        for metric in metric_cols:
            vals: list[float] = []
            for row in valid_rows:
                parsed = _parse_optional_float(row.get(metric), metric)
                if parsed is not None:
                    vals.append(parsed)
            med, q25, q75, iqr = median_iqr(vals)
            summary.append(
                SummaryRow(
                    group=group_key,
                    algo=algo,
                    metric=metric,
                    n=len(vals),
                    median=med,
                    q25=q25,
                    q75=q75,
                    iqr=iqr,
                    n_total=n_total,
                    n_valid=n_valid,
                    n_invalid=n_invalid,
                    n_error=n_error,
                    n_timeout=n_timeout,
                )
            )

    return summary


def compare_pairs(
    rows: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] | None = None,
    algo_col: str = "algo",
    group_cols: Sequence[str] | None = None,
    instance_cols: Sequence[str] | None = None,
    pairs: Sequence[tuple[str, str]] | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
    holm_scope: str = "per_config_metric",
) -> list[PairwiseRow]:
    """Run paired Wilcoxon signed-rank tests with Holm correction and effect size.

    Parameters
    ----------
    rows:
        Parsed CSV rows (e.g. from :func:`load_results`).
    metrics:
        Metric columns to compare. Defaults to standard runner metrics present
        in the CSV.
    algo_col:
        Column identifying the algorithm (default ``"algo"``).
    group_cols:
        Configuration columns defining each table slice (default
        ``("family", "resolution")`` or ``("map", "resolution")``).
    instance_cols:
        Columns uniquely identifying a paired instance (default
        ``("family", "resolution", "seed")`` or ``("map", "resolution", "seed")``).
        Every compared pair of algorithms must share the exact same set of
        instance IDs within each configuration, with no duplicates; otherwise
        ``ValueError`` is raised. Note: runner CSVs do not record grid
        dimensions, so configs with multiple map sizes at the same
        ``resolution`` should include the size in ``family`` (e.g.
        ``maze_64``) to keep instance keys unique.
    pairs:
        Optional explicit sequence of ``(algo_a, algo_b)`` pairs. When omitted,
        all unordered pairs of algorithms present in the dataset are compared.
    alpha:
        Significance threshold applied to Holm-adjusted p-values (default 0.05).
    alternative:
        Wilcoxon alternative hypothesis (``"two-sided"``, ``"greater"``, or
        ``"less"``).
    holm_scope:
        Defines the Holm-Bonferroni hypothesis family:

        - ``"per_config_metric"`` (default): all algorithm pairs within the same
          ``(config, metric)``.
        - ``"per_metric"``: all ``(config, algo_a, algo_b)`` comparisons for a
          given ``metric``.
        - ``"all"``: every comparison in the returned table.
    """
    if holm_scope not in VALID_HOLM_SCOPES:
        raise ValueError(f"holm_scope must be one of {sorted(VALID_HOLM_SCOPES)}, got {holm_scope!r}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not rows:
        return []

    fieldnames = list(rows[0].keys())
    fields = set(fieldnames)
    group_tuple, instance_tuple = resolve_schema(
        fieldnames,
        algo_col=algo_col,
        group_cols=group_cols,
        instance_cols=instance_cols,
    )
    metric_cols = tuple(metrics) if metrics is not None else infer_metrics(rows, fieldnames)
    missing_metrics = [col for col in metric_cols if col not in fields]
    if missing_metrics:
        raise ValueError(f"missing metric column(s): {', '.join(missing_metrics)}")

    has_start = "start" in fields
    groups_order: list[tuple[tuple[str, str], ...]] = []
    seen_groups: set[tuple[tuple[str, str], ...]] = set()
    algos_order: list[str] = []
    seen_algos: set[str] = set()

    # indexed[group_key][algo][instance_id] = row
    indexed: dict[
        tuple[tuple[str, str], ...],
        dict[str, dict[tuple[str, ...], Mapping[str, Any]]],
    ] = defaultdict(lambda: defaultdict(dict))

    for row in rows:
        algo = str(row.get(algo_col, "")).strip()
        if not algo:
            raise ValueError(f"empty {algo_col!r} value in row")
        if algo not in seen_algos:
            seen_algos.add(algo)
            algos_order.append(algo)

        group_key = tuple((col, str(row.get(col, ""))) for col in group_tuple)
        if group_key not in seen_groups:
            seen_groups.add(group_key)
            groups_order.append(group_key)

        inst_parts: list[str] = []
        for col in instance_tuple:
            raw_val = row.get(col)
            if raw_val is None or str(raw_val).strip() == "":
                raise ValueError(f"missing instance id value in column {col!r} for algo {algo!r}")
            inst_parts.append(str(raw_val).strip())
        instance_id = tuple(inst_parts)

        algo_map = indexed[group_key][algo]
        if instance_id in algo_map:
            raise ValueError(
                f"duplicate instance id {instance_id!r} for algo {algo!r} in group {dict(group_key)!r}"
            )
        algo_map[instance_id] = row

    if pairs is None:
        algo_pairs = list(combinations(algos_order, 2))
    else:
        algo_pairs = [(a, b) for a, b in pairs]
        for a, b in algo_pairs:
            if a == b:
                raise ValueError(f"cannot compare algorithm {a!r} with itself")
            if a not in seen_algos or b not in seen_algos:
                raise ValueError(f"requested pair ({a!r}, {b!r}) contains unknown algorithm")

    if not algo_pairs:
        return []

    drafts: list[dict[str, Any]] = []
    for group_key in groups_order:
        group_algos = indexed[group_key]
        group_label = _format_group_label(group_key)
        for algo_a, algo_b in algo_pairs:
            rows_a = group_algos.get(algo_a, {})
            rows_b = group_algos.get(algo_b, {})
            keys_a = set(rows_a.keys())
            keys_b = set(rows_b.keys())
            if not keys_a or not keys_b or keys_a != keys_b:
                raise ValueError(
                    f"instance IDs cannot be paired for ({algo_a!r}, {algo_b!r}) "
                    f"in group {dict(group_key)!r}: "
                    f"count_a={len(keys_a)}, count_b={len(keys_b)}"
                )
            if has_start:
                for inst_id in keys_a:
                    start_a = str(rows_a[inst_id].get("start", "")).strip()
                    start_b = str(rows_b[inst_id].get("start", "")).strip()
                    if start_a and start_b and start_a != start_b:
                        raise ValueError(
                            f"mismatched start cell at instance {inst_id!r} for "
                            f"({algo_a!r}, {algo_b!r}): {start_a!r} != {start_b!r}"
                        )

            for metric in metric_cols:
                samples_a = {
                    inst_id: _valid_metric_value(row, metric, fields)
                    for inst_id, row in rows_a.items()
                }
                samples_b = {
                    inst_id: _valid_metric_value(row, metric, fields)
                    for inst_id, row in rows_b.items()
                }
                res = wilcoxon_paired(samples_a, samples_b, alternative=alternative)
                family_name = _holm_family_name(holm_scope, group_label, metric)
                drafts.append(
                    {
                        "group": group_key,
                        "metric": metric,
                        "algo_a": algo_a,
                        "algo_b": algo_b,
                        "holm_family": family_name,
                        **res,
                    }
                )

    # Apply Holm-Bonferroni correction within each family.
    family_indices: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(drafts):
        family_indices[item["holm_family"]].append(idx)

    adjusted_p: list[float | None] = [None] * len(drafts)
    family_sizes: list[int] = [0] * len(drafts)
    for idxs in family_indices.values():
        p_vals = [drafts[i]["p_value"] for i in idxs]
        tested_count = sum(1 for p in p_vals if p is not None)
        holm_vals = holm_adjust(p_vals)
        for i, p_adj in zip(idxs, holm_vals):
            adjusted_p[i] = p_adj
            family_sizes[i] = tested_count

    results: list[PairwiseRow] = []
    for idx, item in enumerate(drafts):
        p_holm = adjusted_p[idx]
        sig = None if p_holm is None else bool(p_holm < alpha)
        results.append(
            PairwiseRow(
                group=item["group"],
                metric=item["metric"],
                algo_a=item["algo_a"],
                algo_b=item["algo_b"],
                n_instances=item["n_instances"],
                n_paired=item["n_paired"],
                n_excluded=item["n_excluded"],
                median_a=item["median_a"],
                median_b=item["median_b"],
                median_diff=item["median_diff"],
                statistic=item["statistic"],
                p_value=item["p_value"],
                p_holm=p_holm,
                significant=sig,
                rank_biserial=item["rank_biserial"],
                holm_family=item["holm_family"],
                holm_family_size=family_sizes[idx],
            )
        )

    return results


def _classify_row(row: Mapping[str, Any], fields: set[str]) -> str:
    if "timeout" in fields:
        is_timeout = _parse_optional_bool(row.get("timeout"), "timeout")
        if is_timeout is True:
            return "timeout"
    if "error" in fields:
        err = row.get("error")
        if err is not None and str(err).strip() != "":
            return "error"
    if "valid" in fields:
        is_valid = _parse_optional_bool(row.get("valid"), "valid")
        if is_valid is not True:
            return "invalid"
    return "valid"


def _valid_metric_value(row: Mapping[str, Any], metric: str, fields: set[str]) -> float | None:
    if _classify_row(row, fields) != "valid":
        return None
    return _parse_optional_float(row.get(metric), metric)


def _parse_optional_bool(raw: Any, label: str) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text == "":
        return None
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(f"invalid boolean value for {label!r}: {raw!r}")


def _parse_optional_float(raw: Any, label: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"boolean value not allowed for numeric metric {label!r}")
    text = str(raw).strip()
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"invalid numeric value for {label!r}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite numeric value for {label!r}: {raw!r}")
    return value


def _format_group_label(group_key: tuple[tuple[str, str], ...]) -> str:
    if not group_key:
        return "all"
    return ",".join(f"{k}={v}" for k, v in group_key)


def _holm_family_name(holm_scope: str, group_label: str, metric: str) -> str:
    if holm_scope == "per_config_metric":
        return f"{group_label}|{metric}"
    if holm_scope == "per_metric":
        return metric
    return "all"

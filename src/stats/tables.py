"""CSV and Markdown table writers for statistical outputs."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.stats.pipeline import (
    PairwiseRow,
    SummaryRow,
    compare_pairs,
    load_results,
    summarize_runs,
)

VALID_FORMATS: frozenset[str] = frozenset({"csv", "markdown", "both"})

_SUMMARY_STAT_COLS: tuple[str, ...] = (
    "algo",
    "metric",
    "n",
    "median",
    "q25",
    "q75",
    "iqr",
    "n_total",
    "n_valid",
    "n_invalid",
    "n_error",
    "n_timeout",
)

_PAIRWISE_STAT_COLS: tuple[str, ...] = (
    "metric",
    "algo_a",
    "algo_b",
    "n_instances",
    "n_paired",
    "n_excluded",
    "median_a",
    "median_b",
    "median_diff",
    "statistic",
    "p_value",
    "p_holm",
    "significant",
    "rank_biserial",
    "holm_family",
    "holm_family_size",
)


def summary_to_csv(rows: Sequence[SummaryRow], path: Path | str) -> Path:
    """Write descriptive summary rows to a UTF-8 CSV file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    group_cols = _group_columns(rows)
    fieldnames = [*group_cols, *_SUMMARY_STAT_COLS]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            record: dict[str, str] = {col: "" for col in group_cols}
            record.update(row.group_dict())
            record.update(
                {
                    "algo": row.algo,
                    "metric": row.metric,
                    "n": str(row.n),
                    "median": _csv_float(row.median),
                    "q25": _csv_float(row.q25),
                    "q75": _csv_float(row.q75),
                    "iqr": _csv_float(row.iqr),
                    "n_total": str(row.n_total),
                    "n_valid": str(row.n_valid),
                    "n_invalid": str(row.n_invalid),
                    "n_error": str(row.n_error),
                    "n_timeout": str(row.n_timeout),
                }
            )
            writer.writerow(record)
    return destination


def pairwise_to_csv(rows: Sequence[PairwiseRow], path: Path | str) -> Path:
    """Write pairwise Wilcoxon/Holm rows to a UTF-8 CSV file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    group_cols = _group_columns(rows)
    fieldnames = [*group_cols, *_PAIRWISE_STAT_COLS]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            record: dict[str, str] = {col: "" for col in group_cols}
            record.update(row.group_dict())
            record.update(
                {
                    "metric": row.metric,
                    "algo_a": row.algo_a,
                    "algo_b": row.algo_b,
                    "n_instances": str(row.n_instances),
                    "n_paired": str(row.n_paired),
                    "n_excluded": str(row.n_excluded),
                    "median_a": _csv_float(row.median_a),
                    "median_b": _csv_float(row.median_b),
                    "median_diff": _csv_float(row.median_diff),
                    "statistic": _csv_float(row.statistic),
                    "p_value": _csv_float(row.p_value),
                    "p_holm": _csv_float(row.p_holm),
                    "significant": _csv_bool(row.significant),
                    "rank_biserial": _csv_float(row.rank_biserial),
                    "holm_family": row.holm_family,
                    "holm_family_size": str(row.holm_family_size),
                }
            )
            writer.writerow(record)
    return destination


def summary_to_markdown(rows: Sequence[SummaryRow], *, float_fmt: str = ".4g") -> str:
    """Render descriptive summary rows as a GitHub-flavored Markdown table."""
    group_cols = _group_columns(rows)
    headers = [*group_cols, *_SUMMARY_STAT_COLS]
    body: list[list[str]] = []
    for row in rows:
        gmap = row.group_dict()
        body.append(
            [
                *[gmap.get(col, "") for col in group_cols],
                row.algo,
                row.metric,
                str(row.n),
                _md_float(row.median, float_fmt),
                _md_float(row.q25, float_fmt),
                _md_float(row.q75, float_fmt),
                _md_float(row.iqr, float_fmt),
                str(row.n_total),
                str(row.n_valid),
                str(row.n_invalid),
                str(row.n_error),
                str(row.n_timeout),
            ]
        )
    return _render_markdown_table(headers, body)


def pairwise_to_markdown(
    rows: Sequence[PairwiseRow],
    *,
    float_fmt: str = ".4g",
    p_fmt: str = ".4g",
) -> str:
    """Render pairwise Wilcoxon/Holm rows as a GitHub-flavored Markdown table."""
    group_cols = _group_columns(rows)
    headers = [*group_cols, *_PAIRWISE_STAT_COLS]
    body: list[list[str]] = []
    for row in rows:
        gmap = row.group_dict()
        body.append(
            [
                *[gmap.get(col, "") for col in group_cols],
                row.metric,
                row.algo_a,
                row.algo_b,
                str(row.n_instances),
                str(row.n_paired),
                str(row.n_excluded),
                _md_float(row.median_a, float_fmt),
                _md_float(row.median_b, float_fmt),
                _md_float(row.median_diff, float_fmt),
                _md_float(row.statistic, float_fmt),
                _md_float(row.p_value, p_fmt),
                _md_float(row.p_holm, p_fmt),
                "—" if row.significant is None else ("true" if row.significant else "false"),
                _md_float(row.rank_biserial, float_fmt),
                row.holm_family,
                str(row.holm_family_size),
            ]
        )
    return _render_markdown_table(headers, body)


def write_tables(
    input_csv: Path | str,
    output_dir: Path | str,
    *,
    metrics: Sequence[str] | None = None,
    fmt: str = "both",
    alpha: float = 0.05,
    alternative: str = "two-sided",
    holm_scope: str = "per_config_metric",
    group_cols: Sequence[str] | None = None,
    instance_cols: Sequence[str] | None = None,
    prefix: str = "",
) -> dict[str, Path]:
    """Run the full statistical pipeline on ``input_csv`` and write output tables."""
    if fmt not in VALID_FORMATS:
        raise ValueError(f"format must be one of {sorted(VALID_FORMATS)}, got {fmt!r}")

    raw_rows = load_results(input_csv)
    summary_rows = summarize_runs(
        raw_rows,
        metrics=metrics,
        group_cols=group_cols,
    )
    pairwise_rows = compare_pairs(
        raw_rows,
        metrics=metrics,
        group_cols=group_cols,
        instance_cols=instance_cols,
        alpha=alpha,
        alternative=alternative,
        holm_scope=holm_scope,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if fmt in ("csv", "both"):
        written["summary_csv"] = summary_to_csv(summary_rows, out_dir / f"{prefix}summary.csv")
        written["pairwise_csv"] = pairwise_to_csv(pairwise_rows, out_dir / f"{prefix}pairwise.csv")
    if fmt in ("markdown", "both"):
        summary_md_path = out_dir / f"{prefix}summary.md"
        pairwise_md_path = out_dir / f"{prefix}pairwise.md"
        summary_md_path.write_text(summary_to_markdown(summary_rows) + "\n", encoding="utf-8")
        pairwise_md_path.write_text(pairwise_to_markdown(pairwise_rows) + "\n", encoding="utf-8")
        written["summary_md"] = summary_md_path
        written["pairwise_md"] = pairwise_md_path

    return written


def _group_columns(rows: Sequence[Any]) -> list[str]:
    cols: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for col, _ in row.group:
            if col not in seen:
                seen.add(col)
                cols.append(col)
    return cols


def _csv_float(value: float | None) -> str:
    if value is None:
        return ""
    return format(value, ".10g")


def _csv_bool(value: bool | None) -> str:
    if value is None:
        return ""
    return "true" if value else "false"


def _md_float(value: float | None, fmt: str) -> str:
    if value is None:
        return "—"
    return format(value, fmt)


def _render_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    lines = [header_line, sep_line]
    for row in rows:
        escaped = [cell.replace("|", "\\|") for cell in row]
        lines.append("| " + " | ".join(escaped) + " |")
    return "\n".join(lines)

"""Run planners from a YAML file and write one CSV row per run.

Run order follows the file: each algo, then each map, then each seed.
A timed-out or crashed planner becomes an error row; the rest of the batch
still runs. Search counts stay blank unless the planner sets them on
``SearchCounters``. ``peak_memory_bytes`` is the tracemalloc peak during
``plan``, in bytes. Repeated measurements (E1) use the worker's peak RSS
instead to keep tracing overhead out of the median.
"""

import argparse
import csv
import importlib
import importlib.metadata
import inspect
import multiprocessing
import platform
import re
import statistics
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path

import yaml

from src.api import SearchCounters
from src.eval import evaluate
from src.grid import downsample, load_movingai, random_obstacles, sample_start, start_in_free_coarse

ROOT = Path(__file__).resolve().parents[2]
STUB_ENTRY = "src.runner.stub:plan"
_START_TIMEOUT_S = 15.0

COLUMNS = (
    "algo",
    "family",
    "resolution",
    "seed",
    "start",
    "start_in_free_coarse",
    "valid",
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
    "timeout",
    "error",
    "python",
    "libraries",
    "platform",
)

_METRIC_KEYS = ("valid", "coverage", "length", "turns90", "turns180", "overlap")
_NAME_SPLIT = re.compile(r"[<>=!\[]")


@dataclass(frozen=True)
class _Algo:
    name: str
    entry: str


@dataclass(frozen=True)
class _MapSpec:
    family: str
    kind: str
    resolution: int
    height: int | None = None
    width: int | None = None
    density: float | None = None
    map_seed: int | None = None
    downsample: int | None = None
    path: Path | None = None


@dataclass(frozen=True)
class _Instance:
    family: str
    resolution: int
    seed: int
    grid: object
    start: tuple[int, int] | None
    start_in_free_coarse: bool | None
    error: str


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``python -m src.runner --config configs/smoke.yaml``."""
    parser = argparse.ArgumentParser(description="Run planners and write one CSV row per run.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Override the CSV path from the YAML file.")
    args = parser.parse_args(argv)
    try:
        destination = run_config(args.config, output=args.output)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(destination)
    return 0


def run_config(config_path: Path, output: Path | None = None) -> Path:
    """Execute ``config_path`` and return the CSV path. Raises ``ValueError`` on a bad config."""
    config_path = Path(config_path)
    algos, maps, seeds, timeout_s, configured_output = _load_config(config_path)
    destination = Path(output) if output is not None else configured_output
    if not destination.is_absolute():
        destination = ROOT / destination
    instances = [_make_instance(spec, seed) for spec in maps for seed in seeds]
    env = _environment()
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_header(destination)
    for algo in algos:
        for instance in instances:
            _append_row(destination, _run_one(algo, instance, timeout_s, env))
    return destination


def _load_config(config_path: Path):
    if not config_path.is_file():
        raise ValueError(f"config not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config must be a YAML mapping")
    timeout_s = _as_float(_require(raw, "timeout_s", "config"), "timeout_s")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    seeds = _parse_seeds(_require(raw, "seeds", "config"))
    algos = _parse_algos(_require(raw, "algos", "config"))
    maps = _parse_maps(_require(raw, "maps", "config"), config_path)
    for algo in algos:
        load_entry(algo.entry)
    output = Path(raw.get("output", f"results/{config_path.stem}.csv"))
    return algos, maps, seeds, timeout_s, output


def _parse_seeds(raw) -> list[int]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("seeds must be a non-empty list")
    return [_as_int(seed, f"seeds[{index}]") for index, seed in enumerate(raw)]


def _parse_algos(raw) -> list[_Algo]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("algos must be a non-empty list")
    algos = []
    for index, item in enumerate(raw):
        if isinstance(item, str):
            name, entry = _algo_from_string(item)
        elif isinstance(item, dict):
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"algos[{index}] needs a name")
            entry = item.get("entry")
            if entry is None:
                if name == "stub":
                    entry = STUB_ENTRY
                else:
                    raise ValueError(f"algos[{index}] ({name}) needs an entry")
            if not isinstance(entry, str):
                raise ValueError(f"algos[{index}] entry must be a string")
        else:
            raise ValueError(f"algos[{index}] must be a name or a mapping")
        algos.append(_Algo(name=name, entry=entry))
    return algos


def _algo_from_string(item: str) -> tuple[str, str]:
    if item == "stub":
        return "stub", STUB_ENTRY
    if ":" not in item:
        raise ValueError(f"algo {item!r} needs an entry module:function")
    return item.rsplit(":", 1)[1], item


def _parse_maps(raw, config_path: Path) -> list[_MapSpec]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("maps must be a non-empty list")
    return [_parse_map(item, index, config_path) for index, item in enumerate(raw)]


def _parse_map(item, index: int, config_path: Path) -> _MapSpec:
    label = f"maps[{index}]"
    if not isinstance(item, dict):
        raise ValueError(f"{label} must be a mapping")
    family = item.get("family")
    kind = item.get("kind")
    if not isinstance(family, str) or not family.strip():
        raise ValueError(f"{label} needs a family")
    resolution = _as_int(_require(item, "resolution", label), f"{label}.resolution")
    if resolution < 1:
        raise ValueError(f"{label}.resolution must be at least 1")
    if kind == "random":
        height = _as_int(_require(item, "height", label), f"{label}.height")
        width = _as_int(_require(item, "width", label), f"{label}.width")
        density = _as_float(_require(item, "density", label), f"{label}.density")
        map_seed = None if "map_seed" not in item else _as_int(item["map_seed"], f"{label}.map_seed")
        factor = None if "downsample" not in item else _as_int(item["downsample"], f"{label}.downsample")
        if factor is not None and factor < 1:
            raise ValueError(f"{label}.downsample must be at least 1")
        return _MapSpec(
            family=family,
            kind="random",
            resolution=resolution,
            height=height,
            width=width,
            density=density,
            map_seed=map_seed,
            downsample=factor,
        )
    if kind == "file":
        raw_path = _require(item, "path", label)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"{label}.path must be a string")
        path = _resolve_path(raw_path, config_path)
        if not path.is_file():
            raise ValueError(f"{label} map file not found: {path}")
        return _MapSpec(family=family, kind="file", resolution=resolution, path=path)
    raise ValueError(f"{label}.kind must be 'random' or 'file'")


def _resolve_path(raw: str, config_path: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    for candidate in (ROOT / path, Path.cwd() / path, config_path.parent / path):
        if candidate.is_file():
            return candidate
    return ROOT / path


def _make_instance(spec: _MapSpec, seed: int) -> _Instance:
    try:
        grid = _make_grid(spec, seed)
        start = sample_start(grid, seed)
    except ValueError as exc:
        return _Instance(spec.family, spec.resolution, seed, None, None, None, f"ValueError: {exc}")
    return _Instance(
        family=spec.family,
        resolution=spec.resolution,
        seed=seed,
        grid=grid,
        start=start,
        start_in_free_coarse=bool(start_in_free_coarse(grid, start)),
        error="",
    )


def _make_grid(spec: _MapSpec, seed: int):
    if spec.kind == "random":
        map_seed = seed if spec.map_seed is None else spec.map_seed
        grid = random_obstacles(spec.height, spec.width, spec.density, map_seed)
        if spec.downsample is not None:
            return downsample(grid, spec.downsample)
        return grid
    grid = load_movingai(spec.path)
    if spec.resolution == 1:
        return grid
    return downsample(grid, spec.resolution)


def _run_one(algo: _Algo, instance: _Instance, timeout_s: float, env: dict[str, str], repeats: int = 1) -> dict[str, str]:
    if instance.error:
        outcome = {"timeout": False, "error": instance.error}
    else:
        outcome = _execute(algo.entry, instance.grid, instance.start, instance.seed, timeout_s, repeats)
    if outcome.get("error"):
        print(
            f"{algo.name} {instance.family} seed={instance.seed}: {outcome['error']}",
            file=sys.stderr,
        )
    return _as_row(algo, instance, outcome, env)


def _execute(entry: str, grid, start: tuple[int, int], seed: int, timeout_s: float, repeats: int = 1) -> dict:
    context = _process_context()
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(child, entry, grid, start, seed, repeats), daemon=True)
    process.start()
    child.close()
    try:
        ready = _recv(parent, _START_TIMEOUT_S)
        if ready is None:
            _stop(process)
            return _failed("planner did not start", timeout=True)
        if ready.get("phase") == "done":
            _stop(process)
            return ready
        if not parent.poll(timeout_s):
            _stop(process)
            return _failed("timeout", timeout=True)
        payload = _recv(parent, 0)
        _stop(process)
        if payload is None or payload.get("phase") != "done":
            return _failed("worker exited without a result")
        return payload
    finally:
        _stop(process)
        parent.close()


def _worker(conn, entry: str, grid, start, seed: int, repeats: int) -> None:
    try:
        try:
            fn = load_entry(entry)
        except Exception as exc:
            _send(conn, _failed(f"{type(exc).__name__}: {exc}"))
            return
        if not _send(conn, {"phase": "ready"}):
            return
        try:
            counted = _accepts_counters(fn)
            times = []
            for i in range(repeats):
                counters = SearchCounters()
                kwargs = {"counters": counters} if counted else {}
                working = grid.copy()
                if repeats == 1:
                    tracemalloc.start()
                started = time.perf_counter()
                path = fn(working, start, seed, **kwargs)
                times.append(time.perf_counter() - started)
                if i == 0:
                    first_path = path
                elif path != first_path:
                    raise ValueError("planner returned different paths for identical input")
            if repeats == 1:
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            else:
                peak = _peak_rss_bytes()
            runtime = statistics.median(times)
            metrics = _plain_metrics(evaluate(grid, start, path))
            nodes, backtracks, astar_calls = _read_counters(counters)
            _send(
                conn,
                {
                    "phase": "done",
                    "timeout": False,
                    "error": "",
                    "runtime_s": runtime,
                    "peak_memory_bytes": peak,
                    "metrics": metrics,
                    "nodes": nodes,
                    "backtracks": backtracks,
                    "astar_calls": astar_calls,
                },
            )
        except Exception as exc:
            _send(conn, _failed(f"{type(exc).__name__}: {exc}"))
        finally:
            tracemalloc.stop()
    finally:
        conn.close()


def _send(conn, payload) -> bool:
    try:
        conn.send(payload)
    except (BrokenPipeError, EOFError, OSError):
        return False
    return True


def _peak_rss_bytes() -> int | None:
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _accepts_counters(fn) -> bool:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if "counters" in signature.parameters:
        return True
    return any(param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())


def load_entry(entry: str):
    """Import ``module:function`` and return the callable."""
    module_name, separator, func_name = entry.partition(":")
    if not separator or not module_name or not func_name:
        raise ValueError(f"algo entry must be 'module:function', got {entry!r}")
    module = importlib.import_module(module_name)
    try:
        fn = getattr(module, func_name)
    except AttributeError as exc:
        raise ValueError(f"{entry} does not exist") from exc
    if not callable(fn):
        raise ValueError(f"{entry} is not callable")
    return fn


def _read_counters(counters: SearchCounters) -> tuple[int | None, int | None, int | None]:
    return (
        _as_optional_int(counters.nodes, "nodes"),
        _as_optional_int(counters.backtracks, "backtracks"),
        _as_optional_int(counters.astar_calls, "astar_calls"),
    )


def _as_optional_int(value, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int or None")
    return int(value)


def _plain_metrics(metrics: dict) -> dict:
    plain = {}
    for key in _METRIC_KEYS:
        value = metrics[key]
        if value is None:
            plain[key] = None
        elif isinstance(value, bool):
            plain[key] = bool(value)
        elif isinstance(value, int) and not isinstance(value, bool):
            plain[key] = int(value)
        else:
            plain[key] = float(value)
    return plain


def _failed(error: str, timeout: bool = False) -> dict:
    # No measurements are available. _as_row leaves all missing fields blank.
    return {"phase": "done", "timeout": timeout, "error": error}


def _recv(conn, timeout: float):
    if not conn.poll(timeout):
        return None
    try:
        return conn.recv()
    except EOFError:
        return None


def _stop(process) -> None:
    if not process.is_alive():
        process.join(1)
        return
    process.terminate()
    process.join(5)
    if process.is_alive():
        process.kill()
        process.join(5)


def _process_context():
    method = "spawn" if sys.platform == "win32" else "fork"
    return multiprocessing.get_context(method)


def _as_row(algo: _Algo, instance: _Instance, outcome: dict, env: dict[str, str]) -> dict[str, str]:
    metrics = outcome.get("metrics") or {key: None for key in _METRIC_KEYS}
    if instance.start is None:
        start = ""
        coarse = None
    else:
        start = f"{instance.start[0]},{instance.start[1]}"
        coarse = instance.start_in_free_coarse
    values = {
        "algo": algo.name,
        "family": instance.family,
        "resolution": instance.resolution,
        "seed": instance.seed,
        "start": start,
        "start_in_free_coarse": coarse,
        "runtime_s": outcome.get("runtime_s"),
        "nodes": outcome.get("nodes"),
        "backtracks": outcome.get("backtracks"),
        "astar_calls": outcome.get("astar_calls"),
        "peak_memory_bytes": outcome.get("peak_memory_bytes"),
        "timeout": bool(outcome.get("timeout", False)),
        "error": outcome.get("error") or "",
        "python": env["python"],
        "libraries": env["libraries"],
        "platform": env["platform"],
    }
    for key in _METRIC_KEYS:
        values[key] = metrics.get(key)
    return {key: _csv_value(key, values[key]) for key in COLUMNS}


def _csv_value(key: str, value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if key == "runtime_s":
            return f"{value:.6f}"
        return format(value, ".10g")
    return str(value)


def _write_header(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()


def _append_row(path: Path, row: dict[str, str]) -> None:
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writerow(row)


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "libraries": _library_versions(),
        "platform": platform.platform(),
    }


def _library_versions() -> str:
    requirements = ROOT / "requirements.txt"
    if not requirements.is_file():
        raise ValueError(f"requirements.txt not found: {requirements}")
    parts = []
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name = _NAME_SPLIT.split(line, maxsplit=1)[0].strip()
        if not name:
            continue
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = "not-installed"
        parts.append(f"{name}=={version}")
    return ";".join(parts)


def _require(mapping: dict, key: str, label: str):
    if key not in mapping:
        raise ValueError(f"{label} is missing {key}")
    return mapping[key]


def _as_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int")
    return value


def _as_float(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    return float(value)

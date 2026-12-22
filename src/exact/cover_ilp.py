"""Exact shortest covering walk with OR-Tools CP-SAT, for the optimality gap (E5).

``L*`` is the fewest steps of any 4-connected walk that starts at ``start`` and
visits every free cell of the start's component. Because shortest-path costs
obey the triangle inequality, such a walk is an open Hamiltonian path over the
cells where moving between two cells costs their BFS distance (walls respected).
That path is a travelling-salesman problem, modelled as a CP-SAT circuit with
one dummy node that lets the walk end anywhere.
"""

import time
from dataclasses import dataclass

import numpy as np
from ortools.sat.python import cp_model

from src.algos._search import bfs_distance_field, check_input
from src.api import Cell
from src.grid.maps import component_mask

DEFAULT_TIMEOUT_S = 60.0
MAX_EXACT_CELLS = 120  # roughly a 10x10 grid; larger ones only get the lower bound
_RANDOM_SEED = 0


@dataclass(frozen=True)
class ExactResult:
    """Outcome of one solve. ``length`` is ``L*`` only when ``optimal`` is true."""

    optimal: bool
    length: int | None
    lower_bound: int
    cells: int
    status: str
    solve_time_s: float


def lower_bound(grid, start: Cell) -> int:
    """``N - 1`` for ``N`` free cells in the start's component: every step reaches one new cell at best."""
    array, origin = check_input(grid, start)
    return int(component_mask(array, origin).sum()) - 1


def optimality_gap(length: int, optimum: int) -> float:
    """``(L - L*) / L*``. Undefined when ``L*`` is 0 (a one-cell component): returns 0.0 for ``L == 0``."""
    if optimum == 0:
        if length == 0:
            return 0.0
        raise ValueError("gap is undefined when L* is 0 and L is not")
    return (length - optimum) / optimum


def solve_cover(grid, start: Cell, timeout_s: float = DEFAULT_TIMEOUT_S, num_workers: int = 1) -> ExactResult:
    """Solve for ``L*``. Past ``timeout_s`` the result has ``optimal=False`` and ``length=None``.

    A feasible but unproven solution is never reported as ``L*``. The solver's
    proven bound is still returned in ``lower_bound`` (at least ``N - 1``).
    Raises ``ValueError`` above ``MAX_EXACT_CELLS`` cells.
    """
    array, origin = check_input(grid, start)
    cells = _component_cells(array, origin)
    base_bound = len(cells) - 1
    if len(cells) > MAX_EXACT_CELLS:
        raise ValueError(f"{len(cells)} cells is above MAX_EXACT_CELLS={MAX_EXACT_CELLS}; use lower_bound")
    if len(cells) == 1:
        return ExactResult(True, 0, 0, 1, "OPTIMAL", 0.0)
    started = time.perf_counter()
    model = _build_model(array, cells)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(timeout_s)
    solver.parameters.num_workers = int(num_workers)
    solver.parameters.random_seed = _RANDOM_SEED
    status = solver.Solve(model)
    elapsed = time.perf_counter() - started
    name = solver.StatusName(status)
    if status == cp_model.OPTIMAL:
        length = int(round(solver.ObjectiveValue()))
        return ExactResult(True, length, length, len(cells), name, elapsed)
    proven = int(np.ceil(solver.BestObjectiveBound() - 1e-9)) if status == cp_model.FEASIBLE else base_bound
    return ExactResult(False, None, max(base_bound, proven), len(cells), name, elapsed)


def _component_cells(grid: np.ndarray, start: Cell) -> list[Cell]:
    """Cells of the start's component, ``start`` first, the rest in row-major order."""
    rows, cols = np.nonzero(component_mask(grid, start))
    others = [(int(r), int(c)) for r, c in zip(rows, cols) if (int(r), int(c)) != start]
    return [start] + others


def _build_model(grid: np.ndarray, cells: list[Cell]):
    count = len(cells)
    dummy = count  # the walk ends where it enters the dummy node
    model = cp_model.CpModel()
    arcs = []
    cost_terms = []
    for i, origin in enumerate(cells):
        field, _ = bfs_distance_field(grid, origin)
        for j, target in enumerate(cells):
            if i == j:
                continue
            literal = model.NewBoolVar(f"x_{i}_{j}")
            arcs.append((i, j, literal))
            cost_terms.append(int(field[target]) * literal)
        end = model.NewBoolVar(f"end_{i}")
        arcs.append((i, dummy, end))
    begin = model.NewBoolVar("begin")
    arcs.append((dummy, 0, begin))  # cells[0] is the start
    model.Add(begin == 1)
    model.AddCircuit(arcs)
    model.Minimize(sum(cost_terms))
    return model

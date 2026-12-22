"""A* 4 hướng với chi phí cộng thêm cho mỗi lần đổi hướng."""

from heapq import heappop, heappush
from itertools import count
import math

import numpy as np

Cell = tuple[int, int]
Path = list[Cell]
SearchResult = tuple[Path | None, int]

_DIRECTIONS: tuple[Cell, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


def astar_with_turn_penalty(
    grid: np.ndarray,
    start: Cell,
    goal: Cell,
    turn_penalty: float,
    previous_direction: Cell | None = None,
    heuristic: str = "manhattan",
) -> SearchResult:
    """Tìm đường tối thiểu theo chi phí bước + phạt đổi hướng.

    Mỗi cạnh có giá ``1 + turn_penalty`` nếu hướng mới khác hướng trước,
    ngược lại có giá 1. Bước đầu chỉ chịu phạt nếu caller truyền hướng đi trước.
    Manhattan vẫn admissible và consistent khi ``turn_penalty >= 0`` vì
    chi phí mỗi bước không nhỏ hơn 1.
    """
    if not math.isfinite(turn_penalty) or turn_penalty < 0:
        raise ValueError("turn_penalty phải là số hữu hạn không âm")
    if heuristic not in {"manhattan", "zero"}:
        raise ValueError("heuristic phải là 'manhattan' hoặc 'zero'")
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("grid phải là mảng 2 chiều")
    origin = (int(start[0]), int(start[1]))
    target = (int(goal[0]), int(goal[1]))
    if not _free(array, origin) or not _free(array, target):
        return None, 0

    initial_direction = -1
    if previous_direction is not None:
        try:
            initial_direction = _DIRECTIONS.index(
                (int(previous_direction[0]), int(previous_direction[1]))
            )
        except ValueError as error:
            raise ValueError("previous_direction phải là một hướng 4-liên thông") from error
    State = tuple[int, int, int]
    initial: State = (origin[0], origin[1], initial_direction)
    distances: dict[State, float] = {initial: 0.0}
    previous: dict[State, State] = {}
    order = count()
    heap: list[tuple[float, float, int, State]] = [
        (_heuristic(origin, target, heuristic), 0.0, next(order), initial)
    ]
    expanded = 0

    while heap:
        _, cost, _, state = heappop(heap)
        if cost != distances.get(state):
            continue
        expanded += 1
        row, col, previous_direction = state
        if (row, col) == target:
            return _reconstruct(previous, state), expanded

        for direction, (d_row, d_col) in enumerate(_DIRECTIONS):
            neighbor = (row + d_row, col + d_col)
            if not _free(array, neighbor):
                continue
            changed_direction = previous_direction != -1 and direction != previous_direction
            next_cost = cost + 1.0 + (turn_penalty if changed_direction else 0.0)
            next_state: State = (neighbor[0], neighbor[1], direction)
            if next_cost >= distances.get(next_state, math.inf):
                continue
            distances[next_state] = next_cost
            previous[next_state] = state
            estimate = next_cost + _heuristic(neighbor, target, heuristic)
            heappush(heap, (estimate, next_cost, next(order), next_state))

    return None, expanded


def _reconstruct(previous: dict, goal: tuple[int, int, int]) -> Path:
    states = [goal]
    while states[-1] in previous:
        states.append(previous[states[-1]])
    states.reverse()
    return [(row, col) for row, col, _ in states]


def _manhattan(left: Cell, right: Cell) -> int:
    return abs(left[0] - right[0]) + abs(left[1] - right[1])


def _heuristic(left: Cell, right: Cell, name: str) -> int:
    return _manhattan(left, right) if name == "manhattan" else 0


def _free(grid: np.ndarray, cell: Cell) -> bool:
    row, col = cell
    return 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and bool(grid[row, col])

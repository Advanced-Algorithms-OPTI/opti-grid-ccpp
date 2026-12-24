"""Official metrics. Planners must not reimplement this."""

from operator import index

from src.grid.maps import DIRECTIONS, component_mask

Cell = tuple[int, int]
_UNIT_STEPS = set(DIRECTIONS)


def evaluate(grid, start: Cell, path: list[Cell]) -> dict:
    """Score one path. Callers must ignore the numbers when ``valid`` is false.

    Keys: valid, coverage, length, turns90, turns180, overlap.
    """
    if not isinstance(path, list):
        raise TypeError("path must be a list of cells")
    try:
        cells = [_as_cell(cell) for cell in path]
        origin = _as_cell(start)
    except (TypeError, ValueError):
        return {"valid": False, "coverage": None, "length": None,
                "turns90": None, "turns180": None, "overlap": None}
    valid = _is_valid(grid, origin, cells)
    component = component_mask(grid, origin)
    component_size = int(component.sum())
    unique = list(dict.fromkeys(cells))
    if component_size == 0:
        coverage = None
    else:
        visited = sum(1 for cell in unique if _on_component(component, cell))
        coverage = visited / component_size
    overlap = None if not unique else (len(cells) - len(unique)) / len(unique)
    turns90, turns180 = _count_turns(cells)
    return {
        "valid": valid,
        "coverage": coverage,
        "length": len(cells) - 1 if cells else 0,
        "turns90": turns90,
        "turns180": turns180,
        "overlap": overlap,
    }


def _is_valid(grid, start: Cell, path: list[Cell]) -> bool:
    if not path or path[0] != start:
        return False
    height, width = grid.shape
    for row, col in path:
        if not (0 <= row < height and 0 <= col < width) or not bool(grid[row, col]):
            return False
    return all(_step(left, right) in _UNIT_STEPS for left, right in zip(path, path[1:]))


def _count_turns(path: list[Cell]) -> tuple[int, int]:
    turns90 = 0
    turns180 = 0
    if len(path) < 3:
        return turns90, turns180
    for first, second, third in zip(path, path[1:], path[2:]):
        before = _step(first, second)
        after = _step(second, third)
        if before not in _UNIT_STEPS or after not in _UNIT_STEPS:
            continue
        dot = before[0] * after[0] + before[1] * after[1]
        if dot == 0:
            turns90 += 1
        elif dot == -1:
            turns180 += 1
    return turns90, turns180


def _on_component(component, cell: Cell) -> bool:
    row, col = cell
    height, width = component.shape
    return 0 <= row < height and 0 <= col < width and bool(component[row, col])


def _step(left: Cell, right: Cell) -> Cell:
    return right[0] - left[0], right[1] - left[1]


def _as_cell(cell) -> Cell:
    row, col = cell
    if isinstance(row, bool) or isinstance(col, bool):
        raise TypeError("coordinates must be integers")
    return index(row), index(col)

from collections import deque

import networkx as nx
import numpy as np

from src.algos.astar import astar


def _bfs_length(grid, start, goal):
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        (row, col), distance = queue.popleft()
        if (row, col) == goal:
            return distance
        for d_row, d_col in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            neighbor = (row + d_row, col + d_col)
            if (
                0 <= neighbor[0] < grid.shape[0]
                and 0 <= neighbor[1] < grid.shape[1]
                and grid[neighbor]
                and neighbor not in seen
            ):
                seen.add(neighbor)
                queue.append((neighbor, distance + 1))
    return None


def _assert_valid_path(grid, path, start, goal):
    assert path[0] == start
    assert path[-1] == goal
    assert all(grid[cell] for cell in path)
    assert all(
        abs(left[0] - right[0]) + abs(left[1] - right[1]) == 1
        for left, right in zip(path, path[1:])
    )


def test_empty_grid_has_manhattan_length():
    grid = np.ones((4, 5), dtype=bool)
    path, expanded = astar(grid, (0, 0), (3, 4))
    assert path is not None
    _assert_valid_path(grid, path, (0, 0), (3, 4))
    assert len(path) - 1 == 7
    assert expanded > 0


def test_walls_match_bfs_and_never_cross_obstacles():
    grid = np.array(
        [
            [True, True, False, True],
            [False, True, False, True],
            [True, True, True, True],
        ],
        dtype=bool,
    )
    start, goal = (0, 0), (0, 3)
    path, _ = astar(grid, start, goal)
    assert path is not None
    _assert_valid_path(grid, path, start, goal)
    assert len(path) - 1 == _bfs_length(grid, start, goal)


def test_random_small_grids_match_networkx():
    rng = np.random.default_rng(17)
    for _ in range(20):
        grid = rng.random((4, 4)) > 0.25
        grid[0, 0] = True
        grid[-1, -1] = True
        start, goal = (0, 0), (3, 3)
        graph = nx.Graph()
        for row in range(grid.shape[0]):
            for col in range(grid.shape[1]):
                if not grid[row, col]:
                    continue
                graph.add_node((row, col))
                for neighbor in ((row + 1, col), (row, col + 1)):
                    if (
                        0 <= neighbor[0] < grid.shape[0]
                        and 0 <= neighbor[1] < grid.shape[1]
                        and grid[neighbor]
                    ):
                        graph.add_edge((row, col), neighbor)
        try:
            expected = nx.shortest_path_length(graph, start, goal)
        except nx.NetworkXNoPath:
            expected = None
        path, _ = astar(grid, start, goal)
        assert (None if path is None else len(path) - 1) == expected


def test_unreachable_goal_reports_failure():
    grid = np.array([[True, False], [False, True]], dtype=bool)
    path, expanded = astar(grid, (0, 0), (1, 1))
    assert path is None
    assert expanded == 1


def test_blocked_endpoints_report_failure_without_a_path():
    grid = np.array([[True, False]], dtype=bool)
    path, expanded = astar(grid, (0, 0), (0, 1))
    assert path is None
    assert expanded == 0

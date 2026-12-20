"""Grid planners.

Each planner exposes ``plan(grid, start, seed) -> path``. See SPEC.md.
Optional ``counters`` (``src.api.SearchCounters``) records nodes, backtracks,
and A* calls. Leave a field as ``None`` when this planner does not measure it.
"""

from src.algos.astar import astar

__all__ = ["astar"]
"""Planners. STC: Ánh. Wavefront and baseline: Long. A* and BA*: Cường.

Each planner exposes ``plan(grid, start, seed) -> path``. See SPEC.md.
Optional ``counters`` (``src.api.SearchCounters``) records nodes, backtracks,
and A* calls. Leave a field as ``None`` when this planner does not measure it.
"""

"""Figure 6 (part 1, no memory prior) and part 1's supplement tables, from
the results store (plan §4 and §5; runbook §6). B22.

- ``registry``: which model and arm a run id names, and its color, line
  style and marker.
- ``data``: the panels' numbers through the loader, aggregated as plan §2.6
  says, the choices fixed by rule (best in-weights agent, default schedule,
  the meta-learned test, pending the user's decision, and the in-context arm
  by plan §2.5's one-goal check), each model's training N, and every missing
  model, cell or seed.
- ``plot``: panels B to F (panel A is drawn by hand), in core Helvetica.
- ``tables``: S4 and S5 as CSV and markdown (configurations, matrices, the
  second pretraining, the one-goal check).
- ``render``: the CLI, ``python -m analysis.paper_memory.fig6``.
"""

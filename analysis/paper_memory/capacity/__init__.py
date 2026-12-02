"""T5, the Hebbian capacity test (B19; runbook §4.5, plan §8 "Hebbian capacity").

Agent-HaSH's memory alone, with no agent: N held-out arenas, each written once
when a scripted search first arrives within the goal radius, then read at
random cells and headings of every arena after the last write. The read is
scored as the agent uses it: the direction of q, the recalled displacement
projected onto the encoder's local chart, after one and two recall steps,
against the true direction to the goal. The results go to the keys experiment
and the main Agent-HaSH section, not to Figure 6.

Modules:

- ``arenas``: arena sets beyond the 30-arena test sets. A lattice of the
  held-out half at the 80-cell spacing (119 arenas, the curve to N = 100) and
  crowded blocks of N = 30 and 100 arenas at spacings 80 down to 0 (scaffold
  crowding at a fixed memory load; a block is the N slots nearest a centre
  by toroidal distance in cells). Walls and goals by the test sets' rules.
- ``keys``: the four keys and the store rule.

  - ``xi``: the encoded state, ``VectorHash.get_encoded_state`` (a row of
    ``encoded_Phi``, the run's encoder on the smoothed grid code), as
    Agent-HaSH stores it and cues its memory with.
  - ``view``: the agent's sensory input, ``GridEnv.obs_at(cell, psi)`` on the
    arena's env built with the run's env config (panorama weight 1.0), on the
    absolute-direction canvas of ``hopfield_nav.memory.plastic.canvas``
    (values only; unseen directions are 0).
  - ``view_mask``: the plan's view key (plan §3.4), the same canvas with its
    mask of the directions the view covers.
  - ``grid``: the smoothed grid code the encoder reads,
    ``hopfield_nav.memory.grid_code.SmoothedGridCode.at``.

  Only q after one recall step compares across keys: the hetero keys have
  no second step.
  A store at an arrival on a neighbour of the goal writes the goal cell, as
  Agent-HaSH's run does (``allow_offcell_store`` False).
- ``memory``: for xi keys, Agent-HaSH's own ``hopfield.Hopfield`` and readout
  (``rollout/signal.py``); for the other keys, ``HebbianKV``, the same
  outer-product rule and recall step with a key that differs from the value,
  parity-tested against ``Hopfield`` with xi keys (exactly, and on the hetero
  path to a stated float32 tolerance).
- ``run``: lifetimes, scores with standard errors, and the result files under
  ``paths.capacity_dir()/s<stream>/``, each written only after the parity
  record passes for the running commit and device, and holding a copy of it.

Command line (``python -m analysis.paper_memory.capacity``):

    arenas --stream 42 43          mint the lattice and crowd sets (CPU)
    run --stream 42 43             parity check, then every curve (GPU, scaffold)
    parity --stream 42             the parity check alone (GPU, scaffold)
    table --stream 42              print the result files
"""

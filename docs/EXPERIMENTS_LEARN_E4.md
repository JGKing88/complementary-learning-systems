# Learning Agent-HaSH's embedding

Started 2026-12-02. Branch `worktree-learn-e4-embedding`.

Agent-HaSH (run `navigate_embw_E4a95m2p_gseh`) reads its place code from E4, the thresholded
ideal code (`ideal_threshold`, r 7.5 cells, threshold 0.64 SD, 26.2% of 1024 units active, each
code's mean removed, unit norm). E4 is built analytically from the grid phases. The question is
whether a network trained with the project's contrastive loss learns a code equivalent to it.

## 0. Status

Stages 0 to 2 launched 2026-12-02. Results are filled in below as they land.

## 1. What counts

Decided with Jack on 2026-12-02:

- The claim is the binary near-radius loss: att0.5's recipe (attract 0.5, repel 1, rate 0.5,
  mixed batches, cross-environment pairs withheld), with only the output form and the radius
  changed. It is never told E4's kernel.
- An arm whose pair target is E4's own kernel is an upper bound, not the claim.
- The agent may move from input bump 0.25 to 0.10 if a network needs it. E4 itself reads exact
  phases, so its code does not depend on the bump.

A trained code is judged on three levels and one diagnostic:

1. Similarity against distance: half-width 7.2 +- 0.7 cells, 26% active, far mean near 0, curve
   within 0.05 of E4's out to 28 cells.
2. Hopfield probe: within seed spread of E4's numbers (section 2).
3. Agent: ACC, P and path ratio within the two seeds' spread of the run (section 2).
4. Spectrum (diagnostic): power on low module harmonics, similarity at the one-module revival
   displacements, effective waves. This separates "found E4" from "found another code that
   works as well".

## 2. The target

### 2.1 Similarity against distance

E4's measured similarity (`half_width.json`) falls to 0.9 at 2.7 cells, 0.5 at 7.2, 0.25 at
10.6 and 0.1 at 14.5. The expected curve (`encoder_training/threshold_kernel.py`, equal to the
paper's `ThresholdMap.pearson`) is within 0.011 of the measured one out to 28 cells, rms 0.006.

No trained encoder that has been through the probe is narrower than about 14.7 cells (att0.5 is
18.2). The docs' floor for trained codes is a 0.9-similarity radius of about 5 cells
(THEORY R5); E4's is 2.7.

### 2.2 Spectrum

`python -m analysis.learn_e4.spectrum_stats --r 7.5 E4 E6 E3 att43` on the
`trained_spectrum.py` output. "Low |j|" is the share of power whose x harmonic on that module
is 0 or 1 (IDEAL_ENCODER section 24's definition; uniform is 3 / lambda).

| Code | Half-width | Effective waves | Low \|j\| share, modules 11 / 12 / 13 | k(792, 0) | k(143, 0) | Largest k beyond 22.5 cells |
|---|---|---|---|---|---|---|
| E4 | 7.08 | 3,337 | 0.28 / 0.26 / 0.24 | 0.017 | 0.023 | 0.076 |
| E6 (r 5) | 4.73 | 3,720 | 0.27 / 0.25 / 0.24 | -0.011 | 0.011 | 0.074 |
| E3 (r 10) | 9.44 | 2,975 | 0.27 / 0.26 / 0.23 | -0.012 | 0.025 | 0.077 |
| att0.5 s43 | 18.69 | 644 | 0.68 / 0.42 / 0.61 | 0.647 | 0.326 | 0.702 at (0, 786) |

The script reproduces section 24's numbers for the r 16 ideal and att0.5 exactly.

### 2.3 Probe

`analysis/learn_e4/run_probe.sh SET=base`, summarised by `python -m analysis.learn_e4.probe_summary
$CLS_RUNS/results/learn_e4/probe_base`. K = 5, one recall step, Hebbian storage, 20-cell
arenas, mean and range over scaffold seeds 0, 1 and 2.

| Code | Region | Direction error | Within 45 degrees | Exact | Basin | Continuous reach | Dead goals at K = 20 |
|---|---|---|---|---|---|---|---|
| E4, alpha 1 | whole | 28.9 (24.7-33.3) | 0.81 | 0.90 | 13.6 | 0.89 (0.84-0.92) | 0.06 |
| E4, alpha 1 | corner | 29.2 (24.7-34.0) | 0.80 | 0.90 | 13.7 | 0.87 | 0.06 |
| E4, alpha 0.95 | whole | 16.9 (15.0-18.9) | 0.91 | (n/a) | (n/a) | 0.95 (0.92-0.97) | 0.00 |
| E4, alpha 0.95 | corner | 17.5 (16.4-19.9) | 0.90 | (n/a) | (n/a) | 0.93 | 0.00 |
| att0.5 s43, alpha 1 | whole | 7.8 (7.5-8.1) | 0.99 | 0.95 | 25.6 | 0.98 | 0.04 |
| att0.5 s43, alpha 1 | corner | 6.6 | 1.00 | 0.94 | 21.8 | 0.98 | 0.04 |

- On this probe E4 looks worse than att0.5, although it is the better agent code
  (EMBED_WIDTH section 2). The probe scores direction at every cell of a 20-cell arena, and
  E4's recall direction holds only to about 1.8 half-widths (13 cells); the forward-difference
  readout adds an offset that scales as 1 / width (EMBED_WIDTH section 3). So trained codes are
  compared with E4's row, not att0.5's.
- At alpha below 1 recall moves the current code a step toward the stored one instead of
  settling on it, so exact retrieval and basin do not apply (they read 0.02 and 1.0). Direction,
  reach and dead goals do.

### 2.4 Agent

From EMBED_WIDTH section 8.3, held-out protocol at goal radius 0.5:

| Seed | ACC | P | Path ratio | In-training steps |
|---|---|---|---|---|
| 42 | 0.974 +- 0.025 | 0.975 | 1.58 | 15.1 |
| 43 | 0.999 +- 0.001 | 0.997 | 1.46 | 16.7 |

Seed 42's shortfall is one corner arena whose goal it never found.

## 3. What earlier work says

From docs/EXPERIMENTS_IDEAL_ENCODER.md and docs/EXPERIMENTS_UNIQUE_RADIUS.md:

- Gradient descent with within-patch pair losses gets the near field and misses the far field.
  att0.5 matches the r 16 ideal's half-width and effective waves (661 against 758) but puts
  62-69% of its power on the lowest module harmonics, so it aliases at 0.65-0.70 at the
  one-module shifts 143, 780, 792, 924 and 936 cells (section 24). Section 27 traced this to
  the network's bias toward smooth functions, not to the input. No output form moved it
  (sections 27-30).
- With cross-environment pairs withheld, no pair in the loss is more than about 70 cells apart.
  The rate term is the only far-field constraint.
- IdealNet, a trainable integer-frequency layer, fails as a search problem: integer rows are
  isolated minima (sections 11-17).
- Nobody had fitted a network directly to an ideal code's outputs. Section 19's regression used
  a frozen random layer and its readout memorised positions.
- Free ReLU outputs collapse to a few units. The rank profile with homeostasis keeps them
  alive (section 28). Without mean removal the far target 0 needs disjoint supports.
- The input bump attenuates the high module harmonics that the ideal spreads its waves over. At
  bump 0.25 a module harmonic with |j|^2 = 36 reaches the input at 3e-4 of its strength and
  |j|^2 = 72 at 1e-7. At bump 0.10 they are 0.28 and 0.077.
- Only the near radius moves a trained code's half-width much: in an old recipe without the
  rate term, radius 2 and 3 gave 6.5 and 9.3 cells (never probed).

## 4. Stages

| Stage | What | Where |
|---|---|---|
| 0 | E4 baselines: probe, spectrum | `run_probe.sh SET=base`, `run_spectrum.sh E4=...` |
| 1 | Fit networks directly to E4 (control) | `run_distill.sh`, `$CLS_RUNS/sweeps/learn_e4_distill` |
| 2 | Contrastive loss at E4's form, radius 4-12 (claim); tanh control; E4-kernel target (bound) | waves `w73_e4_radius`, `w74_tanh_radius`, `w75_e4_kernel` |
| 3 | Multiplicative network with the best Stage 2 loss | after Stage 1-2 |
| 4 | Agent runs with the best encoders, seeds 42 and 43, plus att0.5 in this configuration | after Stage 2-3 |

### 4.1 Code

- `encoder_training/threshold_kernel.py`: E4's expected similarity against distance, torus
  distances.
- `encoder_training/models.py`: `output_center` for the rank outputs (each code's mean removed
  before the unit norm, which for the rank profile is one constant, as E4 subtracts
  m_theta; homeostasis counts units above the centred floor). `SigmaPiNet`, the multiplicative
  network: hidden unit k is the product over modules of a linear readout of that module's block
  of the grid code, then a linear mix to 1024 units.
- `encoder_training/train.py`: `--graded_kernel`, `--output_center`, `--encoder_type sigma_pi`.
- `encoder_training/train_distill.py`: regress an encoder's standardised pre-activations onto E4's
  units before the threshold, trained on sm50 patches, scored on positions in no patch.
- `analysis/learn_e4/`: `run_probe.sh`, `run_distill.sh`, `spectrum_stats.py`.
- `analysis/hopfield_probe/trained_spectrum.py` takes `LABEL=SPEC` for any encoder.
- Tests: `encoder_training/tests/test_learn_e4.py`.

### 4.2 Waves

All built from w52's att0.5 arm (sm50 patches, batch 4096, lr 3e-4, 1000 epochs, rate 0.5,
attract 0.5, repel 1, bump 0.25, 4 x 256 GELU, 1024 units).

- `w73_e4_radius`: output `relu_rank_homeo` at 26.2% with `output_center`, gain 1; radius 4, 6,
  8, 10, 12; seeds 43 and 44.
- `w74_tanh_radius`: att0.5 itself at radius 6, 8, 10; seed 43.
- `w75_e4_kernel`: w73's form at radius 8 with every pair targeting E4's kernel and
  cross-environment pairs included; seeds 43 and 44.

Jobs run from code snapshots `$CLS_RUNS/code/le4_stage0` (649e9b4) and `le4_stage12` (d3c07ab).
Waves were submitted with `PYTHONPATH=<snapshot> python -P -m encoder_training.sweep_ecp <wave>`
so that the job scripts `cd` into the snapshot.

## 5. Results

### 5.1 Stage 1: fitting networks directly to E4

`encoder_training.train_distill`, seed 43, 72,000 steps at batch 4096 with lr 3e-4 decayed to
5%, trained on sm50 patches (10% of the scaffold). R^2 is of the standardised pre-activations
against E4's units before the threshold; "held out" is positions in no training patch. The
screen columns (`analysis.learn_e4.screen`) are over random scaffold positions, 90% of them
never trained on. Results in `$CLS_RUNS/sweeps/learn_e4_distill/` and
`$CLS_RUNS/results/learn_e4/screen_distill.json`.

| Network | Bump | R^2 train | R^2 held out | Half-width | Similarity at 7.2 / 10.6 / 14.5 cells | Far pairs above 0.25 | Similarity at 792 / 143 cells |
|---|---|---|---|---|---|---|---|
| MLP 4 x 256 (att0.5's) | 0.25 | 0.18 | -0.93 | 12.2 | 0.76 / 0.58 / 0.39 | 0.0028 | 0.58 / 0.28 |
| MLP 4 x 256 | 0.10 | 0.02 | -0.92 | 12.5 | 0.76 / 0.59 / 0.43 | 0.0041 | 0.75 / 0.59 |
| MLP 4 x 1024 | 0.25 | 0.82 | -0.93 | 9.9 | 0.67 / 0.46 / 0.27 | 0.0014 | 0.33 / 0.08 |
| Multiplicative, 4096 products | 0.25 | 0.29 | -0.87 | 9.3 | 0.63 / 0.42 / 0.24 | 0.0029 | 0.67 / 0.52 |
| Multiplicative, 4096 products | 0.10 | 0.66 | -0.64 | 10.3 | 0.68 / 0.48 / 0.30 | 0.0016 | 0.52 / 0.35 |
| E4 | | | | 7.2 | 0.50 / 0.25 / 0.10 | 0.0000 | 0.02 / 0.02 |

- No network reproduces E4 even when given E4's units as the target. The best half-width is
  9.3 cells and every network keeps the one-module revival aliases (0.33-0.75 at 792 cells,
  E4 0.02).
- Off the training patches no MLP's units correlate with E4's (held-out code cosine 0.02-0.03).
  The MLPs' own similarity curves are the same on and off the patches, so they generalise a
  code, just not E4's.
- att0.5's network cannot fit E4's narrow curve even on its training positions: similarity 0.59
  at 10 cells against E4's 0.28. The 4 x 1024 MLP fits the training positions (0.36) and
  reverts to a wider code off them (0.51).
- The multiplicative network is the only one whose units partly generalise (held-out R^2 -0.64,
  code cosine 0.11 at bump 0.10). The narrower bump helps it fit (train R^2 0.66 against 0.29).
  It is the narrowest code but aliases most at 143 and 792 cells. A product unit with a low
  harmonic on one module survives a shift that moves only that module.
- 4096 real product units only just contain E4: one plane wave cos(t1 + t2 + t3) is four real
  three-way products, and E4 has 512 frequencies (cos and sin share eight products, so
  512 x 8 = 4096). A complex product unit, one plane wave per unit, is the obvious next form.

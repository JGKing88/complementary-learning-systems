# Learning Agent-HaSH's embedding

Started 2026-12-02. Branch `worktree-learn-e4-embedding`.

Agent-HaSH (run `navigate_embw_E4a95m2p_gseh`) reads its place code from E4, the thresholded
ideal code (`ideal_threshold`, r 7.5 cells, threshold 0.64 SD, 26.2% of 1024 units active, each
code's mean removed, unit norm). E4 is built analytically from the grid phases. The question is
whether a network trained with the project's contrastive loss learns a code equivalent to it.

## 0. Status

Finished 2026-12-03. Every stage of the plan ran; nothing is still running.

- The claim loss learns E4's near curve and not its far field. At radius 4.5, att0.5's recipe
  with E4's output form gives half-width 7.48 (E4 7.19) and similarity within 0.04 of E4's out to
  28 cells, on both seeds (section 5.2). On the Hopfield probe its direction accuracy is within
  E4's seed spread; exact retrieval (0.79-0.84 against 0.90) and dead goals at high load fall
  short (5.2.1). It keeps one-module revival aliases (0.66 against 0.02) and twice E4's share of
  power on each module's lowest harmonics (5.2.2). No radius, output form, bump or rate term (up
  to 8x, 5.2.3) removes the aliases.
- Multiplicative networks under the claim loss drop a module outright (revival 0.98 at 143
  cells), because two modules already tell apart every position in a 50-cell patch (5.3).
- Fitted directly to E4's units, complex products learn E4 exactly from 40-47% of the scaffold:
  code cosine 0.993 on positions never trained on, every screen number and the probe row equal
  to E4's (5.1.1, 5.2.1). They fail at 20% or less, and the MLP fails at 47%.
- With that network and coverage, no pair loss reaches E4: not the claim, not binary pairs with
  cross-environment negatives, not E4's own kernel on every pair (revivals 0.56-0.96, 5.4). The
  alias displacements are about 1% of pairs, too few for a pair loss to remove them.
- In the agent (paper run's configuration, seeds 42 and 43, held-out protocol; section 5.5):
  the distilled E4 scores ACC 0.992 and 0.992 against E4's 0.974 and 0.999. The claim encoder
  scores 0.974 and 0.949, with more partly solved arenas and slightly longer paths. att0.5, the
  existing trained encoder, scores 0.973 and 0.993 with shorter paths than E4 (1.34-1.42 against
  1.46-1.58).
- Answer: E4 can be learned by a network, but not with the contrastive loss. The contrastive loss
  gives E4's near curve, E4-level probe direction and near-E4 navigation, and not E4's far field.
  A multiplicative network trained on E4's units from 40-47% of the scaffold gives E4 itself,
  far field, probe and agent included. For navigation in this configuration, E4's far field
  is not what the agent needs most: att0.5, wide and aliased, does as well.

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
| 3 | Multiplicative networks with the claim loss | wave `w76_e4_sigma_pi` |
| 4 | Agent runs with the best encoders, seeds 42 and 43, plus att0.5 in this configuration | branch `le4-agent`, section 4.3 |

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
- `w73b_e4_radius`: w73 at radius 4.5 and 5, which bracket E4's half-width.
- `w75_e4_kernel`: w73's form at radius 8 with every pair targeting E4's kernel and
  cross-environment pairs included; seeds 43 and 44. The first pair ran on node3804, whose GPUs
  fail CUDA initialisation while the job exits 0; resubmitted from `le4_stage2c`. `sweep_ecp`
  now excludes that node by default (`--exclude`).
- `w76_e4_sigma_pi`: w73's loss and form with complex products (1024 units, bump 0.10 and
  0.25), real products (4096, bump 0.10) and att0.5's MLP at bump 0.10, radius 4 and 5; seed 43.

Jobs run from code snapshots `$CLS_RUNS/code/le4_stage0` (649e9b4), `le4_stage12` (d3c07ab),
`le4_stage3` (d2a8e28) and `le4_distill_cov` (780fe37).
Waves were submitted with `PYTHONPATH=<snapshot> python -P -m encoder_training.sweep_ecp <wave>`
so that the job scripts `cd` into the snapshot.

### 4.3 Agent runs

The paper run is commit 78cb61b. Branch `le4-agent` is that commit plus this branch's
`encoder_training/models.py` and `config.py` (new output form, sigma-pi networks; the diff from
78cb61b only adds code) and three launcher variables in `hopfield_nav/run_embed_width.sh`: a
WIDTHS entry `tag=PATH` trains on any encoder checkpoint, `FWHM` sets the input bump, `EXCLUDE`
(default node3804). Everything else is the paper run's command (`RECIPE=se_b8_lr1_h100 GEN=1
UPDATES=1000 ALPHA=0.95 MULTISTEP=2 PANORAMA=1.0`), followed by the same held-out job. Gain
does nothing to a rank output, but the agent sets the Hopfield beta from it, so it stays 100.

    REPO=$CLS_RUNS/code/le4_agent_a17dc2a PREFIX=le4 RECIPE=se_b8_lr1_h100 GEN=1 UPDATES=1000 \
      ALPHA=0.95 MULTISTEP=2 PANORAMA=1.0 PARTITION=ou_bcs_normal,pi_evelina9 TRAIN_TIME=8:00:00 \
      [FWHM=0.10] WIDTHS="tag=/path/encoder_final.pt" SUBMIT=1 bash hopfield_nav/run_embed_width.sh

Runs are `$CLS_CKPTS/navigate_le4_<tag>a95m2p_gseh_s<seed>`, held-out results
`$CLS_RESULTS/embed_width/le4_<tag>a95m2p_gseh_s<seed>`.

The runs' `run.json` has an empty `git` field: 78cb61b's manifest code calls git, which a
snapshot does not have, and does not read the snapshot's `GIT_COMMIT`. The commit is in
`$CLS_RUNS/code/le4_agent_a17dc2a/GIT_COMMIT` (le4-agent @ a17dc2a).

| Tag | Encoder | Bump |
|---|---|---|
| d0 | att0.5 (`w52_attract_fwhm/001_att0.5_seed=43`), the reference | 0.25 |
| r45s43 | claim, radius 4.5 (`w73b_e4_radius/000_e4form_r4.5_seed=43`) | 0.25 |
| dspc47 | distilled E4, complex products at 47% (`learn_e4_distill/spc2048_f10_mixsmall_seed=43`) | 0.10 |

## 5. Results

### 5.1 Stage 1: fitting networks directly to E4

`encoder_training.train_distill`, seed 43, 72,000 steps at batch 4096 with lr 3e-4 decayed to
5%, trained on sm50 patches (10% of the scaffold). R^2 is of the standardised pre-activations
against E4's units before the threshold; "held out" is positions in no training patch. The
screen columns (`analysis.learn_e4.screen`) are over random scaffold positions, 90% of them
never trained on. Results in `$CLS_RUNS/sweeps/learn_e4_distill/` and
`$CLS_RUNS/results/learn_e4/screen_distill.json`.

The complex rows are arms 5-8 of `run_distill.sh` (screens in `screen_b.json`, `screen_c.json`).

| Network | Bump | R^2 train | R^2 held out | Half-width | Similarity at 7.2 / 10.6 / 14.5 cells | Far pairs above 0.25 | Similarity at 792 / 143 cells |
|---|---|---|---|---|---|---|---|
| MLP 4 x 256 (att0.5's) | 0.25 | 0.18 | -0.93 | 12.2 | 0.76 / 0.58 / 0.39 | 0.0028 | 0.58 / 0.28 |
| MLP 4 x 256 | 0.10 | 0.02 | -0.92 | 12.5 | 0.76 / 0.59 / 0.43 | 0.0041 | 0.75 / 0.59 |
| MLP 4 x 1024 | 0.25 | 0.82 | -0.93 | 9.9 | 0.67 / 0.46 / 0.27 | 0.0014 | 0.33 / 0.08 |
| Multiplicative, 4096 products | 0.25 | 0.29 | -0.87 | 9.3 | 0.63 / 0.42 / 0.24 | 0.0029 | 0.67 / 0.52 |
| Multiplicative, 4096 products | 0.10 | 0.66 | -0.64 | 10.3 | 0.68 / 0.48 / 0.30 | 0.0016 | 0.52 / 0.35 |
| Complex products, 1024 | 0.25 | 0.38 | -0.89 | 8.5 | 0.60 / 0.37 / 0.20 | 0.0026 | 0.64 / 0.49 |
| Complex products, 1024 | 0.10 | 0.71 | -0.66 | 9.5 | 0.66 / 0.44 / 0.26 | 0.0016 | 0.55 / 0.35 |
| Complex products, 1024, lr 1e-3 | 0.10 | 0.82 | -0.58 | 9.1 | 0.63 / 0.40 / 0.22 | 0.0010 | 0.50 / 0.35 |
| Complex products, 2048 | 0.10 | 0.90 | -0.65 | 9.1 | 0.63 / 0.41 / 0.23 | 0.0011 | 0.49 / 0.31 |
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
  512 x 8 = 4096). A complex product unit is one plane wave when its module tables are
  harmonics, so 512 complex units contain E4 exactly.
- Complex units fit the training positions almost exactly and still do not transfer. At 2048
  units the training code cosine is 0.92 and similarity at 10 cells is 0.29 (E4 0.28); off the
  patches the cosine is 0.11 and similarity at 10 cells is 0.46. Learning rate 1e-3 and twice
  the units change nothing. The function class contains E4 and the fit on 10% of positions does
  not pick it out, so the limit is what 118 patches determine, not what the network can
  represent. Section 5.1.1 confirms it: at 47% coverage the same network learns E4 exactly.

#### 5.1.1 Coverage

Arms 9-14 of `run_distill.sh` (jobs 31361962, 31369487), screens in `screen_distill_cov.json`
and `screen_w78.json`. Held out is
still positions in no patch (53% of the scaffold at 47% coverage, 30% at 70%).

| Network | Mix (patches) | Coverage | R^2 held out | Code cosine held out | Half-width | RMS to E4 | Far > 0.25 | Max revival |
|---|---|---|---|---|---|---|---|---|
| Complex products 2048, bump 0.10 | sm50 (118 x 50) | 10% | -0.65 | 0.11 | 9.13 | 0.111 | 0.0011 | 0.49 |
| same | mix2 (9 x 200, 24 x 100) | 20% | -0.20 | 0.27 | 8.73 | 0.107 | 0.0006 | 0.32 |
| same | sm50x236 (236 x 50) | 20% | 0.09 | 0.40 | 7.72 | 0.042 | 0.0003 | 0.29 |
| same | sm50x470 (470 x 50) | 40% | 0.93 | 0.94 | 6.99 | 0.008 | 0 | 0.04 |
| same | mixsmall (12 x 200, 40 x 100, 200 x 50) | 47% | 0.996 | 0.993 | 7.16 | 0.005 | 0 | 0.02 |
| same | mixtop_xxl (73 patches, 100-200) | 70% | 1.000 | 0.997 | 7.17 | 0.006 | 0 | 0.02 |
| MLP 4 x 1024, bump 0.25 | mixsmall | 47% | -0.67 | 0.11 | 10.26 | 0.149 | 0.0002 | 0.19 |
| E4 | | | | | 7.19 | 0.006 | 0 | 0.02 |

- A network learns E4. Complex products trained on 47% of the scaffold reproduce E4's units on
  positions they never saw (R^2 0.996, code cosine 0.993) and every screen number with them:
  half-width 7.16, far pairs above 0.25 none, p99 0.080, revivals 0.02. This is the first
  network in the project to learn an ideal code exactly, far field included.
- The MLP does not, at the same coverage. It fits a wider code (half-width 10.3) whose units are
  unrelated to E4's off the patches. The product form is necessary.
- Coverage decides it, between 20% and 40%. Arms 13-14 use 50-cell patches only: 470 of them
  (40%) give code cosine 0.94 off the patches and revivals 0.03-0.04; 236 (20%) give 0.40. At
  20%, many small patches beat a few large ones (0.40 against mix2's 0.27), so patch count
  helps, but no 20% layout identifies E4.
- So the obstacle for the claim is neither representation nor bump: products at bump 0.10 can
  hold E4 and find it from 40-47% of the scaffold. Stage 1's target is E4's units at every
  position; the claim loss sees only pairs inside a patch. Section 5.4 gives pair losses the
  same network and coverage.

### 5.2 Stage 2: the contrastive loss at E4's output form

Waves `w73_e4_radius`, `w73b_e4_radius` and `w74_tanh_radius`, scored with
`analysis.learn_e4.screen` and merged with `analysis.learn_e4.screen_table` (seed mean, range in
brackets). "RMS to E4" is over E4's curve out to 28 cells. "Max revival" is the largest
similarity over the six one-module shifts. Screens in `$CLS_RUNS/results/learn_e4/screen_*.json`.

| Encoder | Seeds | Half-width | RMS to E4 | k(7.2) | Far > 0.25 | Far p99 | Max revival |
|---|---|---|---|---|---|---|---|
| E4 | | 7.19 | 0.006 | 0.50 | 0 | 0.080 | 0.02 |
| E4 form, radius 4 | 2 | 6.41 [6.39, 6.43] | 0.040 | 0.43 | 0.0029 | 0.115 | 0.71 |
| E4 form, radius 4.5 (= 5) | 2 | 7.48 [7.48, 7.48] | 0.017 [0.016, 0.018] | 0.53 | 0.0033 | 0.122 | 0.66 |
| E4 form, radius 6 | 2 | 8.88 [8.83, 8.93] | 0.082 | 0.63 | 0.0040 | 0.136 | 0.69 |
| E4 form, radius 8 | 2 | 10.71 [10.67, 10.75] | 0.161 | 0.72 | 0.0051 | 0.161 | 0.75 |
| E4 form, radius 10 | 2 | 12.18 [11.94, 12.43] | 0.221 | 0.78 | 0.0065 | 0.199 | 0.60 |
| E4 form, radius 12 | 2 | 13.82 [13.74, 13.90] | 0.280 | 0.82 | 0.0060 | 0.185 | 0.72 |
| tanh (att0.5's output), radius 6 | 1 | 8.34 | 0.059 | 0.58 | 0.0042 | 0.140 | 0.64 |
| tanh, radius 8 | 1 | 10.45 | 0.150 | 0.69 | 0.0051 | 0.156 | 0.69 |
| tanh, radius 10 | 1 | 12.12 | 0.217 | 0.75 | 0.0052 | 0.167 | 0.70 |
| att0.5 (tanh, radius 20) | 1 | 18.52 | 0.407 | | 0.0073 | 0.211 | 0.65 |
| Bound: E4's kernel as target, radius 8, cross-env pairs in | 2 | 8.43 [8.41, 8.44] | 0.078 | 0.59 | 0.0027 | 0.110 | 0.65 |

- The claim loss matches E4's near curve. At radius 4.5 the similarity at 2.7 / 7.2 / 10.6 /
  14.5 cells is 0.90 / 0.53 / 0.26 / 0.09 against E4's 0.90 / 0.50 / 0.25 / 0.10, the half-width
  is 7.48 cells (the criterion is 7.2 +- 0.7), the largest deviation out to 28 cells is 0.036-0.038
  (at 7-9 cells; the criterion is 0.05) and the two seeds agree to 0.002 in RMS. That is
  level 1 of section 1 for the near field.
- The radius sets the width and the output form does not: half-width rises about 1.1 cells per
  unit of radius, and tanh gives the same curve as E4's form at matched radius (within 0.5 cells).
- The far field does not match. Every trained code keeps one-module revival aliases (0.60-0.75,
  E4 0.02) and about 0.3% of far pairs above 0.25 (E4 none), at every radius and with either
  output. Within-patch pairs never contain these displacements, so nothing in the claim loss
  acts on them; only the rate term reaches across patches (wave `w77_e4_rate` raises it).
- Supervising the far pairs does not remove the aliases either. The bound arm (`w75`) targets
  E4's kernel on every pair, cross-environment ones included, so pairs at the revival
  displacements are pushed toward 0. It keeps revivals of 0.65 and far pairs above 0.25 at
  0.27%, and its near curve is worse than the claim's at radius 4.5 (RMS 0.078 against 0.017).
  With this network the bound is not an upper bound. That points at the MLP rather than the
  loss, as in IDEAL_ENCODER section 27 (a bias toward low harmonics), and is the case for
  Stage 3.
- Radius 4.5 and 5 are the same arm. The near mask is `dist < radius` on integer offsets, and no
  offset has a squared length between 20 and 25, so both radii select the same pairs and each
  seed trained identically (identical logs). Radii only differ where a sum of two squares falls
  between them.

#### 5.2.1 Hopfield probe

The standard probe (section 2.3), whole scaffold and the 0-500 corner, scaffold seeds 0 1 2.
Results in `$CLS_RUNS/results/learn_e4/probe_w73`, `probe_w73b` (scaffold seed 0) and
`probe_w73b_s12` (seeds 1 and 2).

Means over scaffold seeds, whole scaffold / corner. Dead goals at 1 and 20 stored goals.

| Encoder | Alpha | Direction accuracy | Exact | Basin | Dead at K=1 | Dead at K=20 |
|---|---|---|---|---|---|---|
| E4 | 1 | 0.81 / 0.80 | 0.90 / 0.90 | 13.6 / 13.7 | 0.00 / 0.00 | 0.06 / 0.06 |
| Radius 4, seed 43 | 1 | 0.71 / 0.70 | 0.78 / 0.75 | 11.0 / 10.4 | 0.21 / 0.17 | 0.15 / 0.19 |
| Radius 4, seed 44 | 1 | 0.72 / 0.72 | 0.76 / 0.77 | 10.9 / 10.7 | 0.21 / 0.12 | 0.21 / 0.18 |
| Radius 4.5, seed 43 | 1 | 0.81 / 0.80 | 0.83 / 0.79 | 12.8 / 11.2 | 0.04 / 0.04 | 0.12 / 0.12 |
| Radius 4.5, seed 44 | 1 | 0.82 / 0.82 | 0.84 / 0.83 | 12.5 / 12.2 | 0.04 / 0.00 | 0.11 / 0.07 |
| Distilled E4 (products, 47%) | 1 | 0.79 / 0.78 | 0.90 / 0.90 | 13.7 / 13.6 | 0.00 / 0.04 | 0.06 / 0.04 |
| E4 | 0.95 | 0.91 / 0.90 | | | 0.00 / 0.00 | 0.00 / 0.00 |
| Radius 4, seed 43 | 0.95 | 0.83 / 0.81 | | | 0.00 / 0.04 | 0.10 / 0.12 |
| Radius 4, seed 44 | 0.95 | 0.83 / 0.83 | | | 0.00 / 0.00 | 0.07 / 0.10 |
| Radius 4.5, seed 43 | 0.95 | 0.90 / 0.88 | | | 0.04 / 0.04 | 0.08 / 0.07 |
| Radius 4.5, seed 44 | 0.95 | 0.90 / 0.89 | | | 0.04 / 0.00 | 0.06 / 0.03 |
| Distilled E4 (products, 47%) | 0.95 | 0.91 / 0.90 | | | 0.00 / 0.00 | 0.00 / 0.00 |
| att0.5 | 1 | 0.99 / 1.00 | 0.95 / 0.94 | 25.6 / 21.8 | 0.00 / 0.00 | 0.04 / 0.04 |

The radius-4 code probes worse than E4 at both alphas, with dead goals where E4 has none at
alpha 0.95. Two differences could cause it: the far aliases (a goal dies when one co-stored
competitor crosses cosine 0.25, EXPERIMENTS_HOPFIELD_PROBE section 10.3) and the narrower
half-width (6.4 against 7.2; att0.5, at 18.5, probes better than E4).

Radius 4.5 matches E4's width and separates the two. Its direction accuracy is within E4's seed
spread at both alphas (0.88-0.90 against E4's 0.88-0.93 at alpha 0.95; 0.80-0.82 against
0.76-0.84 at alpha 1). So most of the radius-4 deficit was width. What remains is smaller and
consistent with the far aliases: exact retrieval 0.79-0.84 against 0.90, basin 11.2-12.8 against
13.6, and dead goals of 0.03-0.08 at twenty stored goals where E4 has none at alpha 0.95. By
section 1's level 2 the claim encoder passes on direction and falls short on exact retrieval and
dead goals.

The distilled E4 of section 5.1.1 (`probe_distill_cov`) is the positive control: its row is
E4's to within seed spread on every column, dead goals included. The probe tells the two
codes apart only where they differ, in the far field.

#### 5.2.2 Spectrum

`run_spectrum.sh` job 31365545 on seed 43 of each encoder, then
`python -m analysis.learn_e4.spectrum_stats --r 7.5 E4 att43 le4_r45 le4_r4 le4_tanh6 le4_kern
le4_spc2048` (columns as in section 2.2).

| Code | Half-width | Effective waves | Low \|j\| share, modules 11 / 12 / 13 | k(792, 0) | k(143, 0) | Largest k beyond 22.5 cells |
|---|---|---|---|---|---|---|
| E4 | 7.08 | 3,337 | 0.28 / 0.26 / 0.24 | 0.017 | 0.023 | 0.076 |
| Claim, radius 4.5 | 7.51 | 1,178 | 0.58 / 0.65 / 0.57 | 0.623 | 0.663 | 0.872 at (0, 787) |
| Claim, radius 4 | 6.48 | 1,409 | 0.55 / 0.69 / 0.53 | 0.574 | 0.707 | 0.810 at (0, 786) |
| tanh, radius 6 | 8.36 | 1,044 | 0.67 / 0.61 / 0.54 | 0.584 | 0.621 | 0.863 at (0, 786) |
| Bound (E4's kernel on every pair) | 8.74 | 1,549 | 0.62 / 0.54 / 0.59 | 0.646 | 0.529 | 0.782 at (787, 0) |
| Distilled, complex products 2048 | 8.96 | 3,401 | 0.54 / 0.40 / 0.51 | 0.494 | 0.312 | 0.536 at (787, 0) |
| att0.5 s43 | 18.69 | 644 | 0.68 / 0.42 / 0.61 | 0.647 | 0.326 | 0.702 at (0, 786) |

The near curve matches and the spectrum does not. Every trained code puts 53-69% of its power
on each module's lowest harmonics (E4 24-28%, uniform 23-27%) and has a third of E4's effective
waves. A low harmonic of one module is what survives a shift that moves only that module, so
this is the revival alias seen in the screen. It is the same signature IDEAL_ENCODER section 24
found for att0.5, now at E4's half-width: narrowing the code did not spread its power. The
distilled complex network reaches E4's wave count and still over-weights the low harmonics.
By the section 1 diagnostic the claim found another code with E4's near curve, not E4.

#### 5.2.3 The rate term

Wave `w77_e4_rate`, seed 43, screens `screen_w77_a.json` and `screen_w77_b.json`. The rate term
is the only part of the claim loss that acts across patches, so it is the only one that could
reach the revival displacements.

| Radius | rate_lambda | Half-width | RMS to E4 | Far > 0.25 | Far p99 | Max revival |
|---|---|---|---|---|---|---|
| 4.5 | 0.5 (recipe, w73b) | 7.48 | 0.017 | 0.0033 | 0.122 | 0.66 |
| 4.5 | 1 | 7.68 | 0.028 | 0.0026 | 0.108 | 0.63 |
| 4.5 | 2 | 7.77 | 0.035 | 0.0025 | 0.105 | 0.62 |
| 4.5 | 4 | 7.89 | 0.039 | 0.0025 | 0.103 | 0.62 |
| 6 | 0.5 (w73) | 8.88 | 0.082 | 0.0040 | 0.136 | 0.69 |
| 6 | 1 | 8.94 | 0.088 | 0.0032 | 0.115 | 0.67 |
| 6 | 2 | 8.90 | 0.089 | 0.0029 | 0.115 | 0.66 |
| 6 | 4 | 8.74 | 0.085 | 0.0026 | 0.107 | 0.64 |

Eight times the recipe's rate term lowers the far share by a quarter and the revivals by 0.04
and saturates by rate 2. The aliases stay at 0.62. The half-width widens a little (7.48 to
7.89), so the near-curve match gets worse; the narrowing UNIQUE_RADIUS w19 saw in an older
recipe does not happen here. Under the production constraint no setting of the claim loss
removes the aliases.

### 5.3 Stage 3: multiplicative networks with the claim loss

Wave `w76_e4_sigma_pi`, seed 43, screens in `screen_w76_a.json` and `screen_w76_b.json`.

| Encoder | Bump | Radius | Half-width | RMS to E4 | Far > 0.25 | Far p99 | Max revival |
|---|---|---|---|---|---|---|---|
| E4 | | | 7.19 | 0.006 | 0 | 0.080 | 0.02 |
| Complex products, 1024 | 0.10 | 4 | 5.08 | 0.092 | 0.054 | 0.494 | 0.98 |
| Complex products, 1024 | 0.10 | 5 | 6.00 | 0.059 | 0.040 | 0.445 | 0.96 |
| Complex products, 1024 | 0.25 | 4 | 5.67 | 0.064 | 0.0086 | 0.233 | 0.86 |
| Complex products, 1024 | 0.25 | 5 | 7.34 | 0.047 | 0.0072 | 0.212 | 0.81 |
| Real products, 4096 | 0.10 | 4 | 4.97 | 0.097 | 0.058 | 0.502 | 0.98 |
| Real products, 4096 | 0.10 | 5 | 5.63 | 0.075 | 0.065 | 0.547 | 0.98 |
| MLP 4 x 256 | 0.10 | 4 | 6.37 | 0.041 | 0.0033 | 0.119 | 0.70 |
| MLP 4 x 256 | 0.10 | 5 | 7.47 | 0.017 | 0.0041 | 0.134 | 0.68 |
| MLP 4 x 256 (w73b) | 0.25 | 4.5 | 7.48 | 0.017 | 0.0033 | 0.122 | 0.66 |

- Products make the far field worse, not better. At bump 0.10 they alias at 0.96-0.98 at 143
  cells and put 4-6% of far pairs above 0.25 (the MLP 0.3%). The largest revival is at 143 =
  11 x 13, the period of modules 11 and 13 together: these codes have nearly dropped module 12.
- The reason is the patch. Inside a 50-cell patch two modules already tell every position apart
  (their joint period, 132 to 156 cells, exceeds the patch), so a code that ignores one module
  satisfies every within-patch pair. A product unit can drop a module exactly, by setting that
  module's factor to a constant; an MLP drops one only partly. Nothing in the claim loss asks
  for the third module; only the rate term could (wave `w77_e4_rate`).
- Bump 0.10 changes nothing for the MLP: radius 5 at bump 0.10 is the radius 4.5 code at bump
  0.25 to within 0.01 everywhere. The MLP does not use the high harmonics the wider bump hides.
- The plan's Stage 3 premise was that products would remove the aliases because one complex unit
  is one E4 wave. Under within-patch pairs they are free not to be, and they are not.

### 5.4 Pair losses with the network and coverage that carry E4

Wave `w78_e4_products_cov`: 2048 complex products at bump 0.10 (the network of section 5.1.1),
E4's output form, seed 43, screens in `screen_w78.json`. mixsmall is the 47% mix on which
distillation recovers E4; sm50x470 is 40% in 50-cell patches.

| Arm | Loss | Mix | Half-width | RMS to E4 | k(14.5) | Far > 0.25 | Far p99 | Revival 792 / 143 |
|---|---|---|---|---|---|---|---|---|
| claim_mixsmall | claim (binary, radius 5, cross-env withheld) | mixsmall | 10.55 | 0.199 | 0.40 | 0.023 | 0.336 | 0.75 / 0.79 |
| claim_sm50x470 | claim | sm50x470 | 6.03 | 0.064 | 0.12 | 0.072 | 0.596 | 0.65 / 0.96 |
| xenv_mixsmall | binary, radius 5, cross-env negatives allowed | mixsmall | 12.42 | 0.224 | 0.42 | 0.019 | 0.324 | 0.73 / 0.69 |
| kernel_mixsmall | E4's kernel on every pair | mixsmall | 7.33 | 0.148 | 0.32 | 0.012 | 0.263 | 0.59 / 0.56 |
| kernel_sm50 | E4's kernel on every pair | sm50 (10%) | 8.31 | 0.118 | 0.28 | 0.0048 | 0.188 | 0.69 / 0.60 |
| Distilled (section 5.1.1) | E4's units | mixsmall | 7.16 | 0.005 | 0.09 | 0 | 0.080 | 0.02 / 0.02 |
| E4 | | | 7.19 | 0.006 | 0.10 | 0 | 0.080 | 0.02 / 0.02 |

- No pair loss reaches E4 with the network and coverage that distillation needs. Every arm keeps
  revivals of 0.56-0.96 and 1-7% of far pairs above 0.25, worse than the MLP with the claim loss
  (0.3%).
- Far negatives do not fix it. Allowing cross-environment pairs puts negatives at every
  displacement, revivals included, and the revivals stay at 0.69-0.73.
- E4's own kernel on every pair does not fix it either (0.56-0.59), and it leaves a long tail
  (similarity 0.32 at 14.5 cells against E4's 0.10). Pairs near a revival displacement are about
  1% of random pairs, so their share of a pair loss is diluted about a hundredfold. Regressing
  E4's units constrains every position directly, and that converges.
- With 200-cell patches in the mix (mixsmall) the claim code no longer drops a module outright
  (revival at 143 falls from 0.96 to 0.79), since those patches contain the 132-156 cell shifts,
  but it widens to 10.6 cells and its far field gets worse.
- The claim's limit is therefore the pair signal itself, not the network, the bump, the coverage
  or the production constraint. A pair loss that reached E4 would need pairs aimed at the alias
  family (the one-module shifts), which uses knowledge of the modules that E4 builds in and the
  pair losses here do not have.

### 5.5 Stage 4: the agent

Agent-HaSH trained from scratch in the paper run's configuration (section 4.3) on each encoder,
seeds 42 and 43, then scored with the held-out protocol (EMBED_WIDTH section 1.4: 8 evaluation
seeds, 5 fresh arenas each, goal radius 0.5). `python -m analysis.learn_e4.agent_summary`; ACC is
mean +- sem over the 8 evaluation seeds. In-training columns are the last four evaluations with
no distractors.

| Encoder | Seed | ACC | P | Path ratio | In-training steps | First success 1.0 | Evaluation seeds with an arena below 0.9 |
|---|---|---|---|---|---|---|---|
| E4 (paper run) | 42 | 0.974 +- 0.025 | 0.975 | 1.58 | 15.1 | u275 | 1 (seed 8, one arena never found) |
| E4 (paper run) | 43 | 0.999 +- 0.001 | 0.997 | 1.46 | 16.7 | u150 | 0 |
| att0.5 | 42 | 0.973 +- 0.018 | 0.997 | 1.42 | 11.1 | u150 | 2 |
| att0.5 | 43 | 0.993 +- 0.007 | 0.998 | 1.34 | 11.9 | u150 | 1 |
| Claim, radius 4.5 | 42 | 0.974 +- 0.013 | 0.989 | 1.62 | 14.6 | u175 | 2 |
| Claim, radius 4.5 | 43 | 0.949 +- 0.029 | 0.962 | 1.65 | 20.0 | u175 | 4 (seed 8, one arena never found) |
| Distilled E4 (products, 47%, bump 0.10) | 42 | 0.992 +- 0.005 | 0.979 | 1.54 | 17.3 | u225 | 1 (seed 8, the same arena, 0.78) |
| Distilled E4 (products, 47%, bump 0.10) | 43 | 0.992 +- 0.005 | 0.992 | 1.61 | 19.0 | u125 | 1 (seed 8, the same arena, 0.82) |

- att0.5 already does as well as E4 here. Its ACC is within E4's two seeds (0.973 and 0.993
  against 0.974 and 0.999), P is higher, and its paths are shorter (path ratio 1.34-1.42 against
  1.46-1.58, 11-12 steps against 15-17). In this configuration E4 is not a better embedding
  for the agent than att0.5's; it is a different one, narrow and alias-free.
- The claim encoder learns to navigate as fast as E4 (success 1.0 by update 175) and seed 42
  matches E4's seed 42 exactly in ACC. Seed 43 is lower (0.949) and the claim runs have more
  partly solved arenas (six seeds with an arena below 0.9 across both runs, against one for E4),
  with paths slightly longer than E4's. That matches the probe: direction like E4's, a few more
  dead goals. By section 1's level 3 it is close to E4 and not within E4's spread on seed 43.
- Evaluation seed 8 has an arena that E4 seed 42 and claim seed 43 never solve and att0.5
  solves. It is one arena, so it says little about any encoder.
- The distilled E4 drops into the agent. ACC 0.992 on both seeds, inside E4's two seeds, and its
  only weak arena is the evaluation-seed-8 one. Its paths are a little longer than E4's
  (1.54-1.61 against 1.46-1.58, 17-19 steps against 15-17); it reads bump 0.10 instead of
  0.25, which also changes the scaffold the memory stores. A learned network can stand in for
  the hand-built E4 in Agent-HaSH.

### 5.6 Sparsity

`python -m analysis.learn_e4.sparsity` (2026-12-03), 20,000 random scaffold positions, 50 random
20 x 20 arenas; results in `$CLS_RESULTS/learn_e4/sparsity.json` and `sparsity_att05.json`.
Rates are each code with its floor removed (E4: the rectified drive); att0.5's tanh code has no
floor, so its on-units count as active. TR is Treves-Rolls sparseness.

| | E4 | Claim r4.5, s43 / s44 | Distilled E4 | att0.5 |
|---|---|---|---|---|
| Active units per code | 26.2% +- 1.3% | 26.2%, exact | 26.2%, exact | 49.9% on |
| Population TR | 0.157 | 0.157 / 0.157 | 0.157 | 0.454 |
| Unit active share, p5-p95 (min-max) | 23.7-28.6% (22.0-31.6) | 23.9-28.4 / 23.8-28.8% | 23.7-28.6% (21.9-31.5) | 43-57% (38-62) |
| Dead (under 1%) / saturated (over 50%) units | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 509 |
| Lifetime TR | 0.157 | 0.157 / 0.157 | 0.157 | 0.455 |
| Units active anywhere in a 20 x 20 arena | 891 | 785 / 784 | 896 | 826 |
| Fields per active unit in an arena (one-field share) | 1.28 (74%) | 1.16 / 1.15 (86%) | 1.37 (70%) | 1.06 (95%) |
| Field area in an arena, median / mean (cells) | 60 / 95 | 85 / 118 | 51 / 87 | 261 / 234 |
| Shared active units: far pairs / chance / at the 792 shift | 70 / 70 / 74 | 70 / 70 / 187 | 70 / 70 / 74 | 256 / 255 / 394 |

- Population and lifetime sparsity match E4. The rank output fixes 268 of 1024 units active in
  every code (E4 varies by 1.3 points around the same mean) with E4's graded profile, so both
  TRs are 0.157. Homeostasis spreads use over units as evenly as E4's random rotation does: no
  dead or saturated units and the same 5-95% range.
- Single units differ. In an arena the claim's units have fewer, larger fields than E4's
  (median 85 cells against 60; 86% single-field against 74%), and 12% fewer units are active
  anywhere in a given arena. The near curve matches anyway, so the population kernel does not
  pin down field size; nothing measured here explains the difference. The distilled E4 is
  close to E4, slightly finer (51 cells), as it reads bump 0.10.
- The alias appears as active-set overlap. Random far pairs share the chance number of active
  units (70) in every code, but the claim code shares 187 of its 268 active units with the
  position 792 cells away, against 74 for E4 and the distilled E4.
- att0.5 is a dense binary code: half its units on in every code, fields covering most of an
  arena, and half its units on at more than half of all positions.

## 6. Open items

- Pairs aimed at the alias family. Section 5.4 explains the pair losses' failure by dilution:
  revival displacements are about 1% of pairs. Sampling extra negative pairs at the one-module
  shifts (multiples of 132, 143 and 156 cells per axis) would test that directly. It needs
  cross-environment pairs and knowledge of the module periods, so it is outside the claim.
- The distillation coverage threshold lies between 20% and 40% of the scaffold. Where exactly,
  and whether it moves with the number of units, is not measured.
- The claim encoder ran on one encoder seed (43) in the agent. Seed 44 gave the same screen and
  probe numbers, so a second agent pair on it would mostly measure agent-seed spread.
- att0.5 matches E4 in the agent with shorter paths (section 5.5). Whether a narrow, alias-free
  code helps anywhere the agent is tested (more stored goals, larger arenas) is the question
  that would make learning E4's far field worth more effort.

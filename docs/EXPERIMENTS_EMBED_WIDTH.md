# Embedding width against navigation

Started 2026-11-24. The paper's embedding section sets the code's half-width
by a rule, w = E/k, with E the longest distance in the environment. The
question here was whether w = E/6 navigates with the actual Agent-HaSH, since
E/6 at 26% active is the setting that puts ventral CA3 on the family of codes.
It grew into a test of a new model configuration: recall with alpha below 1,
one copy of q in the policy input, the distal panorama, and a faster training
recipe.

Branch `worktree-embedding-paper-section`, worktree
`.claude/worktrees/embedding-paper-section`. Section 12 lists commands and
files.

## 0. Where things stand (2026-12-01)

- E/6 navigates. With d0_base's recipe it reaches held-out goals 95 to 97% of
  the time, against 99.6% for d0_base, with paths about twice the straight
  line. E/4 and E/3 reach 99.8 to 100%. The reduced draft's rule was changed
  from E/4 to E/6 on that basis (commit `7165e91`).
- E/6's failures are all far starts. The recall direction is reliable only
  within about 1.5 w of the goal, and the readout's constant offset is what
  cuts that short of 2.3 w.
- Alpha below 1 removes the offset on the probe but did not help the E/6
  agent. The direction it adds is too faint for the policy to use.
- Changing three things at once (alpha 0.95, q fed once, panorama) on fixed
  arenas made the agents slow to learn to follow the memory. No single change
  and no pair does this. The delay compounds.
- Training on generated arenas (new placement, walls and goals every update)
  with the sample-efficient recipe works. The known-good configuration scores
  0.989 to 0.998 there at a sixth of d0_base's episodes.
- The preferred configuration (E/4 at 26%, alpha 0.95, q once, panorama,
  generated arenas, 100-step sample-efficient recipe) scores 0.962 and 0.974,
  with near-full success on interior goals and its losses on wall and corner
  goals. Its paths are about four steps longer than the anchor's.
- Feeding the policy a second q channel, read after two recall steps, fixes
  that. With the panorama it scores 0.974 and 0.999 (0.999 on the first seed
  without its one never-found corner arena), path ratio 1.58 and 1.46; without
  the panorama 0.992 and 0.995, path ratio 1.39 and 1.42. Both match or beat
  the anchor (0.989, 0.992, path 1.51, 1.56) and learn at its pace.
- Every held-out number here uses goal radius 0.5, the Cosyne controls'
  criterion. The agents train at radius 1.0.

## 1. Setup

### 1.1 Encoders

The agent takes its embedding from `--encoder_checkpoint`. d0_base's is a
trained MLP on the grid code (`sweeps/w52_attract_fwhm/001_att0.5_seed=43`):
1024 units, tanh at gain 100, so a sign code with about half its outputs
positive. It has no r or threshold. Its measured half-width is 18.2 cells,
0.64 E.

The test encoders are a new type, `ideal_threshold`
(`analysis/hopfield_probe/ideal_threshold.py`): the ideal code at kernel width
r, a Haar rotation, a threshold at theta standard deviations, the constant mean
rate removed, unit norm. The output matches the paper's construction in
`paper/embedding/emb.py` to 1.5e-8. After the threshold w = c(theta) r, with
c = 0.947 at 26% active and 0.819 at 10%.

Arenas are 20 by 20 cells, so E = 28.3 cells. Half-widths were measured with
`analysis/hopfield_probe/half_width.py`. Checkpoints are in
`$CLS_RUNS/encoders/ideal_threshold/`.

| Name | r (cells) | theta | Active | w measured (cells) | w / E |
|---|---|---|---|---|---|
| E6 | 5.0 | 0.64 | 26% | 4.81 | 0.170 |
| E4 | 7.5 | 0.64 | 26% | 7.18 | 0.254 |
| E3 | 10.0 | 0.64 | 26% | 9.56 | 0.338 |
| Eref | 19.0 | 0.64 | 26% | 18.26 | 0.645 |
| E6f10 | 5.76 | 1.2816 | 10% | 4.76 | 0.168 |
| E4f10 | 8.64 | 1.2816 | 10% | 7.19 | 0.254 |

Eref was added to match d0_base's width with a thresholded code, so that width
and kind of code can be told apart.

### 1.2 Training recipes

Two setups were used.

The old setup is d0_base's recipe with only the encoder changed. The current
launcher reproduces d0_base's recorded arguments exactly. It has 20 fixed
arenas with one fixed goal each for the whole run, 64 episodes per arena per
update, 200-step rollouts, and 725 updates, which is 928,000 episodes. Half
the arenas each update start with the goal stored and half without, and 0 to
10 unrelated patterns are preloaded in both. A run takes 6 to 10 hours.

The new setup uses the environment generator and a sample-efficient recipe:

    --env_generator --place_region rect:0,0,858,1716 --place_margin 80
    --refresh_place 1 --refresh_wall 1 --refresh_goal 1
    --wall_seeds 0,10000000 --goal_val_frac 0.2
    --envs_per_world 20 --n_train_distractors_min 0 --n_train_distractors_max 9

It draws 20 new arenas, walls and goals every update on half the scaffold and
holds out 20% of goal cells. The recipes are `se_b8_lr1` (8 episodes per
arena, PPO learning rate 1e-4 with 10 epochs of 8 minibatches, target KL 0.1)
and `se_b8_lr1_h100` (the same with 100-step rollouts), both run for 1000
updates, 160,000 episodes. The trainer's startup check confirms the region can
supply the refresh for all 1000 updates. Time per update is set by arenas
times rollout length, not by the batch: 27 to 38 seconds for the 200-step
form and 11 to 20 for the 100-step form, depending on the node.

### 1.3 Policy inputs

d0_base's policy receives 70 numbers: current and previous reward, raw q, the
depth-1 multi-step slot, previous action, previous displacement, and the
60-number wall view. With one recall step the depth-1 slot is a second copy
of raw q. There is no unit-vector channel. "q once" in this document means the
multi-step slot is off, 68 numbers. The run_nav_p2.sh launcher could not turn
the slot off before this work, and no d0_base-recipe run had trained without
it.

The panorama (`--distal_amp 1.0`, cherry-picked from the sensory-key branch)
adds a per-arena value of plus or minus 1 to each view number, read by
absolute angle. The view stays 60 numbers.

### 1.4 Scoring

Held-out scoring is `cosyne2027/run_agenthash_heldout.sh`: 5 fresh arenas per
evaluation seed, 8 seeds, one store-allowed episode per update (200-step cap)
followed by no-store episodes on every seen arena (100-step cap), sampled
actions. P is success on the current arena and ACC success on all five at the
end, over the last 20% of each block. The path ratio is the median of path
length over straight-line distance on successful episodes.

The protocol uses goal radius 0.5, chosen for the Cosyne figure to match the
continual-learning controls. Training and the in-training evaluations use 1.0.
Comparisons between runs are unaffected. Absolute path ratios and the
wall-goal results in section 9 probably are.

The in-training evaluation runs every 25 updates on 6 validation arenas, 16
trials each, 200-step cap, with 0 and 10 distractors.

## 2. Width sweep, old setup

Seeds 42 and 43, 8 evaluation seeds each.

| Code | w / E | ACC | Path ratio |
|---|---|---|---|
| E6 | 0.17 | 0.951, 0.968 | 2.17, 2.10 |
| E4 | 0.25 | 0.999, 0.998 | 1.57, 1.53 |
| E3 | 0.34 | 1.000, 1.000 | 1.29, 1.23 |
| Eref | 0.65 | 1.000, 0.974 | 1.20, 1.23 |
| d0_base u725 | 0.64 | 0.996 | 1.37 |

The thresholded code at d0_base's width matches d0_base, so the kind of code
is not what limits E/6.

## 3. Why E/6 is worse

### 3.1 Failures by start distance

`analysis/hopfield_probe/embed_width_failures.py`. Failure rate by distance
from start to goal, both seeds pooled.

| Start distance (cells) | E6 | E4 | E3 | Eref | d0_base |
|---|---|---|---|---|---|
| 0 to 4 | 0% | 0% | 0% | 0.4% | 0.5% |
| 4 to 8 | 0.4% | 0% | 0% | 0.7% | 0.2% |
| 8 to 12 | 2.8% | 0.04% | 0% | 0.4% | 0.2% |
| 12 to 16 | 6.7% | 0.09% | 0% | 0.5% | 0.2% |
| 16 to 20 | 17% | 0.9% | 0% | 0.6% | 0.2% |
| over 20 | 27% | 4.5% | 0% | 0.5% | 0% |

### 3.2 Recall direction against distance

`analysis/hopfield_probe/embed_width_direction.py` stores goals as the
protocol does and computes q at every cell with the probe harness's recall and
projection. Share of cells within 45 degrees of the true bearing, 5 goals
stored (chance is 0.25):

| Distance to goal (cells) | E6 | E4 | E3 | Eref |
|---|---|---|---|---|
| 2 to 4 | 1.00 | 1.00 | 1.00 | 1.00 |
| 6 to 8 | 0.90 | 1.00 | 1.00 | 1.00 |
| 8 to 10 | 0.43 | 1.00 | 1.00 | 1.00 |
| 10 to 12 | 0.28 | 0.98 | 1.00 | 1.00 |
| 12 to 14 | 0.22 | 0.74 | 1.00 | 1.00 |
| 16 to 18 | 0.22 | 0.33 | 0.92 | 1.00 |

Inside its radius E/6 is accurate (median error 6 degrees at 2 to 4 cells).
Direction holds to about 8 cells for E/6, 13 for E/4 and 19 for E/3, which is
1.5 w, 1.8 w and 2 w.

### 3.3 The readout offset

q is the projection of (recalled code minus current code) onto one-cell
forward differences of the code. The "minus current code" part alone projects
to a fixed vector pointing North-East, whatever is stored. Its length is 0.18
for E6, 0.125 for E4, 0.095 for E3 and 0.05 for Eref, against a peak signal of
about 0.50 in every code. It scales as 1/w. With the offset subtracted the
45-degree radius is about 2.3 w for every width. Near the goal the offset is
part of the exact answer, so the fix is a centred basis and not a subtraction.

## 4. Probe measurements of variants

`analysis/hopfield_probe/embed_width_variants.py`. "Radius" is the distance at
which the share of cells within 45 degrees falls to 0.9. These measure the
signal only. Section 5 shows the agent does not follow them automatically.

### 4.1 Memory and readout variants, E6

| Variant | Radius, 1024 units | Radius, 4096 units | Far q length / peak |
|---|---|---|---|
| As run (Hebbian, alpha 1, projection) | 7.1 | 7.2 | 0.38 |
| Central-difference readout | 9.7 | 11.3 | 0.07 |
| Alpha 0.9, 0.5 or 0.1, one step | 9.5 | 11.3 | 0.01 |
| Projection storage | 7.1 | 7.3 | 0.35 |

More units help only once the offset is gone. Projection storage changes
nothing, because five goals in five arenas are nearly orthogonal. The agent
uses Hebbian storage. Alpha below 1 combined with the central readout is worse
(5.5 cells).

### 4.2 Alpha

With alpha below 1 the recalled vector is the current code plus a step toward
the goal code scaled by the match, so q is roughly

    q = step x match x (gradient + match x offset),
    step = alpha x beta / ((1 - alpha) x units).

The offset vanishes far from the goal, and beta stops being a no-op.

| Alpha | Radius, E6 | Peak q length | Far / peak |
|---|---|---|---|
| 0.5 | 9.5 | 0.033 | 0.01 |
| 0.9 | 9.5 | 0.21 | 0.01 |
| 0.95 | 9.4 | 0.31 | 0.02 |
| 0.98 | 9.0 | 0.41 | 0.04 |
| 0.99 | 7.8 | 0.45 | 0.08 |
| 1 | 7.1 | 0.50 | 0.38 |

There is no interior optimum. Direction is flat for a step up to about 2 and
the offset returns above about 5. Alpha 0.95 is a step of 1.9. On E4 the
radius is 15.0 at alpha 0.9 against 11.8 at alpha 1.

The cost is that q is also multiplied by the match, which fades with distance.
On E6 at alpha 0.95 the q length is 0.31 at 2 to 4 cells, 0.04 at 8 to 10 and
0.011 at 10 to 12. The central readout keeps 0.17 and 0.07 there.

### 4.3 Recall depth

The recall is linear here, so n steps at step size s equal one step at
(1 + s)^n - 1. On E6:

| Alpha | 1 step | 2 steps | 3 steps |
|---|---|---|---|
| 0.5 | 9.5 | 9.5 | 9.5 |
| 0.95 | 9.4 | 8.3 | 7.4 |
| 1 | 7.1 | 7.1 | 7.1 |

On E4 at alpha 0.95, two steps give up about one cell of radius (14.8 to 13.9)
and make q two to three times longer in the middle distances (0.107 to 0.223
at 10 to 12 cells, 0.049 to 0.126 at 12 to 14).

### 4.4 Active share

At matched half-width, 10% active shortens the radius by about a cell: E6 6.9
to 5.9 at alpha 1 and 9.4 to 8.8 at alpha 0.95, E4 11.8 to 10.8 and 14.8 to
13.6. At 10%, 102 of 1024 units are active and about 10 are shared by two
unrelated places, against 267 and 70 at 26%. The E/6 family at 10% has track
fields 0.29 E long and 0.44 fields per cell, so it is off the ventral CA3
match (0.33 E and 1.0, reached at 26%).

## 5. Alpha 0.95 with the agent, E6, old setup

`embw_E6a95_s42`, `_s43`: ACC 0.947 and 0.946, against 0.951 and 0.968 at
alpha 1. Over the same 40 arenas and starts, mean failure is 5.8% against
3.7%. The gain predicted for starts 8 to 12 cells away did not appear: median
steps 24 against 23, failures 3.1% against 1.9%. The probe-based prediction
was wrong. The likely reason is the faint q of section 4.2, which is not
proven.

## 6. New inputs in the old setup

Alpha 0.95, q once and the panorama together, 725 updates.

| Code | Active | ACC, seed 42 | ACC, seed 43 | Old configuration |
|---|---|---|---|---|
| E6 | 26% | 0.696 | 0.845 | 0.951, 0.968 |
| E4 | 26% | 0.959 | 0.329 | 0.999, 0.998 |
| E6 | 10% | 0.316 | 0.452 | |
| E4 | 10% | 0.936 | 0.881 | |

The failed agents never learned to follow the memory signal. With the goal
stored they take as long to reach it (49 to 72 steps) as to find it with no
memory (55 to 84 steps). Old agents take 13 to 24. Search is intact, and the
memory signal is unchanged. Several runs were still improving at update 725.

## 7. Attribution, E4 at 26%, old setup

"Learned by" is the update at which in-training success with the goal stored
reaches about 1.0.

| Changes from the old configuration | Learned by | Final steps | ACC, seeds 42 and 43 | Path ratio |
|---|---|---|---|---|
| None | 150 to 200 | 13, 14 | 0.999, 0.998 | 1.57, 1.53 |
| q once | 200 | 13, 14 | 0.997, 0.999 | 1.66, 1.48 |
| Panorama | 300 to 400 | 14, 16 | 0.974, 0.975 | 1.90, 1.63 |
| Alpha 0.95 + q once | 300, 500 | 14, 16 | 0.994, 0.988 | 1.51, 1.68 |
| Alpha 0.95 + panorama | 300, 500 to 700 | 18, 21 | 0.977, 0.971 | 2.46, 1.74 |
| q once + panorama | 400, 400 | 15, 17 | 0.978, 0.994 | 2.03, 1.95 |
| All three | 400, not by 725 | 18, 72 | 0.959, 0.329 | 2.23, 5.05 |

No single change and no pair fails. The delay grows with the number of
changes, and with all three a run can miss the 725-update budget. Every arm
with the panorama loses about two points, which section 9 traces to corner
goals. The working explanation, not tested directly, is that each change
lowers how much q counts in the policy's input: one copy where there were two,
a shorter q, and a view with a larger range.

## 8. New setup

### 8.1 Anchor and test

The anchor is the known-good configuration (E4 at 26%, alpha 1, q twice, no
panorama) moved into the new setup. The test is E4 at 10%, alpha 1, q once,
panorama.

| Run | Form | In-training steps at u1000 | ACC, seeds 42 and 43 | Path ratio |
|---|---|---|---|---|
| Anchor | 200-step | 12, 15 | 0.994, 0.998 | 1.57, 1.46 |
| Anchor | 100-step | 14, 15 | 0.989, 0.992 | 1.51, 1.56 |
| Test | 200-step | 15, 15 | 0.994, 0.996 | 1.69, 1.66 |
| Test | 100-step | 16, 15 | 0.992, 0.990 | 1.79, 1.69 |

All eight runs reach in-training success 1.00, the anchor by update 100 to 200
and the test by 200 to 300. On fixed arenas the comparable arm (q once plus
panorama) needed until update 400. The 100-step form matches the 200-step form
within half a point and takes 3 to 6 hours against 7.5 to 10.8.

### 8.2 Preferred configuration

E4 at 26%, alpha 0.95, q once, panorama, generated arenas, `se_b8_lr1_h100`,
1000 updates. Run `embw_E4a95qp_gseh`, directory
`$CLS_CKPTS/navigate_embw_E4a95qp_gseh_s42`, commit `ffb6596`.

| | Preferred, seed 42 | Preferred, seed 43 | Anchor, 100-step (42, 43) |
|---|---|---|---|
| In-training success, last 4 evaluations | 1.000 | 1.000 | 1.000, 1.000 |
| In-training steps to goal | 18.9 | 18.8 | 14.7, 16.0 |
| ACC | 0.962 +- 0.024 | 0.974 +- 0.010 | 0.989, 0.992 |
| P | 0.953 | 0.975 | 0.994, 0.991 |
| Path ratio | 1.74 | 1.96 | 1.51, 1.56 |

Both seeds learned (success 1.00 from update 500), with paths about four steps
longer than the anchor's. The same configuration in the old setup scored 0.959
and 0.329.

### 8.3 Two q channels

`MULTISTEP=2` feeds q after one recall step and q after two, 70 inputs, with
everything else as in 8.2. Runs `embw_E4a95m2p_gseh` (panorama) and
`embw_E4a95m2_gseh` (no panorama), seeds 42 and 43, started 2026-12-01 at
22:53 on the lab partitions. In-training steps to a stored goal:

| Run | u100 | u200 | About u250 |
|---|---|---|---|
| Single q (8.2), seeds 42, 43 | 55, 65 | 44, 47 | |
| Two channels, panorama | 30, 30 | 16, 16 | 15.7, 16.3 |
| Two channels, no panorama | 45, 71 | 17, 22 | 17.8, 20.3 |
| Anchor, 100-step | 39, 23 | 16, 17 | |

Final results (in-training numbers are the mean of the last four
evaluations):

| Run | Seed | In-training steps | ACC | P | Path ratio |
|---|---|---|---|---|---|
| Two channels, panorama | 42 | 15.1 | 0.974 +- 0.025 | 0.975 | 1.58 |
| Two channels, panorama | 43 | 16.7 | 0.999 +- 0.001 | 0.997 | 1.46 |
| Two channels, no panorama | 42 | 15.4 | 0.992 +- 0.003 | 0.993 | 1.39 |
| Two channels, no panorama | 43 | 13.6 | 0.995 +- 0.003 | 0.998 | 1.42 |
| Single q, panorama (8.2) | 42, 43 | 18.9, 18.8 | 0.962, 0.974 | 0.953, 0.975 | 1.74, 1.96 |
| Anchor, 100-step | 42, 43 | 14.7, 16.0 | 0.989, 0.992 | 0.994, 0.991 | 1.51, 1.56 |

The panorama seed 42 never found one corner goal, (19, 0), in the
store-allowed episodes, so that arena failed throughout. Without it the run
scores 0.999. All four two-channel runs took 4.6 to 5.1 hours on the lab
partitions.

## 9. Where the remaining failures are

The 40 held-out arenas are the same for every agent. Two have goals in an
exact corner, five on a wall, 13 within two cells of a wall, and 20 in the
interior. Held-out failure rate by goal position:

| Run | Corner | Wall | 1 to 2 from wall | Interior |
|---|---|---|---|---|
| Preferred, seed 42 | 50.0% | 7.5% | 2.4% | 0.1% |
| Preferred, seed 43 | 22.8% | 4.4% | 2.5% | 0.4% |
| Two channels, panorama, seed 42 | 50.0% | 0.4% | 0.1% | 0.0% |
| Two channels, panorama, seed 43 | 3.0% | 0.2% | 0.1% | 0.0% |
| Two channels, no panorama, seed 42 | 7.5% | 1.7% | 0.4% | 0.0% |
| Two channels, no panorama, seed 43 | 6.8% | 0.2% | 0.0% | 0.0% |
| Anchor, 100-step | 8.9% | 0.8% | 0.8% | 0.0% |
| Anchor, 200-step | 2.1% | 1.4% | 0.4% | 0.0% |
| Test, 100-step | 4.0% | 2.0% | 1.2% | 0.0% |
| Old reference (E4) | 2.1% | 0.0% | 0.1% | 0.0% |
| Panorama only, old setup | 48.9% | 0.8% | 0.2% | 0.1% |
| Eref | 0.0% | 4.1% | 0.3% | 0.0% |

Across the 38 scored agents, 6 never found the goal in one arena during the
store-allowed episodes, so its memory stayed empty and every held-out episode
there failed. All six cases are corner or wall goals: (19, 19) four times,
(19, 0) once and (8, 0) once. The preferred run's seed 42 is one of them, and
that single arena is 2.5 of its 3 points below the anchor. Where a goal was
stored it fails 1.9% of the time against 0.9% for the anchor.

Four of the six cases are agents trained with the panorama, out of 19 such
agents, against two of 19 without it. That is suggestive and not conclusive.

The test asks for the goal within 0.5 cells, half the radius the agents
trained on, and training penalises pushing into walls. A corner goal at that
radius needs the agent to drive into the corner. Rescoring at radius 1.0 would
test this and has not been done.

## 10. What the probe did and did not predict

- It predicted where E/6 fails (section 3) and that the code's kind does not
  matter at matched width.
- It predicted a gain from alpha below 1 that the agent did not show (section
  5). A wider 45-degree radius does not help if the signal there is too short
  for the policy to act on. Check the length of q in the added zone as well as
  its direction.
- It predicted a cost of about one cell of radius at 10% active. In the new
  setup the 10% test runs score like the anchor, so the cost is not visible
  at E/4.

## 11. Open items

- Whether the panorama makes corner goals harder to find: with two
  channels, the one dead arena is again a panorama agent's corner goal.
- Rescore key agents at goal radius 1.0.
- The original sample-efficient checkpoints (on d0_base's encoder) have not
  been scored on the held-out protocol. On their own probe they are within a
  few percent of d0_base on path efficiency (1.14 to 1.29 times optimal
  against 1.16 to 1.26).
- Whether the panorama makes corner goals harder to find.
- A d0_base-encoder run in the new configuration, as the wide reference.

## 12. Commands and files

### 12.1 Launcher

`hopfield_nav/run_embed_width.sh` prints the sbatch commands and submits them
with `SUBMIT=1`. Each training job is a `run_nav_p2.sh` variant with
`ENCODER_OVERRIDE`, followed by a held-out job that waits for it.

| Variable | Effect | Name tag |
|---|---|---|
| `WIDTHS="E4:7.5"` or `"E4f10:8.64:1.2816"` | encoder (tag, r, threshold) | `E4`, `E4f10` |
| `ALPHA=0.95` | `--hopfield_alpha` | `a95` |
| `Q_ONLY=1` | multi-step slot off | `q` |
| `MULTISTEP=2` | extra q channel after 2 recall steps | `m2` |
| `PANORAMA=1.0` | `--distal_amp` | `p` |
| `GEN=1` | generated arenas, section 1.2 | `_g` |
| `RECIPE=se_b8_lr1` or `se_b8_lr1_h100` | sample-efficient recipe | `se`, `seh` |
| `UPDATES`, `SEEDS`, `TRAIN_TIME`, `EVAL_TIME`, `PARTITION`, `EVAL_PARTITION` | budget and placement | |

The preferred configuration:

    RECIPE=se_b8_lr1_h100 GEN=1 UPDATES=1000 ALPHA=0.95 Q_ONLY=1 PANORAMA=1.0 \
      WIDTHS="E4:7.5" bash hopfield_nav/run_embed_width.sh

### 12.2 Where results are

- Run directories: `$CLS_CKPTS/navigate_embw_<name>/`, with `run.json`
  (arguments, config, commit, Slurm job id) and `world.json`.
- Training logs: `$CLS_LOGS/nav_p2_<jobid>.out`. Held-out logs:
  `$CLS_LOGS/cosyne_hash_<jobid>.out`.
- Held-out episodes: `$CLS_RESULTS/embed_width/embw_<name>/agenthash_s*.json`.
- Summary table: `python -m analysis.hopfield_probe.embed_width_summary`,
  written to `$CLS_RESULTS/embed_width/summary.json`.
- Probe outputs in `$CLS_RESULTS/embed_width/`: `direction.json`,
  `variants_E6.json`, `alpha_sweep_E6.json`, `alpha_sweep_E4.json`,
  `multistep_E6.json`, `multistep_E4.json`, `sparsity_*.json`.

### 12.3 Scripts

| Script | What it does |
|---|---|
| `analysis/hopfield_probe/ideal_threshold.py` | the encoder and its checkpoint builder |
| `analysis/hopfield_probe/half_width.py` | similarity against distance for any encoder checkpoint |
| `analysis/hopfield_probe/embed_width_summary.py` | held-out success by run |
| `analysis/hopfield_probe/embed_width_failures.py` | failures by start distance |
| `analysis/hopfield_probe/embed_width_direction.py` | direction error by distance from the goal |
| `analysis/hopfield_probe/embed_width_variants.py` | units, readout, storage, alpha, recall depth, threshold |

### 12.4 Operational notes

- All runs were on `ou_bcs_normal` (A100, 1-day limit). `mit_normal_gpu` has a
  6-hour limit and a long queue; a 30-minute job waited seven hours there.
- Changing a queued job with `scontrol update` resets its waiting-time credit.
- Watch jobs through `sacct` states. A scheduler outage makes `squeue` return
  nothing, which reads as "all finished".
- The stored W&B key was rejected on 2026-11-24, so every run logged with
  `WANDB_MODE=offline`. The run directories under `$CLS_RUNS/wandb` can be
  uploaded with `wandb sync` after `wandb login --relogin`.
- The scaffold cache is keyed by the encoder's path. The checkpoint builder
  refuses to overwrite a file for that reason.

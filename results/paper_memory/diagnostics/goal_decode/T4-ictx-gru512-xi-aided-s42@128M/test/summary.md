# Goal decode: T4-ictx-gru512-xi-aided-s42@128M on test sets

Sets [0, 1, 2, 3, 4, 5, 6, 7] (folds [[0, 1, 2, 3], [4, 5, 6, 7]]), 16 lifetimes per set, 10 arenas, schedule k10pass, stride 4. Checkpoint /orcd/pool/003/jackking/cls_runs/paper_memory/runs/T4-ictx-gru512-xi-aided-s42/ckpts/navigate_s128M.pt.

Success in these lifetimes: first trial in a new arena 0.25, follow-ups 0.61 (n 6729), returns 0.27 (n 4918).

Fixed readouts (applied as trained, no fit): readout_goal_disp_head: the aided arm's decode head (an output the action never reads), times 10.

## Decode on revisit steps (scored on the other fold's arenas)

| decoder | n | R2 allo | angle allo (median) | R2 ego | angle ego (median) | R2 goal cell | R2 position |
|---|---|---|---|---|---|---|---|
| state | 386542 | -0.23 | 69.0 | 0.00 | 74.7 | -0.30 | 0.05 |
| layer0 | 386542 | -0.32 | 79.0 | 0.01 | 77.4 | -0.38 | -0.25 |
| layer1 | 386542 | -0.22 | 76.4 | 0.02 | 75.5 | -0.29 | -0.00 |
| layer2 | 386542 | 0.01 | 60.8 | 0.05 | 72.0 | -0.01 | 0.30 |
| input | 386542 | -1.15 | 85.9 | -0.07 | 82.7 | -0.78 | -1.52 |
| zero_state | 386542 | -0.50 | 84.8 | -0.24 | 84.3 | -0.47 | -0.59 |
| succfit | 386542 | -0.12 | 76.6 | -0.08 | 91.8 | -0.17 | -0.08 |
| succfit_top | 386542 | -0.03 | 72.6 | -0.04 | 94.1 | -0.09 | 0.23 |
| readout_goal_disp_head | 386542 | 0.06 | 65.5 | 0.10 | 65.5 | n/a | n/a |
| position_reference | 386542 | 0.40 | 38.0 | 0.42 | 38.0 | -0.00 | -0.00 |
| state, lambda x100 | 386542 | 0.02 | 64.9 | 0.05 | 71.1 | -0.03 | 0.26 |
| state, lambda x10000 | 386542 | 0.03 | 71.1 | 0.02 | 75.5 | 0.02 | 0.07 |
| prefind (fit and scored on pre-find steps) | 313104 | -0.18 | 62.5 | 0.01 | 65.9 | -0.48 | 0.16 |
| position reference on pre-find steps | 313104 | 0.46 | 34.1 | 0.51 | 34.1 | -0.00 | -0.00 |

## Failed against succeeded revisit steps, and pre-find steps

Median angle error of the allocentric vector, then R2 of the goal cell; and the median angle between the policy's mean direction and the decode.

| decoder | failed: angle | failed: R2 goal | succeeded: angle | succeeded: R2 goal | mean dir vs decode: failed | succeeded | pre-find |
|---|---|---|---|---|---|---|---|
| state | 67.5 | -0.32 | 75.6 | -0.30 | 77.5 | 71.2 | 79.9 |
| layer2 | 60.0 | -0.06 | 64.1 | 0.10 | 65.9 | 55.0 | 70.7 |
| succfit | 81.5 | -0.23 | 57.0 | 0.05 | 56.1 | 48.4 | 62.4 |
| succfit_top | 79.6 | -0.19 | 46.3 | 0.32 | 37.6 | 32.3 | 46.2 |
| readout_goal_disp_head | 69.1 | n/a | 50.5 | n/a | 30.4 | 26.5 | 42.1 |
| position_reference | 34.2 | -0.00 | 61.3 | -0.07 | n/a | n/a | n/a |

## Median angle error by step within the revisit trial

| steps | failed: position_reference | failed: state | failed: succfit_top | failed: readout_goal_disp_head | succeeded: position_reference | succeeded: state | succeeded: succfit_top | succeeded: readout_goal_disp_head |
|---|---|---|---|---|---|---|---|---|
| 0 to 0 | 27.1 (6226) | 70.2 (6226) | 67.1 (6226) | 62.1 (6226) | 35.3 (5421) | 49.8 (5421) | 26.4 (5421) | 26.7 (5421) |
| 1 to 4 | 28.7 (6226) | 71.7 (6226) | 69.5 (6226) | 64.0 (6226) | 44.6 (5189) | 58.9 (5189) | 29.3 (5189) | 29.9 (5189) |
| 5 to 19 | 31.6 (18678) | 75.1 (18678) | 75.0 (18678) | 71.6 (18678) | 63.3 (13108) | 75.7 (13108) | 40.1 (13108) | 46.2 (13108) |
| 20 to 49 | 33.6 (49808) | 73.2 (49808) | 80.1 (49808) | 73.2 (49808) | 64.3 (21600) | 81.9 (21600) | 50.4 (21600) | 58.5 (21600) |
| 50 to 99 | 34.4 (74712) | 68.6 (74712) | 80.7 (74712) | 70.7 (74712) | 65.6 (18024) | 80.3 (18024) | 53.5 (18024) | 56.4 (18024) |
| 100 to 200 | 35.2 (155650) | 64.1 (155650) | 80.2 (155650) | 67.4 (155650) | 71.6 (11900) | 77.8 (11900) | 58.4 (11900) | 58.2 (11900) |

## Behaviour on revisit trials (median of trial medians, degrees)

| trials | n | decode error | mean direction vs decoded | mean direction vs true | action vs decoded | action vs true |
|---|---|---|---|---|---|---|
| failed | 6226 | 66.9 | 77.3 | 80.6 | 87.2 | 88.5 |
| succeeded | 5421 | 71.5 | 67.5 | 34.3 | 78.4 | 56.3 |

Speed (cells per step, median; share of steps below 0.05): revisit_failed 0.40 (0.02); revisit_succeeded 0.42 (0.02); prefind 0.43 (0.01).

## Failed revisit trials at 45 degrees

Decodes: the median decode error is at most the threshold. Follows: the median angle between the policy's mean direction and that decode is. Each control row puts its decode in place of the state's.

| decode from | decodes, follows | decodes, not follows | not decodes, follows | not decodes, not follows | n |
|---|---|---|---|---|---|
| state | 217 | 1813 | 556 | 3640 | 6226 |
| position_reference | 444 | 3459 | 362 | 1961 | 6226 |
| input | 91 | 1432 | 277 | 4426 | 6226 |
| zero_state | 43 | 1225 | 132 | 4826 | 6226 |
| top | 446 | 1938 | 969 | 2873 | 6226 |
| succfit | 395 | 1077 | 1534 | 3220 | 6226 |
| succfit_top | 854 | 649 | 3066 | 1657 | 6226 |
| readout_goal_disp_head | 1073 | 516 | 3657 | 980 | 6226 |

Swap-consistent failed trials: 3451 of 6226 (5989 with another found goal); foil goals reach 3399. Among the 4196 that do not decode: 2362, foil 2322.

Share of failed revisit trials passing the 'decodes' rule: state 0.33, state_ego 0.22, ref 0.63, input 0.24, zero_state 0.20, top 0.38, succfit 0.24, succfit_top 0.24, readout_goal_disp_head 0.26.


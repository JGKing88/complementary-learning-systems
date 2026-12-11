# Goal decode: T4-ictx-gru512-xi-aided-s42@final on test sets

Sets [0, 1, 2, 3, 4, 5, 6, 7] (folds [[0, 1, 2, 3], [4, 5, 6, 7]]), 16 lifetimes per set, 10 arenas, schedule k10pass, stride 4. Checkpoint /orcd/pool/003/jackking/cls_runs/paper_memory/runs/T4-ictx-gru512-xi-aided-s42/ckpts/navigate_final.pt.

Success in these lifetimes: first trial in a new arena 0.25, follow-ups 0.64 (n 7142), returns 0.26 (n 5143).

Fixed readouts (applied as trained, no fit): readout_goal_disp_head: the aided arm's decode head (an output the action never reads), times 10.

## Decode on revisit steps (scored on the other fold's arenas)

| decoder | n | R2 allo | angle allo (median) | R2 ego | angle ego (median) | R2 goal cell | R2 position |
|---|---|---|---|---|---|---|---|
| state | 394077 | -0.32 | 75.6 | -0.02 | 78.7 | -0.31 | 0.04 |
| layer0 | 394077 | -0.41 | 86.5 | -0.02 | 84.7 | -0.40 | -0.29 |
| layer1 | 394077 | -0.30 | 84.2 | -0.01 | 81.6 | -0.34 | -0.06 |
| layer2 | 394077 | 0.02 | 62.4 | 0.03 | 75.2 | 0.02 | 0.29 |
| input | 394077 | -1.27 | 88.9 | -0.08 | 85.8 | -0.81 | -1.58 |
| zero_state | 394077 | -0.53 | 87.8 | -0.27 | 88.1 | -0.49 | -0.52 |
| succfit | 394077 | -0.06 | 75.1 | -0.05 | 88.8 | -0.10 | -0.03 |
| succfit_top | 394077 | 0.05 | 66.0 | -0.02 | 89.2 | 0.03 | 0.25 |
| readout_goal_disp_head | 394077 | -0.01 | 77.1 | -0.00 | 77.1 | n/a | n/a |
| position_reference | 394077 | 0.38 | 39.9 | 0.38 | 39.9 | -0.00 | -0.00 |
| state, lambda x100 | 394077 | -0.03 | 71.3 | 0.02 | 75.8 | -0.03 | 0.25 |
| state, lambda x10000 | 394077 | 0.02 | 73.9 | 0.01 | 81.9 | 0.02 | 0.07 |
| prefind (fit and scored on pre-find steps) | 280176 | -0.20 | 69.7 | -0.05 | 73.3 | -0.45 | 0.11 |
| position reference on pre-find steps | 280176 | 0.45 | 36.3 | 0.47 | 36.3 | -0.00 | -0.00 |

## Failed against succeeded revisit steps, and pre-find steps

Median angle error of the allocentric vector, then R2 of the goal cell; and the median angle between the policy's mean direction and the decode.

| decoder | failed: angle | failed: R2 goal | succeeded: angle | succeeded: R2 goal | mean dir vs decode: failed | succeeded | pre-find |
|---|---|---|---|---|---|---|---|
| state | 75.7 | -0.32 | 75.3 | -0.26 | 74.6 | 70.6 | 78.2 |
| layer2 | 63.2 | -0.02 | 58.6 | 0.19 | 61.5 | 51.9 | 68.9 |
| succfit | 79.2 | -0.13 | 57.8 | 0.07 | 59.2 | 49.9 | 67.2 |
| succfit_top | 71.5 | -0.03 | 44.9 | 0.32 | 40.7 | 32.0 | 48.2 |
| readout_goal_disp_head | 84.5 | n/a | 47.4 | n/a | 39.4 | 29.7 | 49.3 |
| position_reference | 37.2 | -0.00 | 56.5 | -0.03 | n/a | n/a | n/a |

## Median angle error by step within the revisit trial

| steps | failed: position_reference | failed: state | failed: succfit_top | failed: readout_goal_disp_head | succeeded: position_reference | succeeded: state | succeeded: succfit_top | succeeded: readout_goal_disp_head |
|---|---|---|---|---|---|---|---|---|
| 0 to 0 | 28.6 (6388) | 75.9 (6388) | 63.9 (6388) | 68.0 (6388) | 34.1 (5897) | 46.9 (5897) | 23.5 (5897) | 24.0 (5897) |
| 1 to 4 | 30.7 (6388) | 76.4 (6388) | 66.2 (6388) | 69.1 (6388) | 45.6 (5641) | 57.5 (5641) | 27.3 (5641) | 26.5 (5641) |
| 5 to 19 | 33.4 (19164) | 79.9 (19164) | 70.4 (19164) | 76.7 (19164) | 64.6 (13828) | 76.0 (13828) | 38.1 (13828) | 39.2 (13828) |
| 20 to 49 | 35.3 (51104) | 79.0 (51104) | 72.9 (51104) | 82.4 (51104) | 59.2 (21245) | 81.6 (21245) | 51.2 (21245) | 54.5 (21245) |
| 50 to 99 | 37.4 (76656) | 76.2 (76656) | 71.5 (76656) | 84.6 (76656) | 58.6 (16809) | 81.3 (16809) | 54.0 (16809) | 58.3 (16809) |
| 100 to 200 | 38.9 (159700) | 73.9 (159700) | 71.6 (159700) | 87.6 (159700) | 62.6 (11257) | 79.8 (11257) | 56.7 (11257) | 60.7 (11257) |

## Behaviour on revisit trials (median of trial medians, degrees)

| trials | n | decode error | mean direction vs decoded | mean direction vs true | action vs decoded | action vs true |
|---|---|---|---|---|---|---|
| failed | 6388 | 75.1 | 74.8 | 79.1 | 86.2 | 87.7 |
| succeeded | 5897 | 70.5 | 67.5 | 31.8 | 78.0 | 52.7 |

Speed (cells per step, median; share of steps below 0.05): revisit_failed 0.40 (0.02); revisit_succeeded 0.44 (0.01); prefind 0.44 (0.01).

## Failed revisit trials at 45 degrees

Decodes: the median decode error is at most the threshold. Follows: the median angle between the policy's mean direction and that decode is. Each control row puts its decode in place of the state's.

| decode from | decodes, follows | decodes, not follows | not decodes, follows | not decodes, not follows | n |
|---|---|---|---|---|---|
| state | 209 | 1540 | 527 | 4112 | 6388 |
| position_reference | 455 | 3287 | 436 | 2210 | 6388 |
| input | 87 | 1394 | 251 | 4656 | 6388 |
| zero_state | 40 | 1052 | 122 | 5174 | 6388 |
| top | 482 | 1794 | 1135 | 2977 | 6388 |
| succfit | 363 | 1275 | 1301 | 3449 | 6388 |
| succfit_top | 862 | 898 | 2831 | 1797 | 6388 |
| readout_goal_disp_head | 901 | 624 | 2919 | 1944 | 6388 |

Swap-consistent failed trials: 3545 of 6388 (6176 with another found goal); foil goals reach 3489. Among the 4639 that do not decode: 2627, foil 2586.

Share of failed revisit trials passing the 'decodes' rule: state 0.27, state_ego 0.09, ref 0.59, input 0.23, zero_state 0.17, top 0.36, succfit 0.26, succfit_top 0.28, readout_goal_disp_head 0.24.


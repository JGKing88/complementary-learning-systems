# Goal decode: T4-ictx-gru512-xi-s42@final on test sets

Sets [0, 1, 2, 3, 4, 5, 6, 7] (folds [[0, 1, 2, 3], [4, 5, 6, 7]]), 16 lifetimes per set, 10 arenas, schedule k10pass, stride 4. Checkpoint /orcd/pool/003/jackking/cls_runs/paper_memory/runs/T4-ictx-gru512-xi-s42/ckpts/navigate_final.pt.

Success in these lifetimes: first trial in a new arena 0.19, follow-ups 0.28 (n 5685), returns 0.24 (n 4319).

## Decode on revisit steps (scored on the other fold's arenas)

| decoder | n | R2 allo | angle allo (median) | R2 ego | angle ego (median) | R2 goal cell | R2 position |
|---|---|---|---|---|---|---|---|
| state | 423026 | -0.28 | 66.7 | -0.04 | 84.2 | -0.40 | -0.25 |
| layer0 | 423026 | -0.36 | 68.4 | -0.03 | 84.0 | -0.46 | -0.36 |
| layer1 | 423026 | -0.12 | 61.9 | -0.01 | 87.2 | -0.26 | 0.02 |
| layer2 | 423026 | -0.36 | 69.3 | -0.01 | 87.7 | -0.60 | 0.07 |
| input | 423026 | -0.90 | 75.8 | -0.09 | 74.6 | -0.68 | -1.34 |
| zero_state | 423026 | -0.35 | 73.9 | -0.07 | 79.7 | -0.37 | -0.41 |
| succfit | 423026 | -0.39 | 97.0 | -0.06 | 92.6 | -0.26 | -0.52 |
| succfit_top | 423026 | -0.32 | 100.9 | -0.01 | 91.0 | -0.44 | -0.15 |
| position_reference | 423026 | 0.53 | 29.9 | 0.57 | 29.9 | -0.00 | -0.00 |
| state, lambda x100 | 423026 | 0.01 | 56.8 | 0.00 | 84.1 | -0.11 | 0.12 |
| state, lambda x10000 | 423026 | 0.05 | 58.9 | 0.00 | 86.3 | 0.00 | 0.14 |
| prefind (fit and scored on pre-find steps) | 393251 | -0.26 | 49.3 | -0.06 | 75.5 | -0.39 | -0.32 |
| position reference on pre-find steps | 393251 | 0.51 | 26.5 | 0.65 | 26.5 | -0.00 | -0.00 |

## Failed against succeeded revisit steps, and pre-find steps

Median angle error of the allocentric vector, then R2 of the goal cell; and the median angle between the policy's mean direction and the decode.

| decoder | failed: angle | failed: R2 goal | succeeded: angle | succeeded: R2 goal | mean dir vs decode: failed | succeeded | pre-find |
|---|---|---|---|---|---|---|---|
| state | 64.2 | -0.41 | 86.3 | -0.54 | 124.9 | 112.5 | 129.2 |
| layer2 | 66.1 | -0.63 | 98.3 | -0.66 | 139.1 | 133.4 | 139.2 |
| succfit | 100.3 | -0.30 | 73.7 | -0.14 | 57.3 | 55.6 | 56.7 |
| succfit_top | 104.0 | -0.52 | 79.4 | -0.08 | 57.4 | 61.6 | 58.9 |
| position_reference | 27.6 | -0.01 | 55.2 | -0.13 | n/a | n/a | n/a |

## Median angle error by step within the revisit trial

| steps | failed: position_reference | failed: state | failed: succfit_top | succeeded: position_reference | succeeded: state | succeeded: succfit_top |
|---|---|---|---|---|---|---|
| 0 to 0 | 28.6 (7412) | 87.4 (7412) | 92.5 (7412) | 42.7 (2592) | 102.5 (2592) | 73.8 (2592) |
| 1 to 4 | 28.8 (7412) | 83.2 (7412) | 94.5 (7412) | 43.8 (2465) | 96.8 (2465) | 71.0 (2465) |
| 5 to 19 | 28.7 (22236) | 80.1 (22236) | 95.9 (22236) | 46.8 (6907) | 94.3 (6907) | 73.9 (6907) |
| 20 to 49 | 27.9 (59296) | 72.3 (59296) | 100.2 (59296) | 53.0 (14861) | 89.4 (14861) | 76.7 (14861) |
| 50 to 99 | 27.7 (88944) | 63.6 (88944) | 104.6 (88944) | 59.9 (14809) | 82.9 (14809) | 80.5 (14809) |
| 100 to 200 | 27.3 (185300) | 59.0 (185300) | 106.8 (185300) | 65.0 (10792) | 76.1 (10792) | 87.3 (10792) |

## Behaviour on revisit trials (median of trial medians, degrees)

| trials | n | decode error | mean direction vs decoded | mean direction vs true | action vs decoded | action vs true |
|---|---|---|---|---|---|---|
| failed | 7412 | 64.1 | 122.9 | 126.4 | 97.2 | 98.4 |
| succeeded | 2592 | 91.3 | 110.6 | 58.5 | 93.8 | 73.8 |

Speed (cells per step, median; share of steps below 0.05): revisit_failed 0.37 (0.03); revisit_succeeded 0.40 (0.02); prefind 0.37 (0.03).

## Failed revisit trials at 45 degrees

Decodes: the median decode error is at most the threshold. Follows: the median angle between the policy's mean direction and that decode is. Each control row puts its decode in place of the state's.

| decode from | decodes, follows | decodes, not follows | not decodes, follows | not decodes, not follows | n |
|---|---|---|---|---|---|
| state | 15 | 2513 | 242 | 4642 | 7412 |
| position_reference | 67 | 5628 | 41 | 1676 | 7412 |
| input | 34 | 2114 | 995 | 4269 | 7412 |
| zero_state | 11 | 2052 | 431 | 4918 | 7412 |
| top | 28 | 2447 | 293 | 4644 | 7412 |
| succfit | 90 | 1041 | 2627 | 3654 | 7412 |
| succfit_top | 127 | 1063 | 2686 | 3536 | 7412 |

Swap-consistent failed trials: 3113 of 7412 (6793 with another found goal); foil goals reach 3233. Among the 4884 that do not decode: 1902, foil 1956.

Share of failed revisit trials passing the 'decodes' rule: state 0.34, state_ego 0.01, ref 0.77, input 0.29, zero_state 0.28, top 0.33, succfit 0.15, succfit_top 0.16.


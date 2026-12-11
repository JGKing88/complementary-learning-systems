# Goal decode: T4-ictx-gru512-noxi-s42@final on test sets

Sets [0, 1, 2, 3, 4, 5, 6, 7] (folds [[0, 1, 2, 3], [4, 5, 6, 7]]), 16 lifetimes per set, 10 arenas, schedule k10pass, stride 4. Checkpoint /orcd/pool/003/jackking/cls_runs/paper_memory/runs/T4-ictx-gru512-noxi-s42/ckpts/navigate_final.pt.

Success in these lifetimes: first trial in a new arena 0.25, follow-ups 0.33 (n 7122), returns 0.29 (n 4977).

## Decode on revisit steps (scored on the other fold's arenas)

| decoder | n | R2 allo | angle allo (median) | R2 ego | angle ego (median) | R2 goal cell | R2 position |
|---|---|---|---|---|---|---|---|
| state | 499932 | 0.16 | 49.7 | 0.11 | 60.5 | 0.00 | 0.35 |
| layer0 | 499932 | 0.04 | 63.5 | 0.08 | 63.8 | -0.02 | 0.11 |
| layer1 | 499932 | 0.15 | 52.0 | 0.09 | 63.1 | -0.01 | 0.33 |
| layer2 | 499932 | 0.15 | 50.1 | 0.08 | 65.0 | 0.00 | 0.32 |
| input | 499932 | 0.02 | 62.3 | 0.07 | 64.2 | -0.00 | 0.06 |
| zero_state | 499932 | 0.04 | 62.5 | 0.11 | 60.9 | -0.02 | 0.10 |
| succfit | 499932 | -0.06 | 72.8 | -0.12 | 102.5 | -0.18 | 0.24 |
| succfit_top | 499932 | -0.07 | 73.9 | -0.11 | 105.3 | -0.17 | 0.20 |
| position_reference | 499932 | 0.45 | 34.0 | 0.48 | 34.0 | -0.00 | -0.00 |
| state, lambda x100 | 499932 | 0.16 | 50.9 | 0.09 | 63.0 | 0.03 | 0.32 |
| state, lambda x10000 | 499932 | 0.08 | 58.4 | 0.03 | 68.5 | 0.01 | 0.16 |
| prefind (fit and scored on pre-find steps) | 287733 | 0.05 | 43.3 | 0.25 | 45.1 | -0.14 | 0.35 |
| position reference on pre-find steps | 287733 | 0.39 | 31.9 | 0.54 | 31.9 | -0.00 | -0.00 |

## Failed against succeeded revisit steps, and pre-find steps

Median angle error of the allocentric vector, then R2 of the goal cell; and the median angle between the policy's mean direction and the decode.

| decoder | failed: angle | failed: R2 goal | succeeded: angle | succeeded: R2 goal | mean dir vs decode: failed | succeeded | pre-find |
|---|---|---|---|---|---|---|---|
| state | 47.5 | -0.02 | 64.4 | -0.36 | 67.5 | 59.2 | 73.3 |
| layer2 | 47.7 | -0.02 | 65.9 | -0.34 | 66.8 | 58.4 | 73.0 |
| succfit | 80.8 | -0.27 | 39.7 | 0.03 | 24.5 | 23.3 | 28.3 |
| succfit_top | 82.1 | -0.26 | 39.9 | 0.06 | 23.1 | 22.2 | 26.9 |
| position_reference | 32.5 | -0.01 | 44.8 | -0.46 | n/a | n/a | n/a |

## Median angle error by step within the revisit trial

| steps | failed: position_reference | failed: state | failed: succfit_top | succeeded: position_reference | succeeded: state | succeeded: succfit_top |
|---|---|---|---|---|---|---|
| 0 to 0 | 29.8 (8332) | 83.5 (8332) | 89.8 (8332) | 31.5 (3767) | 87.0 (3767) | 53.2 (3767) |
| 1 to 4 | 30.0 (8332) | 73.7 (8332) | 82.0 (8332) | 31.6 (3647) | 77.4 (3647) | 45.9 (3647) |
| 5 to 19 | 30.3 (24996) | 63.1 (24996) | 74.8 (24996) | 32.6 (10267) | 68.5 (10267) | 39.7 (10267) |
| 20 to 49 | 31.6 (66656) | 53.6 (66656) | 73.3 (66656) | 38.8 (23385) | 62.6 (23385) | 36.3 (23385) |
| 50 to 99 | 32.3 (99984) | 46.7 (99984) | 79.0 (99984) | 49.7 (24360) | 61.2 (24360) | 38.6 (24360) |
| 100 to 200 | 33.4 (208300) | 43.1 (208300) | 87.1 (208300) | 66.2 (17906) | 62.7 (17906) | 43.2 (17906) |

## Behaviour on revisit trials (median of trial medians, degrees)

| trials | n | decode error | mean direction vs decoded | mean direction vs true | action vs decoded | action vs true |
|---|---|---|---|---|---|---|
| failed | 8332 | 46.4 | 68.5 | 80.3 | 86.3 | 88.9 |
| succeeded | 3767 | 66.2 | 61.1 | 45.0 | 84.2 | 73.6 |

Speed (cells per step, median; share of steps below 0.05): revisit_failed 0.41 (0.01); revisit_succeeded 0.42 (0.01); prefind 0.42 (0.01).

## Failed revisit trials at 45 degrees

Decodes: the median decode error is at most the threshold. Follows: the median angle between the policy's mean direction and that decode is. Each control row puts its decode in place of the state's.

| decode from | decodes, follows | decodes, not follows | not decodes, follows | not decodes, not follows | n |
|---|---|---|---|---|---|
| state | 786 | 3238 | 883 | 3425 | 8332 |
| position_reference | 593 | 5012 | 284 | 2443 | 8332 |
| input | 24 | 3492 | 10 | 4806 | 8332 |
| zero_state | 14 | 3482 | 6 | 4830 | 8332 |
| top | 847 | 3171 | 946 | 3368 | 8332 |
| succfit | 1365 | 88 | 6468 | 411 | 8332 |
| succfit_top | 1363 | 116 | 6388 | 465 | 8332 |

Swap-consistent failed trials: 5121 of 8332 (7659 with another found goal); foil goals reach 5002. Among the 4308 that do not decode: 2977, foil 2928.

Share of failed revisit trials passing the 'decodes' rule: state 0.48, state_ego 0.42, ref 0.67, input 0.42, zero_state 0.42, top 0.48, succfit 0.17, succfit_top 0.18.


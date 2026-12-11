# Goal decode: T4-ictx-gru2048-pilot-xi-s42@final on test sets

Sets [0, 1, 2, 3, 4, 5, 6, 7] (folds [[0, 1, 2, 3], [4, 5, 6, 7]]), 8 lifetimes per set, 10 arenas, schedule k10pass, stride 8. Checkpoint /orcd/pool/003/jackking/cls_runs/paper_memory/runs/T4-ictx-gru2048-pilot-xi-s42/ckpts/navigate_final.pt.

Success in these lifetimes: first trial in a new arena 0.16, follow-ups 0.26 (n 2442), returns 0.21 (n 1937).

## Decode on revisit steps (scored on the other fold's arenas)

| decoder | n | R2 allo | angle allo (median) | R2 ego | angle ego (median) | R2 goal cell | R2 position |
|---|---|---|---|---|---|---|---|
| state | 92881 | -0.40 | 75.5 | -0.01 | 73.6 | -0.30 | -0.55 |
| layer0 | 92881 | -0.53 | 77.8 | -0.07 | 73.5 | -0.37 | -0.84 |
| layer1 | 92881 | -0.30 | 63.9 | -0.02 | 87.8 | -0.37 | -0.20 |
| layer2 | 92881 | -0.23 | 61.2 | -0.01 | 87.5 | -0.34 | -0.09 |
| input | 92881 | -0.72 | 77.2 | -0.06 | 64.2 | -0.51 | -1.35 |
| zero_state | 92881 | -0.29 | 70.7 | -0.02 | 66.2 | -0.22 | -0.59 |
| succfit | 92881 | -0.70 | 123.1 | -0.04 | 94.9 | -0.34 | -0.73 |
| succfit_top | 92881 | -0.55 | 122.9 | -0.01 | 90.3 | -0.60 | -0.38 |
| position_reference | 92881 | 0.50 | 28.9 | 0.58 | 28.9 | -0.01 | -0.00 |
| state, lambda x100 | 92881 | -0.04 | 53.7 | 0.00 | 83.7 | -0.06 | -0.02 |
| state, lambda x10000 | 92881 | 0.00 | 52.9 | 0.00 | 85.8 | -0.01 | 0.01 |
| prefind (fit and scored on pre-find steps) | 114135 | -0.33 | 40.2 | 0.05 | 59.1 | -0.32 | -0.46 |
| position reference on pre-find steps | 114135 | 0.45 | 24.9 | 0.69 | 24.9 | -0.01 | -0.00 |

## Failed against succeeded revisit steps, and pre-find steps

Median angle error of the allocentric vector, then R2 of the goal cell; and the median angle between the policy's mean direction and the decode.

| decoder | failed: angle | failed: R2 goal | succeeded: angle | succeeded: R2 goal | mean dir vs decode: failed | succeeded | pre-find |
|---|---|---|---|---|---|---|---|
| state | 72.4 | -0.31 | 104.7 | -0.92 | 123.7 | 114.2 | 124.4 |
| layer2 | 56.9 | -0.37 | 113.3 | -0.79 | 148.8 | 149.7 | 149.5 |
| succfit | 127.2 | -0.42 | 68.8 | -0.25 | 24.5 | 23.5 | 23.4 |
| succfit_top | 127.2 | -0.71 | 68.1 | -0.33 | 24.2 | 22.8 | 25.2 |
| position_reference | 26.7 | -0.01 | 53.6 | -0.54 | n/a | n/a | n/a |

## Median angle error by step within the revisit trial

| steps | failed: position_reference | failed: state | failed: succfit_top | succeeded: position_reference | succeeded: state | succeeded: succfit_top |
|---|---|---|---|---|---|---|
| 0 to 0 | 27.7 (3330) | 88.9 (3330) | 88.8 (3330) | 41.0 (1049) | 106.2 (1049) | 43.0 (1049) |
| 1 to 4 | n/a (0) | n/a (0) | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| 5 to 19 | 28.0 (6660) | 84.4 (6660) | 99.8 (6660) | 45.3 (1801) | 108.6 (1801) | 47.6 (1801) |
| 20 to 49 | 27.0 (13320) | 77.1 (13320) | 114.8 (13320) | 53.6 (2718) | 106.6 (2718) | 60.7 (2718) |
| 50 to 99 | 26.4 (19980) | 70.8 (19980) | 128.7 (19980) | 61.7 (2440) | 104.0 (2440) | 83.3 (2440) |
| 100 to 200 | 26.4 (39960) | 68.6 (39960) | 134.9 (39960) | 63.2 (1623) | 96.6 (1623) | 101.9 (1623) |

## Behaviour on revisit trials (median of trial medians, degrees)

| trials | n | decode error | mean direction vs decoded | mean direction vs true | action vs decoded | action vs true |
|---|---|---|---|---|---|---|
| failed | 3330 | 71.3 | 124.3 | 133.1 | 97.9 | 100.9 |
| succeeded | 1049 | 104.8 | 115.6 | 51.5 | 94.1 | 71.8 |

Speed (cells per step, median; share of steps below 0.05): revisit_failed 0.24 (0.05); revisit_succeeded 0.27 (0.03); prefind 0.24 (0.05).

## Failed revisit trials at 45 degrees

Decodes: the median decode error is at most the threshold. Follows: the median angle between the policy's mean direction and that decode is. Each control row puts its decode in place of the state's.

| decode from | decodes, follows | decodes, not follows | not decodes, follows | not decodes, not follows | n |
|---|---|---|---|---|---|
| state | 2 | 985 | 318 | 2025 | 3330 |
| position_reference | 14 | 2601 | 3 | 712 | 3330 |
| input | 13 | 938 | 531 | 1848 | 3330 |
| zero_state | 3 | 1111 | 279 | 1937 | 3330 |
| top | 2 | 1362 | 89 | 1877 | 3330 |
| succfit | 44 | 54 | 2602 | 630 | 3330 |
| succfit_top | 43 | 111 | 2455 | 721 | 3330 |

Swap-consistent failed trials: 1290 of 3330 (3014 with another found goal); foil goals reach 1359. Among the 2343 that do not decode: 824, foil 893.

Share of failed revisit trials passing the 'decodes' rule: state 0.30, state_ego 0.11, ref 0.79, input 0.29, zero_state 0.33, top 0.41, succfit 0.03, succfit_top 0.05.


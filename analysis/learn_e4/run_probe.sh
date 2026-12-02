#!/usr/bin/env bash
# Hopfield probe for the learn-E4 line, with the settings of run_relu_mix.sh (Hebbian storage,
# 8 worlds x 20 envs of 20 cells, K = 1 3 5 10 20, whole scaffold and the 500-cell corner).
#
#   CODE=<snapshot> SET=base bash analysis/learn_e4/run_probe.sh [ARRAY]
#   python -m analysis.hopfield_probe.ideal_summary $OUT/probe     # the table
#
# CODE is a scripts/snapshot_code.sh snapshot: the jobs run from it, so later edits to the
# worktree cannot change a queued task. Each ENCS entry is "spec|label|extra probe args".
# Task index = ((encoder * n_regions) + region) * n_seeds + seed.
#
#   SET=base   E4 (the agent's code) at alpha 1 and 0.95, and att0.5 s43, scaffold seeds 0 1 2
#   SET=FILE   any other value: a file with one ENCS entry per line
set -euo pipefail

PY=/home/jackking/.conda/envs/cls/bin/python
CODE=${CODE:?set CODE to a scripts/snapshot_code.sh snapshot}
SET=${SET:-base}
export CODE SET
ROOT=/orcd/pool/003/jackking/cls_runs
E4=$ROOT/encoders/ideal_threshold/E4_r7.5_t0.64_n1024/encoder_final.pt
ATT=$ROOT/sweeps/w52_attract_fwhm/001_att0.5_seed=43/encoder_final.pt

if [[ "$SET" == base ]]; then
    OUT=${OUT:-$ROOT/results/learn_e4/probe_base}
    ENCS=("$E4|E4 alpha 1|" "$ATT|att0.5 s43|" "$E4|E4 alpha 0.95|--alpha 0.95")
    SEEDS=(0 1 2)
else
    OUT=${OUT:?set OUT for a custom SET}
    mapfile -t ENCS < <(grep -v '^\s*#' "$SET" | grep -v '^\s*$')
    read -r -a SEEDS <<< "${SEEDS:-0 1 2}"   # the same three scaffolds as SET=base
fi
REGIONS=("|whole" "0 0 500|corner")
export OUT
NT=$(( ${#ENCS[@]} * ${#REGIONS[@]} * ${#SEEDS[@]} ))

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    mkdir -p "$OUT/logs"
    SEEDS="${SEEDS[*]}" exec sbatch --job-name=le4_probe --partition=ou_bcs_normal,pi_evelina9 \
        --time=3:00:00 --cpus-per-task=16 --mem=32G \
        --array="${1:-0-$(( NT - 1 ))}%${THROTTLE:-6}" \
        --export=ALL,SEEDS="${SEEDS[*]}" \
        --output="$OUT/logs/probe_%A_%a.out" "$0"
fi

cd "$CODE"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
i=$SLURM_ARRAY_TASK_ID
ns=${#SEEDS[@]}; nr=${#REGIONS[@]}
seed=${SEEDS[$(( i % ns ))]}
r=$(( (i / ns) % nr ))
e=$(( i / (ns * nr) ))
echo "host $(hostname)  code $CODE  $(cat GIT_COMMIT 2>/dev/null)"
IFS='|' read -r CK elabel extra <<< "${ENCS[$e]}"
IFS='|' read -r region rlabel <<< "${REGIONS[$r]}"
REG=()
[[ -n "$region" ]] && REG=(--world_region $region)
read -r -a EXTRA <<< "${extra:-}"

"$PY" -m analysis.hopfield_probe.run \
    --ckpt "$CK" --label "$elabel | $rlabel | seed $seed" ${REG[@]+"${REG[@]}"} \
    --n_worlds 8 --n_envs_per_world 20 --k 1 3 5 10 20 \
    --steps 1 2 3 5 10 15 --env_size 20 --Npos 1716 \
    --n_alias 5000 --n_cont_samples 60000 --n_cont_annulus 20000 \
    --seed "$seed" --device cpu --fwhm_fallback 0.25 \
    --storage_rule hebb ${EXTRA[@]+"${EXTRA[@]}"} \
    --out "$OUT/probe/t$i"

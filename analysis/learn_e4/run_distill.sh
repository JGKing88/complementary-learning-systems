#!/usr/bin/env bash
# Stage 1 of the learn-E4 line: fit encoders directly to E4 (encoder_training.train_distill),
# trained on att0.5's patches (sm50, 10% of the scaffold), scored on positions in no patch.
#
#   CODE=<snapshot> bash analysis/learn_e4/run_distill.sh [ARRAY]
#
# CODE is a scripts/snapshot_code.sh snapshot the jobs run from. One GPU task per arm.
#   0 mlp256_f25    att0.5's network (4 x 256 GELU), input bump 0.25 (the agent's)
#   1 mlp256_f10    the same at bump 0.10
#   2 mlp1024_f25   4 x 1024, a capacity control
#   3 sp4096_f25    multiplicative network, 4096 product units, bump 0.25
#   4 sp4096_f10    the same at bump 0.10
set -euo pipefail

PY=/home/jackking/.conda/envs/cls/bin/python
CODE=${CODE:?set CODE to a scripts/snapshot_code.sh snapshot}
SEED=${SEED:-43}
OUT=${OUT:-/orcd/pool/003/jackking/cls_runs/sweeps/learn_e4_distill}
export CODE SEED OUT
ARMS=(
    "mlp256_f25|--encoder_type mlp --hidden_dim 256 --num_hidden_layers 4 --fwhm_ratio 0.25"
    "mlp256_f10|--encoder_type mlp --hidden_dim 256 --num_hidden_layers 4 --fwhm_ratio 0.10"
    "mlp1024_f25|--encoder_type mlp --hidden_dim 1024 --num_hidden_layers 4 --fwhm_ratio 0.25"
    "sp4096_f25|--encoder_type sigma_pi --hidden_dim 4096 --fwhm_ratio 0.25"
    "sp4096_f10|--encoder_type sigma_pi --hidden_dim 4096 --fwhm_ratio 0.10"
)

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    mkdir -p "$OUT/slurm"
    exec sbatch --job-name=le4_distill --partition=ou_bcs_normal,pi_evelina9 \
        --gres=gpu:1 --exclude=node3804 --time=2:00:00 --cpus-per-task=4 --mem=32G \
        --array="${1:-0-$(( ${#ARMS[@]} - 1 ))}" \
        --output="$OUT/slurm/distill_%A_%a.out" "$0"
fi

cd "$CODE"
echo "host $(hostname)  code $CODE  $(cat GIT_COMMIT 2>/dev/null)"
nvidia-smi --query-gpu=name --format=csv,noheader || true
IFS='|' read -r name flags <<< "${ARMS[$SLURM_ARRAY_TASK_ID]}"
read -r -a FL <<< "$flags"
"$PY" -u -m encoder_training.train_distill "${FL[@]}" \
    --output_nonlinearity relu_rank --sparse_active 0.262 --output_center \
    --npos_list sm50 --steps 72000 --batch_size 4096 --lr 3e-4 --seed "$SEED" \
    --save_dir "$OUT" --run_name "${name}_seed=${SEED}"

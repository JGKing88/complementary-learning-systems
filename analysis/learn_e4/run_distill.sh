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
#   5-8 spc*        complex product units (one plane wave per unit): 1024 at bump 0.10 and 0.25,
#                   2048 at 0.10, 1024 at 0.10 with lr 1e-3
#   9-12 coverage   is 10% coverage the limit? spc2048_f10 trained on 20%, 47% (252 small
#                   patches) and 70% of the scaffold, and the 4 x 1024 MLP on 47%; all scored
#                   on positions in no patch
#   13-14           coverage or patch count? spc2048_f10 on 50-cell patches only: 236 (20%, against
#                   mix2's 33 larger patches) and 470 (40%)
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
    "spc1024_f10|--encoder_type sigma_pi_complex --hidden_dim 1024 --fwhm_ratio 0.10"
    "spc1024_f25|--encoder_type sigma_pi_complex --hidden_dim 1024 --fwhm_ratio 0.25"
    "spc2048_f10|--encoder_type sigma_pi_complex --hidden_dim 2048 --fwhm_ratio 0.10"
    "spc1024_f10_lr1e-3|--encoder_type sigma_pi_complex --hidden_dim 1024 --fwhm_ratio 0.10 --lr 1e-3"
    "spc2048_f10_mix2|--encoder_type sigma_pi_complex --hidden_dim 2048 --fwhm_ratio 0.10 --npos_list mix2"
    "spc2048_f10_mixsmall|--encoder_type sigma_pi_complex --hidden_dim 2048 --fwhm_ratio 0.10 --npos_list mixsmall"
    "spc2048_f10_mixtop_xxl|--encoder_type sigma_pi_complex --hidden_dim 2048 --fwhm_ratio 0.10 --npos_list mixtop_xxl"
    "mlp1024_f25_mixsmall|--encoder_type mlp --hidden_dim 1024 --num_hidden_layers 4 --fwhm_ratio 0.25 --npos_list mixsmall"
    "spc2048_f10_sm50x236|--encoder_type sigma_pi_complex --hidden_dim 2048 --fwhm_ratio 0.10 --npos_list sm50x236"
    "spc2048_f10_sm50x470|--encoder_type sigma_pi_complex --hidden_dim 2048 --fwhm_ratio 0.10 --npos_list sm50x470"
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
# shared flags first, the arm's after them, so an arm can override (argparse keeps the last)
"$PY" -u -m encoder_training.train_distill \
    --output_nonlinearity relu_rank --sparse_active 0.262 --output_center \
    --npos_list sm50 --steps 72000 --batch_size 4096 --lr 3e-4 --seed "$SEED" \
    "${FL[@]}" --save_dir "$OUT" --run_name "${name}_seed=${SEED}"

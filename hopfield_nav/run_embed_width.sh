#!/bin/bash
# Does the embedding half-width w = E/6 navigate? Agent-HaSH trained from
# scratch with d0_base's recipe on three thresholded ideal codes, then scored
# with the held-out protocol of cosyne2027/run_agenthash_heldout.sh.
#
# The three encoders are analysis/hopfield_probe/ideal_threshold.py checkpoints:
# 1024 units, 26% active (theta = 0.64), mean rate removed, in a 20 x 20 arena
# (E = 28.3 cells):
#
#     E6  r =  5.0   w = 0.17 E
#     E4  r =  7.5   w = 0.25 E
#     E3  r = 10.0   w = 0.34 E
#
# Each training job is VARIANT=d0_base of run_nav_p2.sh with ENCODER_OVERRIDE.
# The schedule is 725 updates instead of d0_base's 1200, because d0_base hit
# its time limit at update 725 and u725 is the reference. Nothing in the recipe
# reads the total (novelty annealing is off, the env generator is off), so
# updates 1 to 725 are the same computation. SAVE_DIR and WANDB_NAME are set so
# the checkpoint path is known before the job starts and the held-out job can
# be queued behind it.
#
# This script only prints the sbatch commands. SUBMIT=1 runs them.
#
#     bash hopfield_nav/run_embed_width.sh                # print
#     SUBMIT=1 bash hopfield_nav/run_embed_width.sh       # submit 6 + 6 jobs
#     SMOKE=1 SUBMIT=1 bash hopfield_nav/run_embed_width.sh   # E6, 3 updates

set -euo pipefail

REPO=${REPO:-/orcd/home/002/jackking/cls/.claude/worktrees/embedding-paper-section}
RUNS=${CLS_RUNS:-/orcd/pool/003/jackking/cls_runs}
ENC=$RUNS/encoders/ideal_threshold
WIDTHS=${WIDTHS:-"E6:5.0 E4:7.5 E3:10.0"}
SEEDS=${SEEDS:-"42 43"}
UPDATES=${UPDATES:-725}
PARTITION=${PARTITION:-ou_bcs_normal}
TRAIN_TIME=${TRAIN_TIME:-10:00:00}
EVAL_TIME=${EVAL_TIME:-04:00:00}
SUBMIT=${SUBMIT:-0}
SMOKE=${SMOKE:-0}
PREFIX=embw
if [ "$SMOKE" = "1" ]; then
  WIDTHS="E6:5.0"; SEEDS=42; UPDATES=3; PREFIX=embw_smoke
  TRAIN_TIME=00:40:00; EVAL_TIME=00:40:00
fi

# Prints a command, and with SUBMIT=1 runs it and returns the job id in JOB.
JOB=""
run() {
  echo "$*"; echo
  JOB="<jobid>"
  if [ "$SUBMIT" = "1" ]; then JOB=$(eval "$*"); echo "  submitted $JOB"; echo; fi
}

for wr in $WIDTHS; do
  tag=${wr%%:*}; r=${wr##*:}
  encoder=$ENC/${tag}_r${r}_t0.64_n1024/encoder_final.pt
  [ -f "$encoder" ] || { echo "ERROR: no encoder at $encoder" >&2; exit 1; }
  prev_eval=""
  for seed in $SEEDS; do
    name=${PREFIX}_${tag}_s${seed}
    save=$RUNS/agent_ckpts/navigate_$name
    last=navigate_u$UPDATES.pt
    if [ "$SMOKE" = "1" ]; then last=navigate_final.pt; fi
    run "VARIANT=d0_base SEED=$seed REPO=$REPO ENCODER_OVERRIDE=$encoder" \
        "SCHEDULE='interleave:$UPDATES,empty_frac=0.5'" \
        "WANDB_NAME=$name SAVE_DIR=$save" \
        "sbatch --parsable --partition=$PARTITION --time=$TRAIN_TIME" \
        "--job-name=$name $REPO/hopfield_nav/run_nav_p2.sh"
    train=$JOB
    # Held-out jobs of one encoder run one after another: the first builds
    # the 12 GB scaffold cache, which is keyed by the encoder's path.
    dep="afterok:$train"
    if [ -n "$prev_eval" ]; then dep="$dep,afterany:$prev_eval"; fi
    run "CKPT=$save/$last OUT=$RUNS/results/embed_width/$name" \
        "LABEL='$name u$UPDATES' REPO=$REPO SMOKE=$SMOKE" \
        "sbatch --parsable --partition=$PARTITION --time=$EVAL_TIME" \
        "--dependency=$dep --kill-on-invalid-dep=yes" \
        "--job-name=${name}_heldout $REPO/cosyne2027/run_agenthash_heldout.sh"
    prev_eval=$JOB
  done
done

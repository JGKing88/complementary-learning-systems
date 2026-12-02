#!/bin/bash
# Does the embedding half-width w = E/6 navigate? Agent-HaSH trained from
# scratch with d0_base's recipe on four thresholded ideal codes, then scored
# with the held-out protocol of cosyne2027/run_agenthash_heldout.sh.
#
# The four encoders are analysis/hopfield_probe/ideal_threshold.py checkpoints:
# 1024 units, 26% active (theta = 0.64), mean rate removed, in a 20 x 20 arena
# (E = 28.3 cells):
#
#     E6  r =  5.0   w = 0.17 E
#     E4  r =  7.5   w = 0.25 E
#     E3  r = 10.0   w = 0.34 E
#     Eref r = 19.0  w = 0.645 E, the half-width of d0_base's trained encoder
#                    (0.64 E), so this one separates width from kind of code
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
#     SUBMIT=1 bash hopfield_nav/run_embed_width.sh       # submit 8 + 8 jobs
#     SMOKE=1 SUBMIT=1 bash hopfield_nav/run_embed_width.sh   # E6, 3 updates
#
# ALPHA sets the recall's mixing (--hopfield_alpha) and adds it to the run name:
#     ALPHA=0.95 WIDTHS=E6:5.0 SUBMIT=1 bash hopfield_nav/run_embed_width.sh
# trains embw_E6a95_s42 and embw_E6a95_s43.
#
# Q_ONLY=1 turns the multi-step input slot off, so the policy gets raw q once
# (d0_base feeds it twice: the signal slot and the depth-1 multi-step slot), and
# adds "q" to the run name. A WIDTHS entry "d0:" is d0_base's own trained encoder.
#     ALPHA=0.95 Q_ONLY=1 WIDTHS="Eref:19.0 d0:" SUBMIT=1 bash hopfield_nav/run_embed_width.sh
#
# PANORAMA sets the distal panorama's amplitude (--distal_amp) and adds "p" to
# the run name. A WIDTHS entry may carry a threshold as a third field, for an
# active share other than 26%: "E6f10:5.76:1.2816" is w = E/6 at 10% active.
#     ALPHA=0.95 Q_ONLY=1 PANORAMA=1.0 \
#       WIDTHS="E6:5.0 E4:7.5 E6f10:5.76:1.2816 E4f10:8.64:1.2816" \
#       SUBMIT=1 bash hopfield_nav/run_embed_width.sh
#
# RECIPE picks the run_nav_p2.sh variant (default d0_base; se_b8_lr1 and
# se_b8_lr1_h100 are the sample-efficient ones) and GEN=1 trains on generated
# arenas: 20 per update in half the scaffold, with placement, walls and goals
# redrawn every update and 20% of goal cells held out. Both add to the run
# name (_gse, _gseh). EVAL_PARTITION places the held-out jobs, NO_HELDOUT=1
# skips them, and PREFIX renames the series.
#     RECIPE=se_b8_lr1_h100 GEN=1 UPDATES=1000 Q_ONLY=1 PANORAMA=1.0 \
#       WIDTHS="E4f10:8.64:1.2816" SUBMIT=1 bash hopfield_nav/run_embed_width.sh

set -euo pipefail

REPO=${REPO:-/orcd/home/002/jackking/cls/.claude/worktrees/embedding-paper-section}
RUNS=${CLS_RUNS:-/orcd/pool/003/jackking/cls_runs}
ENC=$RUNS/encoders/ideal_threshold
WIDTHS=${WIDTHS:-"E6:5.0 E4:7.5 E3:10.0 Eref:19.0"}
SEEDS=${SEEDS:-"42 43"}
UPDATES=${UPDATES:-725}
PARTITION=${PARTITION:-ou_bcs_normal}
TRAIN_TIME=${TRAIN_TIME:-10:00:00}
EVAL_TIME=${EVAL_TIME:-04:00:00}
# Offline: the stored W&B key was rejected (401) on 2026-11-24. The trainer
# still gets --use_wandb, and the run directory under $CLS_RUNS/wandb can be
# uploaded later with `wandb sync`. WANDB_MODE=online restores d0_base's logging.
WANDB_MODE=${WANDB_MODE:-offline}
SUBMIT=${SUBMIT:-0}
SMOKE=${SMOKE:-0}
ALPHA=${ALPHA:-}
ALPHA_ENV=""; ALPHA_TAG=""
if [ -n "$ALPHA" ]; then
  ALPHA_ENV="HOPFIELD_ALPHA=$ALPHA "
  ALPHA_TAG="a$(printf '%.0f' "$(echo "$ALPHA * 100" | bc -l)")"
fi
Q_ONLY=${Q_ONLY:-0}
Q_ENV=""; Q_TAG=""
if [ "$Q_ONLY" = "1" ]; then Q_ENV="INPUT_HOPFIELD_MULTISTEP=none "; Q_TAG=q; fi
# MULTISTEP gives the recall depths of the extra q channels, in place of
# d0_base's depth 1 (a copy of q). MULTISTEP=2 feeds q after one step (the
# signal slot) and q after two steps; the run name gets "m2".
MULTISTEP=${MULTISTEP:-}
if [ -n "$MULTISTEP" ]; then
  if [ "$Q_ONLY" = "1" ]; then echo "ERROR: Q_ONLY and MULTISTEP are alternatives" >&2; exit 1; fi
  Q_ENV="INPUT_HOPFIELD_MULTISTEP='$MULTISTEP' "; Q_TAG=m$(echo "$MULTISTEP" | tr -d ' ')
fi
RECIPE=${RECIPE:-d0_base}
GEN=${GEN:-0}
EVAL_PARTITION=${EVAL_PARTITION:-$PARTITION}
NO_HELDOUT=${NO_HELDOUT:-0}
G_ENV=""; R_TAG=""
if [ "$GEN" = "1" ]; then
  G_ENV="ENV_GENERATOR=1 PLACE_REGION=rect:0,0,858,1716 PLACE_MARGIN=80 REFRESH_PLACE=1 REFRESH_WALL=1 REFRESH_GOAL=1 WALL_SEEDS=0,10000000 GOAL_VAL_FRAC=0.2 N_TRAIN_DISTRACTORS_MAX=9 "
  R_TAG=_g
fi
case "$RECIPE" in
  d0_base) ;;
  se_b8_lr1) R_TAG=${R_TAG:-_}se ;;
  se_b8_lr1_h100) R_TAG=${R_TAG:-_}seh ;;
  *) R_TAG=${R_TAG:-_}$RECIPE ;;
esac
PANORAMA=${PANORAMA:-}
P_ENV=""; P_TAG=""
if [ -n "$PANORAMA" ]; then P_ENV="DISTAL_AMP=$PANORAMA "; P_TAG=p; fi
D0_ENCODER="$RUNS/sweeps/w52_attract_fwhm/001_att0.5_seed=43/encoder_final.pt"
PREFIX=${PREFIX:-embw}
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

# learn-E4 (docs/EXPERIMENTS_LEARN_E4.md on worktree-learn-e4-embedding): a WIDTHS entry
# "tag=PATH" trains on the encoder checkpoint at PATH. FWHM sets the agent's input bump
# (--fwhm_ratio); it must match the encoder's training bump. The held-out scorer reads it
# from the agent checkpoint.
#     REPO=<snapshot> PREFIX=le4 FWHM=0.10 RECIPE=se_b8_lr1_h100 GEN=1 UPDATES=1000 \
#       ALPHA=0.95 MULTISTEP=2 PANORAMA=1.0 WIDTHS="spc5=/path/encoder_final.pt" \
#       SUBMIT=1 bash hopfield_nav/run_embed_width.sh
FWHM=${FWHM:-}
F_ENV=""
# node3804 fails CUDA init while its jobs exit 0 (2026-12-02).
EXCLUDE=${EXCLUDE:-node3804}
if [ -n "$FWHM" ]; then F_ENV="FWHM_RATIO=$FWHM "; fi

for wr in $WIDTHS; do
  if [[ "$wr" == *=* ]]; then
    tag=${wr%%=*}; encoder=${wr#*=}
  else
    IFS=: read -r tag r theta <<< "$wr"
    theta=${theta:-0.64}
    encoder=$ENC/${tag}_r${r}_t${theta}_n1024/encoder_final.pt
  fi
  if [ "$tag" = "d0" ]; then encoder=$D0_ENCODER; fi
  [ -f "$encoder" ] || { echo "ERROR: no encoder at $encoder" >&2; exit 1; }
  prev_eval=""
  for seed in $SEEDS; do
    name=${PREFIX}_${tag}${ALPHA_TAG}${Q_TAG}${P_TAG}${R_TAG}_s${seed}
    save=$RUNS/agent_ckpts/navigate_$name
    last=navigate_u$UPDATES.pt
    if [ "$SMOKE" = "1" ]; then last=navigate_final.pt; fi
    run "${ALPHA_ENV}${Q_ENV}${P_ENV}${G_ENV}${F_ENV}VARIANT=$RECIPE SEED=$seed REPO=$REPO ENCODER_OVERRIDE='$encoder'" \
        "SCHEDULE='interleave:$UPDATES,empty_frac=0.5'" \
        "WANDB_NAME=$name WANDB_MODE=$WANDB_MODE SAVE_DIR=$save" \
        "sbatch --parsable --partition=$PARTITION --exclude=$EXCLUDE --time=$TRAIN_TIME" \
        "--job-name=$name $REPO/hopfield_nav/run_nav_p2.sh"
    train=$JOB
    if [ "$NO_HELDOUT" = "1" ]; then continue; fi
    # Held-out jobs of one encoder run one after another: the first builds
    # the 12 GB scaffold cache, which is keyed by the encoder's path.
    dep="afterok:$train"
    if [ -n "$prev_eval" ]; then dep="$dep,afterany:$prev_eval"; fi
    run "CKPT=$save/$last OUT=$RUNS/results/embed_width/$name" \
        "LABEL='$name u$UPDATES' REPO=$REPO SMOKE=$SMOKE" \
        "sbatch --parsable --partition=$EVAL_PARTITION --exclude=$EXCLUDE --time=$EVAL_TIME" \
        "--dependency=$dep --kill-on-invalid-dep=yes" \
        "--job-name=${name}_heldout $REPO/cosyne2027/run_agenthash_heldout.sh"
    prev_eval=$JOB
  done
done

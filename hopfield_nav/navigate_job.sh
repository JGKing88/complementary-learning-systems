# Shared body of run_explore.sh / run_exploit.sh / run_navigate.sh.
#
# Sourced, not executed, and only after the caller has `cd`-ed to the repo root
# -- SLURM copies the batch script to a node-local spool directory, so
# $BASH_SOURCE points somewhere useless and a relative path from the repo root
# is the only thing that resolves. Same reason scripts/cls_env.sh says so.
#
# This file is a pass-through, not a policy. Every one of `train_navigate`'s
# flags has an environment variable here, named after it in upper case, and
# **an unset variable is not passed at all**. That rule is what makes the two
# cases work with one table:
#
#   fresh run  -- an unpassed flag falls back to the trainer's own argparse
#                 default, which is where those defaults belong.
#   LOAD_CKPT  -- an unpassed flag is inherited from the parent checkpoint,
#                 because `--load_checkpoint` takes the parent's config as its
#                 base and lets only the flags actually on the command line
#                 override it. A launcher that spelled out a value it did not
#                 mean would silently overwrite the parent.
#
# So a launcher sets only what it wants to say. run_navigate.sh sets everything
# (guarded on LOAD_CKPT); run_explore.sh and run_exploit.sh set a handful.
#
# Only three are always passed: SCHEDULE (required), ENCODER (the trainer
# requires it) and DEVICE.
#
# Booleans take 1/0 (also true/false, yes/no, on/off) and become --flag or
# --no-flag. Lists take a space-separated string: LAMBDAS="11 12 13".

set -euo pipefail

if [ -z "${SCHEDULE:-}" ]; then
    echo "ERROR: SCHEDULE is required, e.g. SCHEDULE='explore:600'" >&2
    exit 1
fi

ENCODER=${ENCODER:-encoders/run_20260422_185816/encoder_best.pt}
DEVICE=${DEVICE:-cuda}

module load miniforge/24.3.0-0
module load cuda/13.0.1

source activate cls
# wandb auth comes from ~/.netrc (machine api.wandb.ai). Run `wandb login`
# once if it is missing; never paste an API key into a tracked script.
unset CUDA_VISIBLE_DEVICES

source scripts/cls_env.sh

ARGS=(
    --encoder_checkpoint "$ENCODER"
    --schedule "$SCHEDULE"
    --device "$DEVICE"
)

# Each helper ends in `return 0` on purpose: `[ -n "" ] && ...` as the last
# command would make the function return non-zero, and under `set -e` that
# exits the job. An unset knob is the normal case, not a failure.
_arg()  { [ -n "${2:-}" ] && ARGS+=("--$1" "$2"); return 0; }
_list() { [ -n "${2:-}" ] && { ARGS+=("--$1"); for _v in $2; do ARGS+=("$_v"); done; }; return 0; }
_bool() {
    case "${2:-}" in
        1|true|True|yes|on)   ARGS+=("--$1") ;;
        0|false|False|no|off) ARGS+=("--no-$1") ;;
    esac
    return 0
}

# --- Encoder / scaffold ----------------------------------------------------
_arg  encoder_gain                    "${ENCODER_GAIN:-}"
_arg  hopfield_beta                   "${HOPFIELD_BETA:-}"
_arg  hopfield_alpha                  "${HOPFIELD_ALPHA:-}"
_arg  fwhm_ratio                      "${FWHM_RATIO:-}"
_list lambdas                         "${LAMBDAS:-}"
_arg  Np                              "${NP:-}"
_bool static-vectorhash               "${STATIC_VECTORHASH:-}"

# --- Environment -----------------------------------------------------------
_arg  size                            "${SIZE:-}"
_arg  observation_size                "${OBSERVATION_SIZE:-}"
_arg  distal_amp                      "${DISTAL_AMP:-}"
_arg  movement_mode                   "${MOVEMENT_MODE:-}"
_arg  goal_reward                     "${GOAL_REWARD:-}"
_arg  goal_radius                     "${GOAL_RADIUS:-}"
_arg  time_penalty                    "${TIME_PENALTY:-}"
_bool continuous_normalize            "${CONTINUOUS_NORMALIZE:-}"
_arg  max_action_norm                 "${MAX_ACTION_NORM:-}"
_arg  min_action_norm                 "${MIN_ACTION_NORM:-}"
_bool allow_offcell_store             "${ALLOW_OFFCELL_STORE:-}"
_arg  wall_resolution                 "${WALL_RESOLUTION:-}"
_arg  distal_amp                      "${DISTAL_AMP:-}"
_arg  memory_backend                  "${MEMORY_BACKEND:-}"
_arg  grid_mlp_checkpoint             "${GRID_MLP_CHECKPOINT:-}"
_bool scale_q_by_c                    "${SCALE_Q_BY_C:-}"
_bool input_memory_conf               "${INPUT_MEMORY_CONF:-}"
_arg  recurrent_memory_checkpoint     "${RECURRENT_MEMORY_CHECKPOINT:-}"
_arg  recurrent_c_scale               "${RECURRENT_C_SCALE:-}"
_bool trainable_memory                "${TRAINABLE_MEMORY:-}"
_arg  trainable_memory_init           "${TRAINABLE_MEMORY_INIT:-}"
_arg  trainable_memory_hidden         "${TRAINABLE_MEMORY_HIDDEN:-}"
_arg  trainable_memory_lr_scale       "${TRAINABLE_MEMORY_LR_SCALE:-}"
_bool input_grid_code                 "${INPUT_GRID_CODE:-}"
_arg  aux_goal_weight                 "${AUX_GOAL_WEIGHT:-}"
_arg  aux_disp_weight                 "${AUX_DISP_WEIGHT:-}"
_arg  head_mlp_layers                 "${HEAD_MLP_LAYERS:-}"
_bool freeze_trunk                    "${FREEZE_TRUNK:-}"
_bool freeze_view_input               "${FREEZE_VIEW_INPUT:-}"
_arg  teacher_noise_deg               "${TEACHER_NOISE_DEG:-}"
_arg  sup_epochs                      "${SUP_EPOCHS:-}"
_arg  synth_rehearsal_steps           "${SYNTH_REHEARSAL_STEPS:-}"
_arg  synth_rehearsal_batch           "${SYNTH_REHEARSAL_BATCH:-}"
_list synth_rehearsal_iters           "${SYNTH_REHEARSAL_ITERS:-}"
_arg  synth_rehearsal_tbptt           "${SYNTH_REHEARSAL_TBPTT:-}"
_bool synth_rehearsal_balance         "${SYNTH_REHEARSAL_BALANCE:-}"
_arg  synth_rehearsal_cap             "${SYNTH_REHEARSAL_CAP:-}"
_arg  synth_rehearsal_prefind         "${SYNTH_REHEARSAL_PREFIND:-}"
_arg  synth_rehearsal_pursue_known    "${SYNTH_REHEARSAL_PURSUE_KNOWN:-}"
_arg  hopfield_storage_rule           "${HOPFIELD_STORAGE_RULE:-}"
_bool egocentric_heading              "${EGOCENTRIC_HEADING:-}"
_bool reset_state_on_teleport         "${RESET_STATE_ON_TELEPORT:-}"

# --- Agent -----------------------------------------------------------------
_arg  hopfield_mode                   "${HOPFIELD_MODE:-}"
_arg  hidden_size                     "${HIDDEN_SIZE:-}"
_arg  num_rnn_layers                  "${NUM_RNN_LAYERS:-}"
_arg  init_log_std                    "${INIT_LOG_STD:-}"
_bool freeze_log_std                  "${FREEZE_LOG_STD:-}"
_bool input_prev_reward               "${INPUT_PREV_REWARD:-}"
_bool input_prev_action               "${INPUT_PREV_ACTION:-}"
_bool input_prev_displacement         "${INPUT_PREV_DISPLACEMENT:-}"
_bool action_squash                   "${ACTION_SQUASH:-}"
_bool state_dependent_std             "${STATE_DEPENDENT_STD:-}"
_arg  log_std_min                     "${LOG_STD_MIN:-}"
_arg  log_std_max                     "${LOG_STD_MAX:-}"
_bool action_polar                    "${ACTION_POLAR:-}"
_arg  init_log_kappa                  "${INIT_LOG_KAPPA:-}"
_arg  log_kappa_min                   "${LOG_KAPPA_MIN:-}"
_arg  log_kappa_max                   "${LOG_KAPPA_MAX:-}"
_bool input_abs_position              "${INPUT_ABS_POSITION:-}"
_bool input_chart_frac                "${INPUT_CHART_FRAC:-}"
_bool input_q_magnitude               "${INPUT_Q_MAGNITUDE:-}"
_bool input_visited                   "${INPUT_VISITED:-}"
_arg  aux_visited_weight              "${AUX_VISITED_WEIGHT:-}"
_arg  aux_visited_radius              "${AUX_VISITED_RADIUS:-}"
_arg  log_kappa_max_end               "${LOG_KAPPA_MAX_END:-}"
_arg  log_kappa_anneal_updates       "${LOG_KAPPA_ANNEAL_UPDATES:-}"
_arg  init_speed_mu                   "${INIT_SPEED_MU:-}"
_arg  init_speed_nu                   "${INIT_SPEED_NU:-}"
_arg  speed_nu_min                    "${SPEED_NU_MIN:-}"
_arg  speed_nu_max                    "${SPEED_NU_MAX:-}"
_arg  speed_mu_eps                    "${SPEED_MU_EPS:-}"
_arg  dir_soft                        "${DIR_SOFT:-}"
_arg  freeze_speed                    "${FREEZE_SPEED:-}"
_bool input_hopfield_raw              "${INPUT_HOPFIELD_RAW:-}"
_bool input_hopfield_signal           "${INPUT_HOPFIELD_SIGNAL:-}"
_bool input_sensory                   "${INPUT_SENSORY:-}"
_bool input_encoded_state             "${INPUT_ENCODED_STATE:-}"
_bool input_goal_in_memory            "${INPUT_GOAL_IN_MEMORY:-}"
_list input_hopfield_multistep        "${INPUT_HOPFIELD_MULTISTEP:-}"
_arg  rnn_cell                        "${RNN_CELL:-}"
_arg  rnn_nonlinearity                "${RNN_NONLINEARITY:-}"

# --- Optimization ----------------------------------------------------------
_arg  lr                              "${LR:-}"
_arg  move_ent_coef                   "${MOVE_ENT_COEF:-}"
_arg  ppo_clip_coef                   "${PPO_CLIP_COEF:-}"
_arg  ppo_epochs                      "${PPO_EPOCHS:-}"
_arg  n_minibatches                   "${N_MINIBATCHES:-}"
_arg  target_kl                       "${TARGET_KL:-}"
_arg  lr_warmup_updates               "${LR_WARMUP_UPDATES:-}"
_arg  lr_warmup_start_frac            "${LR_WARMUP_START_FRAC:-}"
_arg  adaptive_kl                     "${ADAPTIVE_KL:-}"
_arg  adaptive_kl_factor              "${ADAPTIVE_KL_FACTOR:-}"
_arg  adaptive_lr_min                 "${ADAPTIVE_LR_MIN:-}"
_arg  adaptive_lr_max                 "${ADAPTIVE_LR_MAX:-}"
_arg  gamma                           "${GAMMA:-}"
_arg  gae_lambda                      "${GAE_LAMBDA:-}"
_arg  vf_coef                         "${VF_COEF:-}"

# --- Reward shaping --------------------------------------------------------
_arg  novelty_reward                  "${NOVELTY_REWARD:-}"
_bool novelty_anneal                  "${NOVELTY_ANNEAL:-}"
_arg  revisit_anneal_updates          "${REVISIT_ANNEAL_UPDATES:-}"
_arg  alias_mod                       "${ALIAS_MOD:-}"
_arg  place_dropout                   "${PLACE_DROPOUT:-}"
_arg  heading_dropout                 "${HEADING_DROPOUT:-}"
_bool persistence_one_sided           "${PERSISTENCE_ONE_SIDED:-}"
_bool novelty_scale_remaining         "${NOVELTY_SCALE_REMAINING:-}"
_arg  novelty_scale_cap               "${NOVELTY_SCALE_CAP:-}"
_arg  revisit_penalty                 "${REVISIT_PENALTY:-}"
_arg  wall_penalty                    "${WALL_PENALTY:-}"
_arg  persistence_bonus               "${PERSISTENCE_BONUS:-}"
_bool persistence_realized            "${PERSISTENCE_REALIZED:-}"

# --- Explore-regime behavior -----------------------------------------------
_arg  regime_assignment               "${REGIME_ASSIGNMENT:-}"
_arg  env_repeats                     "${ENV_REPEATS:-}"
_bool redraw_goal_per_rollout         "${REDRAW_GOAL_PER_ROLLOUT:-}"
_bool task_novelty_after_store        "${TASK_NOVELTY_AFTER_STORE:-}"
_arg  obs_dropout                     "${OBS_DROPOUT:-}"
_arg  exploit_obs_dropout             "${EXPLOIT_OBS_DROPOUT:-}"
_arg  exploit_heading_dropout         "${EXPLOIT_HEADING_DROPOUT:-}"
_arg  ewc_lambda                      "${EWC_LAMBDA:-}"
_arg  prior_kl_coef                   "${PRIOR_KL_COEF:-}"
_arg  fisher_trajectories             "${FISHER_TRAJECTORIES:-}"
_bool reset_kappa_head                "${RESET_KAPPA_HEAD:-}"
_bool eval_deterministic              "${EVAL_DETERMINISTIC:-}"
_bool explore_goals_off               "${EXPLORE_GOALS_OFF:-}"
_bool explore_ends_on_goal            "${EXPLORE_ENDS_ON_GOAL:-}"
_arg  epsilon_explore                 "${EPSILON_EXPLORE:-}"
_arg  epsilon_anneal_updates          "${EPSILON_ANNEAL_UPDATES:-}"

# --- Env generator / train-val splits (docs/EVAL_SPLITS_DESIGN.md) ---------
# Unset, every launcher takes the historical placement path and these are
# inert. ENV_GENERATOR=1 draws envs from the declared domains; a PLACE_REGION
# rect or a GOAL_REGION ring/interior/quadrant is what gives the checkpoint an
# OOD val set later (`eval_all --split place=ood`). REFRESH_GOAL replaces the
# deleted --randomize_goal_per_rollout, which this file used to pass through.
_bool env_generator                   "${ENV_GENERATOR:-}"
_arg  place_region                    "${PLACE_REGION:-}"
_arg  goal_region                     "${GOAL_REGION:-}"
_arg  wall_seeds                      "${WALL_SEEDS:-}"
_arg  place_margin                    "${PLACE_MARGIN:-}"
_arg  goal_val_frac                   "${GOAL_VAL_FRAC:-}"
_arg  refresh_place                   "${REFRESH_PLACE:-}"
_arg  refresh_wall                    "${REFRESH_WALL:-}"
_arg  refresh_goal                    "${REFRESH_GOAL:-}"
_arg  refresh_size                    "${REFRESH_SIZE:-}"

# --- Distractors -----------------------------------------------------------
_arg  n_train_distractors_min         "${N_TRAIN_DISTRACTORS_MIN:-}"
_arg  n_train_distractors_max         "${N_TRAIN_DISTRACTORS_MAX:-}"
_arg  n_train_emp_distractors_min     "${N_TRAIN_EMP_DISTRACTORS_MIN:-}"
_arg  n_train_emp_distractors_max     "${N_TRAIN_EMP_DISTRACTORS_MAX:-}"
_arg  n_train_distractors_max_end     "${N_TRAIN_DISTRACTORS_MAX_END:-}"
_arg  n_train_emp_distractors_max_end "${N_TRAIN_EMP_DISTRACTORS_MAX_END:-}"
_arg  distractor_curriculum_updates   "${DISTRACTOR_CURRICULUM_UPDATES:-}"

# --- log-sigma anneal ------------------------------------------------------
_arg  log_std_anneal_start_update     "${LOG_STD_ANNEAL_START_UPDATE:-}"
_arg  log_std_anneal_end_update       "${LOG_STD_ANNEAL_END_UPDATE:-}"
_arg  log_std_anneal_target           "${LOG_STD_ANNEAL_TARGET:-}"

# --- Rollout shape ---------------------------------------------------------
_arg  batch_envs                      "${BATCH_ENVS:-}"
_arg  steps_per_rollout               "${STEPS_PER_ROLLOUT:-}"
_arg  num_worlds                      "${NUM_WORLDS:-}"
_arg  envs_per_world                  "${ENVS_PER_WORLD:-}"
_arg  seed                            "${SEED:-}"

# --- Eval ------------------------------------------------------------------
_arg  num_val_envs                    "${NUM_VAL_ENVS:-}"
_arg  n_val_trials                    "${N_VAL_TRIALS:-}"
_list val_distractors                 "${VAL_DISTRACTORS:-}"
_arg  eval_every                      "${EVAL_EVERY:-}"
_arg  print_every                     "${PRINT_EVERY:-}"
_arg  eval_scope                      "${EVAL_SCOPE:-}"
_arg  eval_max_steps                  "${EVAL_MAX_STEPS:-}"

# --- Artifacts / logging ---------------------------------------------------
_arg  ckpt_every                      "${CKPT_EVERY:-}"
_arg  save_dir                        "${SAVE_DIR:-}"
_arg  load_checkpoint                 "${LOAD_CKPT:-}"
_arg  wandb_project                   "${WANDB_PROJECT:-}"
[ "${USE_WANDB:-1}" != "0" ] && ARGS+=(--use_wandb)

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "SLURM output log: /home/jackking/cls/hopfield_nav/logs/slurm_${JOB_LABEL:-navigate}_${SLURM_JOB_ID}.out"
fi
echo "=== ${JOB_LABEL:-navigate}  schedule='$SCHEDULE' ==="
if [ -n "${LOAD_CKPT:-}" ]; then
    echo "    resuming from $LOAD_CKPT"
    echo "    (config inherited from it; only the flags set above override)"
else
    echo "    fresh init, encoder=$ENCODER"
fi

# DRY_RUN=1 prints the assembled command, one flag per line, and stops --
# for checking what a launcher variant resolves to without a GPU.
if [ -n "${DRY_RUN:-}" ]; then
    printf '  %s\n' python -u -m hopfield_nav.train_navigate "${ARGS[@]}" ${EXTRA:-}
    exit 0
fi

# EXTRA is unquoted on purpose: it is a flag string, not one argument.
python -u -m hopfield_nav.train_navigate "${ARGS[@]}" ${EXTRA:-}

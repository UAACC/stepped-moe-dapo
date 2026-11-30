#!/bin/bash
# DAPO training (verl main_ppo, VeOmni engine, vLLM rollout) with run-time verification.
# Usage: docs/3-usage.md. Verification of the algorithm: docs/evidence/verification-results.md.
#
# Usage:  dapo/train.sh [--dry-run] [PRESET.env ...] [KEY=VAL ...] [-- extra hydra overrides ...]
#   --dry-run: preflight + effective-config check + print the config, no training.
#   Presets (dapo/presets/*.env) are sourced in order, then KEY=VAL arguments override them.
#   Needs an active Python environment with verl, VeOmni, vLLM and this repo installed
#   (pip install --no-deps --no-build-isolation -e <repo>); it loads no modules and submits nothing.
#
# The DAPO algorithm settings (clip 0.2/0.28, token-mean loss, GRPO advantages, no KL, dynamic sampling
# on accuracy, soft overlong punishment) are NOT knobs: they come from dapo_check/config.py, the
# configuration verified in experiment 05. Before training, the composed verl config is checked
# against it and the run aborts on any mismatch.
#
# Steps: preflight (model / data / knobs / versions) -> segment-routing L0 checks (segment checkpoints)
#        -> effective-config check -> train -> probe report (PROBES=1).
# Outputs in $RUN: run_info.json, knobs.env, effective_config.yaml, config_check.txt, train.log,
#        probes/ and probe_report.json (PROBES=1), ckpt/ (SAVE_FREQ > 0).
set -uo pipefail
# The whole script is one function, parsed completely before it runs: editing this file while a job
# executes it can then not change that job (bash reads scripts lazily; one of our runs lost its post-training
# steps that way).
main() {
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SMOE_REPO=${SMOE_REPO:-$(dirname "$HERE")}
export PYTHONPATH=$SMOE_REPO:${PYTHONPATH:-}

EXTRA=()
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --) shift; EXTRA=("$@"); break ;;
    --dry-run) DRY_RUN=1 ;;
    *.env) [[ -f $1 ]] || { echo "preset $1 not found"; exit 2; }; set -a; source "$1"; set +a ;;
    *=*) export "$1" ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument $1 (expected PRESET.env, KEY=VAL or --)"; exit 2 ;;
  esac
  shift
done

# ------------------------------------------------------------------ knobs
: "${MODEL:?set MODEL=<checkpoint dir>}" "${TRAIN:?set TRAIN=<train parquet>}"
VAL=${VAL:-}
TAG=${TAG:-dapo}
NNODES=${NNODES:-1}           # >1 needs a running Ray cluster (RAY_ADDRESS), see docs/3-usage.md
NGPU=${NGPU:-4}               # GPUs per node used by verl
EP=${EP:-$NGPU}               # VeOmni expert-parallel size (1 for dense models)
TP=${TP:-$NGPU}               # vLLM tensor-parallel size per rollout replica
GPU_UTIL=${GPU_UTIL:-0.6}     # vLLM gpu_memory_utilization
N=${N:-8}                     # responses per prompt (G)
BSZ=${BSZ:-8}                 # prompts per rollout step
MINI=${MINI:-$BSZ}            # prompts per PPO mini-batch: BSZ/MINI gradient updates per step
MAX_PROMPT=${MAX_PROMPT:-1024}
MAX_RESP=${MAX_RESP:-2048}    # L_max of Eq. 13 (generation cap)
OVERLONG=${OVERLONG:-512}     # L_cache of Eq. 13
WARMUP=${WARMUP:-0}           # lr warm-up steps (paper: 20)
STEPS=${STEPS:-5}
TEST_FREQ=${TEST_FREQ:--1}
VAL_BEFORE=${VAL_BEFORE:-False}
SAVE_FREQ=${SAVE_FREQ:--1}
OFFLOAD=${OFFLOAD:-False}            # verl manual param/optimizer offload
FSDP_OFFLOAD=${FSDP_OFFLOAD:-False}  # VeOmni FSDP2 CPUOffloadPolicy; use with OFFLOAD=False
BUCKET_MB=${BUCKET_MB:-1024}         # weight-sync bucket to vLLM
REPLAY=${REPLAY:-disabled}           # disabled | R3 (rollout routing replay; recommended for MoE)
TOKLEN=${TOKLEN:-$(( (MAX_PROMPT + MAX_RESP) * 2 ))}  # ppo_max_token_len_per_gpu
MOE_IMPL=${MOE_IMPL:-fused_triton}   # VeOmni MoE kernel ("fused" = quack needs SM90; fused_triton verified)
ATTN_IMPL=${ATTN_IMPL:-flash_attention_2}
GDN_IMPL=${GDN_IMPL:-fla}            # Qwen3.5/3.6 GatedDeltaNet kernels
PROBES=${PROBES:-1}                  # run-time verification probes (experiment 05 L4b), cheap
SEG_CHECKS=${SEG_CHECKS:-1}          # segment-routing L0 checks before a segment run
LOGGER=${LOGGER:-'["console"]'}
PROFILE=${PROFILE:-dapo}             # dapo (training) | miles_ci | miles_ci_tokenmean (learning-gate parity only)
REWARD_VARIANT=${REWARD_VARIANT:-}   # empty = the profile's verifier (dapo: strict); dapo also allows lenient (separate arm)
THINKING=${THINKING:-False}          # chat-template enable_thinking
export SMOE_TRAINABLE=${SMOE_TRAINABLE:-}   # router_only | router_ffn | full | empty (= all trainable)
if [[ $REPLAY == R3 ]]; then ROLLOUT_RR=True; else ROLLOUT_RR=False; fi

RUNS_ROOT=${RUNS_ROOT:-$PWD/runs}
RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)}   # e.g. the scheduler job id
RUN=${OUT_DIR:-$RUNS_ROOT/dapo_${TAG}_${RUN_ID}}   # fixed OUT_DIR = resumable
mkdir -p "$RUN"
export RAY_TMPDIR=${RAY_TMPDIR:-${TMPDIR:-/tmp}/ray}
# Some job schedulers set the AMD variable ROCR_VISIBLE_DEVICES next to CUDA_VISIBLE_DEVICES;
# verl workers refuse to start when both are set (verl/single_controller/base/worker.py).
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export VLLM_USE_V1=1

KNOBS=(MODEL TRAIN VAL TAG NNODES NGPU EP TP GPU_UTIL N BSZ MINI MAX_PROMPT MAX_RESP OVERLONG WARMUP STEPS TEST_FREQ
       VAL_BEFORE SAVE_FREQ OFFLOAD FSDP_OFFLOAD BUCKET_MB REPLAY TOKLEN MOE_IMPL ATTN_IMPL GDN_IMPL PROBES SMOE_TRAINABLE
       PROFILE REWARD_VARIANT THINKING)
for k in "${KNOBS[@]}"; do printf '%s=%q\n' "$k" "${!k}"; done > "$RUN/knobs.env"
echo "=== DAPO run $RUN"; cat "$RUN/knobs.env"
if [[ -f $SMOE_REPO/SNAPSHOT_COMMIT ]]; then cp "$SMOE_REPO/SNAPSHOT_COMMIT" "$RUN/git.txt"; cp "$SMOE_REPO/SNAPSHOT_STATUS" "$RUN/git_status.txt"
else git -C "$SMOE_REPO" rev-parse HEAD > "$RUN/git.txt" 2>/dev/null; git -C "$SMOE_REPO" status --short > "$RUN/git_status.txt" 2>/dev/null; fi

# ------------------------------------------------------------------ preflight
echo "=== preflight"
KV=(); for k in "${KNOBS[@]}"; do KV+=("$k=${!k}"); done
python -m dapo_check.preflight --model "$MODEL" --train "$TRAIN" ${VAL:+--val "$VAL"} --knobs "${KV[@]}" \
  --out "$RUN/run_info.json" || { echo "preflight failed; not training"; exit 1; }
SEGMENT=$(jq -r 'if .segment_routing.mode == "segment" and (.segment_routing.segment_length // 1) > 1 then 1 else 0 end' "$MODEL/config.json")
if [[ $SEGMENT == 1 && $SEG_CHECKS == 1 && $DRY_RUN == 0 ]]; then
  echo "=== segment-routing L0 checks"
  python "$SMOE_REPO/tests/run_l0_checks.py" --out "$RUN" > "$RUN/l0_checks.log" 2>&1 \
    || { tail -30 "$RUN/l0_checks.log"; echo "segment-routing checks failed; not training"; exit 1; }
  tail -1 "$RUN/l0_checks.log"
fi

# ------------------------------------------------------------------ verl config
mapfile -t DAPO_ARGS < <(python -m dapo_check.config_check overrides "$MAX_RESP" "$OVERLONG" "$WARMUP" "$PROFILE" "$REWARD_VARIANT")
[[ ${#DAPO_ARGS[@]} -gt 10 ]] || { echo "could not get the DAPO overrides"; exit 1; }
ARGS=(
  model_engine=veomni
  "${DAPO_ARGS[@]}"
  data.train_files="$TRAIN"
  data.val_files="${VAL:-$TRAIN}"
  data.prompt_key=prompt
  data.truncation=left
  data.max_prompt_length=$MAX_PROMPT
  data.train_batch_size=$BSZ
  data.filter_overlong_prompts=True
  +data.apply_chat_template_kwargs.enable_thinking=$THINKING
  actor_rollout_ref.model.path="$MODEL"
  actor_rollout_ref.model.external_lib=smoe.verl_ext
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.actor.optim.weight_decay=0.1
  actor_rollout_ref.actor.optim.clip_grad=1.0
  actor_rollout_ref.actor.ppo_mini_batch_size=$MINI
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$TOKLEN
  actor_rollout_ref.actor.veomni.param_offload=$OFFLOAD
  actor_rollout_ref.actor.veomni.optimizer_offload=$OFFLOAD
  actor_rollout_ref.actor.veomni.enable_fsdp_offload=$FSDP_OFFLOAD
  actor_rollout_ref.actor.veomni.expert_parallel_size=$EP
  actor_rollout_ref.actor.veomni.ulysses_parallel_size=1
  actor_rollout_ref.actor.veomni.attn_implementation=$ATTN_IMPL
  actor_rollout_ref.actor.veomni.moe_implementation=$MOE_IMPL
  actor_rollout_ref.actor.veomni.causal_conv1d_implementation=$GDN_IMPL
  actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=$GDN_IMPL
  actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=$GDN_IMPL
  actor_rollout_ref.actor.veomni.router_replay.mode=$REPLAY
  actor_rollout_ref.rollout.enable_rollout_routing_replay=$ROLLOUT_RR
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.tensor_model_parallel_size=$TP
  actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_UTIL
  actor_rollout_ref.rollout.n=$N
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.enforce_eager=True
  actor_rollout_ref.rollout.max_num_batched_tokens=$(( MAX_PROMPT + MAX_RESP ))
  actor_rollout_ref.rollout.max_model_len=$(( MAX_PROMPT + MAX_RESP ))
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=$BUCKET_MB
  actor_rollout_ref.rollout.val_kwargs.do_sample=False
  actor_rollout_ref.rollout.val_kwargs.temperature=0
  trainer.logger="$LOGGER"
  trainer.project_name=smoe-dapo
  trainer.experiment_name="$TAG"
  trainer.n_gpus_per_node=$NGPU
  trainer.nnodes=$NNODES
  trainer.val_before_train=$VAL_BEFORE
  trainer.test_freq=$TEST_FREQ
  trainer.save_freq=$SAVE_FREQ
  trainer.total_epochs=1000
  trainer.total_training_steps=$STEPS
  trainer.default_local_dir="$RUN/ckpt"
)
if [[ $PROBES == 1 ]]; then
  export DAPO_PROBE_DIR=$RUN/probes
  ARGS+=(+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=dapo_check.probes.install)
fi
ARGS+=("${EXTRA[@]}")

echo "=== effective-config check (DAPO settings of dapo_check/config.py)"
python -m verl.trainer.main_ppo "${ARGS[@]}" --cfg job > "$RUN/effective_config.yaml" 2> "$RUN/effective_config.err" \
  || { tail -20 "$RUN/effective_config.err"; echo "config composition failed"; exit 1; }
python -m dapo_check.config_check check "$RUN/effective_config.yaml" "$PROFILE" "$REWARD_VARIANT" | tee "$RUN/config_check.txt"
[[ ${PIPESTATUS[0]} -eq 0 ]] || { echo "effective config is not DAPO (an override above changed it?); not training"; exit 1; }
if [[ $DRY_RUN == 1 ]]; then
  echo "=== dry run: effective config in $RUN/effective_config.yaml; algorithm section:"
  grep -A3 -E "^  (clip_ratio_(low|high|c)|loss_agg_mode|use_kl_loss|entropy_coeff):|^  filter_groups:|^  reward_manager:|^  reward_kwargs:|^  custom_reward_function:" "$RUN/effective_config.yaml" | head -60
  echo "=== dry run OK (no training)"; exit 0
fi

# ------------------------------------------------------------------ train
echo "=== train"
python -m verl.trainer.main_ppo "${ARGS[@]}" 2>&1 | tee "$RUN/train.log"
rc=${PIPESTATUS[0]}
echo "=== training rc=$rc"
grep -h "smoe.verl_ext" "$RUN/train.log" | sort | uniq -c | sort -rn | head -20 > "$RUN/hooks.txt"
if [[ $PROBES == 1 ]]; then
  echo "=== probe report (experiment 05 L4b/L4c criteria)"
  python -m dapo_check.probe_report "$DAPO_PROBE_DIR" --out "$RUN/probe_report.json" > "$RUN/probe_report.txt"
  prc=$?
  python - "$RUN/probe_report.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
for k, v in r.items():
    if isinstance(v, dict) and "pass" in v:
        print(f"  {k:28s} {'PASS' if v['pass'] else 'FAIL'}")
print("  overall:", "PASS" if r["PASS"] else "FAIL")
EOF
  if [[ $prc -ne 0 && $rc -eq 0 ]]; then echo "probe report FAILED (see $RUN/probe_report.json)"; rc=3; fi
fi
exit $rc
}
main "$@"
exit $?

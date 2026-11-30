# 3. How to use it

Companion documents: [1-design.md](1-design.md) (design) and [2-verification.md](2-verification.md) (verification).

## 3.1 Requirements

- **Environment.** A Python 3.12 environment with the pinned versions: verl `8612d02`, VeOmni
  `3336c403`, vLLM 0.34.0, torch 2.14.0. `docs/environment.md` describes how to build it, step by step, with known
  pitfalls.
- **This repository, installed into that environment.** This also registers the vLLM segment-routing
  plugin; without it, vLLM silently routes per token.

  ```bash
  pip install --no-deps --no-build-isolation -e <repo>
  ```
- **The Stepped-MoE routing patch**, copied to `reference/segment_routing.py`. It is not distributed with this
  repository; see `reference/README.md`. Token-routed models train without it.
- **A checkpoint and data** in the formats of §3.3.

## 3.2 Four steps

```bash
cd <repo>

# 1. Self-test (CPU, ~3 min; ~25 min with --mutants). Must end with "SELFTEST PASSED".
#    It re-checks every DAPO component of the installed verl against the paper oracle.
bash dapo/selftest.sh --mutants

# 2. Dry run: preflight + effective-config check, no GPUs used for training.
bash dapo/train.sh --dry-run dapo/presets/<hardware>.env \
     MODEL=/path/to/segment-checkpoint TRAIN=/path/to/train.parquet VAL=/path/to/val.parquet

# 3. Smoke run: 5 steps, 2 updates per step, probes on. Must end with "overall: PASS".
bash dapo/train.sh dapo/presets/<hardware>.env dapo/presets/smoke.env \
     MODEL=... TRAIN=... VAL=... TAG=my-smoke

# 4. Real run: choose the scale, fix OUT_DIR (makes it resumable), save checkpoints.
bash dapo/train.sh dapo/presets/<hardware>.env dapo/presets/dapo_paper_scale.env \
     MODEL=... TRAIN=... VAL=... OUT_DIR=/path/to/run STEPS=... SAVE_FREQ=20
```

**Argument precedence, low to high:** environment variables, then preset files (in the order given),
then `KEY=VAL` arguments. Arguments after `--` are passed to verl as extra Hydra overrides. Any override
that changes the DAPO algorithm makes the run stop at the config check.

**Example for the lab configuration** (S=8, K=8, one node with 4x L40S):

```bash
bash dapo/train.sh dapo/presets/qwen36_35b_a3b_l40s_4gpu.env dapo/presets/smoke.env \
     MODEL=/models/stepped-moe-sft-s8k8 TRAIN=/data/dapo-math-17k-dedup.parquet VAL=/data/aime-2024.parquet \
     TAG=s8k8-smoke
```

On a cluster, call `dapo/train.sh` from your job script after activating the environment. Recommended:
copy the repository to node-local storage at job start and run from that copy, so that later edits cannot
affect a running job; set `RUN_ID` (for example to the scheduler's job id) to name the run directory.

## 3.3 Inputs

**Checkpoint.**
- A Hugging Face directory with the original Qwen3.6-35B-A3B weight names.
- For a Stepped-MoE model, add this to `config.json`:

  ```json
  "segment_routing": {"mode": "segment", "segment_length": 8, "num_experts": 8,
                      "exempt_layers": 0, "mixture_weights": "token"}
  ```
- Use the values the model was fine-tuned with.
- `REPLAY=R3`, the default in the 35B preset, requires `mixture_weights: "token"`.
- Without the field, the model trains as an ordinary MoE. That is the control arm.

**Data.** Parquet in the DAPO-Math-17k layout:

| Column | Content |
|---|---|
| `prompt` | Chat messages; the last user message must ask for an `Answer:` line |
| `data_source` | `math_dapo` |
| `reward_model.ground_truth` | The integer answer |

- The published DAPO-Math-17k parquet repeats each prompt about 100 times. Deduplicate it first with
  `scripts/prepare_dapo_data.py`, which leaves 17,398 prompts.
- `scripts/prepare_gsm8k_dapo.py` shows how to convert other math data to this layout.

## 3.4 Knobs

| Knob | Default | Meaning |
|---|---|---|
| `MODEL`, `TRAIN`, `VAL` | required | Checkpoint directory; train and validation parquet files |
| `TAG`, `OUT_DIR`, `RUNS_ROOT` | `dapo`, (new dir), `./runs` | Run name. A fixed `OUT_DIR` makes the run resumable |
| `NNODES`, `NGPU` | 1, 4 | Nodes; GPUs per node |
| `EP`, `TP` | `NGPU` | Expert-parallel size for training; tensor-parallel size for vLLM |
| `N`, `BSZ`, `MINI` | 8, 8, `BSZ` | Responses per prompt (G); prompts per step; prompts per mini-batch. Each step does `BSZ/MINI` updates |
| `MAX_PROMPT`, `MAX_RESP`, `OVERLONG` | 1024, 2048, 512 | Prompt cap; response cap `L_max`; overlong cache `L_cache` |
| `WARMUP`, `STEPS` | 0, 5 | Learning-rate warm-up steps (the paper uses 20); total steps |
| `TEST_FREQ`, `VAL_BEFORE`, `SAVE_FREQ` | -1, False, -1 | Validation frequency; validate before training; checkpoint frequency |
| `REPLAY` | `disabled` | `R3` replays rollout experts in training (recommended for MoE) |
| `SMOE_TRAINABLE` | empty (all parameters) | `router_only`, `router_ffn` or `full` |
| `OFFLOAD`, `FSDP_OFFLOAD`, `BUCKET_MB`, `GPU_UTIL`, `TOKLEN` | see `train.sh` | Memory settings |
| `MOE_IMPL`, `ATTN_IMPL`, `GDN_IMPL` | `fused_triton`, `flash_attention_2`, `fla` | VeOmni kernels. `fused` needs SM90 and is not verified here |
| `PROFILE` | `dapo` | Algorithm profile. Only `dapo` is for training |
| `REWARD_VARIANT` | `strict` | The authors' verifier. `lenient` is verl's version and only for a separate comparison arm |
| `THINKING` | False | Chat-template `enable_thinking` |
| `PROBES` | 1 | Run-time verification (cheap) |
| `LOGGER` | `["console"]` | For example `'["console","wandb"]'` |

**What is not a knob.** The DAPO algorithm settings are fixed in `dapo_check/config.py`:
- clip 0.2 / 0.28;
- token-mean loss;
- GRPO advantages;
- no KL;
- dynamic sampling on accuracy;
- overlong factor 1;
- learning rate 1e-6.

To change any of them, edit that file and rerun `dapo/selftest.sh --mutants`.

## 3.5 Outputs, and how to tell whether a run is trustworthy

Everything is written to the run directory.

| File | Content |
|---|---|
| `knobs.env`, `run_info.json`, `git.txt` | Arguments, software versions, preflight warnings, code commit |
| `effective_config.yaml`, `config_check.txt` | The verl config that ran, and its check against the DAPO settings |
| `train.log` | verl metrics per step (see below) |
| `probe_report.json` | PASS/FAIL per probe and overall |

**Metrics to watch in `train.log`:**
- `critic/score/mean`: training reward;
- `val-core/.../acc`: validation accuracy;
- `rollout_corr/k3_kl`: rollout/training mismatch. About 1e-4 to 3e-4 with R3 is normal;
- `actor/pg_clipfrac`;
- `training/filter_groups/evicted_samples`: see the last bullet below.

**Probe report entries:**

| Entry | Checks |
|---|---|
| `1_reward` | Every reward equals verifier + Eq. 13 |
| `2_filter` | No group with uniform accuracy was trained on |
| `3_advantage` | Advantages match the oracle |
| `4_tokens` | The loss normaliser equals the tokens summed over ranks |
| `5_loss` | Loss matches the oracle |
| `L4c_replay` | Saved micro-batches recomputed offline |
| `6_on_policy_first_microbatch` | Reported only: `ppo_kl` of each step's first micro-batch. Exactly 0 on dense models; 5e-5 to 5e-4 on 35B MoE |

**Reading the result:**
- **Do not trust a run whose probe report is FAIL.** Look at the failing entry first.
- If a job was killed before writing the report, generate it by hand:
  `python -m dapo_check.probe_report <run>/probes`.
- **First smoke on a new checkpoint: look at its accuracy first.** If almost all groups are all-wrong
  (for example S=8 without SFT: 1.3% correct), dynamic sampling keeps resampling. In our 35B smoke with
  only 8 prompts per step, that already made each step take 20 to 44 minutes; larger batches take hours.
- **Watch `training/filter_groups/evicted_samples`.**
  - verl v1 refills filtered groups without any cap; it ignores `max_num_gen_batches`.
  - If nearly every group is all-wrong or all-right, training stalls in rollout without an error.
  - A segment model without SFT is too weak for DAPO-Math (S=8 without SFT: 4.3% on GSM8K). Use an SFT
    checkpoint or easier data.

## 3.6 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `config_check` MISMATCH, run stops | An override changed the algorithm (§3.4) |
| preflight: segment plugin not installed | Run `pip install -e <repo>` in the training environment |
| preflight: R3 with `mixture_weights="segment"` | Use `REPLAY=disabled` or a token-mixture checkpoint |
| Workers refuse to start (ROCR/HIP and CUDA visible-device variables both set) | Some job schedulers export `ROCR_VISIBLE_DEVICES`. `train.sh` unsets it |
| vLLM KV cache does not fit | `max_model_len` is set to `MAX_PROMPT+MAX_RESP`; lower them or raise `GPU_UTIL` |
| Out of memory at the first weight sync | Use `FSDP_OFFLOAD=True OFFLOAD=False` and a smaller `BUCKET_MB` |
| Data loading is very slow | DAPO-Math-17k was not deduplicated |
| Training stalls in rollout | Dynamic sampling finds no informative groups (§3.5) |
| A running job changed after editing code | Run each job from its own copy of the repository (§3.2) |

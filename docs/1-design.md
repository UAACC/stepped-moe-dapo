# 1. How the DAPO training code is designed

Scope: DAPO reinforcement learning for Qwen3.6-35B-A3B and Stepped-MoE (segment-routed) checkpoints derived from it.
Companion documents: [2-verification.md](2-verification.md) (how correctness was established) and
[3-usage.md](3-usage.md) (how to run it).

## 1.1 Goals and principles

1. **The algorithm is the DAPO paper** (arXiv 2503.14476): Clip-Higher, dynamic sampling, token-level loss,
   soft overlong punishment, no KL. Where the paper is silent we made explicit, written decisions (§1.6).
2. **Scale with existing engines; do not write a new trainer.** Orchestration is verl, training is VeOmni
   (FSDP2 + expert parallelism), rollout is vLLM. We add only what Stepped-MoE needs and what verification needs.
3. **Segment routing must be identical in training and in rollout**, driven by one field in the checkpoint.
4. **The configuration that runs is the configuration that was verified.** Algorithm settings are not
   free knobs; they come from one source and the composed config is checked before every run.
5. **Every run verifies itself.** Run-time probes compare what the trainer actually computes with an
   independent reference, and a report says PASS/FAIL at the end.

## 1.2 Software stack

| Layer | Component | Version |
|---|---|---|
| Orchestration (rollout -> reward -> filter -> advantage -> update -> weight sync) | verl `main_ppo`, v1 trainer (Ray + TransferQueue) | commit `8612d02` |
| Training engine | VeOmni: FSDP2, expert parallelism (EP), gradient checkpointing | `3336c403` |
| Rollout engine | vLLM, v1 GPU model runner, eager mode | 0.34.0 |
| Framework | torch 2.14, transformers 5.18, flash-attn 2.8.3, flash-linear-attention 0.5.2 | see `docs/environment.md` |

The versions are pinned; `docs/environment.md` records how the environment is built.

## 1.3 One training step

```
            prompts (parquet)
                  |
   vLLM rollout ---------------------  smoe.vllm_seg plugin: segment routing in every MoE layer
   (G responses per prompt)             routed experts returned per token (for R3)
                  |
   reward loop: DAPORewardManager -----  dapo_check.reward: correctness +1/-1 (DAPO authors' verifier)
                                        + soft overlong punishment (Eq. 13)
                  |
   replay buffer: dynamic sampling ----  drop groups whose accuracy is all-0 or all-1 (Eq. 11); refill
                  |
   old log-probs: VeOmni actor forward   once per step, before any update (pi_old)
                  |
   advantages: GRPO -----------------  (R_i - mean) / (std + 1e-6) within each prompt group (Eq. 9)
                  |
   actor update: VeOmni FSDP2 + EP ----  smoe.verl_ext: segment routing installed before parallelisation,
   BSZ/MINI mini-batches                 anchors set per packed micro-batch; R3 replays rollout experts
   clipped surrogate, eps 0.2 / 0.28     loss = token-mean over ALL tokens of the mini-batch on all ranks
                  |
   weight sync to vLLM ---------------  colocated: full tensors streamed in 512 MB buckets via CUDA IPC
```

### Weight synchronisation (training -> rollout)

Training and rollout share the same GPUs (`hybrid_engine`), and they take turns using them. After every
step, and once at start-up, these four things happen:

1. **Export from training.** The actor exports its parameters one tensor at a time
   (`get_per_tensor_param`): FSDP shards and EP shards are gathered into full tensors with Hugging Face
   names.
2. **Hand over in-process.** The `naive` checkpoint engine passes this generator to the rollout side;
   nothing goes over the network.
3. **Send to vLLM.** The tensors are packed into buckets (`BUCKET_MB`) and sent to the vLLM workers on
   the same GPU through CUDA IPC handles.
4. **Load in vLLM.** vLLM calls `start_reload` (vLLM 0.34 API), loads each bucket with
   `model.load_weights`, which handles name mapping and tensor-parallel sharding, then calls
   `finish_reload`. The KV and prefix caches are cleared because they were computed with the old
   weights.

Segment-routing settings are not weights: each engine reads them from the checkpoint at load time.

## 1.4 What we wrote, what we reuse

| File | Role |
|---|---|
| `reference/segment_routing.py` | The Stepped-MoE routing patch: `install_routing`, `prediction_anchors`, `routing_context`. **Not distributed with this package**: users supply it (`reference/README.md`). The verified version is identified by its SHA-256, and preflight warns on any other version |
| `smoe/verl_ext.py` | verl extension, loaded in every training worker via `actor_rollout_ref.model.external_lib`. It installs the segment-routing patch from `config.json` between model construction and FSDP2/EP parallelisation, sets the segment anchors for every packed micro-batch, and applies `SMOE_TRAINABLE` |
| `smoe/packing.py` | Segment anchors in verl's packed (remove-padding) micro-batch layout |
| `smoe/vllm_seg.py` | vLLM general plugin, registered as an entry point in `pyproject.toml`. It applies segment routing inside vLLM's router; requires eager mode |
| `dapo_check/config.py` | **Single source of the algorithm settings**, as named profiles (`dapo` for training; `miles_ci*` only for a learning benchmark) |
| `dapo_check/config_check.py` | Generates the verl overrides from `config.py` and checks the *effective* composed config against it |
| `dapo_check/reward.py` | Correctness verifier (decision D4). Returns both the strict and the lenient verdict on every response |
| `dapo_check/vendor/` | Verbatim copies of independent reference implementations: the DAPO authors' verifier, and the miles loss and grader |
| `dapo_check/preflight.py` | Pre-run checks of software, checkpoint, data and knobs |
| `dapo_check/probes.py`, `probe_report.py` | Run-time verification probes and the end-of-run PASS/FAIL report |
| `dapo_check/oracle.py` | Paper-only reference implementation, used by tests and probes |
| `dapo/train.sh`, `dapo/presets/`, `dapo/selftest.sh` | Launcher, hardware/scale presets, self-test |

Everything else (losses, advantages, reward manager, replay buffer, engines, weight sync) is unmodified
verl, VeOmni and vLLM code. Our code reaches into them only through their own extension points:
`external_lib`, the vLLM general-plugin entry point, `reward.custom_reward_function`, the Ray
`worker_process_setup_hook` (probes only) and Hydra overrides. No upstream file is patched on disk.

## 1.5 Checkpoint contract (Stepped-MoE)

A checkpoint is a Hugging Face directory with the original Qwen3.6-35B-A3B weight names. Its `config.json`
carries one extra field:

```json
"segment_routing": {"mode": "segment", "segment_length": 8, "num_experts": 8,
                    "exempt_layers": 0, "mixture_weights": "token"}
```

- **Meaning, per request.** Prompt tokens are routed per token. From the last prompt token on, every
  `segment_length`-th token is an *anchor* that picks its own top-`num_experts` experts; the tokens
  that follow reuse their anchor's experts until the next anchor.
- **Exempt layers.** The first `exempt_layers` layers keep ordinary routing.
- **Mixture weights.** With `"token"`, each token mixes the chosen experts with its own router
  probabilities. With `"segment"`, it uses the anchor's weights.
- **Without the field**, the model is the ordinary token-routed MoE.
- **Rollout/training alignment.** Both engines install exactly this routing. With R3
  (`REPLAY=R3`), the training forward additionally replays the experts that vLLM actually chose. R3
  replays token-wise weights, so it requires `mixture_weights="token"`; preflight enforces this.
- **Lab checkpoints.** The lab's checkpoints use `segment_length = num_experts = 8`.

## 1.6 How the paper maps to code, and the decisions where it is silent

| Paper | Implementation |
|---|---|
| Eq. 7 reward +1 / -1 | `dapo_check.reward`, variant `strict` = the DAPO authors' `math_dapo.py` |
| Eq. 13 soft overlong punishment | verl reward-loop `DAPORewardManager`, `L_max = MAX_RESP`, `L_cache = OVERLONG` |
| Eq. 11 dynamic sampling | verl v1 replay buffer: `filter_groups`, metric `acc` |
| Eq. 9 group-normalised advantage | verl `compute_grpo_outcome_advantage` |
| Eq. 8 / 10 clipped surrogate, eps_low 0.2, eps_high 0.28 | verl `compute_policy_loss_vanilla` |
| Eq. 12 token-level loss | verl `agg_loss(token-mean)`: divided by the token count of the whole mini-batch over all data-parallel ranks |
| §2.3 no KL | KL loss and KL reward off; entropy bonus 0 |

Where the paper is silent or ambiguous, these are the decisions; each is tested
(`docs/evidence/verification-design.md`):

| ID | Question | Decision |
|---|---|---|
| D1 | Which std goes into the advantage? | Sample std plus 1e-6 (as verl and miles do) |
| D2 | Normaliser of Eq. 8 | Tokens of the whole mini-batch, as in the authors' released verl recipe. The literal equation normalises per group; the gradients differ by about 20% on average (measured) |
| D3 | Dual-clip | `clip_ratio_c=10` from the verl recipe. Not in the paper; acts only for A < 0 and ratio > 10 |
| D4 | Answer verifier | The authors' verifier (strict, `Answer:` line). verl's lenient verifier (also accepts `\boxed{}`) is a separate arm only; both verdicts are logged |
| D5 | Overlong filtering (masking truncated samples) | Not implemented. verl and the authors' released recipe do not have it either |
| D6 | Filter metric | Accuracy, not the shaped reward |
| D7 | Updates per step | `BSZ/MINI`. The paper uses 16; the smoke preset uses 2, so that clipping is exercised |

## 1.7 Safeguards built into the launcher

- **Single source.** `dapo/train.sh` takes all algorithm overrides from `dapo_check/config.py`.
- **Effective-config check.** It composes the full verl config (`--cfg job`) and checks it field by
  field. Any mismatch aborts before training. This catches silent misconfiguration, such as legacy
  keys that verl ignores without error.
- **Preflight.** Checks software versions, checkpoint routing, data format and knob consistency.
- **Run-time probes** (default on; [2-verification.md](2-verification.md)). The probes patch their
  target modules lazily, after the modules are first imported, so they never initialise CUDA before Ray
  assigns GPUs.
- **Immutable runs.** The script is one function, so bash parses it completely before running it. Running
  each job from its own copy of the repository (see 3-usage.md §3.2) means editing the code cannot change
  a running job.

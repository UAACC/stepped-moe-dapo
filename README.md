# Stepped-MoE DAPO

DAPO reinforcement learning for **Qwen3.6-35B-A3B** and **Stepped-MoE (segment-routed) checkpoints**
derived from it. It runs on verl + VeOmni (FSDP2 + expert parallelism) + vLLM; segment routing is
identical in training and rollout; and every run verifies its own algorithm at run time.

| Document | Content |
|---|---|
| [docs/1-design.md](docs/1-design.md) | How the code is designed |
| [docs/2-verification.md](docs/2-verification.md) | How correctness was established |
| [docs/3-usage.md](docs/3-usage.md) | How to use it |
| [docs/environment.md](docs/environment.md) | Building the pinned environment |
| [docs/evidence/](docs/evidence/) | Verification design, full results, and the audit that started it |

## Quick start

After building the environment and running `pip install --no-deps --no-build-isolation -e .`, and copying the
Stepped-MoE routing patch to `reference/segment_routing.py` (it is not distributed with this repository; see
[reference/README.md](reference/README.md)):

```bash
bash dapo/selftest.sh --mutants          # CPU only; must print SELFTEST PASSED
bash dapo/train.sh --dry-run dapo/presets/qwen36_35b_a3b_l40s_4gpu.env MODEL=... TRAIN=... VAL=...
bash dapo/train.sh dapo/presets/qwen36_35b_a3b_l40s_4gpu.env dapo/presets/smoke.env MODEL=... TRAIN=... VAL=...
```

The checkpoint declares its routing in `config.json`, for example
`"segment_routing": {"mode": "segment", "segment_length": 8, "num_experts": 8, "exempt_layers": 0, "mixture_weights": "token"}`.
See [docs/3-usage.md](docs/3-usage.md).

## Experiments and conclusions

Unless stated otherwise: Qwen3.6-35B-A3B in bf16, on 4x NVIDIA L40S per node. Experiments 1-4 were run
in the research repository this package was exported from; their records are not included here.
Experiment 5 is in [docs/evidence/](docs/evidence/).

### 1. Segment routing without training costs a lot of accuracy

GSM8K (1,319 problems), greedy decoding, segment routing switched on without any training:

| Routing | Token (ordinary MoE) | S=2 | S=4 | S=8 | S=16 | S=32 |
|---|---|---|---|---|---|---|
| Accuracy | **95.5%** | 89.1% | 36.8% | **4.3%** | 1.9% | 1.4% |
| KL(token ‖ segment), nat/token | 0 | 0.16 | 0.39 | 0.68 | 0.83 | 0.97 |

The original router changes experts very often:
- between adjacent tokens, 57-96% of a layer's experts change;
- an 8-token window uses 31-56 distinct experts, while segment routing allows only 8.

Keeping the first layers token-routed (exempt layers) barely helps: 6.4% for S=8 with 8 exempt layers.

**Conclusion: an S≥4 model must be fine-tuned (SFT) before RL.** Without SFT, nearly every DAPO group is
all-wrong and gives no learning signal.

### 2. The segment-routing patch is exact inside the real training engine

Tested inside VeOmni FSDP2 + EP=2 with gradient checkpointing and verl's packed micro-batches,
against the Hugging Face reference:
- the chosen experts are identical at all 176 answer positions;
- loss differs by 2.4e-5 (relative);
- packing is bitwise clean.

### 3. Rollout and training must route the same way

| Rollout setting (S=2 checkpoint, DAPO on DAPO-Math) | Rollout/training k3 KL |
|---|---|
| vLLM routes per token (no plugin) | 0.15-0.19 |
| vLLM with our segment-routing plugin | 0.007 |
| **Plugin + R3 (training replays vLLM's experts)** | **3.1e-4 to 3.5e-4** |
| Control: ordinary model, without R3 / with R3 | 7.9e-4 to 9.8e-4 / about 1.6e-4 |

Finding: Qwen3.6's bf16 router logits are often near-tied at the top-8 boundary. The median gap
between the 8th and 9th logit is 0.031, about one bf16 step.
- So even ordinary token routing gives the same top-8 set in vLLM and in training only 73% of the time.
- Segment routing amplifies such a flip: an anchor's choice is reused by its whole segment.
- R3 removes the effect, which is why it is the default for segment checkpoints.

### 4. The DAPO implementation is correct (verification ladder)

| Level | Check | Result |
|---|---|---|
| L0 | Oracle written from the paper only, independently reviewed | Matches every equation |
| L1 | Each component of the code that runs vs. the oracle, the DAPO authors' verifier and miles' loss | Loss and gradient error ~1e-16 |
| L2 | Gradient under 900 random data-parallel / micro-batch splits, and real multi-process ranks | Relative error ≤ 3e-16 |
| L3 | 12 deliberately injected bugs | 12/12 caught |
| L4a | Composed training config checked against the DAPO settings before every run | Mismatches abort the run |
| L4b/c | Run-time probes in real runs: rewards, filtering, advantages, loss normaliser, loss; offline replay | All pass (0.6B and 35B) |
| L4d | Expert-parallel gradient: EP=2 vs. EP=1 | Identical (cosine 1.000000) |

Pre-registered criteria that failed are reported, with the reason for each, in
[docs/2-verification.md](docs/2-verification.md). None of them points to a defect in the training code.

### 5. It learns

| Run (Qwen3-0.6B, GSM8K, 60 steps, greedy evaluation) | Step 0 | Step 20 | Step 40 | Step 60 |
|---|---|---|---|---|
| DAPO, DAPO-Math prompt format and verifier | 34.3% | 55.7% | 58.2% | **58.9%** |
| Same setup as miles' CI learning test (threshold ≥ 71% at step 60), miles' loss averaging | 63.2% | 70.8% | 70.5% | **71.9%** |
| Same, with DAPO's token-mean loss | 63.0% | 69.3% | 70.3% | **71.9%** |

### 6. It runs on the 35B target model

Smoke runs: 5 steps, 2 updates per step, R3, router-only training (the memory limit of 4x L40S).

| | Ordinary model | S=2 checkpoint | S=8 checkpoint without SFT |
|---|---|---|---|
| Effective-config check | pass | pass | pass |
| Rollout/training k3 KL | 1.4e-4 to 1.8e-4 | 3.0e-4 to 3.4e-4 | 3.0e-4 to 3.9e-4 |
| Probe report | **PASS** | **PASS** | **PASS** |
| Time per step | 10 to 14 min | 9 to 17 min | 20 to 44 min |

At S=8, rollout and training therefore agree as closely as at S=2, and every probe passes.
S=8 without SFT answers only 1.3% of GSM8K correctly. Dynamic sampling therefore discards most
groups and refills them (50 to 129 discarded responses per step), which is why its steps are slow. This is
the expected behaviour (see 1), not a code problem.
**Learning at S=8 needs an S=8 SFT checkpoint.**

### 7. Defects this process found and fixed

| Defect | How it was found | Fix |
|---|---|---|
| The DAPO overlong penalty was never applied, and dynamic sampling was off | Audit against miles: legacy config keys that verl silently ignores | Overrides generated from one source; the composed config is checked before training |
| The default verifier was more lenient than the paper's (`\boxed{}` fallback) | Comparison with the DAPO authors' verifier | The authors' verifier is the baseline; the lenient one is a separate, logged arm |
| Probes initialised CUDA before Ray assigned GPUs, putting all ranks on one GPU | First probe run | Lazy post-import patching, plus a regression test |
| Editing the launcher changed a running job (bash reads scripts lazily) | Lost post-training steps in one run | Whole-script parsing; per-job code snapshot |

Other findings:
- **Loss normaliser.** DAPO's released code, which this package follows, normalises the loss by all
  tokens of the mini-batch. The literal Eq. 8 normalises per group. The two gradients differ by about
  20% on average.
- **When old log-probabilities are computed.** In verl they are computed once per step, before any
  update. Evidence: in the first mini-batch of every step `ppo_kl` is exactly 0; in the second it
  reaches 1.5e-3 and clipping is active.

## Limits (not yet verified)

- Long training runs on the 35B model, and learning at S=8 (needs the SFT checkpoint).
- Multi-node training; full-parameter training of 35B; GPUs other than L40S.
- Software versions other than verl `8612d02` / vLLM 0.34.0. Run `dapo/selftest.sh` after any change.

## Repository layout

| Path | Content |
|---|---|
| `dapo/` | Launcher (`train.sh`), presets, self-test |
| `dapo_check/` | Algorithm settings, config check, verifier, preflight, run-time probes, paper oracle; `vendor/` holds verbatim third-party reference code (Apache-2.0) |
| `smoe/` | Segment routing for verl/VeOmni (`verl_ext.py`, `packing.py`) and for vLLM (`vllm_seg.py`, a vLLM plugin) |
| `reference/` | Where the Stepped-MoE routing patch goes (`segment_routing.py`, **not distributed**; see `reference/README.md`) |
| `tests/` | `tests/dapo/` (self-test suite), segment-routing checks, optional GPU checks |
| `scripts/` | Environment build script, data preparation, segment-checkpoint maker |

---
Exported from the research repository at commit `43351e77196bfc47de6c8c4cc88f568f363b0e71` on 2026-11-30.

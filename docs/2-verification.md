# 2. How we established that the DAPO code is correct

Design and pass criteria: `docs/evidence/verification-design.md`. Full results: `docs/evidence/verification-results.md`.
Companion documents: [1-design.md](1-design.md) and [3-usage.md](3-usage.md).

## 2.1 Approach

- **Check the code that actually runs**, not a re-implementation of it. Tests call the exact verl
  functions the trainer calls, and probes observe the real trainer.
- **Compare against references that share no code with it:**
  - an oracle written only from the paper;
  - the DAPO authors' own verifier;
  - miles' loss, a second framework.
- **Write the pass criteria before running.** When a criterion failed, the failure is reported as
  such. Any criterion added afterwards is labelled as post hoc.
- **Prove the tests can fail.** Known bugs are injected one at a time (mutation testing), and each must
  be caught.

### What other projects do

We surveyed TRL, OpenRLHF, the official DAPO release, slime, miles and verl (source only; commits in the
design note):

- None of them numerically tests Clip-Higher (eps_high different from eps_low) in the PPO loss.
- Only miles gates on learning (an accuracy threshold).
- verl's DAPO overlong test exercises the legacy reward manager, not the one that runs.

We adopted the useful patterns we found:
- **OpenRLHF:** split-batch and uneven micro-batch tests.
- **slime:** real multi-process ranks, replaying the same batch across parallel layouts, and step-0 KL checks.
- **TRL:** exact-expectation gradient tests.
- **miles:** learning threshold.

## 2.2 The verification ladder and results

| Level | What | Result |
|---|---|---|
| **L0** oracle | `dapo_check/oracle.py`, written from the paper only (float64, explicit loops). Reviewed line by line against the paper by an independent reviewer who saw no framework code | No mismatch with the equations; all 8 gradient regions agree with a hand derivation. Review comments fixed |
| **L1** components | Code that runs vs. the oracle and the external references (details below) | Loss and gradient error 4.4e-16 and 1.1e-16 |
| **L2** distributed aggregation | Gradient under any data-parallel / micro-batch split vs. Eq. 8 on the whole mini-batch (details below) | Max relative error 2.8e-16 (simulated), 1e-16 (gloo) |
| **L3** mutation testing | 12 injected bugs (list below) | **12 of 12 caught** |
| **L4a** effective config | The composed verl config is checked field by field before every run | Our overrides: 0 mismatches; the old launcher is rejected |
| **L4b/c** run-time probes | Inside real runs: reward = verifier + Eq. 13; no zero-variance group reaches training; advantages = oracle; per mini-batch, the local token counts summed over ranks equal the loss normaliser; loss = oracle; saved micro-batches replayed offline | All pass on Qwen3-0.6B and on 35B-A3B (plain, S=2) |
| **L4d** expert parallelism | DAPO gradient under VeOmni FSDP2 + EP=2 vs. EP=1 vs. a single-GPU HF reference (toy MoE, segment routing) | EP=2 equals EP=1 (cosine 1.000000, norm ratio 1.000000); see 2.3 |
| **L5** learning | Qwen3-0.6B on GSM8K, 60 steps (details below) | 34.3% -> 58.9%; miles-parity run: see 2.5 |

**L1 details.** Each component, as the trainer runs it, against the oracle and the external references:

| Component | Result |
|---|---|
| Verifier: 22 cases vs. the authors' verifier | Identical on all 22 |
| Overlong penalty, through the reward-loop manager | Error 0 |
| Group filter: 20,000 random groups vs. Eq. 11 | Identical |
| Advantages | Error 4.4e-16; uniform groups give exactly 0 |
| Clipped surrogate: 10 hand-computed regions (including Clip-Higher and dual-clip) and 28,983 random tokens | Loss error 4.4e-16, gradient error 1.1e-16 |
| Loss vs. miles' implementation | Relative error 4.3e-8 (miles computes the ratio in float32) |
| Exact-expectation policy gradient | Error 9.7e-17 |

**L2 details.**
- 900 random data-parallel / micro-batch splits (DP 1, 2, 4), and real gloo process ranks (2 and 4).
- Negative control: sample-level averaging (GRPO's) is detected as different.

**L3 details.** The 12 injected bugs:
- swapped eps;
- symmetric clip;
- sequence-mean loss;
- local instead of global token count;
- no std division;
- no mean subtraction;
- overlong off;
- overlong sign flipped;
- filtering on reward;
- filtering off;
- legacy config keys;
- lenient verifier in the baseline.

**L5 details.**
- Qwen3-0.6B, GSM8K in DAPO format, 60 steps: greedy accuracy 34.3% -> 58.9%.
- A run matching miles' CI benchmark is in 2.5.

The CPU part (L1, L2, L3, L4a and the probe-installation test) is packaged as `dapo/selftest.sh`. In our
runs: 60 tests passed and 12 of 12 mutants were caught.

## 2.3 Pre-registered criteria that failed, and why

We report these as failures; none indicates a defect in the training code.

| Criterion | What happened | Explanation and follow-up |
|---|---|---|
| L1: logged `pg_clipfrac` must agree to 1e-12 | It agreed to 2.4e-8 | verl computes this metric in float32 by construction. Its tolerance was relaxed to 1e-6 after the run; loss and gradient tolerances were unchanged |
| L4b: loss relative error ≤ 1e-5 (Qwen3-0.6B) | 3 of 354 micro-batches reached 1.85e-5 | Those losses nearly cancel (about 1e-4); their absolute error, 2.5e-9, is float32 summation error. The criterion was revised for later runs to the error relative to the summed magnitude of the terms. All later runs pass it with ≤ 1.5e-7 |
| L4d A: VeOmni EP=2 vs. HF bf16, cosine ≥ 0.99 | Cosine was 0.962 (router) and 0.965 (experts) | Measured against an fp32 ground truth, the HF bf16 reference itself only reaches 0.970; VeOmni reaches 0.992 and 0.995. EP itself is exact (EP=2 vs. EP=1, same kernels: cosine 1.000000). A negative control (missing ×dp_size) is detected (norm ratio 0.500) |

## 2.4 Real defects found by this process

1. **The overlong punishment had never been applied in earlier runs.**
   - The launcher used legacy `reward_model.*` keys. verl `8612d02` silently ignores them: its
     migration function is never called.
   - As a result verl ran the plain reward manager without the overlong term, and dynamic sampling was
     also off.
   - Proven from the run's printed config and from the reward minimum: -1 instead of -2 with 50%
     truncated responses.
   - Fixed by the single-source overrides and the effective-config check. A mutation test now guards
     against it.
2. **The verifier was more lenient than the paper's.** verl's version falls back to `\boxed{}` and
   accepts bold labels. This is now decision D4: the strict verifier for the baseline, lenient only as a
   separate arm.
3. **Probes installed at Ray worker start-up put every rank on GPU 0.**
   - Importing verl calls `torch.cuda.is_available()` before Ray sets `CUDA_VISIBLE_DEVICES`.
   - Fixed with lazy post-import patching, plus a regression test.
4. **Editing the launcher while a job ran changed that job.** bash reads scripts lazily. Fixed with
   whole-script parsing and per-job code snapshots.

## 2.5 Evidence on the target model (Qwen3.6-35B-A3B, 4x L40S, R3, router-only, 2 updates per step)

| | Plain model | S=2 checkpoint | S=8 checkpoint (lab configuration) |
|---|---|---|---|
| Effective-config check | 0 mismatches | 0 mismatches | 0 mismatches; preflight and segment-routing checks pass |
| Rollout/training k3 KL | 1.4e-4 to 1.8e-4 | 3.0e-4 to 3.4e-4 | 3.0e-4 to 3.9e-4 |
| PPO clip fraction | up to 5e-4 (clipping active) | up to 1.4e-4 | 1.1e-4 to 5e-4 |
| Probe report | **PASS**: 1,264 rewards exact, 0 uniform groups, advantage error 1.3e-7, all token counts exact, loss error 1.5e-7, replay error 5e-8 | **PASS**: same checks, loss error 1.2e-7, replay error 8e-8 | **PASS**: 3,512 rewards exact, 0 uniform groups of 40, advantage error 9.8e-8, all token counts exact, loss error 1.4e-7, replay error 5e-8 |
| `ppo_kl` of each step's first micro-batch (reported only) | -1.9e-5 to 5e-5 | -9e-5 to 0 | -1.9e-4 to 4.6e-4 |
| Time per step | 10 to 14 min | 9 to 17 min | 20 to 44 min (refilling filtered groups) |

- **When old log-probs are computed.** Qwen3-0.6B, 2 updates per step. In the first mini-batch of every
  step, `ppo_kl` is exactly 0 on both ranks. In the second it is up to 1.5e-3, with clipping active.
  So pi_old is computed once, before the updates; it is not re-derived from the current forward.
- **Learning benchmark against miles.** Same model, data, prompts, grader and evaluation as miles' CI
  test, whose threshold is ≥ 0.71 at step 60 (greedy GSM8K). Results:
  - step 0: 0.632 and 0.630;
  - step 20: 0.708 and 0.693;
  - step 40: 0.705 and 0.703;
  - step 60: **0.719 and 0.719**. Both pass the 0.71 threshold.

  The two numbers are the miles-identical loss aggregation and DAPO's token-mean.
- **Probes in those two runs.** The token-mean run passes every probe. In the miles-aggregation run, the
  loss probe checked against the token-mean formula; the probe did not yet model sample-level
  averaging, so that entry is recorded as FAIL. The probe now models both modes (unit-tested); the
  offline replay of that run with the corrected probe agrees to 3.8e-8.

- **S=8 (S=8, K=8, the lab configuration).** The checkpoint was made from the base model by adding the
  routing field, without SFT.
  - All 5 smoke steps complete, and every probe passes.
  - The rollout/training gap (k3 KL 3.0e-4 to 3.9e-4) is the same as at S=2.
  - The model is weak: the strict verifier marks 1.3% of 3,512 responses correct. Dynamic sampling discards
    50 to 129 responses per step and refills them, so a step takes 20 to 44 minutes even with 8 prompts.
  - `ppo_kl` of the first micro-batch, which is reported only and not a criterion, is larger than in the
    other two runs: up to 4.6e-4, with a largest per-token |log ratio| of 0.63. Its cause has not been
    investigated. It is of the same order as the rollout/training gap.
  - Learning at S=8 needs the lab's S=8 SFT checkpoint, which is expected to be far stronger.

## 2.6 Not yet verified

- Learning at S=8. This needs an SFT checkpoint.
- Long runs on 35B-A3B. Only 5-step smoke runs so far.
- Multi-node training.
- Full-parameter training of 35B: it does not fit 4x L40S.
- Hardware other than L40S.
- A direct parameter-by-parameter check that vLLM holds the trainer's weights after each sync. It is
  covered indirectly by the stable rollout/training KL.
- verl versions other than `8612d02`. Run `dapo/selftest.sh` on any other version.

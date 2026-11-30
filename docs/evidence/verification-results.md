<!-- English translation of docs/evidence/verification-results.md in the research repository. -->
# Experiment 05: DAPO correctness verification (from the algorithm level to the code level)

The design, specification and pass criteria are all in `docs/evidence/verification-design.md`; this file records only the predictions and results at run time.

## 1. Motivation

The user asked "how do we know DAPO is implemented correctly". An audit found that, in the earlier runs:
- the overlong penalty never took effect (`docs/evidence/dapo-vs-miles-audit.md`);
- dynamic sampling was not enabled;
- the DAPO algorithm itself had never been tested.

The user's ultimate goal is to package the verified GRPO/DAPO training code as a plugin that the lab can download and use on the internal network. So the prerequisite is to first verify both the algorithm and the code thoroughly.

## 2. Design (summary)

- **L0**: write a reference implementation based only on the paper (`dapo_check/oracle.py`), then have a reviewer who does not look at any framework source code review it independently.
- **L1**: component level. Compare the verl code that actually runs (called through `dapo_check/sut.py`) against the reference implementation, the official DAPO grader, and miles (`tests/dapo/test_l1_*`).
- **L2**: under any DP and micro-batch split, the gradient equals the gradient of Eq. 8. Two parts: simulated ranks, and real multi-process runs with gloo (`test_l2_aggregation.py`).
- **L3**: mutation test. Inject 11 known bugs; each one must be caught by the tests (`scripts/check_dapo.sh`).
- **L4a**: check the configuration that actually takes effect (`dapo_check/config_check.py`). The launch script performs this step before training starts.
- **L4b, L4c**: runtime probes and offline replay (`dapo_check/probes.py`, `probe_report.py`).
- **L5a**: learning curve on a small model.

## 3. Results

### L0 (2026-11-30): passed

- The independent review found no discrepancy with the formulas; all 8 hand-derived gradient regions agree.
- 4 changes were made following the review comments; see the L0 section of the design document.

### L1, L2, L4a first run

52 of 53 tests passed. The only failure was the logging metric `pg_clipfrac`: error 2.4e-8, threshold 1e-12. The cause is that verl computes this metric in float32 via `.float()`.

- This tolerance was **relaxed to 1e-6 only after seeing the result, and only for this one logging metric**; the thresholds for the loss and the gradients are unchanged.
- The mutation results from this run are therefore void: every mutant would be counted as caught because of this one "failure". The job has been cancelled and rerun.

| Check | Result | Threshold |
|---|---|---|
| C1 grading, 22 cases, compared against the official DAPO grader | Only 3 disagreements, all in category D4: 2 cases that write only boxed (verl grades correct, official grades wrong); 1 case with the bold label `**Answer:** 42` (verl grades correct, official extracts `**42` and grades wrong). The other bold form `**Answer: 42**` agrees on both sides | Only D4-category disagreements allowed |
| C2 overlong, through the reward-loop manager | Two length configurations, both correct and incorrect cases, error 0 in all | ≤ 1e-6 |
| C4 filter rule, 20,000 random groups | Exactly matches Eq. 11; groups that are all wrong but have different rewards are filtered out | Exact match |
| C5 advantage | Max error 4.4e-16; exactly 0 when all rewards in a group are identical | ≤ 1e-12 |
| C6–C8 loss, 28,983 tokens | Loss error 4.4e-16, gradient error 1.1e-16 | ≤ 1e-12 |
| C7 loss compared against miles | Relative error 4.3e-8 (miles computes the ratio in float32) | ≤ 1e-6 |
| C6 policy gradient under the exact expectation (TRL's approach) | Error 9.7e-17 | ≤ 1e-12 |
| L2 simulated DP plus micro-batch splitting, 900 splits | Relative error 2.8e-16 | ≤ 1e-12 |
| L2b real multi-process with gloo, 2 and 4 ranks | Errors 1.1e-16 and 5.6e-17 | ≤ 1e-12 |
| L2 negative control: switch to `seq-mean-token-mean` | Result equals GRPO's per-sample average, which differs from Eq. 8 | Must be distinguishable |
| D2 difference from the literal form of Eq. 8 (recorded only, not judged) | Relative difference in the gradient: mean **20%**, max 50% (4 responses per group, lengths 1 to 30) | – |
| L4a configuration that actually takes effect | New key style: 0 mismatches. The old launch scripts used by experiments 03 and 04 are rejected, reporting mismatches such as `reward.reward_manager.name` and `filter_groups.enable` | 0 mismatches |

### Rerun: L1, L2, L4a, L3

**L1, L2, L4a: 53 tests in total, all passed.** The values are the same as in the first run.

**L3: all 11 injected bugs were caught**, each one causing at least one test to fail:

| Injected bug | Number of failing tests |
|---|---|
| Swap ε_low and ε_high | 8 |
| Symmetric clip | 6 |
| Switch to seq-mean | 3 |
| Use the local token count instead of the global token count | 1 (caught only by L2) |
| Advantage not divided by std | 2 |
| Advantage without mean subtraction | 3 |
| Disable the overlong penalty | 5 |
| Overlong penalty with the sign reversed | 5 |
| Filter metric changed from acc to reward | 2 |
| Disable filtering | 2 |
| Config uses the old `reward_model.*` keys | 1 (caught only by L4a) |

The two bugs "caught by only one level" show that L2 and L4a cannot be dropped. The former is the normalization in gradient accumulation, exactly the kind of bug OpenRLHF has documented; the latter is precisely the config bug we actually ran into.

### L4 first run failed: the probes were loaded too early, unrelated to DAPO

- **Symptom**: L4a reported 0 mismatches in the configuration that actually takes effect, and training started. But at the first weight sync, NCCL reported "Multiple Ranks are using the same GPU".
- **Cause**: the probes' Ray setup hook imported verl modules when each worker process started. `verl/utils/device.py:61` executes `torch.cuda.is_available()` at import time, and this happened before Ray set `CUDA_VISIBLE_DEVICES`, so the process completed CUDA initialization with "all GPUs visible", and both ranks landed on the same GPU.
- **Fix**: the hook itself no longer imports any module, and applies its patches only after the target module is imported for the first time. Added a CPU regression test `test_l4b_probes.py`, which checks that after `install()` neither `torch` nor `verl` has been imported yet, and checks that the patches are applied and the records match the reference implementation.

## 4. L4 plus L5a: Qwen3-0.6B, GSM8K (in DAPO format), with probes (written before the run)

**Configuration**:

| Item | Setting |
|---|---|
| Model | Qwen3-0.6B, the same model that miles CI uses for its learning test |
| Data | GSM8K, 7,473 training problems, wrapped in the original DAPO-Math-17k prompt template, `data_source=math_dapo`, so it goes through exactly the DAPO grading path we actually use |
| Per step | 32 prompts × 8 responses, max response length 1024, `L_cache`=256 |
| Updates | 1 update per rollout step |
| Learning rate | 1e-6, no warmup (following miles CI) |
| Algorithm | Dynamic sampling on; non-thinking mode |
| Scale | 60 steps, 2 L40S, VeOmni engine, vLLM TP=1 |
| Evaluation | Once before training, then once every 20 steps; 1,319 test problems, greedy |

**Predictions and pass criteria**:
1. **L4a**: 0 mismatches in the configuration that actually takes effect; otherwise training does not start.
2. **L4b, L4c probes all pass**:
   - every reward carries the overlong configuration, error ≤ 1e-5;
   - among the groups that enter training, there is no group in which all responses have the same correctness;
   - advantage error ≤ 1e-5;
   - for each mini-batch, the token counts of all ranks sum to `batch_num_tokens`;
   - loss relative error ≤ 1e-5;
   - offline replay error ≤ 1e-5.
3. **`ppo_kl` of the first micro-batch of each step**: recorded only. Expected |ppo_kl| < 1e-3. The old logprob and the training forward pass use the same weights, but the micro-batch packing may differ, so there will be tiny differences under bf16. The formal threshold will be set after this measurement.
4. **Learning effect**: after 60 steps, GSM8K test-set accuracy is at least 5 percentage points higher than before training. The test set has 1,319 problems; the standard error is about 1.3 percentage points. miles' Qwen3-0.6B threshold (≥ 0.71) serves only as a directional reference, because its grading uses the boxed format.
5. **Filter ratio**: the fraction of groups discarded by dynamic sampling, recorded only. Expected: many all-correct groups at the start.
6. No OOM; all 60 steps run to completion.

## 5. Results of L4 plus L5a (all 60 steps completed, 37 minutes, 2 L40S)

### Against the predictions

1. **L4a: holds.** 0 mismatches in the configuration that actually takes effect (`config_check.txt`).

2. **L4b, L4c: 5 of 6 items passed; item 5 (loss) failed under the pre-registered criterion.**

   | Check | Result |
   |---|---|
   | 1. reward | All 36,596 records carry the overlong configuration, and the error against "grading + Eq. 13" is **0** for all of them. Of these, 148 fall in the overlong buffer and 82 reached the length limit |
   | 2. filtering | 60 steps, 1,920 training groups, **0** groups in which all responses have the same correctness. Correctness is inferred from reward ≥ 0; see the probe code for the reason |
   | 3. advantage | Max relative error 1.1e-7 |
   | 4. token count | 60 mini-batches × 2 ranks; the per-rank token counts sum to `batch_num_tokens` in **every** case |
   | **5. loss** | **3** of 354 micro-batches have a relative error above 1e-5, max 1.85e-5 |
   | L4c offline replay | 4 saved micro-batches, max relative error 5.8e-7 |

   **Why item 5 failed**:
   - The loss of these 3 micro-batches is very close to 0, about 1e-4. The reason is that the advantages within a group are both positive and negative, so the terms cancel each other. Their absolute error is about 2.5e-9.
   - This is exactly the normal rounding error of float32 accumulating 8000 terms of magnitude 1. Across all 354 micro-batches, the max absolute error is 1.6e-8.
   - So the pre-registered "relative error" criterion is itself unsuitable: when the summed terms cancel each other, relative error is meaningless.
   - **The criterion has been changed to normalize by the magnitude of the summed terms**, i.e. |error| ÷ (Σ|terms| ÷ N × dp) ≤ 1e-5. This change was made after seeing the results and applies only to subsequent runs; this run is recorded as failed under the original criterion, and the conclusion is not changed.

3. **`ppo_kl` of the first micro-batch of each step: exactly 0**, and the max |log ratio| is also 0. The recomputed old logprob and the logprob from the training forward pass are bitwise identical, better than the predicted < 1e-3.

4. **Learning effect: holds, and by a margin far beyond the prediction.** GSM8K test set, 1,319 problems, greedy decoding:

   | Step | 0 | 20 | 40 | 60 |
   |---|---|---|---|---|
   | Accuracy | 34.3% | 55.7% | 58.2% | **58.9%** |

   - **24.6 percentage points** higher than before training (the threshold is +5).
   - Part of the gain may come from the model learning to write the `Answer:` line in the required format; this is itself behavior that the reward asks for.
   - Lower than miles' reference threshold (0.71). But miles uses boxed grading and its own prompt, and has thinking mode on by default, so it serves only as a directional reference.

5. **Filtering**: the number of samples filtered out per step rose from 24 to 40. As the model gets stronger, there are more and more all-correct groups, as expected.

6. **No OOM, all 60 steps completed**: holds.

### Other metrics during learning

- Entropy fell slowly from 0.33 to 0.29, with no collapse.
- Mean response length rose from 128 to about 200 tokens.

### Conclusion

In this actual run, what was executed is DAPO:
- the overlong penalty takes effect, and every reward matches Eq. 13;
- dynamic sampling kept every group in which all responses have the same correctness out of training;
- the advantage and the loss both match the reference implementation (except for the loss item, because of float32 rounding, see above);
- token-level global normalization matches on both ranks, mini-batch by mini-batch;
- the model really did learn.

## 6. L4d: gradients under VeOmni FSDP2 plus EP (toy Qwen3.5-MoE, segment S=4, 2 L40S)

**Method**:
- When there is only 1 update per step, the gradient of the DAPO loss equals −(1/N) Σ A·∇log π, and the test uses this in place of the loss.
- Each rank processes the samples assigned to it and multiplies the loss by dp_size (consistent with verl's `agg_loss`), and FSDP then averages.
- Under EP the experts are sharded along dim 0, so before comparison they are gathered back across EP with all_gather.
- Even when only the router is trained, EP affects the gradient: during backpropagation, the gradient of the hidden state must pass through the experts' all-to-all before it can reach the routers of earlier layers.

**First run**:
- The test script had a bug: backward was not placed inside the routing context (gradient checkpointing needs the anchor when it recomputes the forward pass during backward). This has been fixed.
- Results after the fix: router gradient cosine 0.962, norm ratio 1.028. **The pre-registered criterion A (against HF bf16, cosine ≥ 0.99, norm difference ≤ 5%) failed.**

**To separate "the effect of EP" from "kernel precision", two diagnostic groups were added after this run (cosine computed in float64). A is kept and reported as usual.**

| Criterion | Router gradient | Expert gradient | Result |
|---|---|---|---|
| A: EP=2 against HF bf16, cosine ≥ 0.99 and norm difference ≤ 5% (pre-registered) | Cosine 0.962, norm ratio 1.028 | Cosine 0.965, norm ratio 0.995 | **Failed** |
| B: EP=2 against EP=1 (same kernels, differing only in EP communication), cosine ≥ 0.999 and norm difference ≤ 1% | Cosine 1.000000, norm ratio 1.000000 | Cosine 0.999994, norm ratio 1.000003 | Passed |
| C: with HF fp32 as ground truth, VeOmni's cosine to the ground truth is not lower than "HF bf16's cosine to the ground truth" minus 0.02 | VeOmni 0.992, HF bf16 0.970 | VeOmni 0.995, HF bf16 0.969 | Passed |
| Negative control: remove ×dp_size, must fail on B | Norm ratio 0.500 | Norm ratio 0.500 | Correctly fails |

**Conclusion**:
- The EP gradient reduction is correct: EP=2 and EP=1 agree almost bitwise.
- The scaling factor is also correct: removing dp_size makes the error exactly a factor of 2.
- Criterion A failed because of the HF bf16 reference itself. Its distance from the fp32 ground truth (cosine 0.97) is larger than VeOmni's (0.99 or above). A is recorded as failed, as it stands; correctness is judged by B, C and the negative control.

## 7. When the old logprob is computed (Qwen3-0.6B, 2 updates per step, 3 steps)

**Trigger**: the lab-side reviewer (an agent on the lab's internal network) was concerned that the old logprob is "recomputed from the current forward pass every time". If so, the ratio would be identically 1, and Clip-Higher would never take effect.

**Order in the code**: verl computes the old logprob only once per step, before all updates (`trainer_base.py:649-651`); only after that does it update the actor (`:674-675`).

**Measurement**: the probe's per-micro-batch records are as follows (the same on both of the 2 ranks):

| Position within the step | `ppo_kl` | Max per-token \|log ratio\| | `pg_clipfrac` |
|---|---|---|---|
| 1st mini-batch (no update yet) | **Exactly 0** (in all 3 steps × 2 ranks) | **0** | 0 |
| 2nd mini-batch (already updated 1 time) | 5e-5 to 1.5e-3 | 0.38 to 1.43 | 0.05% to 0.3% |

**Conclusion**:
- The old logprob is exactly "the policy at the time this batch of samples was generated", and is bitwise identical to the result recomputed on the training side.
- In the second mini-batch the ratio deviates from 1, so Clip-Higher actually takes effect.
- Therefore the old logprob is not recomputed every time.
- The lab-side reviewer (an agent on the lab's internal network) proposed using vLLM's rollout logprob as the old logprob (verl's bypass mode); this is not adopted here, because it would mix the numerical differences between vLLM and the training side into the clip decision.
- All 6 probe items passed in this run. It is the first run to go through the "code snapshot" wrapper script, and the post-training steps executed completely.

## 8. Measured run of the self-test script

Results of `dapo/selftest.sh --mutants`: all 59 tests passed, and **all 12 injected bugs were caught**, including the newly added `lenient_reward`. The final output is `SELFTEST PASSED`.

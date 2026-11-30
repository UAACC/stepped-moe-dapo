<!-- English translation of docs/evidence/verification-design.md in the research repository. -->
# DAPO correctness verification: a complete design from the algorithm level to the code level (2026-11-30)

## 0. Purpose and scope

**User requirements**:
- First verify the correctness of DAPO, all the way from the algorithm level down to the code level;
- Look at how others have verified it;
- After verification passes, split this part of the training code out into a plugin that the lab can download and use directly on the internal network (yellow zone).

**Question to answer**: Is the training that our system (verl `8612d02` + VeOmni + vLLM 0.34) actually executes the algorithm of the DAPO paper?

- Only the algorithm itself is considered. Consistency of the model architecture and of segment routing is the responsibility of `ALIGNMENT.md`, experiment 02 and experiment 04, and is not repeated here.
- Motivation: `docs/evidence/dapo-vs-miles-audit.md` found two things. First, the overlong penalty never took effect because a config key was written wrong; second, the DAPO algorithm itself had never been checked.

This document is the **design and pass criteria written in advance**. Results are written in the README of experiment 05; the criteria here are not changed.

## 1. Specification: the original papers

The basis is the arXiv HTML versions of three papers (the authors' LaTeX source):
- DAPO: 2503.14476v2
- GRPO: DeepSeekMath, 2402.03300v3
- Dr. GRPO: 2503.20783v2

### 1.1 DAPO objective (§3, Eq. 8–9)

$$
\mathcal{J}_{\text{DAPO}}(\theta)=\mathbb{E}_{(q,a)\sim\mathcal{D},\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\text{old}}}(\cdot\mid q)}
\Big[\frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}\min\big(r_{i,t}(\theta)\hat A_{i,t},\ \text{clip}(r_{i,t}(\theta),1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}})\hat A_{i,t}\big)\Big]
$$

Constraint: $0<|\{o_i\mid\texttt{is\_equivalent}(a,o_i)\}|<G$

where:
- $r_{i,t}(\theta)=\dfrac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_\text{old}}(o_{i,t}\mid q,o_{i,<t})}$
- $\hat A_{i,t}=\dfrac{R_i-\text{mean}(\{R_i\})}{\text{std}(\{R_i\})}$

### 1.2 Component list

Each component is labelled with its source in the paper; all later tests refer to the numbering here.

| ID | Component | Paper source | Formula or rule |
|---|---|---|---|
| C1 | Correctness reward | §2.4 Eq. 7 | +1 for a correct answer (`is_equivalent`), otherwise −1 |
| C2 | Soft overlong penalty | §3.4 Eq. 13 | 0 when $\lvert y\rvert\le L_{\max}-L_{\text{cache}}$; $\frac{(L_{\max}-L_{\text{cache}})-\lvert y\rvert}{L_{\text{cache}}}$ within $(L_{\max}-L_{\text{cache}}, L_{\max}]$; −1 when exceeding $L_{\max}$. The paper says this term is "added to the original correctness reward" |
| C3 | Overlong filtering | §3.4 | "masks the loss of truncated samples", i.e. truncated samples do not enter the loss |
| C4 | Dynamic sampling | §3.2 Eq. 11, Algorithm 1 | Filter **by accuracy**: keep groups with 0 < number correct < G; over-sample until the batch is full |
| C5 | Within-group advantage | Eq. 9 | $(R_i-\text{mean})/\text{std}$; $R_i$ already includes the C2 penalty |
| C6 | Importance ratio | Eq. 9 | Computed per token; $\pi_{\theta_\text{old}}$ is the policy at the time this batch of rollouts was generated |
| C7 | Clip-Higher | §3.1 Eq. 10 | $\varepsilon_{\text{low}}=0.2$, $\varepsilon_{\text{high}}=0.28$ |
| C8 | Token-level normalization | §3.3 Eq. 12 | The normaliser is $1/\sum_i\lvert o_i\rvert$; long responses have more influence |
| C9 | No KL | §2.3 | "we will exclude the KL term" |
| C10 | Optimizer | §4.1 | AdamW, constant lr 1e-6, linear warm-up over the first **20** rollout steps; each step 512 prompts × 16 responses, mini-batch 512, 16 updates per rollout step |
| C11 | Data | §3.5 | DAPO-Math-17K; all answers are integers |

### 1.3 What the paper does not specify: our decisions

Each item states its rationale. Items that differ in behavior are flagged separately in the L1 tests.

| ID | Unspecified point | Decision | Rationale |
|---|---|---|---|
| D1 | Population or sample std; whether to add ε to the denominator | Sample std (unbiased), 1e-6 added to the denominator | Both verl (`core_algos.py:321`) and miles (`train_data_conversion.py:366`) do this. The two kinds of std differ only by a constant factor $\sqrt{G/(G-1)}$. With dynamic sampling on, std > 0, but only provided the overlong penalty coefficient is < 2 (pointed out by the L0 review) |
| D2 | How $\sum\lvert o_i\rvert$ is taken | Over the whole mini-batch, across all DP ranks. **This is a deliberate departure from the literal form of Eq. 8** (pointed out by the L0 review): Eq. 8 places $1/\sum_{i=1}^G\lvert o_i\rvert$ inside the expectation over each prompt, which literally means that each group is first averaged over its own tokens and then averaged across groups | The difference between the two: each group's gradient is multiplied by a factor equal to "this group's token count ÷ the average token count across groups", so groups with long responses get more weight. Reasons for choosing the mini-batch: first, the implementation released by the DAPO authors (verl recipe, token-mean) and miles with per-token loss enabled both do this; second, only this approach fully satisfies the statement in §3.3 that "regardless of response length, every token is raised or lowered equally"; third, the paper's mini-batch is 512 responses, which splits groups apart, so per-group normalization is not clearly defined at the implementation level. The reference implementation keeps `normalizer="per_group"` to quantify the difference |
| D3 | dual-clip | Keep the verl recipe's `clip_ratio_c=10` | The paper does not have this term. It only takes effect when A < 0 and r > 10; marked as "an addition beyond the paper" |
| D4 | How the answer is extracted; how `is_equivalent` is implemented | To be decided: the original version only recognizes `Answer:`; the verl version also falls back to looking for `\boxed{}` | First measure the difference between the two implementations on real responses, then decide |
| D5 | Whether C3 and C2 are enabled together; whether masked-out truncated samples still count | By default only C2 is on. The reference implementation provides a C3 switch (`overlong_filter`): truncated samples contribute no loss tokens and are removed from both numerator and denominator; but their reward still participates in the within-group mean/std and in the count of Eq. 11 | Table 1 of the paper lists the two as row-by-row cumulative improvements, so the final DAPO appears to use both; but the verl recipe released by the DAPO authors only implements C2, and verl itself has no C3 either. **Our system does not have C3; this is a known gap relative to the paper's final configuration.** The practice of "the reward still participates in the within-group statistics" is consistent with miles' `mask_truncated_zero_reward` |
| D6 | Which metric the filter uses and how it decides | `metric=acc`; a group is filtered out when its within-group population std is exactly 0 | The paper specifies filtering by accuracy. verl's default `reward` metric includes the overlong penalty, so all-wrong groups would be kept because their lengths differ |
| D7 | How many updates per rollout step | 1 for small-scale verification; 16, as in the paper, for real training | With only 1 update the ratio is always approximately 1 and C7 is never triggered, so L1 and L2 must test C7 separately |

## 2. How others verify

See the survey summary in Section 5. The conclusion: no single project covers all of the levels below.

## 3. Verification levels and pass criteria (fixed in advance)

### L0 Specification review: independent reference implementation (oracle)

- **What**: Write a reference implementation `dapo_ref.py` based only on the formulas in §1.
  - Use float64, written as explicit loops, with no vectorization, and without importing verl or miles;
  - Each line is commented with the corresponding equation number in the paper.
- **Independent review**: Bring in a separate reviewer (a subagent) that does not look at verl/miles code; give it only the paper's formulas and the reference implementation, and have it check line by line.
- **Pass criterion**: The review finds no discrepancy with the formulas. Every D item is written out explicitly in the code.
- **Result (2026-11-30): Pass.**
  - The independent review read the paper HTML, did not open any framework's source code, and did not run any code. Its conclusion was that no discrepancy with the formulas was found; all 8 gradient regions it derived by hand agree with the reference implementation.
  - 4 changes were made according to the review comments:
    1. D2 was re-recorded as "a deliberate departure from the literal form of Eq. 8", and an option for per-group normalization was added;
    2. Added the C3 switch and made D5 explicit;
    3. Corrected the precondition for std > 0 in D1 (penalty coefficient < 2);
    4. Added parameter checks: `clip_c > 1 + ε_high`, the valid range of ε, penalty coefficient ≥ 0.
  - Two further points are left for the tests to handle: at the kinks of the clip, the reference implementation takes the value from the side inside the interval, so the L1 boundary cases must avoid the kinks or be judged according to that side; the log ratio in the random tests must be bounded to avoid `exp` overflow.

### L1 Component level: compare the code that actually runs against the reference implementation

The object under test must be **the code that is actually called at run time**. That was the lesson from last time: verl's tests cover the legacy reward manager, while what actually runs is the reward-loop version.

| Component | Code under test (verl `8612d02`) | Compared against | Tests |
|---|---|---|---|
| C1 | `utils/reward_score/math_dapo.py::compute_score` | The original math_dapo (miles keeps the original implementation), the reference implementation | Existing cases from miles and verl; hand-written boundary cases; real responses saved from rollouts. Measure the fraction of cases where the two implementations' verdicts disagree |
| C2 | `experimental/reward_loop/reward_manager/dapo.py::run_single` | Reference implementation | Boundary lengths: $L_{\max}-L_{\text{cache}}$, plus 1, $L_{\max}$; different coefficients |
| C4 | The group decision in `trainer/ppo/v1/replay_buffer.py` (:315) | The reference implementation's 0 < number correct < G | Random groups, G from 2 to 16, accuracy from 0 to 1 |
| C5 | `core_algos.compute_grpo_outcome_advantage` (the one verl actually calls during training) | Reference implementation, miles | Random rewards, with values including ±1 plus the overlong penalty |
| C6–C8 | `core_algos.compute_policy_loss_vanilla`, plus `agg_loss(token-mean, global_batch_info)` | Reference implementation, miles' `compute_policy_loss` | Loss value; gradient with respect to log π (float64 autograd, also compared with the hand-derived gradient formula); the four clip regions (sign of A × whether r is out of bounds); clip boundary points |

- **Scale**: hand-computed cases with known answers, plus at least 10,000 random cases.
- **Pass criteria**:
  - For components with identical formulas, max absolute error ≤ 1e-12 in float64;
  - Reward verdicts: only disagreements whose cases are listed one by one and attributed to D4 are acceptable; everything else must be exactly identical.

### L2 Aggregation semantics: does the gradient under distributed training equal the paper's gradient

- **What**: Simulate following verl's actual data path:
  1. A mini-batch is split across ranks according to DP size, and each rank further splits its part into multiple micro-batches according to dynamic bsz;
  2. Each micro-batch calls `agg_loss(..., dp_size, batch_num_tokens)`, then runs backward to accumulate gradients;
  3. Finally, gradients are averaged across ranks the way FSDP does it.
- **Compared against**: the gradient that the reference implementation computes directly with Eq. 8 over the whole mini-batch.
- **Scale**: 1,000+ random splits, DP of 1, 2 and 4, number of micro-batches from 1 to 8.
- **Pass criterion**: max absolute error ≤ 1e-12 in float64.
- **Negative control**: after switching to `seq-mean-token-mean` (the aggregation used in the original GRPO paper), the gradient must differ from Eq. 8; this proves that the test can actually distinguish the two aggregation modes.
- **L2b real multi-process** (borrowed from slime): launch 2 to 4 ranks on CPU with the gloo backend. `batch_num_tokens` is summed with a real all-reduce, and gradients are averaged with a real all-reduce. The result must equal the reference implementation's full-batch gradient, with error ≤ 1e-12 in float64.

### L3 Mutation test: can the tests catch known bugs

- **What**: Inject the following errors one by one, only one at a time, then re-run L1, L2 and L4a:
  1. Swap ε_low and ε_high;
  2. Change to a symmetric clip (0.2 on both sides);
  3. Switch to `seq-mean-token-mean`;
  4. Use the local token count instead of the global token count;
  5. Remove the divide-by-std step from the advantage;
  6. Omit the mean subtraction from the advantage;
  7. Turn the overlong penalty off, or flip its sign;
  8. Change the filter metric from acc to reward;
  9. Turn filtering off;
  10. Use the legacy `reward_model.*` keys in the config, i.e. the bug we actually ran into.
- **Pass criterion**: every injected error makes at least one test fail. If some change is mathematically equivalent to the original formula and therefore could not be detected in principle, the reason must be written out for each such case.

### L4 Run time: what actually executes is the code that was tested

- **L4a Check the effective configuration**: after launch, check the following items in the printed effective configuration, and exit immediately if any of them does not match:
  - reward manager name;
  - overlong settings;
  - whether `filter_groups` is enabled and what its metric is;
  - `loss_agg_mode`;
  - upper and lower clip bounds;
  - whether KL and entropy are turned off;
  - `norm_adv_by_std_in_grpo`.
- **L4b Run-time probes**: via `external_lib`, wrap the functions that are actually called in each process, and check at every step:
  1. Each sample's reward equals the verifier score plus the overlong penalty, with the penalty recomputed from the response length;
  2. In the batch that enters training, there is no group whose within-group correctness is all identical;
  3. Each group's advantage has mean 0 and agrees with the reference implementation;
  4. The local token counts summed over all micro-batches and all ranks equal `batch_num_tokens`;
  5. On the real micro-batch tensors, the policy loss recomputed in float64 agrees with the reference implementation;
  6. For the first mini-batch of each rollout step: `ppo_kl` is approximately 0 and `clipfrac` is 0 (the miles CI check, `checks.py:16-27`).
- **L4c Replay check**: save the tensors of one real training step (reward, uid, response length, old/new logprob, advantage, mask), and recompute them offline with the reference implementation.
- **L4d Replay under a different parallel configuration** (borrowed from slime and miles): train the batch of the same training step under two configurations, EP=2/DP=2 and single GPU, and compare grad norm; relative error ≤ 1%. This item covers the reduction of expert gradients under EP, which the L2 simulation cannot cover.
- **Where to run**: first on a toy model (2 GPUs), then on the original Qwen3.6.
- **Pass criteria**:
  - Items 1, 2 and 4 hold exactly;
  - Items 3 and 5: relative error ≤ 1e-5 in float32;
  - Item 6: `ppo_kl` < 1e-6 (toy model). The threshold for the real model will be set after the first actual measurement, and will then be written into the record together with its rationale.

### L5 Learning effect

- **L5a Small-model learning curve**, with the method copied from the miles and verl CI:
  - Setup: GSM8K, 60 steps; 32 prompts per step, 8 responses each; max response length 1024; lr 1e-6; dynamic sampling on;
  - External reference: miles' Qwen3-0.6B reaches eval/gsm8k ≥ 0.71 after 60 steps (`test_qwen3_0.6B_fsdp_colocated_2xGPU.py:94-95`);
  - Pass criterion: eval exceeds the pre-training baseline and reaches the reference threshold. If it does not, we must be able to explain where the gap comes from (engine, hyperparameters, etc.).
- **L5b DAPO on the original Qwen3.6** (DAPO-Math):
  - Predictions: accuracy rises; entropy does not collapse; the filtering ratio is reasonable; the training-inference alignment metrics satisfy `ALIGNMENT.md`;
  - This result also serves as the "plain MoE + DAPO" control group.
- **L5c (optional) Clip-Higher ablation**: compare entropy curves against a symmetric clip; we should see a difference like the one in Figure 2 of the paper. High cost, so it goes last.

## 4. Order and resources

| Order | Content | Resources |
|---|---|---|
| 1 | L0 reference implementation, plus independent review | No GPU |
| 2 | L1, L2, L3 (pytest), run in a CPU job | 1 CPU job, a few minutes |
| 3 | L4: fix the config, add the probes, run the toy model for 2 to 3 steps | 2 L40S, about 30 minutes |
| 4 | L5a small-model learning curve | 2 L40S, a few hours |
| 5 | L4 and L5b on Qwen3.6 | 4 L40S |
| 6 | After everything passes, package as a plugin (as a separate experiment) | |

## 5. Survey: how others verify

For all six surveyed repositories, only the source code was read; nothing was run. All six were shallow-cloned locally:

| Repository | commit |
|---|---|
| TRL | `51516aa` |
| OpenRLHF | `83b31ec` |
| Official DAPO | `33fe317` |
| slime | `e3b669f` |
| miles | `14704e3` |
| verl | `8612d02` |

### 5.1 What each project does

| Verification method | TRL | OpenRLHF | Official DAPO | slime | miles | verl |
|---|---|---|---|---|---|---|
| Hand-computed exact values of loss and advantage | Partial | ✔ | – | ✔ | Partial | Partial |
| **Numerical test of Clip-Higher (ε_high ≠ ε_low)** | – | – (only 0.2/0.2 tested) | – | Only CISPO tested | – | – |
| Semantic difference between token-mean and seq-mean | ✔ | ✔ | – | ✔ | – | Only token-sum tested |
| Independence from DP and CP splitting | – | ✔ (simulated ranks) | – | ✔ (real multi-process ranks) | – | Only token-sum tested |
| Gradient-accumulation normalization (uneven micro-batch splits) | ✔ | ✔ | – | ✔ | – | – |
| Unbiased gradient: gradient is 0 under the exact expectation | ✔ | ✔ (KL) | – | – | – | – |
| Advantage is exactly 0 when all rewards in a group are identical, or the group is filtered out | ✔ | ✔ | – | ✔ | ✔ | – |
| Unit test of the overlong penalty | ✔ | ✔ | Ablation experiments only | None | Does not have this component | Tests the legacy manager |
| Unit test of reward verdicts | ✔ | ✔ | – | ✔ (aligned with the original DAPO verifier) | ✔ | ✔ |
| Step-0 check: KL is 0, training-side logprob equals the reference model | – | – | – | ✔ | ✔ | – |
| Replaying the same rollout under different parallel configurations and comparing grad norm | ✔ (excluding GRPO) | – | – | ✔ (1%) | ✔ (3%) | – |
| **Learning-effect threshold (fails if it does not learn)** | – | – | – | – | ✔ | Only looks at best reward |
| Published reproduction results | – | – | ✔ (AIME 50, ablation Table 1) | – | – | – |

### 5.2 Implications for this design

- **Practices borrowed**:
  - OpenRLHF: uneven micro-batches must also equal the global token-mean; added to L2.
  - slime: use real multi-process ranks to check that the gradient is independent of the split (new L2b, gloo backend on CPU); replay the same rollout under a different parallel configuration (new L4d); the step-0 check (L4b item 6).
  - TRL: when the advantage is constant, the exact-expectation gradient is 0 (new L1 case).
  - OpenRLHF: when all rewards are identical, the advantage must be exactly 0, to guard against the "residual amplified after dividing by std + ε" bug (new L1 case).
- **What we need to add that others do not cover**:
  - Numerical tests of Clip-Higher on the PPO path;
  - Overlong tests of the reward-loop manager that actually runs;
  - Checking the effective configuration (L4a). The config-migration bug we hit would not be caught by any project's tests.
- **The official DAPO verifier only looks at the last 300 characters of the response** (`eval/math_dapo.py`); L1 must check whether the verl version does the same.
- **Reference for L5**: only miles has a learning-effect threshold (Qwen3-0.6B, 60 steps, ≥ 0.71). The DAPO paper's result (Qwen2.5-32B, about 5000 steps, AIME 50) is at too large a scale and can only serve as a directional reference.

### 5.3 The two projects whose source we have already read

**miles** (`14704e3`):
- Unit tests: reward function (`tests/fast/rollout/rm_hub/test_math_dapo_utils.py`), numerical stability of the ratio (`test_ppo_ratio_numerics.py`), GRPO normalization (`test_train_data_conversion.py:467-586`);
- First mini-batch of each rollout: `ppo_kl < 1e-9` and `clipfrac < 1e-10` (`checks.py:16-27`);
- The same rollout data is trained separately by the Megatron and FSDP backends; grad norm relative error ≤ 3% (`checks.py:50-62`);
- Small-model learning-curve thresholds: Qwen3-0.6B ≥ 0.71 after 60 steps, Qwen2.5-0.5B ≥ 0.55 after 250 steps.

**verl** (`8612d02`):
- `test_loss_aggregation_on_cpu.py` only tests that token-sum is independent of micro-batch and DP splitting; **token-mean is not tested**;
- For GRPO, it only tests that the vectorized version agrees with the original loop version (`test_core_algos_on_cpu.py:263-291`); this is self-consistency, not a check against the paper's formula;
- The DAPO overlong test targets the legacy manager (`tests/workers/reward_manager/test_dapo_on_cpu.py:99`); for the reward-loop version that actually runs, only the constructor is tested; the config-migration bug is not covered by any test;
- The e2e test only checks whether the best reward exceeds a threshold (`tests/special_e2e/check_results.py:52`).

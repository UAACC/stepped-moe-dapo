<!-- English translation of docs/evidence/dapo-vs-miles-audit.md in the research repository. -->
# Is our DAPO implemented correctly? An item-by-item check against miles (2026-11-30)

The user's question: how do we know DAPO is implemented correctly? Look into it with reference to miles' DAPO.

**Conclusion: there was previously no evidence that DAPO was implemented correctly, and this check found a real error.**
- Experiments 03 and 04 only proved two things: the pipeline runs end to end; routing is consistent between the training and inference sides (k3 KL).
- The algorithmic semantics of DAPO were never checked separately. B0 in `PLAN.md` (loss unit tests, compared against verl) was not done either.

Problems found by the check:
- **The overlong penalty never took effect** (Section 2);
- **Dynamic sampling was not enabled**;
- **The reward function is more lenient than the original DAPO**;
- **There is no evidence of any learning effect**: whether reward and eval go up was never measured.

## 0. Objects checked

| Object | Version | Location |
|---|---|---|
| verl (the one we use) | `8612d02` | local clone |
| verl-recipe (the original DAPO recipe) | `385df51` | local clone, `dapo/run_dapo_qwen2.5_32b.sh` |
| miles (radixark/miles, a fork of slime aimed at large-scale MoE RL) | `14704e3` (2026-11-30) | local clone |
| Our launch script at the time (since replaced by `dapo/train.sh`) | this repository | |

miles has no separate "DAPO recipe". DAPO is assembled from several GRPO switches:
- `--eps-clip 0.2 --eps-clip-high 0.28`;
- `--over-sampling-batch-size` plus `--dynamic-sampling-filter-path ...check_reward_nonzero_std`;
- no KL;
- `--calculate-per-token-loss`.

For examples, see `scripts/run_qwen3_4b.py:145-187` and `docs/models/muse-spark/muse-spark-open.md:96`.

## 1. Item-by-item comparison

| DAPO component | Original DAPO recipe | miles | Ours | Verdict |
|---|---|---|---|---|
| **Clip-Higher** ε_low 0.2, ε_high 0.28 | 0.2 / 0.28, clip_ratio_c 10 | `compute_policy_loss` (`math_utils.py:255-277`): `max(-r·A, -clip(r, 1-ε_low, 1+ε_high)·A)`; dual-clip `eps_clip_c` is off by default (`algo.py:94-97`) | verl `compute_policy_loss_vanilla` (starting at `core_algos.py:1286`): same formula, and additionally clamps the log ratio to ±20; `clip_ratio_c=10` | ✅ Formula matches (checked by reading the code; no numerical test yet) |
| **Token-level loss** | `loss_agg_mode=token-mean` | With `--calculate-per-token-loss` on: the per-token losses are summed, then divided by the total token count across all DP ranks for this step (`objective.py:247-260`, `context_parallel.py:318`). **When it is off, the default is to average within each sample first and then across samples**, which is not what DAPO does | `token-mean`: `masked_sum / batch_num_tokens * dp_size` (`core_algos.py:1170-1175`). `batch_num_tokens` is the sum of loss_mask over the whole mini-batch, all-reduced over the DP group (`veomni/transformer_impl.py:478-483`) | ✅ Consistent with DAPO (checked by reading the code) |
| **No KL** | None | None | `use_kl_loss=False`, `use_kl_in_reward=False` | ✅ |
| **GRPO advantage** | (r − mean) / (std + ε) | `train_data_conversion.py:353-367`: subtract the group mean, divide by `std + 1e-6` (torch.std, unbiased) | `core_algos.py:320-325`: the same formula, ε = 1e-6 | ✅ |
| **reward** | `math_dapo`: only recognizes `Answer:`; +1 if correct, −1 if wrong | `math_dapo_utils.py`: the original implementation, only recognizes `Answer:` (`:186`), converts the ground-truth answer to an integer (`:210`) | verl's version of `math_dapo.py`: also recognizes bold `**Answer:**` (`:169`); **when `Answer:` is not found, falls back to looking for `\boxed{}`** (`:241-248`); +1 if correct, −1 if wrong (`:275`) | ⚠️ More lenient than the original. Of the roughly 45% and 8% accuracies reported earlier, how much came from the boxed fallback is unknown |
| **Overlong penalty** | Buffer 4096, response limit 20480, penalty coefficient 1.0 | Does not have the original DAPO soft overlong penalty. It has two other things: a length penalty applied only to correct samples (`docs/advanced/algorithms/length-penalties.md`); samples that are truncated and have reward ≤ 0 do not enter the loss (`sample_filters.py:29`) | **Not in effect**, see Section 2 | ❌ Config error |
| **Dynamic sampling** | `filter_groups.enable=True`, `metric=acc`, `max_num_gen_batches=10` (recipe `:25-27`) | Over-sample, then discard groups whose within-group reward standard deviation is 0 (`common_filters.py:102`, `sglang_rollout.py:537-570`) | **Not enabled**. The current verl v1 trainer already supports `algorithm.filter_groups` (`trainer_base.py:172-215`); the recipe's `main_dapo` is not needed | ❌ Missing |
| Updates per step | 512 prompts ÷ mini-batch 32 = 16 updates | The CI test is 256 samples ÷ 256 = 1 update | `MINI=BSZ`, 1 update | A hyperparameter, not counted as an error. But with only 1 update per step the ratio stays approximately 1, and Clip-Higher has in practice never been triggered (clipfrac ≤ 1.5e-4) |
| lr warm-up | 10 steps | Constant lr | None | Minor difference |

## 2. Error: the overlong penalty never took effect

- **What we wrote**: `reward_model.reward_manager=dapo`, plus `+reward_model.reward_kwargs.overlong_buffer_cfg.*` and `max_resp_len`. This is the legacy verl syntax.
- **What verl `8612d02` actually reads** is `config.reward.*`:
  - The DAPO manager that is actually used reads its config from `config.reward.reward_kwargs` (`verl/experimental/reward_loop/reward_manager/dapo.py:32-35`);
  - Which manager is selected depends on `config.reward.reward_manager.name`, whose default is `naive`.
- **Why the legacy syntax was not converted**: verl has a function, `migrate_legacy_reward_impl`, that moves legacy keys to their new location (`reward_loop.py:39`; lines 48-51 and 69-72 move exactly these two items). But in the entire verl codebase, **nothing calls it** (grep finds only the definition and the export in `__init__`).
- **Why no error was raised**: the `+` prefix silently creates a new key, so a wrong key does not raise an error.
- **The run log confirms it directly**: in the effective config printed by one of those runs:
  - `reward.reward_manager.name: 'naive'` (`train.log:823`);
  - the `reward_model.reward_manager: 'dapo'` and `reward_kwargs` we wrote were left in the legacy config block that nobody reads (`train.log:883-899`).
- **The numbers agree as well**: in both runs `critic/rewards/min` is exactly −1.0, yet at the time 42% to 50% of responses ran up to the 2048 limit. If the overlong penalty had been in effect (buffer 512, coefficient 1), the reward of these responses should have been −1 − 512/512 = −2.0.
- **Scope of impact**:
  - In all DAPO runs of experiments 03 and 04, the reward was ±1 without the length penalty;
  - The `naive` manager with `data_source=math_dapo` still calls `math_dapo.compute_score`, so the correct/incorrect verdict itself is unchanged;
  - The training-inference alignment conclusion (k3 KL) depends only on logprob and is not affected.

## 3. How miles proves it is correct

1. **Unit tests of the reward function**: `tests/fast/rollout/rm_hub/test_math_dapo_utils.py`, covering boxed extraction, answer normalization, `Answer:` scoring, and `compute_score`.
2. **Learning-curve tests** (CI automatically checks whether eval reaches a threshold):
   - `tests/e2e/short/test_qwen3_0.6B_fsdp_colocated_2xGPU.py`: Qwen3-0.6B, GSM8K, 2 GPUs;
   - Config: GRPO plus Clip-Higher 0.2/0.28 plus dynamic sampling; 32 prompts per step, 8 responses each, max response length 1024, lr 1e-6;
   - After 60 steps, **eval/gsm8k must be ≥ 0.71** (`:94-95`; a comment says this is a loose threshold);
   - Another test: Qwen2.5-0.5B for 250 steps, must be ≥ 0.55 (`tests/e2e/long/test_qwen2.5_0.5B_gsm8k.py:92-93`).
3. **Consistency checks**: checked automatically in `--ci-test` mode:
   - KL between the training side and the rollout side (can be turned off with `--ci-disable-kl-checker`);
   - Checksum of the weight synchronization (`arguments.py:1618-1625`);
   - Sample ownership.

In other words, miles relies on three layers of evidence: unit tests, "a small model reaches an eval threshold after a fixed number of steps", and training-inference consistency. We only have the third layer.

## 4. Proposed remedies (experiment 05: DAPO correctness)

1. **Fix the config, and make the launch script fail fast**:
   - Write it as `reward.reward_manager.name=dapo`, `+reward.reward_kwargs.overlong_buffer_cfg.*`, `+reward.reward_kwargs.max_resp_len`;
   - Turn on `algorithm.filter_groups.enable=True metric=acc`;
   - After launch, check the manager name and the overlong settings in the printed effective config, and exit if they are wrong;
   - Turn on `trainer.rollout_data_dir` to save the responses for later inspection.
2. **L0 unit tests** (CPU only, added to `tests/run_l0_checks.py`):
   - reward: port miles' test cases and run them on verl's `math_dapo`, counting the boxed fallback separately; hand-compute a few overlong examples (0 when the response length ≤ limit minus buffer, −coefficient when the response fills the limit);
   - loss: hand-compute Clip-Higher and dual-clip and compare with verl; compare token-mean results under different micro-batch splits and different DP sizes, which should be exactly identical;
   - GRPO advantage and the dynamic sampling filter rule.
3. **Learning-curve test**: following miles, run GSM8K for 60 steps on a small model and see whether eval passes the threshold.
   - miles' Qwen3-0.6B ≥ 0.71 can be used as an external reference;
   - Qwen2.5-0.5B-Instruct and Qwen3.5-2B are already available locally;
   - 2 L40S are enough, much cheaper than going straight to 35B.
4. **Finally, run DAPO on the original Qwen3.6**, confirm that reward goes up, and use it as the "plain MoE + DAPO" control group.

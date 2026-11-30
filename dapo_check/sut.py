"""System under test: thin adapters onto the verl code (8612d02) that our DAPO training actually runs.

  scorer       dapo_check.reward.compute_score (reward.custom_reward_function), variant from the config (D4)
  reward       verl/experimental/reward_loop/reward_manager/dapo.py  DAPORewardManager.run_single
               (the reward-loop manager the v1 trainer instantiates, not the legacy workers/reward_manager)
  filter       the group rule of verl/trainer/ppo/v1/replay_buffer.py (_dapo_filtered_keys); the rule is
               transcribed and its source line pinned, the runtime check is L4b
  advantage    verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage (trainer_utils.py GRPO branch)
  policy loss  core_algos.compute_policy_loss_vanilla + agg_loss with global_batch_info, as
               verl/workers/utils/losses.py::ppo_loss calls it

DAPO_MUTANT=<name> injects one known bug (L3 mutation testing); empty = production behaviour.
"""
import inspect
import os

import numpy as np
import torch

from .config import DAPO

MUTANT = os.environ.get("DAPO_MUTANT", "")
MUTANTS = ["swap_eps", "symmetric_clip", "seq_mean", "local_tokens", "no_std", "no_mean",
           "overlong_off", "overlong_sign", "filter_reward", "filter_off", "legacy_reward_keys", "lenient_reward"]
if MUTANT and MUTANT not in MUTANTS:
    raise ValueError(f"unknown DAPO_MUTANT {MUTANT!r}")


def cfg():
    """The DAPO settings with the active mutant applied."""
    c = dict(DAPO)
    if MUTANT == "swap_eps":
        c["eps_low"], c["eps_high"] = c["eps_high"], c["eps_low"]
    elif MUTANT == "symmetric_clip":
        c["eps_high"] = c["eps_low"]
    elif MUTANT == "seq_mean":
        c["loss_agg_mode"] = "seq-mean-token-mean"
    elif MUTANT == "no_std":
        c["norm_adv_by_std_in_grpo"] = False
    elif MUTANT == "overlong_off":
        c["overlong_enable"] = False
    elif MUTANT == "overlong_sign":
        c["overlong_penalty_factor"] = -c["overlong_penalty_factor"]
    elif MUTANT == "filter_reward":
        c["filter_metric"] = "reward"
    elif MUTANT == "filter_off":
        c["filter_groups"] = False
    elif MUTANT == "lenient_reward":  # bug: the baseline silently uses the lenient verifier
        c["reward_variant"] = "lenient"
    return c


# ------------------------------------------------------------------ C1 scorer
def score(solution_str, ground_truth, data_source="math_dapo"):
    """The production verifier: dapo_check.reward.compute_score (reward.custom_reward_function) with the
    configured variant (D4)."""
    from dapo_check.reward import compute_score
    return compute_score(data_source, solution_str, ground_truth, variant=cfg()["reward_variant"])


# ------------------------------------------------------------------ C2 reward manager
class _Tok:
    def decode(self, ids, skip_special_tokens=True):
        return ""


def reward(score_value, acc, response_length, max_resp_len, overlong_len, prompt_length=3):
    """One response through DAPORewardManager.run_single; the scorer is stubbed to (score, acc)."""
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.experimental.reward_loop.reward_manager.dapo import DAPORewardManager

    c = cfg()
    conf = OmegaConf.create({"reward": {"reward_kwargs": {
        "overlong_buffer_cfg": {"enable": c["overlong_enable"], "len": overlong_len,
                                "penalty_factor": c["overlong_penalty_factor"], "log": True},
        "max_resp_len": max_resp_len}}})

    def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kw):
        return {"score": score_value, "acc": acc}

    mgr = DAPORewardManager(conf, _Tok(), compute_score)
    responses = torch.ones(1, max_resp_len, dtype=torch.long)
    attn = torch.zeros(1, prompt_length + max_resp_len, dtype=torch.long)
    attn[0, : prompt_length + response_length] = 1
    data = DataProto.from_dict(
        tensors={"responses": responses, "attention_mask": attn},
        non_tensors={"data_source": np.array(["math_dapo"], dtype=object),
                     "reward_model": np.array([{"ground_truth": "1"}], dtype=object),
                     "extra_info": np.array([{}], dtype=object)})
    out = mgr.loop.run_until_complete(mgr.run_single(data))
    return float(out["reward_score"]), out["reward_extra_info"]


# ------------------------------------------------------------------ C4 dynamic sampling
REPLAY_BUFFER_RULE = "float(values[0]) if len(values) > 1 and float(np.std(values)) == 0.0 else None"


def filter_rule_pinned():
    """True if verl's replay buffer still contains the transcribed group rule verbatim."""
    import verl.trainer.ppo.v1.replay_buffer as rb
    return REPLAY_BUFFER_RULE in inspect.getsource(rb)


def keep_group(accs, rewards):
    """verl's decision for one group: a group is filtered when its metric values are all equal."""
    c = cfg()
    if not c["filter_groups"]:
        return True
    values = [float(a) for a in accs] if c["filter_metric"] == "acc" else [float(r) for r in rewards]
    shared = float(values[0]) if len(values) > 1 and float(np.std(values)) == 0.0 else None
    return shared is None


# ------------------------------------------------------------------ C5 advantages
def advantages(rewards, uids, lengths, dtype=torch.float64):
    """Per-response advantages from compute_grpo_outcome_advantage (reward on the last valid token)."""
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    c = cfg()
    b, t = len(rewards), max(lengths)
    mask = torch.zeros(b, t, dtype=dtype)
    tlr = torch.zeros(b, t, dtype=dtype)
    for i, (r, n) in enumerate(zip(rewards, lengths, strict=True)):
        mask[i, :n] = 1
        tlr[i, n - 1] = r
    if MUTANT == "no_mean":  # bug: forget to subtract the group mean
        out = []
        for i, r in enumerate(rewards):
            grp = torch.tensor([rewards[j] for j in range(b) if uids[j] == uids[i]], dtype=dtype)
            out.append(float(r / (grp.std() + 1e-6)))
        return out
    adv, _ = compute_grpo_outcome_advantage(token_level_rewards=tlr, response_mask=mask,
                                            index=np.array(uids, dtype=object),
                                            norm_adv_by_std_in_grpo=c["norm_adv_by_std_in_grpo"])
    for i, n in enumerate(lengths):  # every loss token of a response carries the same advantage
        assert torch.all(adv[i, :n] == adv[i, 0]) and torch.all(adv[i, n:] == 0)
    return [float(adv[i, 0]) for i in range(b)]


# ------------------------------------------------------------------ C6-C8 policy loss
class _ActorCfg:
    """The attributes compute_policy_loss_vanilla reads from verl's ActorConfig."""

    def __init__(self, c, global_batch_info):
        self.clip_ratio = c["eps_low"]
        self.clip_ratio_low = c["eps_low"]
        self.clip_ratio_high = c["eps_high"]
        self.global_batch_info = global_batch_info
        self._extra = {"clip_ratio_c": c["clip_c"]}

    def get(self, key, default=None):
        return self._extra.get(key, default)


def policy_loss(log_prob, old_log_prob, adv, mask, dp_size, batch_num_tokens, global_batch_size,
                loss_agg_mode=None):
    """compute_policy_loss_vanilla on one micro-batch, with the global batch info ppo_loss passes.

    log_prob, old_log_prob, adv: [bs, T]; mask: [bs, T] (0/1). Returns (pg_loss, pg_metrics).
    """
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla

    c = cfg()
    if MUTANT == "local_tokens":  # bug: normalise by this micro-batch's tokens instead of the global count
        batch_num_tokens = int(mask.sum())
    gbi = {"dp_size": dp_size, "batch_num_tokens": batch_num_tokens, "global_batch_size": global_batch_size,
           "loss_scale_factor": None}
    return compute_policy_loss_vanilla(
        old_log_prob=old_log_prob, log_prob=log_prob, advantages=adv, response_mask=mask.to(bool),
        loss_agg_mode=loss_agg_mode or c["loss_agg_mode"], config=_ActorCfg(c, gbi), rollout_is_weights=None)

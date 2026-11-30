"""L4a: the algorithm overrides for verl 8612d02, and a check of the *effective* config.

The bug this exists for: overrides written as the legacy `reward_model.*` keys are silently kept in
an unread block (verl's migrate_legacy_reward_impl is never called), so verl ran the `naive` reward
manager without the overlong punishment (docs/evidence/dapo-vs-miles-audit.md §2). dapo/train.sh takes its
algorithm overrides from `overrides()` and, before training, checks the composed config with `check()`.

CLI:
  python -m dapo_check.config_check overrides MAX_RESP OVERLONG_LEN [WARMUP [PROFILE [VARIANT]]]
  python -m dapo_check.config_check check EFFECTIVE.yaml [PROFILE [VARIANT]]   -> exit 1 on any mismatch
(EFFECTIVE.yaml = `python -m verl.trainer.main_ppo <overrides> --cfg job`.) PROFILE defaults to dapo.
"""
import os
import sys

from .config import profile as get_profile

REWARD_FN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reward.py")


def overrides(max_resp_len, overlong_len, warmup_steps=None, profile="dapo", variant=None):
    c = get_profile(profile, variant)
    legacy = os.environ.get("DAPO_MUTANT") == "legacy_reward_keys"
    rk = "reward_model" if legacy else "reward"   # the bug: legacy prefix
    out = [
        f"algorithm.adv_estimator={c['adv_estimator']}",
        f"algorithm.norm_adv_by_std_in_grpo={c['norm_adv_by_std_in_grpo']}",
        f"algorithm.use_kl_in_reward={c['use_kl_in_reward']}",
        "algorithm.kl_ctrl.kl_coef=0.0",
        f"algorithm.filter_groups.enable={c['filter_groups']}",
        f"algorithm.filter_groups.metric={c['filter_metric']}",
        f"actor_rollout_ref.actor.clip_ratio_low={c['eps_low']}",
        f"actor_rollout_ref.actor.clip_ratio_high={c['eps_high']}",
        f"actor_rollout_ref.actor.clip_ratio_c={c['clip_c']}",
        f"actor_rollout_ref.actor.loss_agg_mode={c['loss_agg_mode']}",
        "actor_rollout_ref.actor.policy_loss.loss_mode=vanilla",
        f"actor_rollout_ref.actor.use_kl_loss={c['use_kl_loss']}",
        "actor_rollout_ref.actor.kl_loss_coef=0.0",
        f"actor_rollout_ref.actor.entropy_coeff={c['entropy_coeff']}",
        f"actor_rollout_ref.actor.optim.lr={c['lr']}",
        f"data.max_response_length={max_resp_len}",
        (f"{rk}.reward_manager={c['reward_manager']}" if legacy else f"reward.reward_manager.name={c['reward_manager']}"),
        f"+{rk}.reward_kwargs.overlong_buffer_cfg.enable={c['overlong_enable']}",
        f"+{rk}.reward_kwargs.overlong_buffer_cfg.len={overlong_len}",
        f"+{rk}.reward_kwargs.overlong_buffer_cfg.penalty_factor={c['overlong_penalty_factor']}",
        f"+{rk}.reward_kwargs.overlong_buffer_cfg.log=True",
        f"+{rk}.reward_kwargs.max_resp_len={max_resp_len}",
        f"reward.custom_reward_function.path={REWARD_FN}",
        "reward.custom_reward_function.name=compute_score",
        f"+reward.custom_reward_function.reward_kwargs.variant={c['reward_variant']}",
    ]
    if c["adam_betas"] is not None:
        out.append(f"actor_rollout_ref.actor.optim.betas=[{c['adam_betas'][0]},{c['adam_betas'][1]}]")
    if warmup_steps is not None:
        out.append(f"actor_rollout_ref.actor.optim.lr_warmup_steps={warmup_steps}")
    return out


def _get(cfg, dotted):
    cur = cfg
    for k in dotted.split("."):
        if cur is None or k not in cur:
            return "<missing>"
        cur = cur[k]
    return cur


def check(cfg, profile="dapo", variant=None):
    """Return a list of mismatches between an effective verl config (DictConfig or dict) and the profile."""
    c = get_profile(profile, variant)
    a = "actor_rollout_ref.actor."
    want = {
        "algorithm.adv_estimator": c["adv_estimator"],
        "algorithm.norm_adv_by_std_in_grpo": c["norm_adv_by_std_in_grpo"],
        "algorithm.use_kl_in_reward": c["use_kl_in_reward"],
        "algorithm.filter_groups.enable": c["filter_groups"],
        "algorithm.filter_groups.metric": c["filter_metric"],
        a + "clip_ratio_low": c["eps_low"],
        a + "clip_ratio_high": c["eps_high"],
        a + "clip_ratio_c": c["clip_c"],
        a + "loss_agg_mode": c["loss_agg_mode"],
        a + "policy_loss.loss_mode": "vanilla",
        a + "use_kl_loss": c["use_kl_loss"],
        a + "entropy_coeff": c["entropy_coeff"],
        a + "optim.lr": c["lr"],
        "reward.reward_manager.source": "register",
        "reward.reward_manager.name": c["reward_manager"],
        "reward.reward_kwargs.overlong_buffer_cfg.enable": c["overlong_enable"],
        "reward.reward_kwargs.overlong_buffer_cfg.penalty_factor": c["overlong_penalty_factor"],
        "reward.reward_kwargs.max_resp_len": _get(cfg, "data.max_response_length"),
        "reward.custom_reward_function.path": REWARD_FN,
        "reward.custom_reward_function.name": "compute_score",
        "reward.custom_reward_function.reward_kwargs.variant": c["reward_variant"],
        # nothing may sit in the legacy block: verl 8612d02 never migrates it
        "reward_model.reward_manager": None,
        "reward_model.reward_kwargs": "<missing>",
    }
    errors = [f"{k}: effective {_get(cfg, k)!r}, want {v!r}" for k, v in want.items() if _get(cfg, k) != v]
    if c["adam_betas"] is not None:
        betas = _get(cfg, a + "optim.betas")
        if betas == "<missing>" or [float(x) for x in betas] != list(c["adam_betas"]):
            errors.append(f"{a}optim.betas: effective {betas!r}, want {list(c['adam_betas'])!r}")
    n = _get(cfg, "reward.reward_kwargs.overlong_buffer_cfg.len")
    if not (isinstance(n, int) and 0 < n <= _get(cfg, "data.max_response_length")):
        errors.append(f"reward.reward_kwargs.overlong_buffer_cfg.len: {n!r} not in (0, max_response_length]")
    return errors


def main(argv):
    if argv[:1] == ["overrides"]:
        warm = int(argv[3]) if len(argv) > 3 else None
        prof = argv[4] if len(argv) > 4 else "dapo"
        var = argv[5] if len(argv) > 5 and argv[5] else None
        print("\n".join(overrides(int(argv[1]), int(argv[2]), warm, prof, var)))
        return 0
    if argv[:1] == ["check"]:
        from omegaconf import OmegaConf
        prof = argv[2] if len(argv) > 2 else "dapo"
        var = argv[3] if len(argv) > 3 and argv[3] else None
        errors = check(OmegaConf.load(argv[1]), prof, var)
        for e in errors:
            print(f"[dapo config check] MISMATCH {e}")
        print(f"[dapo config check] profile={prof} variant={var or 'default'}: "
              f"{'FAIL' if errors else 'OK'} ({len(errors)} mismatches)")
        return 1 if errors else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

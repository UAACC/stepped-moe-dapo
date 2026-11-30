"""L4a: the overrides the launcher uses compose into an effective verl config that is DAPO.

Composes verl's own Hydra config (verl/trainer/config/ppo_trainer.yaml, model_engine=veomni) exactly as
`python -m verl.trainer.main_ppo` would, then runs dapo_check.config_check.check on it.
"""
from pathlib import Path

import verl
from hydra import compose, initialize_config_dir

from dapo_check import config_check

CONFIG_DIR = str(Path(verl.__file__).parent / "trainer" / "config")


def _compose(extra):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="ppo_trainer", overrides=["model_engine=veomni", *extra])


import pytest


@pytest.mark.parametrize("profile,variant", [("dapo", None), ("dapo", "lenient"), ("miles_ci", None),
                                             ("miles_ci_tokenmean", None)])
def test_l4a_overrides_give_the_profile(profile, variant, report):
    cfg = _compose(config_check.overrides(2048, 512, None, profile, variant))
    errors = config_check.check(cfg, profile, variant)
    report.setdefault("l4a_errors", {})[f"{profile}/{variant}"] = errors
    assert errors == [], "\n".join(errors)


def test_l4a_profiles_are_not_interchangeable():
    """A miles_ci config must not pass as dapo (and the lenient arm must not pass as the baseline)."""
    assert config_check.check(_compose(config_check.overrides(2048, 512, None, "miles_ci")), "dapo")
    assert config_check.check(_compose(config_check.overrides(2048, 512, None, "dapo", "lenient")), "dapo")


def test_l4a_checker_rejects_the_old_launcher():
    """The overrides scripts/dapo_run.sh used in experiments 03-04 must be rejected."""
    old = ["algorithm.adv_estimator=grpo", "algorithm.use_kl_in_reward=False",
           "actor_rollout_ref.actor.clip_ratio_low=0.2", "actor_rollout_ref.actor.clip_ratio_high=0.28",
           "actor_rollout_ref.actor.clip_ratio_c=10.0", "actor_rollout_ref.actor.loss_agg_mode=token-mean",
           "actor_rollout_ref.actor.use_kl_loss=False", "actor_rollout_ref.actor.entropy_coeff=0",
           "actor_rollout_ref.actor.optim.lr=1e-6", "data.max_response_length=2048",
           "reward_model.reward_manager=dapo",
           "+reward_model.reward_kwargs.overlong_buffer_cfg.enable=True",
           "+reward_model.reward_kwargs.overlong_buffer_cfg.len=512",
           "+reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0",
           "+reward_model.reward_kwargs.overlong_buffer_cfg.log=False",
           "+reward_model.reward_kwargs.max_resp_len=2048"]
    errors = config_check.check(_compose(old))
    joined = "\n".join(errors)
    assert "reward.reward_manager.name" in joined and "filter_groups.enable" in joined, joined

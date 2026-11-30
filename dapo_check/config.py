"""The algorithm settings this project runs: one dict per profile. The launcher's effective-config check
(L4a) and the tests read these, so the tests check the configuration that is actually launched.

  dapo         DAPO (arXiv 2503.14476v2 §3-4) plus decisions D1-D7 of docs/evidence/verification-design.md.
               The only profile for real training.
  miles_ci     parity with miles' CI learning test (tests/e2e/short/test_qwen3_0.6B_fsdp_colocated_2xGPU.py):
               same algorithm switches as that test (clip 0.2/0.28, dynamic sampling, no KL/entropy, no
               overlong shaping, miles' per-sample loss mean, Adam beta2 0.98, miles' boxed "math" grader).
               Only for the L5 learning gate against miles' threshold.
  miles_ci_tokenmean  miles_ci with DAPO's token-mean loss (what `dapo` ships), same gate.
"""

DAPO = {
    "adv_estimator": "grpo",
    "norm_adv_by_std_in_grpo": True,     # Eq. 9; D1: sample std + 1e-6
    "eps_low": 0.2,                      # Eq. 10
    "eps_high": 0.28,                    # Eq. 10
    "clip_c": 10.0,                      # D3: dual-clip from the verl recipe, not in the paper
    "loss_agg_mode": "token-mean",       # Eq. 12; D2: normaliser = mini-batch total over all DP ranks
    "use_kl_loss": False,                # §2.3
    "use_kl_in_reward": False,           # §2.3
    "entropy_coeff": 0.0,
    "reward_manager": "dapo",            # correctness +/-1 (Eq. 7) + soft overlong punishment (Eq. 13)
    "reward_variant": "strict",          # D4: the DAPO authors' verifier ("Answer:" line); see dapo_check/reward.py
    "overlong_enable": True,
    "overlong_penalty_factor": 1.0,      # Eq. 13 has no factor (= 1)
    "filter_groups": True,               # Eq. 11
    "filter_metric": "acc",              # D6: accuracy, not the shaped reward
    "lr": 1e-6,                          # §4.1
    "adam_betas": None,                  # verl default (0.9, 0.999); the paper does not specify
}

_MILES_CI = {**DAPO, "overlong_enable": False, "reward_variant": "miles_math",
             "loss_agg_mode": "seq-mean-token-mean", "adam_betas": (0.9, 0.98)}

PROFILES = {
    "dapo": DAPO,
    "miles_ci": _MILES_CI,
    "miles_ci_tokenmean": {**_MILES_CI, "loss_agg_mode": "token-mean"},
}


def profile(name="dapo", reward_variant=None):
    """The settings of a profile; reward_variant may select the lenient arm of the dapo profile."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; expected one of {sorted(PROFILES)}")
    c = dict(PROFILES[name])
    if reward_variant:
        if name == "dapo" and reward_variant not in ("strict", "lenient"):
            raise ValueError("the dapo profile allows reward_variant strict (baseline) or lenient (separate arm)")
        c["reward_variant"] = reward_variant
    return c

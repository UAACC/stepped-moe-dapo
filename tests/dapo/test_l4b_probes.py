"""L4b probes on CPU: installing them imports nothing (regression: probes installed at worker start-up initialised CUDA too early), and once the target
modules are imported the production functions are wrapped and the records agree with the oracle."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SCRIPT = textwrap.dedent("""
    import sys, json
    from dapo_check import probes
    probes.install()
    leaked = sorted(m for m in ("torch", "verl") if m in sys.modules)
    import torch
    from verl.trainer.ppo import core_algos
    import verl.trainer.ppo.v1.utils as v1u
    from verl.trainer.ppo import trainer_utils
    from verl.experimental.reward_loop.reward_manager import dapo as rmd
    wrapped = {
        "loss": getattr(core_algos.POLICY_LOSS_REGISTRY["vanilla"], "_dapo_probe", False),
        "advantage_v1": getattr(v1u.compute_advantage, "_dapo_probe", False),
        "advantage_trainer_utils": getattr(trainer_utils.compute_advantage, "_dapo_probe", False),
        "reward": getattr(rmd.DAPORewardManager.run_single, "_dapo_probe", False),
    }
    sys.path.insert(0, "__REPO__")
    from dapo_check import sut
    g = torch.Generator().manual_seed(0)
    lp = torch.randn(3, 5, dtype=torch.float32, generator=g) * 0.3 - 2
    old = lp + 0.4 * torch.randn(3, 5, generator=g)
    adv = torch.randn(3, 1, generator=g).expand(3, 5).contiguous()
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.float32)
    # sut.policy_loss goes through compute_policy_loss_vanilla directly; call the registry entry instead
    fn = core_algos.get_policy_loss_fn("vanilla")
    cfg = sut._ActorCfg(sut.cfg(), {"dp_size": 2, "batch_num_tokens": 20, "global_batch_size": 6, "loss_scale_factor": None})
    fn(old_log_prob=old, log_prob=lp, advantages=adv, response_mask=mask.bool(), loss_agg_mode="token-mean", config=cfg)
    print(json.dumps({"leaked": leaked, "wrapped": wrapped}))
""")


def test_l4b_install_is_lazy_and_probes_agree(tmp_path):
    env = dict(os.environ, DAPO_PROBE_DIR=str(tmp_path), PYTHONPATH=f"{REPO}:{os.environ.get('PYTHONPATH', '')}")
    out = subprocess.run([sys.executable, "-c", SCRIPT.replace("__REPO__", str(REPO))], env=env, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["leaked"] == [], f"install() imported {res['leaked']} (CUDA could be initialised too early)"
    assert all(res["wrapped"].values()), res["wrapped"]
    recs = [json.loads(line) for p in tmp_path.glob("loss_*.jsonl") for line in p.read_text().splitlines()]
    assert len(recs) == 1 and "probe_error" not in recs[0], recs
    assert recs[0]["local_tokens"] == 9 and recs[0]["batch_num_tokens"] == 20 and recs[0]["dp_size"] == 2
    assert recs[0]["rel_err"] <= 1e-5, recs[0]
    installs = [json.loads(line) for p in tmp_path.glob("install_*.jsonl") for line in p.read_text().splitlines()]
    assert not [r for r in installs if "error" in r], installs


def test_l4b_expected_loss_matches_verl_in_both_aggregation_modes():
    """The probe's expectation must model every aggregation mode it is used with (the miles-parity run used
    seq-mean-token-mean, which the first probe version did not model)."""
    import random

    import torch

    from dapo_check import oracle, sut
    from dapo_check.config import DAPO
    from dapo_check.probes import expected_loss

    rng = random.Random(7)
    for mode in ("token-mean", "seq-mean-token-mean"):
        for _ in range(50):
            b, t = rng.randint(1, 6), rng.randint(1, 20)
            lens = [rng.randint(1, t) for _ in range(b)]
            old = torch.tensor([[rng.uniform(-5, -0.1) for _ in range(t)] for _ in range(b)], dtype=torch.float64)
            lp = old + torch.tensor([[rng.uniform(-0.6, 0.6) for _ in range(t)] for _ in range(b)], dtype=torch.float64)
            adv = torch.tensor([[a] * t for a in [rng.gauss(0, 1) for _ in range(b)]], dtype=torch.float64)
            mask = torch.tensor([[1.0] * n + [0.0] * (t - n) for n in lens], dtype=torch.float64)
            gbi = {"dp_size": 2, "batch_num_tokens": int(mask.sum()) + 7, "global_batch_size": b + 3,
                   "loss_scale_factor": None}
            loss, _ = sut.policy_loss(lp, old, adv, mask, dp_size=2, batch_num_tokens=gbi["batch_num_tokens"],
                                      global_batch_size=gbi["global_batch_size"], loss_agg_mode=mode)
            rows = [[oracle.token_objective(a, o, v, DAPO["eps_low"], DAPO["eps_high"], DAPO["clip_c"])[0]
                     for a, o, v in zip(lp[i, :n].tolist(), old[i, :n].tolist(), adv[i, :n].tolist())]
                    for i, n in enumerate(lens)]
            want, scale = expected_loss(rows, mode, gbi)
            assert abs(float(loss) - want) <= 1e-9 * max(scale, 1e-12), (mode, float(loss), want)

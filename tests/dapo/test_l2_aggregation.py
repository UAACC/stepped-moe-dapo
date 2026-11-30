"""L2: the gradient verl's data path produces equals the gradient of Eq. 8 over the whole mini-batch.

A tiny shared-parameter policy (logp = log_softmax(W x)[y], float64) is trained on a random mini-batch.
verl's path: split the mini-batch over DP ranks and each rank into micro-batches; per micro-batch
call compute_policy_loss_vanilla with the global batch info that ppo_loss passes
(dp_size, batch_num_tokens = mini-batch total over all ranks), backward and accumulate; FSDP then
averages the gradient over ranks. Oracle: d(-J)/dW with J from oracle.dapo_objective on the whole
mini-batch. L2b repeats this with real torch.distributed (gloo) ranks.
"""
import os
import random
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dapo_check import oracle, sut
from dapo_check.config import DAPO

F64 = torch.float64
V, D = 11, 6


def make_problem(seed, n_samples=None):
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    n = n_samples or rng.randint(4, 24)
    w0 = torch.randn(V, D, dtype=F64, generator=g)
    w_old = w0 + 0.3 * torch.randn(V, D, dtype=F64, generator=g)  # ratios away from 1: clipping active
    samples = []
    for i in range(n):
        L = rng.randint(1, 30)
        samples.append({"x": torch.randn(L, D, dtype=F64, generator=g),
                        "y": torch.randint(0, V, (L,), generator=g),
                        "adv": 0.0 if rng.random() < 0.1 else rng.gauss(0, 1.5),
                        "group": i // 4})
    for s in samples:
        s["old"] = torch.log_softmax(s["x"] @ w_old.T, -1).gather(1, s["y"][:, None])[:, 0]
    return w0, samples


def logp_of(w, s):
    return torch.log_softmax(s["x"] @ w.T, -1).gather(1, s["y"][:, None])[:, 0]


def oracle_grad(w0, samples, normalizer="minibatch", objective=oracle.dapo_objective):
    w = w0.clone().requires_grad_(True)
    lps = [logp_of(w, s) for s in samples]
    osamples = [{"logp": lp.tolist(), "old_logp": s["old"].tolist(), "adv": s["adv"], "group": s["group"]}
                for lp, s in zip(lps, samples)]
    kw = {"normalizer": normalizer} if objective is oracle.dapo_objective else {}
    _, grads = objective(osamples, DAPO["eps_low"], DAPO["eps_high"], DAPO["clip_c"], **kw)
    gflat = torch.tensor([v for gi in grads for v in gi], dtype=F64)
    (gw,) = torch.autograd.grad(torch.cat(lps), w, grad_outputs=-gflat)  # loss = -J
    return gw


def micro_loss(w, micro, dp_size, n_tokens, n_samples, loss_agg_mode=None):
    t = max(len(s["y"]) for s in micro)
    lp = torch.full((len(micro), t), -3.0, dtype=F64)
    old = torch.full((len(micro), t), -3.0, dtype=F64)
    adv = torch.zeros(len(micro), t, dtype=F64)
    mask = torch.zeros(len(micro), t, dtype=F64)
    rows = []
    for i, s in enumerate(micro):
        n = len(s["y"])
        row = torch.cat([logp_of(w, s), torch.full((t - n,), -3.0, dtype=F64)])  # padding: finite junk
        rows.append(row)
        old[i, :n] = s["old"]
        adv[i, :] = s["adv"]
        mask[i, :n] = 1
    lp = torch.stack(rows)
    loss, _ = sut.policy_loss(lp, old, adv, mask, dp_size=dp_size, batch_num_tokens=n_tokens,
                              global_batch_size=n_samples, loss_agg_mode=loss_agg_mode)
    return loss


def split(rng, samples, dp):
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    ranks = [idx[r::dp] for r in range(dp)]
    out = []
    for r in ranks:
        k = rng.randint(1, min(8, len(r)))
        cuts = sorted(rng.sample(range(1, len(r)), k - 1)) if k > 1 else []
        bounds = [0] + cuts + [len(r)]
        out.append([[samples[i] for i in r[a:b]] for a, b in zip(bounds, bounds[1:])])
    return out


def verl_grad(w0, samples, layout, loss_agg_mode=None):
    dp = len(layout)
    n_tokens = sum(len(s["y"]) for s in samples)
    grads = []
    for micro_batches in layout:
        w = w0.clone().requires_grad_(True)
        for micro in micro_batches:
            micro_loss(w, micro, dp, n_tokens, len(samples), loss_agg_mode).backward()
        grads.append(w.grad)
    return torch.stack(grads).mean(0)  # FSDP / DDP gradient averaging over DP ranks


def test_l2_any_split_equals_eq8(report):
    rng = random.Random(5)
    worst, cases = 0.0, 0
    for seed in range(300):
        w0, samples = make_problem(seed)
        ref = oracle_grad(w0, samples)
        for dp in (1, 2, 4):
            if dp > len(samples):
                continue
            g = verl_grad(w0, samples, split(rng, samples, dp))
            err = float((g - ref).abs().max()) / max(1.0, float(ref.abs().max()))
            worst = max(worst, err)
            cases += 1
    report["l2_simulated"] = {"cases": cases, "max_rel_err": worst}
    assert worst <= 1e-12


def test_l2_negative_control_seq_mean():
    """GRPO's sample-level aggregation must be distinguishable: it equals grpo_objective, not Eq. 8."""
    rng = random.Random(6)
    w0, samples = make_problem(123, n_samples=12)
    layout = split(rng, samples, 2)
    g = verl_grad(w0, samples, layout, loss_agg_mode="seq-mean-token-mean")
    assert float((g - oracle_grad(w0, samples, objective=oracle.grpo_objective)).abs().max()) <= 1e-12
    assert float((g - oracle_grad(w0, samples)).abs().max()) > 1e-6


def test_l2_d2_vs_literal_eq8_size(report):
    """Not pass/fail: how far D2 (mini-batch normaliser) is from the literal per-group normaliser."""
    rels = []
    for seed in range(50):
        w0, samples = make_problem(1000 + seed, n_samples=16)
        a, b = oracle_grad(w0, samples), oracle_grad(w0, samples, normalizer="per_group")
        rels.append(float((a - b).norm() / a.norm()))
    report["d2_minibatch_vs_per_group_rel_grad_diff"] = {"mean": sum(rels) / len(rels), "max": max(rels)}


# ------------------------------------------------------------------ L2b: real gloo ranks
def _worker(rank, world, init_file, seed, out_dir):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    torch.set_default_dtype(torch.float32)
    w0, samples = make_problem(seed, n_samples=4 * world + 3)
    rng = random.Random(seed + rank)
    mine = samples[rank::world]  # this rank's share of the mini-batch
    local = torch.tensor([float(sum(len(s["y"]) for s in mine))], dtype=F64)
    dist.all_reduce(local)  # batch_num_tokens, as VeOmni's forward_backward_batch computes it
    k = rng.randint(1, min(4, len(mine)))
    bounds = [0] + sorted(rng.sample(range(1, len(mine)), k - 1)) + [len(mine)] if k > 1 else [0, len(mine)]
    w = w0.clone().requires_grad_(True)
    for a, b in zip(bounds, bounds[1:]):
        micro_loss(w, mine[a:b], world, int(local.item()), len(samples)).backward()
    dist.all_reduce(w.grad)
    w.grad /= world
    if rank == 0:
        err = float((w.grad - oracle_grad(w0, samples)).abs().max())
        with open(os.path.join(out_dir, f"l2b_{world}_{seed}.txt"), "w") as f:
            f.write(repr(err))
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_l2b_real_gloo_ranks(world, report):
    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(5):
            init_file = os.path.join(tmp, f"init_{world}_{seed}")
            mp.spawn(_worker, args=(world, init_file, seed, tmp), nprocs=world, join=True)
            worst = max(worst, float(open(os.path.join(tmp, f"l2b_{world}_{seed}.txt")).read()))
    report[f"l2b_gloo_world{world}_max_abs_err"] = worst
    assert worst <= 1e-12

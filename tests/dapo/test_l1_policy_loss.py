"""L1, C6-C8: the clipped surrogate (Clip-Higher, dual-clip) and its gradient, production code vs oracle.

Oracle parameters always come from dapo_check.config.DAPO (the specification); the system under test
uses sut.cfg(), which a mutant may change.
"""
import math
import random

import pytest
import torch

from dapo_check import oracle, sut
from dapo_check.config import DAPO

EPS_LOW, EPS_HIGH, CLIP_C = DAPO["eps_low"], DAPO["eps_high"], DAPO["clip_c"]
F64 = torch.float64


def _one_token(adv, ratio):
    """verl loss and d loss / d logp for a single token (batch of one, token-mean over one token)."""
    lp = torch.tensor([[math.log(ratio)]], dtype=F64, requires_grad=True)
    old = torch.zeros(1, 1, dtype=F64)
    a = torch.tensor([[adv]], dtype=F64)
    loss, metrics = sut.policy_loss(lp, old, a, torch.ones(1, 1), dp_size=1, batch_num_tokens=1, global_batch_size=1)
    loss.backward()
    return float(loss), float(lp.grad), metrics


# (A, r, term, d term / d logp): hand values for eps_low 0.2, eps_high 0.28, clip_c 10
REGIONS = [
    (+1.0, 0.50, 0.50, 0.50),    # A>0, below the range: unclipped side is the min
    (+1.0, 1.10, 1.10, 1.10),    # A>0, inside
    (+1.0, 1.25, 1.25, 1.25),    # A>0, inside only because eps_high = 0.28 (> 0.2): Clip-Higher
    (+1.0, 1.50, 1.28, 0.00),    # A>0, above 1 + eps_high: clipped, no gradient
    (-1.0, 0.50, -0.80, 0.00),   # A<0, below 1 - eps_low: clipped, no gradient
    (-1.0, 0.78, -0.80, 0.00),   # A<0, just below 0.8: clipped (eps_low is 0.2, not 0.28)
    (-1.0, 0.90, -0.90, -0.90),  # A<0, inside
    (-1.0, 1.50, -1.50, -1.50),  # A<0, above the range: unclipped (pessimistic) side
    (-1.0, 15.0, -10.0, 0.00),   # A<0, r > clip_c: dual-clip floor c*A
    (0.0, 1.30, 0.00, 0.00),     # A = 0
]


@pytest.mark.parametrize("adv,ratio,term,grad", REGIONS, ids=[f"A{a:+.0f}_r{r}" for a, r, _, _ in REGIONS])
def test_c7_clip_regions_known_answer(adv, ratio, term, grad):
    o_term, o_grad = oracle.token_objective(math.log(ratio), 0.0, adv, EPS_LOW, EPS_HIGH, CLIP_C)
    assert abs(o_term - term) <= 1e-12 and abs(o_grad - grad) <= 1e-12  # oracle vs hand value
    loss, g, _ = _one_token(adv, ratio)
    assert abs(loss - (-term)) <= 1e-12, f"loss {loss} vs -term {-term}"
    assert abs(g - (-grad)) <= 1e-12, f"dloss/dlogp {g} vs {-grad}"


def _random_batch(rng, b, t):
    lens = [rng.randint(1, t) for _ in range(b)]
    lp = torch.zeros(b, t, dtype=F64)
    old = torch.zeros(b, t, dtype=F64)
    mask = torch.zeros(b, t, dtype=F64)
    adv = torch.zeros(b, t, dtype=F64)
    for i, n in enumerate(lens):
        a = 0.0 if rng.random() < 0.1 else rng.gauss(0, 1.5)
        for j in range(t):
            o = rng.uniform(-6, -0.01)
            old[i, j] = o
            lp[i, j] = o + rng.uniform(-0.7, 0.7)  # ratio in [0.5, 2]
            adv[i, j] = a
        mask[i, :n] = 1
    return lp, old, adv, mask, lens


def _oracle_on(lp, old, adv, lens):
    samples = [{"logp": lp[i, :n].tolist(), "old_logp": old[i, :n].tolist(), "adv": float(adv[i, 0])}
               for i, n in enumerate(lens)]
    return oracle.dapo_objective(samples, EPS_LOW, EPS_HIGH, CLIP_C), samples


def test_c6_c8_random_batches_match_eq8(report):
    rng = random.Random(2)
    worst_loss = worst_grad = worst_frac = 0.0
    n_tokens = 0
    for _ in range(400):
        lp, old, adv, mask, lens = _random_batch(rng, rng.randint(1, 12), rng.randint(1, 40))
        (j, grads), samples = _oracle_on(lp, old, adv, lens)
        lp.requires_grad_(True)
        loss, metrics = sut.policy_loss(lp, old, adv, mask, dp_size=1, batch_num_tokens=int(mask.sum()),
                                        global_batch_size=len(lens))
        loss.backward()
        worst_loss = max(worst_loss, abs(float(loss) + j))
        for i, n in enumerate(lens):
            for t in range(n):
                worst_grad = max(worst_grad, abs(float(lp.grad[i, t]) + grads[i][t]))
            assert torch.all(lp.grad[i, n:] == 0)  # padding gets no gradient
        clipped = [oracle.clipped(a, b, s["adv"], EPS_LOW, EPS_HIGH)
                   for s in samples for a, b in zip(s["logp"], s["old_logp"])]
        worst_frac = max(worst_frac, abs(metrics["actor/pg_clipfrac"] - sum(clipped) / len(clipped)))
        n_tokens += len(clipped)
    report["c6_c8"] = {"tokens": n_tokens, "max_abs_loss_err": worst_loss, "max_abs_grad_err": worst_grad,
                       "max_clipfrac_err": worst_frac}
    assert worst_loss <= 1e-12 and worst_grad <= 1e-12
    # pg_clipfrac is a logged metric, computed by verl as torch.gt(...).float() (float32 by construction);
    # the first run measured 2.4e-8 against 1e-12 -> tolerance is float32 (post hoc, metric only)
    assert worst_frac <= 1e-6


def test_c7_against_miles(miles_loss, report):
    """Second independent implementation: miles' compute_policy_loss (computes the ratio in float32)."""
    rng = random.Random(3)
    worst = 0.0
    for _ in range(200):
        lp, old, adv, mask, lens = _random_batch(rng, rng.randint(1, 8), rng.randint(1, 30))
        loss, _ = sut.policy_loss(lp, old, adv, mask, dp_size=1, batch_num_tokens=int(mask.sum()),
                                  global_batch_size=len(lens))
        m = mask.bool()
        per_tok, _ = miles_loss(old[m] - lp[m], adv[m], EPS_LOW, EPS_HIGH, CLIP_C)
        ref = per_tok.double().sum() / m.sum()
        worst = max(worst, abs(float(loss) - float(ref)) / max(1.0, abs(float(ref))))
    report["c7_miles_max_rel_err"] = worst
    assert worst <= 1e-6


def test_c6_on_policy_gradient_is_the_policy_gradient(report):
    """TRL-style exact expectation: at r = 1, E_{v~pi}[grad loss_v] = -grad E_pi[A]; zero for constant A."""
    g = torch.Generator().manual_seed(4)
    theta = torch.randn(7, dtype=F64, generator=g, requires_grad=True)
    worst = 0.0
    for adv_vec in (torch.full((7,), 0.7, dtype=F64), torch.randn(7, dtype=F64, generator=g)):
        probs = torch.softmax(theta, -1).detach()
        expected = torch.zeros(7, dtype=F64)
        for v in range(7):
            logp = torch.log_softmax(theta, -1)[v].view(1, 1)
            loss, _ = sut.policy_loss(logp, logp.detach(), adv_vec[v].view(1, 1), torch.ones(1, 1),
                                      dp_size=1, batch_num_tokens=1, global_batch_size=1)
            (gv,) = torch.autograd.grad(loss, theta)
            expected += probs[v] * gv
        (pg,) = torch.autograd.grad(-(torch.softmax(theta, -1) * adv_vec).sum(), theta)
        worst = max(worst, float((expected - pg).abs().max()))
        if torch.all(adv_vec == adv_vec[0]):
            assert float(expected.abs().max()) <= 1e-12
    report["c6_policy_gradient_max_err"] = worst
    assert worst <= 1e-12

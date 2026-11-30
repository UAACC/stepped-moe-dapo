"""DAPO reference implementation (the oracle for experiment 05).

Written only from the paper, DAPO arXiv 2503.14476v2 (equation numbers below), plus the decisions
D1-D7 of docs/evidence/verification-design.md where the paper is silent. Deliberately naive:
plain Python floats (IEEE float64), explicit loops, no torch, no verl / miles imports, so that it
shares no code with the implementations it checks.

Objective (Eq. 8), maximised:
  J = 1/sum_i |o_i| * sum_i sum_t min( r_it * A_i , clip(r_it, 1-eps_low, 1+eps_high) * A_i )
  r_it = pi_theta(o_it | q, o_i<t) / pi_old(o_it | q, o_i<t)
  A_i  = (R_i - mean(R)) / std(R)      within the group of G responses of one prompt   (Eq. 9)
  s.t. 0 < #{correct in group} < G                                                       (Eq. 11)
  R_i  = correctness reward (+1 / -1, Eq. 7) + soft overlong punishment (Eq. 13)
The loss a trainer minimises is -J.
"""
import math

# ------------------------------------------------------------------ rewards
def correctness_reward(is_equivalent):
    """C1, Eq. 7: +1 if the predicted answer is equivalent to the ground truth, else -1."""
    return 1.0 if is_equivalent else -1.0


def overlong_penalty(length, l_max, l_cache, factor=1.0):
    """C2, Eq. 13 (soft overlong punishment), added to the correctness reward.

    0 for |y| <= L_max - L_cache; ((L_max - L_cache) - |y|) / L_cache on (L_max - L_cache, L_max];
    -1 beyond L_max. `factor` scales the whole term (verl's penalty_factor; the paper uses 1).
    """
    if l_cache <= 0 or l_cache > l_max:
        raise ValueError("need 0 < L_cache <= L_max")
    if factor < 0:
        raise ValueError("the overlong factor must be >= 0")
    expected = l_max - l_cache
    if length <= expected:
        return 0.0
    if length <= l_max:
        return factor * (expected - length) / l_cache
    return -factor


def total_reward(is_equivalent, length, l_max, l_cache, factor=1.0, overlong=True):
    """R_i: correctness reward plus (if enabled) the overlong punishment."""
    r = correctness_reward(is_equivalent)
    if overlong:
        r += overlong_penalty(length, l_max, l_cache, factor)
    return r


# ------------------------------------------------------------------ dynamic sampling
def keep_group(correct_flags):
    """C4, Eq. 11: keep a prompt's group iff 0 < number of correct responses < G.

    D6: decided on correctness (is_equivalent), never on the shaped reward."""
    n = sum(1 for c in correct_flags if c)
    return 0 < n < len(correct_flags)


# ------------------------------------------------------------------ advantages
def group_advantages(rewards, eps=1e-6, std="sample", divide_by_std=True):
    """C5, Eq. 9: A_i = (R_i - mean) / std over one group (G >= 2).

    D1: the paper does not say which std or epsilon; default = sample (unbiased, divisor G-1) std
    and A_i = (R_i - mean) / (std + eps). std="population" uses divisor G. divide_by_std=False
    gives the Dr. GRPO advantage (R_i - mean).
    """
    g = len(rewards)
    if g < 2:
        raise ValueError("a group needs G >= 2 responses")
    mean = math.fsum(rewards) / g
    ss = math.fsum((r - mean) ** 2 for r in rewards)
    if std == "sample":
        sd = math.sqrt(ss / (g - 1))
    elif std == "population":
        sd = math.sqrt(ss / g)
    else:
        raise ValueError(std)
    if not divide_by_std:
        return [r - mean for r in rewards]
    return [(r - mean) / (sd + eps) for r in rewards]


# ------------------------------------------------------------------ policy objective
def token_objective(logp, old_logp, adv, eps_low, eps_high, clip_c=None):
    """One token's term of Eq. 8: min(r*A, clip(r, 1-eps_low, 1+eps_high)*A).

    clip_c (D3, dual-clip, not in the paper): for A < 0 the term is floored at clip_c * A.
    Returns (term, d term / d logp). The derivative is exact away from the kinks
    (r = 1 - eps_low, r = 1 + eps_high, clip_c * A = term), where it is one-sided.
    """
    if not (0 <= eps_low < 1 and eps_high >= 0):
        raise ValueError("need 0 <= eps_low < 1 and eps_high >= 0")
    if clip_c is not None and clip_c <= 1.0 + eps_high:
        raise ValueError("dual-clip needs clip_c > 1 + eps_high")
    r = math.exp(logp - old_logp)
    unclipped = r * adv
    r_clipped = min(max(r, 1.0 - eps_low), 1.0 + eps_high)
    clipped = r_clipped * adv
    if unclipped <= clipped:  # includes r inside the clip range, where the two are equal
        term, grad = unclipped, r * adv          # d(r*A)/dlogp = r*A
    else:
        term = clipped                           # the clipped branch is the min
        inside = (1.0 - eps_low) < r < (1.0 + eps_high)
        grad = r * adv if inside else 0.0        # clip() is flat outside its range
    if clip_c is not None and adv < 0 and clip_c * adv > term:
        term, grad = clip_c * adv, 0.0
    return term, grad


def clipped(logp, old_logp, adv, eps_low, eps_high):
    """True when the clip changes this token's term (the definition behind 'clip fraction')."""
    r = math.exp(logp - old_logp)
    r_clipped = min(max(r, 1.0 - eps_low), 1.0 + eps_high)
    return r_clipped * adv < r * adv


def dapo_objective(samples, eps_low=0.2, eps_high=0.28, clip_c=None, normalizer="minibatch",
                   overlong_filter=False):
    """C6-C8, Eq. 8 over one mini-batch.

    samples: list of dicts with "logp", "old_logp" (lists, one entry per loss token of o_i), "adv"
    (A_i), and optionally "group" (prompt id) and "truncated" (bool).
    normalizer:
      "minibatch" (D2, what verl / the DAPO release / miles per-token loss do): every token weighs
          1 / (total loss tokens of the mini-batch). A deliberate reading of Eq. 8, see the design note.
      "per_group" (Eq. 8 literally): each group is averaged over its own tokens, then groups are
          averaged; a token weighs 1 / (#groups * tokens of its group).
    overlong_filter (C3, D5): truncated samples contribute no loss tokens (numerator and
      normaliser); their rewards still entered the group advantage and Eq. 11 upstream.
    Returns (J, grads) with grads[i][t] = dJ / d logp[i][t]; the loss is -J.
    """
    def active(s):
        return not (overlong_filter and s.get("truncated", False))

    if normalizer == "minibatch":
        n_tokens = sum(len(s["logp"]) for s in samples if active(s))
        if n_tokens == 0:
            raise ValueError("no loss tokens")
        weight = {id(s): 1.0 / n_tokens for s in samples}
    elif normalizer == "per_group":
        tokens = {}
        for s in samples:
            if active(s):
                tokens[s["group"]] = tokens.get(s["group"], 0) + len(s["logp"])
        groups = [g for g, n in tokens.items() if n > 0]
        if not groups:
            raise ValueError("no loss tokens")
        weight = {id(s): 1.0 / (len(groups) * tokens[s["group"]]) for s in samples if active(s)}
    else:
        raise ValueError(normalizer)
    terms, grads = [], []
    for s in samples:
        g_i = []
        for lp, olp in zip(s["logp"], s["old_logp"], strict=True):
            if not active(s):
                g_i.append(0.0)
                continue
            term, grad = token_objective(lp, olp, s["adv"], eps_low, eps_high, clip_c)
            terms.append(term * weight[id(s)])
            g_i.append(grad * weight[id(s)])
        grads.append(g_i)
    return math.fsum(terms), grads


def grpo_objective(samples, eps_low=0.2, eps_high=0.28, clip_c=None):
    """Negative control: GRPO's sample-level aggregation (DAPO Eq. 5 with beta = 0), i.e. the mean
    over responses of each response's token mean. Differs from Eq. 8 unless all |o_i| are equal."""
    per_sample, grads = [], []
    for s in samples:
        n_i = len(s["logp"])
        t_i, g_i = [], []
        for lp, olp in zip(s["logp"], s["old_logp"], strict=True):
            term, grad = token_objective(lp, olp, s["adv"], eps_low, eps_high, clip_c)
            t_i.append(term)
            g_i.append(grad / n_i / len(samples))
        per_sample.append(math.fsum(t_i) / n_i)
        grads.append(g_i)
    return math.fsum(per_sample) / len(samples), grads


# ------------------------------------------------------------------ one full step
def dapo_step(groups, l_max, l_cache, factor=1.0, overlong=True, dynamic_sampling=True, eps=1e-6):
    """Rewards -> dynamic sampling -> advantages for a list of prompt groups.

    groups: list of lists of responses, each {"correct": bool, "length": int}. Returns the kept
    groups as lists of {"reward": R_i, "adv": A_i} (dropped groups are omitted when
    dynamic_sampling is True).
    """
    out = []
    for grp in groups:
        if dynamic_sampling and not keep_group([o["correct"] for o in grp]):
            continue
        rewards = [total_reward(o["correct"], o["length"], l_max, l_cache, factor, overlong) for o in grp]
        advs = group_advantages(rewards, eps=eps)
        out.append([{"reward": r, "adv": a} for r, a in zip(rewards, advs, strict=True)])
    return out

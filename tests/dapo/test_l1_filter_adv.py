"""L1, C4-C5: dynamic-sampling group rule and GRPO group advantages, production code vs oracle."""
import random

import pytest

from dapo_check import oracle, sut

L_MAX, L_CACHE = 64, 16


def _random_group(rng, g):
    p = rng.random()
    return [{"correct": rng.random() < p, "length": rng.randint(1, L_MAX)} for _ in range(g)]


# ------------------------------------------------------------------ C4
def test_c4_rule_is_pinned():
    """The transcribed rule must still be verl's (replay_buffer.py, _dapo_filtered_keys)."""
    assert sut.filter_rule_pinned()


def test_c4_all_wrong_with_overlong_spread_is_dropped():
    """Eq. 11 is on correctness: an all-wrong group whose shaped rewards differ (overlong) must be dropped."""
    grp = [{"correct": False, "length": n} for n in (10, 50, 60, 64)]
    rewards = [oracle.total_reward(o["correct"], o["length"], L_MAX, L_CACHE) for o in grp]
    assert len(set(rewards)) > 1  # the shaped rewards do differ
    assert not oracle.keep_group([o["correct"] for o in grp])
    assert sut.keep_group([o["correct"] for o in grp], rewards) is False


def test_c4_random_groups_match_eq11(report):
    rng = random.Random(0)
    n = kept = 0
    for _ in range(20000):
        grp = _random_group(rng, rng.choice([2, 3, 4, 8, 16]))
        accs = [o["correct"] for o in grp]
        rewards = [oracle.total_reward(o["correct"], o["length"], L_MAX, L_CACHE) for o in grp]
        want = oracle.keep_group(accs)
        assert sut.keep_group(accs, rewards) == want, (accs, rewards)
        n += 1
        kept += want
    report["c4_random"] = {"groups": n, "kept": kept}


# ------------------------------------------------------------------ C5
def _check_groups(groups, tol):
    rewards, uids, lengths, want = [], [], [], []
    for gi, rs in enumerate(groups):
        rewards += rs
        uids += [f"q{gi}"] * len(rs)
        lengths += [1 + (7 * k) % 13 for k in range(len(rs))]
        want += oracle.group_advantages(rs)
    got = sut.advantages(rewards, uids, lengths)
    err = max(abs(a - b) for a, b in zip(got, want, strict=True))
    assert err <= tol, f"max |verl - Eq. 9| = {err}"
    return err


def test_c5_known_answer():
    """[1,-1,-1,-1]: mean -0.5, sample std 1 -> (1.5, -0.5, -0.5, -0.5) / (1 + 1e-6)."""
    got = sut.advantages([1.0, -1.0, -1.0, -1.0], ["a"] * 4, [3, 5, 2, 4])
    want = [x / (1 + 1e-6) for x in (1.5, -0.5, -0.5, -0.5)]
    assert max(abs(a - b) for a, b in zip(got, want)) <= 1e-12


def test_c5_random_groups_match_eq9(report):
    rng = random.Random(1)
    worst = 0.0
    for _ in range(300):
        groups = []
        for _ in range(rng.randint(1, 8)):
            grp = _random_group(rng, rng.choice([2, 4, 8, 16]))
            if rng.random() < 0.5:
                groups.append([oracle.total_reward(o["correct"], o["length"], L_MAX, L_CACHE) for o in grp])
            else:
                groups.append([rng.uniform(-3, 3) for _ in grp])
        worst = max(worst, _check_groups(groups, 1e-12))
    report["c5_max_abs_err"] = worst


def test_c5_uniform_group_is_zero(report):
    """OpenRLHF's regression: equal rewards must not be amplified by 1/(std + eps)."""
    worst = 0.0
    for v in (0.3, -1.0, 1.0, 0.1 + 0.2, -1.0625):
        for g in (2, 8, 16, 64):
            got = sut.advantages([v] * g, ["u"] * g, [4] * g)
            worst = max(worst, max(abs(a) for a in got))
    report["c5_uniform_max_abs_adv"] = worst
    assert worst <= 1e-8

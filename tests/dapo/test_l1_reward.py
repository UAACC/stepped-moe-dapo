"""L1, C1-C2: correctness scorer and overlong punishment, production code vs references.

C1 reference: the official DAPO scorer (BytedTsinghua-SIA/DAPO eval/math_dapo.py), i.e. Eq. 7 with the
authors' own is_equivalent. Allowed disagreements are only the D4 categories (verl's \\boxed{}
fallback and bold "**Answer:**" label), each listed by case.
C2 reference: oracle.overlong_penalty (Eq. 13) through the reward-loop DAPORewardManager.run_single.
"""
import pytest

from dapo_check import oracle, sut

# (case id, solution string, ground truth, D4 category if the two scorers are allowed to differ)
CORPUS = [
    ("plain", "So the total is 42.\nAnswer: 42", "42", None),
    ("plain_wrong", "Answer: 41", "42", None),
    ("dollars_math", "Answer: $42$", "42", None),
    ("boxed_after_label", "Answer: \\boxed{42}", "42", None),
    ("lowercase", "answer: 42", "42", None),
    ("no_space", "Answer:42", "42", None),
    ("final_answer", "Final Answer: 42", "42", None),
    ("last_label_wins", "Answer: 42\nWait, recheck.\nAnswer: 43", "42", None),
    ("label_then_box_wrong", "Answer: 42\n\\boxed{41}", "42", None),
    ("label_newline", "Answer:\n42", "42", None),
    ("thousands_comma", "Answer: 1,000", "1000", None),
    ("decimal_zero", "Answer: 42.0", "42", None),
    ("text_units", "Answer: 42 apples", "42", None),
    ("empty", "", "42", None),
    ("label_beyond_300_chars", "Answer: 42\n" + "x" * 400, "42", None),
    ("label_within_300_chars", "x" * 400 + "\nAnswer: 42", "42", None),
    ("negative", "Answer: -7", "-7", None),
    ("boxed_only_wrong", "The result is \\boxed{41}.", "42", None),
    ("boxed_only", "The result is \\boxed{42}.", "42", "boxed_fallback"),
    ("boxed_only_multiple", "First \\boxed{7}, finally \\boxed{42}", "42", "boxed_fallback"),
    ("bold_label", "**Answer:** 42", "42", "bold_label"),
    ("bold_label_inner", "**Answer: 42**", "42", None),  # both verifiers agree (measured)
]


@pytest.mark.parametrize("case,sol,gt,d4", CORPUS, ids=[c[0] for c in CORPUS])
def test_c1_scorer_matches_official(case, sol, gt, d4, official_dapo, report):
    """D4 decided: the baseline verifier is the official one, so it must agree on EVERY case; the
    lenient arm (verl's math_dapo) is logged alongside and may differ only in the D4 categories."""
    ours = sut.score(sol, gt)
    ref = official_dapo.compute_score(sol, gt)
    assert ours["score"] in (1.0, -1.0) and ref["score"] in (1.0, -1.0)  # Eq. 7 values
    assert bool(ours["acc"]) == (ours["score"] == 1.0)
    report.setdefault("c1_corpus", {})[case] = {"baseline": ours["score"], "official": ref["score"],
                                                 "acc_lenient": ours["acc_lenient"], "d4": d4}
    assert ours["score"] == ref["score"], f"{case}: baseline {ours} vs official {ref}"
    assert ours["acc_strict"] == bool(ref["acc"])
    if d4 is None:
        assert ours["acc_lenient"] == bool(ref["acc"]), f"{case}: lenient differs outside D4"
    else:
        assert ours["acc_lenient"] != bool(ref["acc"]), f"{case}: expected a D4 difference"


def test_c1_refuses_unknown_data_source():
    from dapo_check.reward import compute_score
    with pytest.raises(ValueError):
        compute_score("openai/gsm8k", "Answer: 1", "1")


# ------------------------------------------------------------------ C2
@pytest.mark.parametrize("max_resp,cache", [(64, 16), (2048, 512)])
@pytest.mark.parametrize("correct", [True, False])
def test_c2_overlong_matches_eq13(max_resp, cache, correct, report):
    lengths = sorted({1, max_resp - cache - 1, max_resp - cache, max_resp - cache + 1,
                      max_resp - cache // 2, max_resp - 1, max_resp} | set(range(1, max_resp + 1, max(1, max_resp // 64))))
    worst = 0.0
    for n in lengths:
        got, extra = sut.reward(1.0 if correct else -1.0, correct, n, max_resp, cache)
        want = oracle.total_reward(correct, n, max_resp, cache, factor=1.0)
        worst = max(worst, abs(got - want))
        assert abs(got - want) <= 1e-6, f"len {n}: manager {got} vs Eq. 13 {want}"
        assert bool(extra["acc"]) == correct  # the filter metric is not changed by the penalty
    report.setdefault("c2_max_abs_err", {})[f"{max_resp}/{cache}/{correct}"] = worst


def test_c2_boundaries_exact():
    """Hand values: L_max=64, L_cache=16 -> 0 up to 48, -1/16 at 49, -0.5 at 56, -1 at 64."""
    for n, pen in [(48, 0.0), (49, -1 / 16), (56, -0.5), (64, -1.0)]:
        got, _ = sut.reward(1.0, True, n, 64, 16)
        assert abs(got - (1.0 + pen)) <= 1e-6, (n, got)

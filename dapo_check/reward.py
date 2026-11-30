"""Correctness reward for DAPO (Eq. 7) with an explicit choice of verifier (decision D4).

verl calls this as reward.custom_reward_function (dapo/train.sh sets it); the DAPO reward manager
(verl/experimental/reward_loop/reward_manager/dapo.py) then adds the soft overlong punishment (Eq. 13).

Variants (reward.custom_reward_function.reward_kwargs.variant):
  strict     the DAPO authors' verifier, verbatim (vendor/dapo_official_math_dapo.py,
             BytedTsinghua-SIA/DAPO eval/math_dapo.py): last "Answer:" line in the last 300 characters,
             Minerva normalisation; +1 / -1. The DAPO baseline.
  lenient    verl 8612d02's math_dapo: as strict, plus bold "**Answer:**" labels and a \\boxed{} fallback
             when no "Answer:" line exists; +1 / -1. A separate arm, never mixed into the baseline.
  miles_math miles' "math" grader (vendor/miles_rm_math_utils.py grade_answer_verl: last \\boxed{}
             answer, mathd + sympy equivalence) mapped to +1 / -1. Only for the miles CI parity run.
Every call returns both strict and lenient verdicts (acc_strict, acc_lenient), whatever the variant,
so the two definitions can be compared on the same responses without mixing them.
"""
import importlib.util
import os

_VENDOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
_MODS = {}
VARIANTS = ("strict", "lenient", "miles_math")
DATA_SOURCES = ("math_dapo", "math", "math_dapo_reasoning")


def _vendor(name, filename):
    if name not in _MODS:
        spec = importlib.util.spec_from_file_location(f"dapo_check_vendor_{name}", os.path.join(_VENDOR, filename))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODS[name] = mod
    return _MODS[name]


def strict_score(solution_str, ground_truth):
    return _vendor("official", "dapo_official_math_dapo.py").compute_score(solution_str, ground_truth)


def lenient_score(solution_str, ground_truth):
    from verl.utils.reward_score import math_dapo
    return math_dapo.compute_score(solution_str, ground_truth)


def miles_math_correct(solution_str, ground_truth):
    return bool(_vendor("miles_math", "miles_rm_math_utils.py").grade_answer_verl(solution_str, ground_truth))


def compute_score(data_source, solution_str, ground_truth, extra_info=None, variant="strict", **kwargs):
    if variant not in VARIANTS:
        raise ValueError(f"unknown reward variant {variant!r}; expected one of {VARIANTS}")
    if data_source not in DATA_SOURCES and not str(data_source).startswith("aime"):
        raise ValueError(f"data_source {data_source!r} is not a DAPO math source; refusing to score it")
    strict = strict_score(solution_str, ground_truth)
    lenient = lenient_score(solution_str, ground_truth)
    if variant == "strict":
        acc, pred = bool(strict["acc"]), strict["pred"]
    elif variant == "lenient":
        acc, pred = bool(lenient["acc"]), lenient["pred"]
    else:
        acc, pred = miles_math_correct(solution_str, ground_truth), None
    return {"score": 1.0 if acc else -1.0, "acc": acc, "pred": "" if pred is None else str(pred),
            "acc_strict": bool(strict["acc"]), "acc_lenient": bool(lenient["acc"])}

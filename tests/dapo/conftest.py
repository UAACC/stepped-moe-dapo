"""Shared fixtures for the DAPO checks (experiment 05).

Independent implementations used as cross-references are verbatim copies in vendor/ (see its README):
  official DAPO scorer   vendor/dapo_official_math_dapo.py   (BytedTsinghua-SIA/DAPO 33fe317)
  miles policy loss      vendor/miles_math_utils.py           (radixark/miles 14704e3)
miles' functions are extracted with ast (decorators dropped) so that importing miles is not needed.
"""
import ast
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
VENDOR = REPO / "dapo_check" / "vendor"  # verbatim copies, see dapo_check/vendor/README.md
REPORT_DIR = Path(os.environ.get("DAPO_REPORT_DIR", "/tmp/dapo_report"))


def load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_functions(path, names, extra_globals):
    """Compile only the named top-level functions and constants of a source file (decorators removed)."""
    tree = ast.parse(Path(path).read_text())
    def name_of(n):
        if isinstance(n, ast.FunctionDef):
            return n.name
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            return n.targets[0].id
        return None

    keep = [n for n in tree.body if name_of(n) in names]
    missing = set(names) - {name_of(n) for n in keep}
    if missing:
        raise LookupError(f"{missing} not found in {path}")
    for n in keep:
        if isinstance(n, ast.FunctionDef):
            n.decorator_list = []
    ns = dict(extra_globals)
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return {k: ns[k] for k in names}


@pytest.fixture(scope="session")
def official_dapo():
    path = VENDOR / "dapo_official_math_dapo.py"
    if not path.exists():
        pytest.fail(f"vendored official DAPO scorer missing: {path}")
    return load_file_module("official_math_dapo", path)


@pytest.fixture(scope="session")
def miles_loss():
    path = VENDOR / "miles_math_utils.py"
    if not path.exists():
        pytest.fail(f"vendored miles source missing: {path}")
    fns = load_functions(path, ["_LOG_RATIO_EXP_CLAMP", "_safe_clamp_log_ratio", "_safe_exp_neg_ppo_kl", "compute_policy_loss"],
                         {"torch": torch, "Tensor": torch.Tensor})
    return fns["compute_policy_loss"]


@pytest.fixture(scope="session")
def report():
    """Collects named results; written to $DAPO_REPORT_DIR/<mutant or production>.json at exit."""
    data = {}
    yield data
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tag = os.environ.get("DAPO_MUTANT") or "production"
    (REPORT_DIR / f"{tag}.json").write_text(json.dumps(data, indent=1, default=str))

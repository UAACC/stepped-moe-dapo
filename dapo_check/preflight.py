"""Pre-flight checks for a DAPO run (dapo/train.sh calls this before composing the verl config).

    python -m dapo_check.preflight --model DIR --train FILE [--val FILE] --knobs KEY=VAL ... [--out run_info.json]

Errors abort the run; warnings are printed and recorded. Checks:
  software  verl / vLLM / torch versions; verl commit vs the one experiment 05 verified (warning:
            run dapo/selftest.sh on any other verl); vLLM segment plugin when the model needs it
  model     config.json segment_routing (docs/1-design.md §1.5): mode, segment_length, mixture_weights; R3 replays
            token-wise weights, so REPLAY=R3 with mixture_weights="segment" is an error
  data      parquet columns; data_source (math_dapo -> DAPO scorer, Eq. 7); integer ground truths;
            the "Answer:" instruction in prompts (the DAPO scorer reads an "Answer:" line)
  knobs     N >= 2 (GRPO needs a group); BSZ % MINI == 0; 0 < OVERLONG <= MAX_RESP;
            TOKLEN >= MAX_PROMPT + MAX_RESP; EP divides the world size; TP divides GPUs per node
"""
import argparse
import json
import os
import subprocess
import sys

VERIFIED_VERL = "8612d0292c38dbe7b104a8c783594f5c57119fa7"   # experiment 05
VERIFIED = {"vllm": "0.34.0", "torch": "2.14.0"}
VERIFIED_PATCH_SHA256 = "2b660f34eef0426a2e568c895fbac4ec485ac6e497129d72f948d656238a74fd"  # reference/segment_routing.py


class Report:
    def __init__(self):
        self.errors, self.warnings, self.info = [], [], {}

    def error(self, msg):
        self.errors.append(msg)
        print(f"[preflight] ERROR   {msg}")

    def warn(self, msg):
        self.warnings.append(msg)
        print(f"[preflight] WARNING {msg}")

    def ok(self, msg):
        print(f"[preflight] ok      {msg}")


def _verl_commit():
    import verl
    root = os.path.dirname(os.path.dirname(verl.__file__))
    try:
        return subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or None
    except Exception:
        return None


def check_software(r, needs_plugin):
    import torch
    import verl
    import vllm
    r.info["versions"] = {"verl": getattr(verl, "__version__", "?"), "verl_commit": _verl_commit(),
                          "vllm": vllm.__version__, "torch": torch.__version__}
    c = r.info["versions"]["verl_commit"]
    if c != VERIFIED_VERL:
        r.warn(f"verl commit {c} is not the verified {VERIFIED_VERL[:7]}: run dapo/selftest.sh on this verl "
               "before trusting the run (it re-checks every DAPO component against the oracle)")
    else:
        r.ok(f"verl {VERIFIED_VERL[:7]} (verified in experiment 05)")
    for k, v in VERIFIED.items():
        have = r.info["versions"][k].split("+")[0]
        if have != v:
            r.warn(f"{k} {have} differs from the verified {v}")
    if needs_plugin:
        from importlib.metadata import entry_points
        if not any(e.value == "smoe.vllm_seg:register" for e in entry_points(group="vllm.general_plugins")):
            r.error("the checkpoint uses segment routing but the vLLM plugin smoe.vllm_seg is not installed "
                    "(pip install --no-deps --no-build-isolation -e <repo>); vLLM would route per token")
        else:
            r.ok("vLLM segment-routing plugin installed")


def check_patch(r, needed):
    """The Stepped-MoE routing patch (reference/segment_routing.py) is not distributed with the package."""
    import hashlib
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reference", "segment_routing.py")
    if not os.path.isfile(path):
        r.info["routing_patch"] = None
        if needed:
            r.error(f"{path} is missing: segment checkpoints and SMOE_TRAINABLE need the Stepped-MoE routing patch "
                    "(see reference/README.md)")
        return
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    r.info["routing_patch"] = {"path": path, "sha256": digest}
    if digest != VERIFIED_PATCH_SHA256:
        r.warn(f"reference/segment_routing.py differs from the verified version (sha256 {digest[:12]} vs "
               f"{VERIFIED_PATCH_SHA256[:12]}): run tests/run_l0_checks.py before trusting segment routing")
    else:
        r.ok("routing patch is the verified version")


def check_model(r, model, k):
    path = os.path.join(model, "config.json")
    if not os.path.isfile(path):
        r.error(f"{path} not found")
        return False
    cfg = json.load(open(path))
    seg = cfg.get("segment_routing")
    r.info["segment_routing"] = seg
    if not seg:
        r.ok("no segment_routing in config.json: standard token routing")
        return False
    mode = seg.get("mode")
    if mode != "segment" or int(seg.get("segment_length", 1)) <= 1:
        r.ok(f"segment_routing present but inactive ({seg}): token routing")
        return False
    mix = seg.get("mixture_weights", "token")
    if k.get("REPLAY") == "R3" and mix != "token":
        r.error(f"REPLAY=R3 replays token-wise weights, but the checkpoint uses mixture_weights={mix!r}: "
                "use REPLAY=disabled or a token-mixture checkpoint")
    if k.get("REPLAY") != "R3":
        r.warn("segment checkpoint without REPLAY=R3: experiment 04 measured rollout/train k3 KL ~7e-3 "
               "without R3 vs ~3e-4 with it (docs/1-design.md §1.5)")
    r.ok(f"segment routing S={seg.get('segment_length')} K={seg.get('num_experts')} "
         f"exempt={seg.get('exempt_layers', 0)} mixture={mix}")
    return True


def check_data(r, train, val, variant="strict"):
    import pandas as pd
    for name, path in (("train", train), ("val", val)):
        if not path:
            continue
        if not os.path.isfile(path):
            r.error(f"{name} file {path} not found")
            continue
        df = pd.read_parquet(path)
        need = {"prompt", "data_source", "reward_model"}
        if not need <= set(df.columns):
            r.error(f"{name}: columns {sorted(df.columns)} lack {sorted(need - set(df.columns))}")
            continue
        sources = df["data_source"].value_counts().to_dict()
        r.info[f"{name}_rows"], r.info[f"{name}_data_sources"] = len(df), sources
        dapo_like = {"math_dapo", "math", "math_dapo_reasoning"}
        other = {s for s in sources if s not in dapo_like and not str(s).startswith("aime")}
        if other:
            r.warn(f"{name}: data_source {sorted(other)} is not scored by the DAPO math scorer")
        gts = df["reward_model"].map(lambda x: str(x.get("ground_truth", "")) if isinstance(x, dict) else "")
        bad = int((~gts.str.strip().str.lstrip("-").str.isdigit()).sum())
        if bad:
            r.warn(f"{name}: {bad}/{len(df)} ground truths are not integers (DAPO-Math answers are integers)")
        head = df["prompt"].head(5000).map(lambda m: m[-1]["content"] if len(m) else "")
        dup = 1 - head.nunique() / max(len(head), 1)
        if name == "train" and dup > 0.5:  # val sets repeat prompts on purpose (avg@k), e.g. AIME x32
            r.warn(f"{name}: {dup:.0%} of the first {len(head)} prompts are duplicates (the published DAPO-Math-17k "
                   "parquet repeats each prompt ~100x): deduplicate with scripts/prepare_dapo_data.py")
        sample = df["prompt"].head(200).map(lambda m: m[-1]["content"] if len(m) else "")
        no_ans = int((~sample.str.contains("Answer:")).sum())
        if no_ans and variant != "miles_math":
            r.warn(f"{name}: {no_ans}/200 sampled prompts lack the 'Answer:' instruction the DAPO scorer expects")
        r.ok(f"{name}: {len(df)} rows, data_source {sources}")


def check_knobs(r, k):
    def i(name):
        return int(k[name])
    try:
        world = i("NNODES") * i("NGPU")
        if i("N") < 2:
            r.error("N (responses per prompt) must be >= 2: GRPO advantages are group-relative")
        if i("BSZ") % i("MINI"):
            r.error(f"BSZ={k['BSZ']} must be a multiple of MINI={k['MINI']}")
        if not 0 < i("OVERLONG") <= i("MAX_RESP"):
            r.error(f"need 0 < OVERLONG <= MAX_RESP (got {k['OVERLONG']}, {k['MAX_RESP']})")
        if i("TOKLEN") < i("MAX_PROMPT") + i("MAX_RESP"):
            r.error(f"TOKLEN={k['TOKLEN']} < MAX_PROMPT+MAX_RESP: a full sequence would not fit a micro-batch")
        if world % i("EP"):
            r.error(f"EP={k['EP']} must divide the world size {world}")
        if i("NGPU") % i("TP"):
            r.error(f"TP={k['TP']} must divide NGPU={k['NGPU']}")
        r.ok(f"knobs: world {world}, {i('BSZ')} prompts x {i('N')} responses, {i('BSZ') // i('MINI')} update(s)/step, "
             f"L_max {k['MAX_RESP']}, L_cache {k['OVERLONG']}")
    except (KeyError, ValueError) as e:
        r.error(f"knob missing or not an integer: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val")
    ap.add_argument("--knobs", nargs="*", default=[])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    k = dict(kv.split("=", 1) for kv in a.knobs)
    r = Report()
    r.info["knobs"] = k
    seg = check_model(r, a.model, k)
    check_patch(r, seg or bool(k.get("SMOE_TRAINABLE")))
    check_software(r, seg)
    check_data(r, a.train, a.val, k.get("REWARD_VARIANT") or ("miles_math" if k.get("PROFILE", "dapo").startswith("miles") else "strict"))
    check_knobs(r, k)
    r.info.update(errors=r.errors, warnings=r.warnings)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r.info, f, indent=1, default=str)
    print(f"[preflight] {'FAIL' if r.errors else 'OK'}: {len(r.errors)} error(s), {len(r.warnings)} warning(s)")
    return 1 if r.errors else 0


if __name__ == "__main__":
    sys.exit(main())

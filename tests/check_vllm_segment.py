"""vLLM 0.34 + smoe.vllm_seg plugin vs the training-side reference, on the toy qwen3_5_moe checkpoint.

    python tests/check_vllm_segment.py --out <dir>      (1 GPU, training venv, repo pip-installed)

Pass criteria (written before running):
  plugin     segment checkpoints: the plugin reports installation on 4 of 4 routers; the plain
             checkpoint (same weights, no segment_routing field): nothing installed.
  invariant  in vLLM's own routed_experts output, at every answer position of every request and every
             layer, the expert SET equals its anchor's set: 100% for the segment checkpoints. For the
             plain checkpoint the same statistic must be clearly below 100% (the plugin changes routing).
  reference  HF Qwen3_5MoeForConditionalGeneration (bf16) with the reference patch, teacher-forced on
             prompt + vLLM's greedy tokens with prediction_anchors: expert sets identical to vLLM's at
             >= 99.5% of (answer position, layer) pairs (bf16 kernel noise may flip a near tie), and the
             generated tokens' logprob |vLLM - HF| has mean < 0.02.
Each vLLM run is a subprocess so GPU memory is released between checkpoints.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

REPO = os.environ.get("SMOE_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from reference import segment_routing as sr  # noqa: E402

BASE = os.environ.get("SMOE_TOY_CKPT", "ckpt/toy-seg2")  # overridden by --base
PROMPT_LENS = (3, 7, 12, 20, 33, 5)
NEW = 40  # overridden by --max-new
K = 2  # overridden by --k
TP = 1
GPU_UTIL = 0.3
RESULTS = {}


def record(name, passed, **info):
    RESULTS[name] = {"pass": bool(passed), **info}
    print(f"[{'PASS' if passed else 'FAIL'}] {name} {json.dumps(info, default=str)[:700]}", flush=True)


def variant(dst, seg):
    """Same toy weights (symlinks), config.json with the given segment_routing (None = field removed)."""
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for f in os.listdir(BASE):
        if f != "config.json":
            os.symlink(os.path.join(BASE, f), os.path.join(dst, f))
    cfg = json.load(open(os.path.join(BASE, "config.json")))
    cfg.pop("segment_routing", None)
    if seg is not None:
        cfg["segment_routing"] = seg
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    return dst


VLLM_CHILD = r"""
import json, sys
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
ckpt, out, prompts, new, tp, util = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
llm = LLM(model=ckpt, enforce_eager=True, gpu_memory_utilization=util, tensor_parallel_size=tp,
          max_model_len=2048, enable_return_routed_experts=True, seed=0)
sp = SamplingParams(temperature=0.0, max_tokens=new, ignore_eos=True, logprobs=0)
res = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp)
rows = []
for r in res:
    c = r.outputs[0]
    lps = [list(d.values())[0].logprob if d else None for d in (c.logprobs or [])]
    re = c.routed_experts
    rows.append({"prompt": r.prompt_token_ids, "tokens": list(c.token_ids), "logprobs": lps,
                 "routed_shape": None if re is None else list(re.shape),
                 "routed": None if re is None else re.tolist()})
json.dump(rows, open(out, "w"))
"""


def run_vllm(ckpt, prompts, out_json, log):
    env = dict(os.environ)
    p = subprocess.run([sys.executable, "-c", VLLM_CHILD, ckpt, out_json, json.dumps(prompts), str(NEW), str(TP), str(GPU_UTIL)],
                       capture_output=True, text=True, env=env, timeout=1800)
    open(log, "w").write(p.stdout + "\n" + p.stderr)
    if p.returncode != 0:
        print(p.stderr[-6000:])
        raise RuntimeError(f"vLLM child failed for {ckpt} (rc={p.returncode}); see {log}")
    installed = [line for line in (p.stdout + p.stderr).splitlines() if "segment routing installed" in line]
    return json.load(open(out_json)), installed


def follower_agreement(rows, S):
    """Fraction of (answer position, layer) pairs whose expert set equals the anchor's set (vLLM output)."""
    same = total = 0
    for r in rows:
        re = np.asarray(r["routed"])  # [positions, layers, k]
        p = len(r["prompt"])
        for q in range(p - 1, re.shape[0]):
            j = q - (p - 1)
            a = q - j % S
            if a == q:
                continue
            for layer in range(re.shape[1]):
                total += 1
                same += int(sorted(re[q, layer]) == sorted(re[a, layer]))
    return same, total


def hf_reference(ckpt, rows, S):
    """S=None: unpatched HF (token routing), the control for vLLM without the plugin."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration
    if TP > 1:  # big model: spread over the visible GPUs, fast grouped-GEMM experts
        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
            ckpt, dtype=torch.bfloat16, device_map="auto", experts_implementation="grouped_mm").eval()
    else:
        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()
    if S is not None:
        sr.install_routing(model, sr.RoutingConfig(mode="segment", segment_length=S, num_experts=K))
    taps, hs = {}, []
    for name, m in model.named_modules():
        if type(m).__name__ == "Qwen3_5MoeTopKRouter":
            layer = int(sr._LAYER_INDEX.search(name).group(1))
            hs.append(m.register_forward_hook(
                lambda mod, a, o, layer=layer: taps.__setitem__(layer, (o[0].detach().float(), o[2].detach()))))
    same = total = 0
    lp_diff = []
    diag = {"mismatch_at_anchor": 0, "mismatch_at_follower": 0, "follower_mismatch_with_anchor_mismatch": 0,
            "margins_mismatched_anchor": [], "margins_all_anchor": []}
    step = S or 1
    with torch.no_grad():
        for r in rows:
            p, gen = r["prompt"], r["tokens"]
            ids = torch.tensor([p + gen], device="cuda")
            labels = ids.clone()
            labels[:, : len(p)] = -100
            pos = torch.arange(ids.shape[1], device="cuda")[None]
            anchors = sr.prediction_anchors(labels, pos, step)
            with sr.routing_context(anchors):
                logits = model(input_ids=ids, position_ids=pos, use_cache=False).logits[0].float()
            lp = torch.log_softmax(logits, -1)
            for k, tok in enumerate(gen):
                if r["logprobs"][k] is not None:
                    lp_diff.append(abs(lp[len(p) - 1 + k, tok].item() - r["logprobs"][k]))
            re = np.asarray(r["routed"])
            for layer, (lg, sel) in taps.items():
                top = torch.sort(lg, -1, descending=True).values
                gap = (top[:, K - 1] - top[:, K]).tolist()  # last selected minus first unselected
                bad_anchor = set()
                for q in range(len(p) - 1, min(re.shape[0], ids.shape[1] - 1)):
                    a = int(anchors[q])
                    ok = sorted(re[q, layer]) == sorted(sel[q].tolist())
                    total += 1
                    same += int(ok)
                    if a == q:
                        diag["margins_all_anchor"].append(gap[q])
                        if not ok:
                            diag["mismatch_at_anchor"] += 1
                            diag["margins_mismatched_anchor"].append(gap[q])
                            bad_anchor.add(q)
                    elif not ok:
                        diag["mismatch_at_follower"] += 1
                        diag["follower_mismatch_with_anchor_mismatch"] += int(a in bad_anchor)
    for h in hs:
        h.remove()
    m_bad, m_all = diag.pop("margins_mismatched_anchor"), diag.pop("margins_all_anchor")
    diag["median_margin_mismatched_anchor"] = float(np.median(m_bad)) if m_bad else None
    diag["median_margin_all_anchor"] = float(np.median(m_all)) if m_all else None
    return same, total, float(np.mean(lp_diff)), float(np.max(lp_diff)), diag


def main():
    global BASE, NEW, K, TP, GPU_UTIL
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE, help="checkpoint dir whose weights all variants share (symlinks)")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--tp", type=int, default=TP)
    ap.add_argument("--gpu-util", type=float, default=GPU_UTIL)
    ap.add_argument("--max-new", type=int, default=NEW)
    ap.add_argument("--prompts", choices=["random", "gsm8k"], default="random")
    ap.add_argument("--gsm8k", help="GSM8K test parquet (column question), for --prompts gsm8k")
    ap.add_argument("--n-prompts", type=int, default=6)
    ap.add_argument("--segments", default="2,4", help="segment lengths to test, comma separated")
    args = ap.parse_args()
    BASE, NEW, K, TP, GPU_UTIL = args.base, args.max_new, args.k, args.tp, args.gpu_util
    os.makedirs(args.out, exist_ok=True)
    if args.prompts == "gsm8k":  # real chat prompts (non-thinking), as in experiment 01
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(BASE)
        qs = pq.read_table(args.gsm8k).to_pylist()[: args.n_prompts]
        prompts = []
        for r in qs:
            text = tok.apply_chat_template(
                [{"role": "user", "content": r["question"] + "\nSolve the problem step by step. "
                  "End your answer with a line of the form '#### <number>'."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompts.append(tok(text, add_special_tokens=False)["input_ids"])
    else:
        g = torch.Generator().manual_seed(3)
        prompts = [torch.randint(1000, 5000, (n,), generator=g).tolist() for n in PROMPT_LENS]
    base_cfg = json.load(open(os.path.join(BASE, "config.json")))
    base_seg = base_cfg.get("segment_routing") or {"mode": "segment", "num_experts": K, "trainable": "full",
                                                    "mixture_weights": "token", "exempt_layers": 0}
    seg_lens = [int(s) for s in args.segments.split(",")]
    cks = {f"S{s}": variant(f"{args.out}/ck-S{s}", {**base_seg, "segment_length": s}) for s in seg_lens}
    cks["plain"] = variant(f"{args.out}/ck-plain", None)
    outs = {}
    for name, ck in cks.items():
        try:
            rows, installed = run_vllm(ck, prompts, f"{args.out}/vllm_{name}.json", f"{args.out}/vllm_{name}.log")
        except Exception as e:
            record(f"vllm_{name}", False, error=repr(e)[:400])
            continue
        outs[name] = rows
        want = 0 if name == "plain" else 1
        full = [s for s in installed if re.search(r"installed on (\d+) of \1 MoE", s)]
        ok = (len(installed) >= 1 and len(full) == len(installed)) if want else not installed
        record(f"plugin_{name}", ok, installed_lines=installed[:2], routed_shape=rows[0]["routed_shape"],
               prompt_len=len(rows[0]["prompt"]), generated=len(rows[0]["tokens"]))
    for name, S in ((f"S{s}", s) for s in seg_lens):
        if name in outs:
            same, total = follower_agreement(outs[name], S)
            record(f"invariant_{name}", total > 0 and same == total, follower_equals_anchor=f"{same}/{total}")
    if "plain" in outs:
        same, total = follower_agreement(outs["plain"], 2)
        record("invariant_plain_differs", total > 0 and same < 0.9 * total,
               follower_equals_anchor_without_plugin=f"{same}/{total}")
    for name, S in ((f"S{s}", s) for s in seg_lens):
        if name in outs:
            same, total, lp_mean, lp_max, diag = hf_reference(cks[name], outs[name], S)
            record(f"reference_{name}", total > 0 and same >= 0.995 * total and lp_mean < 0.02,
                   identical_sets=f"{same}/{total}", logprob_absdiff_mean=lp_mean, logprob_absdiff_max=lp_max, **diag)
    # Control (added after the first run missed the 99.5% threshold): vLLM WITHOUT the plugin vs
    # unpatched HF, i.e. the agreement token routing has between the two engines anyway.
    if "plain" in outs:
        same, total, lp_mean, lp_max, diag = hf_reference(cks["plain"], outs["plain"], None)
        record("control_plain_vs_unpatched_hf", True, identical_sets=f"{same}/{total}",
               logprob_absdiff_mean=lp_mean, logprob_absdiff_max=lp_max, **diag)
    passed = sum(r["pass"] for r in RESULTS.values())
    json.dump({"passed": passed, "total": len(RESULTS), "checks": RESULTS},
              open(f"{args.out}/vllm_segment_check.json", "w"), indent=1, default=str)
    print(f"{passed}/{len(RESULTS)} passed")
    sys.exit(0 if passed == len(RESULTS) else 1)


if __name__ == "__main__":
    main()

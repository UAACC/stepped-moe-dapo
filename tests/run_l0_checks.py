"""L0 correctness checks (PLAN A2, A3, A5, B2b), pass criteria written before running.

Run inside a job: python tests/run_l0_checks.py --out <dir>. Writes l0_checks.json and exits
non-zero if any check fails. All model checks use FP32 unless the name says bf16.

A2  anchors: vectorized reference == loop reference on random packed batches; properties.
A3  router patch vs the unpatched model:
    (1) token mode and segment S=1 give bitwise-identical logits;
    (2) S>1: every position uses its anchor's experts; anchors use their own top-k;
    (3) anchor weights: Qwen equal to the original (FP32 <= 1e-6, bf16 <= 1 ulp);
        OLMoE equal to the original divided by its sum (the normalization confound);
    (4) state_dict names and values unchanged;
    (5) trainable-parameter counts equal hand formulas, incl. Qwen3.6-35B-A3B on meta device.
    (+) exempt emulation: install(exempt=N) == install(all) + set_arm(exempt=N), bitwise.
A5  (1) causality: changing tokens after t leaves logits <= t unchanged up to FP noise;
    (2) generation: token-arm KV decoding == HF generate; segment KV decoding == full-prefix
        recompute; segment KV decoding == teacher-forced reference on the generated tokens.
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import torch

from reference import segment_routing as sr
from smoe import tiny
from smoe.anchors_ref import anchors_loop
from smoe.generation import (RouterTap, generate_full_prefix, generate_segment, install_generation,
                             left_pad, set_arm, teacher_forced_batch)

RESULTS = {}

# Logprob tolerance for KV decoding vs full-prefix / teacher-forced (FP32). Without flash-linear-attention
# HF runs the pure-torch GDN and the paths agree to ~5e-7 (tolerance 1e-4, py3.14 venv). With FLA installed
# (training venv) HF swaps in FLA kernels: chunked for full sequences, recurrent for decode, whose FP32
# results differ by ~3e-4 (measured). Tokens must still be identical and experts must match exactly.
try:
    import fla  # noqa: F401
    LP_TOL = 1e-3
except ImportError:
    LP_TOL = 1e-4


def record(name, passed, **info):
    RESULTS[name] = {"pass": bool(passed), **info}
    print(f"[{'PASS' if passed else 'FAIL'}] {name} {json.dumps(info, default=str)[:400]}", flush=True)


# ---------------------------------------------------------------- A2
def check_a2(n_cases=10000, seed=0):
    rng = random.Random(seed)
    mismatches, prop_fail = 0, 0
    first_bad = None
    for case in range(n_cases):
        batch, length = rng.randint(1, 4), rng.randint(1, 48)
        seg = rng.choice([1, 1, 2, 3, 4, 5, 8, 16, 64])
        positions, labels = [], []
        for _ in range(batch):
            row = []
            while len(row) < length:
                row += list(range(rng.randint(1, length)))
            positions.append(row[:length])
            mode = rng.random()
            lab = []
            while len(lab) < length:
                run = rng.randint(1, 12)
                masked = mode < 0.1 or (mode < 0.9 and rng.random() < 0.5)
                lab += [-100 if masked else rng.randint(0, 1000) for _ in range(run)]
            if mode > 0.95:
                lab = [rng.randint(0, 1000) for _ in range(length)]
            labels.append(lab[:length])
        lab_t, pos_t = torch.tensor(labels), torch.tensor(positions)
        got = sr.prediction_anchors(lab_t, pos_t, seg).tolist()
        ref = anchors_loop(labels, positions, seg)
        # Only the label MASK may matter: change every unmasked label value.
        lab2 = torch.where(lab_t == -100, lab_t, (lab_t + 7) % 1001)
        got2 = sr.prediction_anchors(lab2, pos_t, seg).tolist()
        if got != ref or got2 != got:
            mismatches += 1
            first_bad = first_bad or {"labels": labels, "positions": positions, "S": seg, "got": got, "ref": ref}
        for i, a in enumerate(got):
            b, t, ta = i // length, i % length, a % length
            ok = (a // length == b and ta <= t and got[a] == a and t - ta < seg
                  and all(positions[b][k] != 0 for k in range(ta + 1, t + 1)))
            if not ok:
                prop_fail += 1
    record("A2_anchor_fuzz", mismatches == 0 and prop_fail == 0, cases=n_cases,
           mismatches=mismatches, property_failures=prop_fail, first_bad=first_bad)


# ---------------------------------------------------------------- B (DAPO packing)
def check_packing(n_cases=2000, seed=0):
    """smoe.packing.packed_anchors on verl-style packed micro-batches == loop reference built
    independently from (prompt, response) lengths; multi-turn masks are rejected."""
    from smoe.packing import packed_anchors
    rng = random.Random(seed)
    bad, first_bad = 0, None
    for _ in range(n_cases):
        b = rng.randint(1, 5)
        seg = rng.choice([1, 2, 3, 4, 8])
        p = [rng.randint(1, 12) for _ in range(b)]
        r = [rng.randint(0, 20) for _ in range(b)]
        width = max(r) + rng.randint(0, 3)
        pad = rng.choice([0, 0, rng.randint(1, 7)])
        values = torch.tensor([rng.randint(3, 500) for _ in range(sum(p) + sum(r))])
        offsets = torch.tensor([0] + list(__import__("itertools").accumulate(pi + ri for pi, ri in zip(p, r))))
        mb = {"input_ids": torch.nested.nested_tensor_from_jagged(values, offsets),
              "response_mask": torch.tensor([[1] * ri + [0] * (width - ri) for ri in r])}
        total = sum(p) + sum(r) + pad
        got = packed_anchors(mb, total, seg, "cpu").tolist()
        labels, pos = [], []
        for pi, ri in zip(p, r):
            labels += [-100] * pi + [1] * ri
            pos += list(range(pi + ri))
        labels += [-100] * pad
        pos += list(range(pad))
        want = anchors_loop([labels], [pos], seg)
        if got != want:
            bad += 1
            first_bad = first_bad or {"p": p, "r": r, "pad": pad, "S": seg, "got": got, "want": want}
    try:
        mb = {"input_ids": torch.nested.nested_tensor_from_jagged(torch.arange(10), torch.tensor([0, 10])),
              "response_mask": torch.tensor([[1, 0, 1, 0]])}
        packed_anchors(mb, 10, 2, "cpu")
        rejects = False
    except NotImplementedError:
        rejects = True
    record("B.packing_anchors_vs_loop", bad == 0 and rejects, cases=n_cases, mismatches=bad,
           multi_turn_rejected=rejects, first_bad=first_bad)


def _simulate_vllm(seed, skip_anchor=False):
    """Simulate vLLM scheduling (chunked prefill, decode, preemption + re-prefill, slot reuse) and
    run smoe.vllm_seg.build_meta + route for one layer. Returns (got, want, mismatches)."""
    from smoe.vllm_seg import build_meta, route
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    S, K, E, slots = rng.choice([2, 3, 4, 8]), 2, 8, 6
    reqs = []
    for i in range(rng.randint(1, 5)):
        p, n_gen = rng.randint(1, 10), rng.randint(1, 25)
        reqs.append({"p": p, "L": p + n_gen, "done": 0, "slot": None})  # positions 0 .. L-2 get computed
    own = {i: torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(r["L"])]) for i, r in enumerate(reqs)}
    cache_ids = torch.zeros((1, slots, K), dtype=torch.int32)
    cache_w = torch.zeros((1, slots, K))
    cache_pos = torch.full((1, slots), -1, dtype=torch.long)
    mismatch = torch.zeros(1, dtype=torch.long)
    prompt_len = torch.zeros(slots, dtype=torch.int32)
    free = list(range(slots))
    got = {i: {} for i in range(len(reqs))}
    skipped = False
    pending = list(range(len(reqs)))
    while any(r["done"] < r["L"] - 1 for r in reqs):
        active = [i for i in pending if reqs[i]["done"] < reqs[i]["L"] - 1]
        for i in active:  # admit into a slot (slots are reused after requests finish)
            if reqs[i]["slot"] is None and free:
                reqs[i]["slot"] = free.pop(rng.randrange(len(free)))
                prompt_len[reqs[i]["slot"]] = reqs[i]["p"]
        batch = [i for i in active if reqs[i]["slot"] is not None and rng.random() < 0.8]
        if not batch:
            continue
        positions, qsl, idx_map = [], [0], []
        for i in batch:
            r = reqs[i]
            if not skip_anchor and r["done"] > r["p"] and rng.random() < 0.1:  # preemption: recompute from scratch
                r["done"] = 0
            start = r["done"]
            if start < r["p"]:  # prefill chunk (may reach into the answer after a preemption)
                n = rng.randint(1, r["L"] - 1 - start)
            else:
                n = 1
            if (skip_anchor and not skipped and start >= r["p"] and start + 1 < r["L"] - 1
                    and (start - (r["p"] - 1)) % S == 0):
                r["done"] += 1  # pretend a cached prefix skipped this anchor
                skipped = True
                continue
            positions += list(range(start, start + n))
            qsl.append(qsl[-1] + n)
            idx_map.append(r["slot"])
            r["done"] = start + n
        if len(qsl) == 1:
            continue
        T = len(positions)
        pad = rng.choice([0, 0, 3])
        pos_t = torch.tensor(positions + [0] * pad)
        meta = build_meta(pos_t, torch.tensor(qsl), torch.tensor(idx_map, dtype=torch.int32), prompt_len,
                          len(idx_map), T, T + pad, S)
        ids = torch.zeros((T + pad, K), dtype=torch.int32)
        owners = []
        for b, slot in enumerate(idx_map):
            i = next(ii for ii in batch if reqs[ii]["slot"] == slot)
            for q in range(qsl[b], qsl[b + 1]):
                ids[q] = own[i][positions[q]]
                owners.append((i, positions[q]))
        logits = torch.randn(T + pad, E, generator=g)
        w = torch.softmax(logits, -1).gather(-1, ids.long())
        w_out, ids_out = route(0, ids, w, logits, meta, cache_ids, cache_w, cache_pos, mismatch, "token")
        for q, (i, p) in enumerate(owners):
            got[i][p] = ids_out[q].tolist()
            ref_w = torch.softmax(logits[q].gather(-1, ids_out[q].long()), -1)
            assert torch.allclose(w_out[q], ref_w), "weights"
        for i in batch:  # finished requests free their slot
            if reqs[i]["done"] >= reqs[i]["L"] - 1 and reqs[i]["slot"] is not None:
                free.append(reqs[i]["slot"])
                reqs[i]["slot"] = None
    want = {}
    for i, r in enumerate(reqs):
        labels = torch.tensor([[-100] * r["p"] + [1] * (r["L"] - r["p"])])
        pos = torch.arange(r["L"])[None]
        anchors = sr.prediction_anchors(labels, pos, S)
        want[i] = {p: own[i][int(anchors[p])].tolist() for p in range(r["L"] - 1)}
    return got, want, int(mismatch.sum()), skipped


def check_vllm_meta_route(n_cases=300):
    """vLLM-side segment routing logic (smoe.vllm_seg) vs the reference anchors, under simulated
    vLLM scheduling; a skipped anchor must be detected by the anchor-cache position check."""
    bad, mism, first_bad = 0, 0, None
    for seed in range(n_cases):
        got, want, m, _ = _simulate_vllm(seed)
        mism += m
        if got != want:
            bad += 1
            first_bad = first_bad or seed
    detected, tried = 0, 0
    for seed in range(n_cases, n_cases + 100):
        _, _, m, skipped = _simulate_vllm(seed, skip_anchor=True)
        if skipped:
            tried += 1
            detected += int(m > 0)
    record("B.vllm_meta_route_vs_reference", bad == 0 and mism == 0 and tried > 0 and detected == tried,
           cases=n_cases, mismatching_cases=bad, cache_mismatches=mism, first_bad_seed=first_bad,
           skipped_anchor_cases=tried, skipped_anchor_detected=detected)


# ---------------------------------------------------------------- helpers
def random_batch(kind_vocab, batch, seed, device, prompt_range=(5, 20), answer_range=(10, 40)):
    g = random.Random(seed)
    prompts = [[g.randint(3, kind_vocab - 1) for _ in range(g.randint(*prompt_range))] for _ in range(batch)]
    answers = [[g.randint(3, kind_vocab - 1) for _ in range(g.randint(*answer_range))] for _ in range(batch)]
    return prompts, answers


def native_k(model):
    return getattr(model.config, "text_config", model.config).num_experts_per_tok


def install(model, seg, exempt=0, mixture="token", wrap=True):
    cfg = sr.RoutingConfig(mode="segment", segment_length=seg, num_experts=native_k(model),
                           mixture_weights=mixture, exempt_layers=exempt)
    sr.install_routing(model, cfg)
    if wrap:
        install_generation(model)
    return model


def forward_logits(model, ids, mask, pos, labels=None, seg=None):
    if labels is None:
        return model(input_ids=ids, attention_mask=mask, position_ids=pos).logits
    with sr.routing_context(sr.prediction_anchors(labels, pos, seg)):
        return model(input_ids=ids, attention_mask=mask, position_ids=pos).logits


def ulp_bf16(x):
    x = x.float().abs().clamp(min=2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(x)) - 7)


# ---------------------------------------------------------------- A3
def check_a3(kind, device):
    base = tiny.build(kind, seed=0, device=device, router_std=1.0)
    prompts, answers = random_batch(tiny.VOCAB, 4, seed=1, device=device)
    ids, labels, mask, pos = teacher_forced_batch(prompts, answers, 0, device)
    with torch.no_grad():
        ref = forward_logits(base, ids, mask, pos)

        m_tok = copy.deepcopy(base)
        sr.install_routing(m_tok, sr.RoutingConfig(mode="token", num_experts=native_k(base)))
        m_s1 = install(copy.deepcopy(base), 1)
        out_tok = forward_logits(m_tok, ids, mask, pos)
        out_s1 = forward_logits(m_s1, ids, mask, pos, labels, 1)
        record(f"A3.1_{kind}_token_and_S1_bitwise", torch.equal(ref, out_tok) and torch.equal(ref, out_s1),
               max_diff_token=(ref - out_tok).abs().max().item(), max_diff_s1=(ref - out_s1).abs().max().item())

        sd0, sd1 = base.state_dict(), m_s1.state_dict()
        same = list(sd0) == list(sd1) and all(torch.equal(sd0[k], sd1[k]) for k in sd0)
        record(f"A3.4_{kind}_state_dict_unchanged", same, n_tensors=len(sd0))

        for seg in (2, 4, 8):
            m = install(copy.deepcopy(base), seg)
            tap = RouterTap(m, keep_inputs=True)
            anchors = sr.prediction_anchors(labels, pos, seg)
            with sr.routing_context(anchors):
                m(input_ids=ids, attention_mask=mask, position_ids=pos)
            anchor_rows = torch.unique(anchors)
            follows, own_topk, w_err, prompt_norm = True, True, 0.0, []
            routers = dict((i, mod) for i, (_, mod) in enumerate(tiny.routers(m)))
            for layer, recs in tap.records.items():
                sel, w = recs[0]
                inp = tap.inputs[layer][0]
                _, w0, idx0 = routers[layer]._segment_original_forward(inp)
                follows &= bool(torch.equal(sel, sel[anchors]))
                own_topk &= bool(torch.equal(sel[anchor_rows], idx0[anchor_rows]))
                target = w0 if kind == "qwen" else w0 / w0.sum(-1, keepdim=True)
                w_err = max(w_err, (w[anchor_rows] - target[anchor_rows]).abs().max().item())
                if kind == "olmoe":
                    inactive = anchors == torch.arange(anchors.numel(), device=device)
                    prompt_norm.append(((w[inactive].sum(-1) - 1).abs().max().item(),
                                        (w0[inactive].sum(-1) - 1).abs().max().item()))
            tap.remove()
            info = {"S": seg, "anchor_weight_max_err": w_err}
            if prompt_norm:
                info["olmoe_inactive_rows_weight_sum_minus_1(patched, original)"] = [
                    max(p[0] for p in prompt_norm), max(p[1] for p in prompt_norm)]
            record(f"A3.2_{kind}_S{seg}_follow_anchor", follows and own_topk, **info)
            record(f"A3.3_{kind}_S{seg}_anchor_weights_fp32", w_err <= 1e-6, **info)

        if kind == "qwen":  # bf16: anchor weights within 1 bf16 ulp of the original
            mb = install(copy.deepcopy(base).to(torch.bfloat16), 4)
            tap = RouterTap(mb, keep_inputs=True)
            anchors = sr.prediction_anchors(labels, pos, 4)
            with sr.routing_context(anchors):
                mb(input_ids=ids, attention_mask=mask, position_ids=pos)
            rows = torch.unique(anchors)
            worst = 0.0
            routers = dict((i, mod) for i, (_, mod) in enumerate(tiny.routers(mb)))
            for layer, recs in tap.records.items():
                sel, w = recs[0]
                _, w0, idx0 = routers[layer]._segment_original_forward(tap.inputs[layer][0])
                same_idx = (sel[rows] == idx0[rows]).all(-1)
                d = ((w[rows] - w0[rows]).float().abs() / ulp_bf16(w0[rows]))[same_idx]
                worst = max(worst, d.max().item())
            tap.remove()
            record("A3.3_qwen_S4_anchor_weights_bf16_ulps", worst <= 1.0, max_ulps=worst)

        # Exempt emulation (used by the experiment) == the reference's own exempt install.
        m_ref = install(copy.deepcopy(base), 4, exempt=2, wrap=False)
        m_emu = install(copy.deepcopy(base), 4)
        set_arm(m_emu, 4, exempt_layers=2)
        a = forward_logits(m_ref, ids, mask, pos, labels, 4)
        b = forward_logits(m_emu, ids, mask, pos, labels, 4)
        record(f"A3.x_{kind}_exempt_emulation_bitwise", torch.equal(a, b), max_diff=(a - b).abs().max().item())

    # Trainable counts vs hand formulas.
    cfg = base.config
    L, E, H = cfg.num_hidden_layers, cfg.num_experts, cfg.hidden_size
    inter = cfg.moe_intermediate_size if kind == "qwen" else cfg.intermediate_size
    router = L * E * H
    experts = L * E * 3 * inter * H
    shared = L * (3 * cfg.shared_expert_intermediate_size * H + H) if kind == "qwen" else 0
    total = sum(p.numel() for p in base.parameters())
    got = {mode: sr.set_trainable_parameters(copy.deepcopy(base), mode)["trainable_numel"]
           for mode in ("router_only", "router_ffn", "full")}
    want = {"router_only": router, "router_ffn": router + experts + shared, "full": total}
    record(f"A3.5_{kind}_trainable_counts", got == want, got=got, want=want)


def check_a3_meta_35b():
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
    # config only: an explicit dir, else the checkpoint dapo/train.sh is training, else the hub id
    path = os.environ.get("QWEN36_CONFIG") or os.environ.get("MODEL") or "Qwen/Qwen3.6-35B-A3B"
    cfg = AutoConfig.from_pretrained(path).text_config
    with torch.device("meta"):
        model = Qwen3_5MoeForCausalLM(cfg)
    routers = sr.install_routing(model, sr.RoutingConfig(mode="segment", segment_length=8, num_experts=8))
    n = sr.set_trainable_parameters(model, "router_only")["trainable_numel"]
    record("A3.5_qwen36_35b_meta_router_only", len(routers) == 40 and n == 20_971_520,
           routers=len(routers), router_only=n, model_type=cfg.model_type)


# ---------------------------------------------------------------- A5
def check_a5(kind, device):
    base = tiny.build(kind, seed=0, device=device, router_std=1.0)
    seg = 4
    m = install(copy.deepcopy(base), seg)
    prompts, answers = random_batch(tiny.VOCAB, 3, seed=2, device=device)

    # (1) causality, one row at a time
    before, after = 0.0, 0.0
    with torch.no_grad():
        for p, a in zip(prompts, answers):
            ids, labels, mask, pos = teacher_forced_batch([p], [a], 0, device)
            t = len(p) + len(a) // 2
            ids2 = ids.clone()
            ids2[0, t + 1:] = torch.randint(3, tiny.VOCAB, (ids.shape[1] - t - 1,), device=device)
            l1 = forward_logits(m, ids, mask, pos, labels, seg)
            l2 = forward_logits(m, ids2, mask, pos, labels, seg)
            before = max(before, (l1[0, : t + 1] - l2[0, : t + 1]).abs().max().item())
            after = max(after, (l1[0, t + 1:] - l2[0, t + 1:]).abs().max().item())
    record(f"A5.1_{kind}_causality", before <= 1e-5 and after > 1e-2, max_diff_up_to_t=before,
           max_diff_after_t=after)

    eos = [1]
    n_new = 24
    # (2a) token arm with KV decoding == HF generate on the unpatched model
    set_arm(m, 1)
    ids, mask = left_pad(prompts, 0, device)
    toks, _, lens = generate_segment(m, ids, mask, n_new, eos, 0)
    hf = base.generate(input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=n_new,
                       pad_token_id=0, eos_token_id=1)[:, ids.shape[1]:]
    k = min(hf.shape[1], toks.shape[1])
    same = [bool(torch.equal(toks[b, : min(int(lens[b]), k)], hf[b, : min(int(lens[b]), k)])) for b in range(len(prompts))]
    record(f"A5.2a_{kind}_token_kv_decode_equals_hf_generate", all(same), rows_identical=same)

    for mixture in ("token", "segment"):
        set_arm(m, seg, mixture_weights=mixture)
        # (2b) KV decoding == full-prefix recompute (one unpadded prompt at a time)
        tok_ok, lp_err = True, 0.0
        for p in prompts:
            pid = torch.tensor(p, device=device)
            ref_t, ref_lp = generate_full_prefix(m, pid, n_new, seg, eos)
            t2, lp2, _ = generate_segment(m, pid[None], torch.ones_like(pid)[None], n_new, eos, 0)
            got_t = t2[0, : len(ref_t)].tolist()
            tok_ok &= got_t == ref_t
            if got_t == ref_t:
                lp_err = max(lp_err, max(abs(x - y) for x, y in zip(lp2[0, : len(ref_t)].tolist(), ref_lp)))
        record(f"A5.2b_{kind}_{mixture}w_kv_decode_equals_full_prefix", tok_ok and lp_err <= LP_TOL,
               tokens_identical=tok_ok, max_logprob_diff=lp_err)

        # (2c) batched, left-padded KV decoding == teacher-forced reference on the same tokens
        ids, mask = left_pad(prompts, 0, device)
        tap = RouterTap(m)
        toks, lps, lens = generate_segment(m, ids, mask, n_new, eos, 0)
        dec = {layer: recs for layer, recs in tap.records.items()}
        tap.clear()
        gen = [toks[b, : int(lens[b])].tolist() for b in range(len(prompts))]
        tids, tlabels, tmask, tpos = teacher_forced_batch(prompts, gen, 0, device)
        with torch.no_grad():
            logits = forward_logits(m, tids, tmask, tpos, tlabels, seg).float()
        tf = tap.records
        tap.remove()
        lp_tf = torch.log_softmax(logits, -1)
        width, padlen = tids.shape[1], ids.shape[1]
        mism, total, lp_err = 0, 0, 0.0
        for b, (p, g) in enumerate(zip(prompts, gen)):
            for j in range(len(g)):
                lp_err = max(lp_err, abs(lps[b, j].item() - lp_tf[b, len(p) - 1 + j, g[j]].item()))
            for layer in tf:
                tf_sel = tf[layer][0][0].view(len(prompts), width, -1)
                for j in range(len(g)):  # answer offset j at TF position len(p)-1+j
                    if j == 0:
                        d = dec[layer][0][0].view(len(prompts), padlen, -1)[b, -1]
                    else:
                        d = dec[layer][j][0][b]
                    total += 1
                    mism += int(not torch.equal(torch.sort(d).values, torch.sort(tf_sel[b, len(p) - 1 + j]).values))
        record(f"A5.2c_{kind}_{mixture}w_kv_decode_equals_teacher_forced", mism == 0 and lp_err <= LP_TOL,
               expert_mismatches=mism, compared=total, max_logprob_diff=lp_err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    steps = [("A2", lambda: check_a2()), ("B packing", lambda: check_packing()),
             ("B vllm route", lambda: check_vllm_meta_route()), ("A3 meta 35B", check_a3_meta_35b)]
    for kind in ("qwen", "olmoe"):
        steps += [(f"A3 {kind}", lambda k=kind: check_a3(k, args.device)),
                  (f"A5 {kind}", lambda k=kind: check_a5(k, args.device))]
    for name, fn in steps:
        try:
            fn()
        except Exception as e:  # keep going; a crash is a failed check
            import traceback
            traceback.print_exc()
            record(f"CRASH_{name}", False, error=repr(e))
    summary = {"device": args.device, "torch": torch.__version__, "logprob_tol": LP_TOL, "seconds": round(time.time() - t0, 1),
               "passed": sum(r["pass"] for r in RESULTS.values()), "total": len(RESULTS), "checks": RESULTS}
    import os
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/l0_checks.json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"{summary['passed']}/{summary['total']} passed in {summary['seconds']} s")
    sys.exit(0 if summary["passed"] == summary["total"] else 1)


if __name__ == "__main__":
    main()

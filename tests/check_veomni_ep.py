"""Integration check: the reference segment patch inside VeOmni's real training path (FSDP2 + EP).

    torchrun --nproc_per_node=2 tests/check_veomni_ep.py --out <dir>

What is compared (pass criteria written before running):
  reference  HF transformers Qwen3_5MoeForConditionalGeneration (the class the patch was written
             for), bf16, one unpacked sample at a time, patch installed, routing_context from
             prediction_anchors. Ground truth for the segment semantics.
  veomni     the same checkpoint built the way verl's VeOmni engine builds it: meta init ->
             install_routing (between build_foundation_model and build_parallelize_model, as
             PLAN §9 prescribes) -> build_parallelize_model with FSDP2, EP=2, gradient
             checkpointing on; the two samples PACKED into one row (verl's rmpad layout) with
             VeOmni's varlen kwargs; L40S kernels (fused_triton MoE, fla GDN).
Checks:
  routing    per layer, the expert SET chosen at every answer position is identical to the
             reference (100%; routers are widened so bf16 noise cannot flip a choice), and inside
             each segment every position uses its anchor's set.
  logits     max |logit diff| / max |logit| < 3e-2 and |loss diff| / loss < 1e-2 (different
             kernels in bf16: FLA vs torch GDN, fused_triton vs eager experts, varlen FA2 vs SDPA).
  backward   backward with gradient checkpointing inside the routing context runs; router weights
             get finite, non-zero gradients on every rank.
"""
import argparse
import json
import os
import sys
import traceback

import torch
import torch.distributed as dist

REPO = os.environ.get("SMOE_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from reference import segment_routing as sr  # noqa: E402

S, K, PROMPT, LENS = 4, 2, 10, (40, 24)
RESULTS = {}


def record(name, passed, **info):
    RESULTS[name] = {"pass": bool(passed), **info}
    if dist.get_rank() == 0:
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {json.dumps(info, default=str)[:600]}", flush=True)


def make_checkpoint(path):
    """Random toy checkpoint in plain HF format (same config as env/toy), routers widened."""
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(f"{REPO}/env/toy/qwen3_5_moe_toy")
    model = Qwen3_5MoeForConditionalGeneration(cfg)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("mlp.gate.weight"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    model.to(torch.bfloat16).save_pretrained(path)


def router_taps(model):
    taps, handles = {}, []
    for name, m in model.named_modules():
        if type(m).__name__ == "Qwen3_5MoeTopKRouter":
            layer = int(sr._LAYER_INDEX.search(name).group(1))
            handles.append(m.register_forward_hook(
                lambda mod, a, out, layer=layer: taps.setdefault(layer, []).append(out[2].detach())))
    return taps, handles


def batch(device):
    g = torch.Generator().manual_seed(2)
    samples = [torch.randint(0, 1000, (n,), generator=g) for n in LENS]
    return [s.to(device) for s in samples]


def reference(ckpt, samples):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()
    sr.install_routing(model, sr.RoutingConfig(mode="segment", segment_length=S, num_experts=K))
    taps, handles = router_taps(model)
    logits, sel, loss_num, loss_den = [], {}, 0.0, 0
    with torch.no_grad():
        for x in samples:
            ids = x[None]
            labels = ids.clone()
            labels[:, :PROMPT] = -100
            pos = torch.arange(ids.shape[1], device=ids.device)[None]
            taps.clear()
            with sr.routing_context(sr.prediction_anchors(labels, pos, S)):
                out = model(input_ids=ids, position_ids=pos, labels=labels, use_cache=False)
            logits.append(out.logits[0].float())
            n = int((labels[:, 1:] != -100).sum())
            loss_num += out.loss.item() * n
            loss_den += n
            for layer, v in taps.items():
                sel.setdefault(layer, []).append(v[0])
    for h in handles:
        h.remove()
    del model
    torch.cuda.empty_cache()
    return torch.cat(logits), {k: torch.cat(v) for k, v in sel.items()}, loss_num / loss_den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ep", type=int, default=2)
    args = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    ckpt = f"{args.out}/toy_ckpt"
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        make_checkpoint(ckpt)
    dist.barrier()

    samples = batch("cuda")
    ref = reference(ckpt, samples) if rank == 0 else None
    dist.barrier()

    try:
        from veomni.arguments import AcceleratorConfig, FSDPConfig, MixedPrecisionConfig
        from veomni.distributed import parallel_state
        from veomni.distributed.torch_parallelize import build_parallelize_model
        from veomni.models.auto import build_foundation_model
        from veomni.utils.seqlen_pos_transform_utils import prepare_fa_kwargs_from_position_ids
        from verl.workers.config import VeOmniEngineConfig
        from verl.workers.engine.veomni.transformer_impl import _build_ops_implementation_config

        acc = AcceleratorConfig(dp_shard_size=world, ep_size=args.ep, init_device="meta",
                                fsdp_config=FSDPConfig(fsdp_mode="fsdp2"))
        parallel_state.init_parallel_state_from_config(acc, name=None)
        eng = VeOmniEngineConfig(moe_implementation="fused_triton", causal_conv1d_implementation="fla",
                                 chunk_gated_delta_rule_implementation="fla", rms_norm_gated_implementation="fla")
        model = build_foundation_model(config_path=ckpt, weights_path=ckpt, torch_dtype="bfloat16",
                                       attn_implementation=eng.attn_implementation,
                                       ops_implementation=_build_ops_implementation_config(eng), init_device="meta")
        routers = sr.install_routing(model, sr.RoutingConfig(mode="segment", segment_length=S, num_experts=K))
        model = build_parallelize_model(model, init_device="meta", weights_path=ckpt, enable_reshard_after_forward=True,
                                        mixed_precision=MixedPrecisionConfig(enable=False),
                                        enable_gradient_checkpointing=True,
                                        basic_modules=list(getattr(model, "_no_split_modules", None) or []))
        model.train()
        taps, _ = router_taps(model)
        ids = torch.cat(samples)[None]
        pos = torch.cat([torch.arange(len(s), device="cuda") for s in samples])[None]
        labels = ids.clone()
        labels[pos < PROMPT] = -100
        (cu_q, cu_k), (mq, mk) = prepare_fa_kwargs_from_position_ids(pos)
        fa = {"cu_seq_lens_q": cu_q, "cu_seq_lens_k": cu_k, "max_length_q": mq, "max_length_k": mk}
        anchors = sr.prediction_anchors(labels, pos, S)
        with sr.routing_context(anchors):
            out = model(input_ids=ids, position_ids=pos, labels=labels, use_cache=False, **fa)
            out.loss.backward()
        sel = {layer: v[0] for layer, v in taps.items()}  # first call = forward (recompute appends more)
        with torch.no_grad(), sr.routing_context(anchors):
            logits_nolabel = model(input_ids=ids, position_ids=pos, use_cache=False, **fa).logits
        # Packing isolation: the second sample alone, same kernels. Any difference from its slice of
        # the packed forward can only come from packing (e.g. GDN state leaking across the boundary).
        alone = samples[1][None]
        pos2 = torch.arange(alone.shape[1], device="cuda")[None]
        lab2 = alone.clone()
        lab2[pos2 < PROMPT] = -100
        (c2q, c2k), (m2q, m2k) = prepare_fa_kwargs_from_position_ids(pos2)
        with torch.no_grad(), sr.routing_context(sr.prediction_anchors(lab2, pos2, S)):
            logits_alone = model(input_ids=alone, position_ids=pos2, use_cache=False, cu_seq_lens_q=c2q,
                                 cu_seq_lens_k=c2k, max_length_q=m2q, max_length_k=m2k).logits
        gr = [p.grad for n, p in model.named_parameters() if n.endswith("mlp.gate.weight") and p.grad is not None]
        gnorm = torch.stack([g.float().norm() if not hasattr(g, "full_tensor") else g.full_tensor().float().norm()
                             for g in gr]) if gr else torch.zeros(1, device="cuda")
        ok_b = torch.tensor(float(bool(gr) and torch.isfinite(gnorm).all() and (gnorm > 0).all()), device="cuda")
        dist.all_reduce(ok_b, op=dist.ReduceOp.MIN)
        record("backward", ok_b.item() == 1.0, routers_patched=len(routers), router_grads=len(gr),
               router_grad_norms=[round(x, 4) for x in gnorm.tolist()][:4], rank0_loss=out.loss.item())

        if rank == 0:
            ref_logits, ref_sel, ref_loss = ref
            # With labels VeOmni computes a fused loss and returns no logits; take them from a second,
            # label-free forward under the same routing context.
            got = logits_nolabel[0].float()
            ans = (labels[0] != -100).nonzero().view(-1) - 1  # positions that predict answer tokens
            same, total, follow = 0, 0, True
            for layer, r in ref_sel.items():
                a = torch.sort(sel[layer][ans], -1).values
                b = torch.sort(r[ans], -1).values
                same += int((a == b).all(-1).sum())
                total += ans.numel()
                follow &= bool(torch.equal(sel[layer], sel[layer][anchors]))
            record("routing", same == total and follow, identical_sets=f"{same}/{total}",
                   follow_anchor=follow, layers=len(ref_sel))
            rel = ((got - ref_logits).abs().max() / ref_logits.abs().max()).item()
            dl = abs(out.loss.item() - ref_loss) / ref_loss
            record("logits", rel < 3e-2 and dl < 1e-2, max_rel_logit_diff=rel, loss_veomni=out.loss.item(),
                   loss_reference=ref_loss, rel_loss_diff=dl)
            # Diagnostics added after the first run missed the logits threshold (criterion unchanged):
            # where the largest difference sits, per packed sample, and the scale-free token metrics
            # of docs/1-design.md §1.5 (KL, logprob diff of the actual next token, top-1 agreement).
            diff = (got - ref_logits).abs()
            per_pos = diff.max(-1).values
            lp_r, lp_v = torch.log_softmax(ref_logits, -1), torch.log_softmax(got, -1)
            kl = (lp_r.exp() * (lp_r - lp_v)).sum(-1)
            nxt = ids[0, 1:]
            dlp = (lp_r[:-1].gather(-1, nxt[:, None]) - lp_v[:-1].gather(-1, nxt[:, None])).abs().view(-1)
            bounds = [0, LENS[0], sum(LENS)]
            per_sample = [{"max_abs": per_pos[a:b].max().item(), "mean_abs": diff[a:b].mean().item()}
                          for a, b in zip(bounds[:-1], bounds[1:])]
            record("logits_diagnostics", True, ref_logit_absmax=ref_logits.abs().max().item(),
                   argmax_position=int(per_pos.argmax()), per_sample=per_sample,
                   kl_mean=kl.mean().item(), kl_max=kl.max().item(),
                   next_token_logprob_absdiff_mean=dlp.mean().item(), next_token_logprob_absdiff_max=dlp.max().item(),
                   top1_agree=(got.argmax(-1) == ref_logits.argmax(-1)).float().mean().item(),
                   per_position_max_abs_36_to_52=[round(x, 4) for x in per_pos[36:52].tolist()])
            packed_slice = got[LENS[0]:]
            iso = (packed_slice - logits_alone[0].float()).abs()
            record("packing_isolation", iso.max().item() < 1e-2, max_abs_packed_vs_alone=iso.max().item(),
                   per_position_max_abs_first8=[round(x, 4) for x in iso.max(-1).values[:8].tolist()],
                   alone_vs_reference_max_abs=(logits_alone[0].float() - ref_logits[LENS[0]:]).abs().max().item())
    except Exception as e:
        traceback.print_exc()
        record("veomni_fsdp2_ep", False, error=repr(e)[:500])

    if rank == 0:
        passed = sum(r["pass"] for r in RESULTS.values())
        json.dump({"world": world, "ep": args.ep, "passed": passed, "total": len(RESULTS), "checks": RESULTS},
                  open(f"{args.out}/veomni_ep_check.json", "w"), indent=1, default=str)
        print(f"{passed}/{len(RESULTS)} passed", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if all(r["pass"] for r in RESULTS.values()) and RESULTS else 1)


if __name__ == "__main__":
    main()

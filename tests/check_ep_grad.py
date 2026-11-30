"""Experiment 05 L4d: the DAPO gradient under VeOmni FSDP2 + EP (toy Qwen3.5-MoE, segment routing S=4).

    torchrun --nproc_per_node=2 tests/check_ep_grad.py run --out DIR --ep 2 [--ref]   # rank 0 saves grads
    python tests/check_ep_grad.py compare --out DIR                                    # criteria -> JSON

At ratio 1 (one update per rollout step), the DAPO loss -(1/N) sum_i sum_t min(r A, clip(r) A) has the
gradient of L = -(1/N) sum_i A_i sum_t log pi(o_it), N = answer tokens of the whole mini-batch.
  veomni EP=e  built as verl's VeOmni engine builds it (meta init, segment patch, FSDP2 + EP=e, gradient
               checkpointing, fused_triton experts, fla GDN); rank r takes samples r::world and scales its
               loss by dp_size (verl's agg_loss); FSDP averages; expert grads gathered over EP ranks.
  reference    HF Qwen3_5MoeForConditionalGeneration, one GPU, all samples, bf16 and fp32 (--ref).
EP matters even for router-only training: the hidden-state gradient flows back through the expert
all-to-all into every earlier layer's router.

Criteria
  A (pre-registered; failed in the first run): veomni EP=2 vs HF bf16, router and expert grads:
      cosine >= 0.99 and |norm ratio - 1| <= 0.05.  Router cosine came out 0.962 -> FAILED as registered.
  Added after that run (diagnostics that separate EP from kernel precision; A stays reported):
  B EP isolation: veomni EP=2 vs veomni EP=1 (same kernels; only the EP communication differs):
      cosine >= 0.999 and |norm ratio - 1| <= 0.01, router and expert grads.
  C precision floor: with HF fp32 as truth, cosine(veomni EP=2, fp32) >= cosine(HF bf16, fp32) - 0.02.
  Negative control: EP=2 without the dp_size factor must fail B's norm criterion.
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
sys.path.insert(0, os.path.join(REPO, "tests"))
from reference import segment_routing as sr  # noqa: E402
from check_veomni_ep import K, PROMPT, S, make_checkpoint  # noqa: E402

LENS = (40, 64, 33, 52, 47, 58)
ADV = (1.3, -0.7, 0.4, -1.1, 0.9, -0.5)


def samples(device):
    g = torch.Generator().manual_seed(3)
    return [torch.randint(0, 1000, (n,), generator=g).to(device) for n in LENS]


def sample_backward(model, x, adv, n_total, scale, fa_kwargs=None):
    """Backward of -(scale / N) * A * sum_t log p(x_t | x_<t) over the answer tokens (positions >= PROMPT).
    Forward AND backward inside the routing context (checkpoint recompute needs the anchors)."""
    ids = x[None]
    pos = torch.arange(ids.shape[1], device=ids.device)[None]
    labels = ids.clone()
    labels[pos < PROMPT] = -100
    with sr.routing_context(sr.prediction_anchors(labels, pos, S)):
        out = model(input_ids=ids, position_ids=pos, use_cache=False, **(fa_kwargs(pos) if fa_kwargs else {}))
        logp = torch.log_softmax(out.logits[0, :-1].float(), -1).gather(-1, ids[0, 1:, None])[:, 0]
        mask = labels[0, 1:] != -100
        (-(scale / n_total) * adv * logp[mask].sum()).backward()


def wanted(name):
    return name.endswith("mlp.gate.weight") or ".mlp.experts." in name


def local_grads(named_params):
    out = {}
    for n, p in named_params:
        key = n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
        if p.grad is None or not wanted(key):
            continue
        g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
        out[key] = g.detach().float()
    return out


def reference_grads(ckpt, xs, n_total, dtype):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration
    ref = Qwen3_5MoeForConditionalGeneration.from_pretrained(ckpt, dtype=dtype).cuda().train()
    sr.install_routing(ref, sr.RoutingConfig(mode="segment", segment_length=S, num_experts=K))
    for x, a in zip(xs, ADV):
        sample_backward(ref, x, a, n_total, 1.0)
    g = {k: v.cpu() for k, v in local_grads(ref.named_parameters()).items()}
    del ref
    torch.cuda.empty_cache()
    return g


def run(args):
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    ckpt = f"{args.out}/toy_ckpt"
    if rank == 0 and not os.path.isdir(ckpt):
        os.makedirs(args.out, exist_ok=True)
        make_checkpoint(ckpt)
    dist.barrier()
    xs = samples("cuda")
    n_total = sum(n - PROMPT for n in LENS)
    if rank == 0 and args.ref:
        torch.save(reference_grads(ckpt, xs, n_total, torch.bfloat16), f"{args.out}/grads_ref_bf16.pt")
        torch.save(reference_grads(ckpt, xs, n_total, torch.float32), f"{args.out}/grads_ref_fp32.pt")
    dist.barrier()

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
    sr.install_routing(model, sr.RoutingConfig(mode="segment", segment_length=S, num_experts=K))
    model = build_parallelize_model(model, init_device="meta", weights_path=ckpt, enable_reshard_after_forward=True,
                                    mixed_precision=MixedPrecisionConfig(enable=False),
                                    enable_gradient_checkpointing=True,
                                    basic_modules=list(getattr(model, "_no_split_modules", None) or []))
    model.train()

    def fa(pos):
        (cq, ck), (mq, mk) = prepare_fa_kwargs_from_position_ids(pos)
        return {"cu_seq_lens_q": cq, "cu_seq_lens_k": ck, "max_length_q": mq, "max_length_k": mk}

    for i in range(rank, len(LENS), world):  # verl: losses scaled by dp_size; FSDP averages over ranks
        sample_backward(model, xs[i], ADV[i], n_total, float(world), fa)
    g = local_grads(model.named_parameters())
    n_exp = model.config.text_config.num_experts if hasattr(model.config, "text_config") else model.config.num_experts
    for k in sorted(g):  # EP shards experts on dim 0; full_tensor() only undoes the FSDP sharding
        if ".mlp.experts." in k and g[k].shape[0] != n_exp:
            assert args.ep == world and g[k].shape[0] * args.ep == n_exp, (k, g[k].shape, n_exp)
            parts = [torch.empty_like(g[k]) for _ in range(world)]
            dist.all_gather(parts, g[k].contiguous())
            g[k] = torch.cat(parts, 0)
    if rank == 0:
        torch.save({k: v.cpu() for k, v in g.items()}, f"{args.out}/grads_veomni_ep{args.ep}.pt")
        print(f"saved grads_veomni_ep{args.ep}.pt ({len(g)} tensors)", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def metrics(a, b, keys):
    va = torch.cat([a[k].flatten() for k in keys]).double()  # float64: float32 cosines of large vectors exceeded 1
    vb = torch.cat([b[k].flatten() for k in keys]).double()
    return {"params": len(keys), "cosine": torch.nn.functional.cosine_similarity(va, vb, dim=0).item(),
            "norm_ratio": (va.norm() / vb.norm()).item()}


def compare(args):
    load = lambda n: torch.load(f"{args.out}/{n}.pt")  # noqa: E731
    ep2, ep1, bf16, fp32 = load("grads_veomni_ep2"), load("grads_veomni_ep1"), load("grads_ref_bf16"), load("grads_ref_fp32")
    groups = {"router": sorted(k for k in fp32 if k.endswith("mlp.gate.weight")),
              "expert": sorted(k for k in fp32 if ".mlp.experts." in k)}
    for name, keys in groups.items():
        for d in (ep2, ep1, bf16):
            bad = [k for k in keys if k not in d or d[k].shape != fp32[k].shape]
            assert not bad, f"{name}: missing / mismatched {bad[:3]}"
    res = {}
    for name, keys in groups.items():
        a = metrics(ep2, bf16, keys)
        res[f"A_{name}_ep2_vs_hf_bf16"] = {**a, "pass": a["cosine"] >= 0.99 and abs(a["norm_ratio"] - 1) <= 0.05}
        b = metrics(ep2, ep1, keys)
        res[f"B_{name}_ep2_vs_ep1"] = {**b, "pass": b["cosine"] >= 0.999 and abs(b["norm_ratio"] - 1) <= 0.01}
        floor = metrics(bf16, fp32, keys)
        c = metrics(ep2, fp32, keys)
        c1 = metrics(ep1, fp32, keys)
        res[f"C_{name}_precision_floor"] = {"hf_bf16_vs_fp32": floor, "veomni_ep2_vs_fp32": c, "veomni_ep1_vs_fp32": c1,
                                            "pass": c["cosine"] >= floor["cosine"] - 0.02}
        neg = metrics({k: v / 2 for k, v in ep2.items()}, ep1, keys)
        res[f"negative_control_{name}_without_dp_scale"] = {**neg, "must_fail_B": True,
                                                            "pass": abs(neg["norm_ratio"] - 1) > 0.01}
        res[f"per_layer_{name}_ep2_vs_ep1"] = {k.split(".layers.")[1].split(".")[0] + k.rsplit(".", 1)[-1]: metrics(ep2, ep1, [k])
                                               for k in keys}
    res["PASS_preregistered_A"] = all(v["pass"] for k, v in res.items() if k.startswith("A_"))
    res["PASS_B_C_negative"] = all(v["pass"] for k, v in res.items()
                                   if k.startswith(("B_", "C_", "negative_control")))
    json.dump(res, open(f"{args.out}/ep_grad_check.json", "w"), indent=1, default=str)
    for k, v in res.items():
        if isinstance(v, dict) and "pass" in v:
            print(f"[{'PASS' if v['pass'] else 'FAIL'}] {k} " + json.dumps({x: y for x, y in v.items() if x != "pass"},
                                                                         default=str)[:300])
    print("A (pre-registered):", "PASS" if res["PASS_preregistered_A"] else "FAIL",
          "| B + C + negative control:", "PASS" if res["PASS_B_C_negative"] else "FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "compare"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ep", type=int, default=2)
    ap.add_argument("--ref", action="store_true")
    a = ap.parse_args()
    try:
        run(a) if a.mode == "run" else compare(a)
    except Exception:
        traceback.print_exc()
        sys.exit(1)

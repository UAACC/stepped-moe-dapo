"""Stepped-MoE segment routing inside vLLM 0.34 (the DAPO rollout side).

Loaded in every vLLM process (engine core and each TP worker) as a vLLM general plugin: the repo's
pyproject.toml registers `smoe_segment_routing = smoe.vllm_seg:register` under `vllm.general_plugins`.
Nothing happens unless the served checkpoint's config.json has `segment_routing` with mode "segment"
and segment_length > 1 (docs/1-design.md §1.5), so stock models are unaffected.

Semantics are the reference's (reference/segment_routing.py with prediction_anchors), per request:
  answer offset j = position - (prompt_len - 1)   (the last prompt token is offset 0)
  j < 0                 prompt token: its own top-k
  j >= 0, j % S == 0    anchor: its own top-k; cached per (layer, request slot)
  otherwise             follower: the experts its anchor (offset j - j % S) chose
  layers below exempt_layers: untouched
  weights (mixture "token"): softmax of THIS token's router logits over the selected experts, for
    every real token (as the reference recomputes them when S > 1); mixture "segment": the anchor's.
prompt_len is vLLM's own RequestState.prompt_len (the user prompt; prefill_len can be larger after
preemption), positions are the absolute token positions vLLM computes in prepare_inputs.

Where it hooks (vLLM 0.34, v2 GPU model runner vllm/v1/worker/gpu/model_runner.py):
  GPUModelRunner.load_model     -> find every MoE runner's `router` (BaseRouter) and wrap its
                                   `_compute_routing`; vLLM captures routed experts right after it
                                   (base_router.py _select_experts), so `routed_experts` outputs
                                   reflect segment routing.
  GPUModelRunner.prepare_inputs -> per-token metadata for the scheduled batch (GPU tensors).
  GPUModelRunner.execute_model  -> metadata cleared afterwards, so dummy / profiling runs (which do
                                   not go through prepare_inputs) route normally; anchor-cache
                                   consistency is checked once per step.
A follower whose anchor is in the same step (e.g. re-prefill after preemption, chunked prefill) takes
the anchor's in-batch choice; otherwise it reads the per-(layer, slot) cache, which stores the
anchor's position and is verified against the expected anchor position (mismatch -> RuntimeError).

Requirements (checked): enforce_eager (no CUDA graphs: the routing reads per-step metadata),
no speculative decoding, K == the model's top-k.
Prefix caching is allowed (vLLM needs it for routed_experts output, verl enables it by default): a new
request always recomputes its last prompt token (offset 0, the first anchor) and decode never reads the
prefix cache, so no anchor is skipped. The one case that can skip an anchor is a preempted request
resumed from cached blocks of its own generated tokens; then the anchor-position check raises instead
of routing wrongly. Avoid preemption (enough KV cache).
"""
import json
import os
import re

import torch

STATE = {"cfg": None, "meta": None, "layers": 0, "cache_ids": None, "cache_w": None, "cache_pos": None,
         "mismatch": None, "steps": 0}
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _log(msg):
    print(f"[smoe.vllm_seg pid={os.getpid()}] {msg}", flush=True)


def _read_cfg(model_path):
    path = os.path.join(model_path, "config.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        seg = json.load(f).get("segment_routing")
    if not seg or seg.get("mode") != "segment" or int(seg.get("segment_length", 1)) <= 1:
        return None
    return seg


# ------------------------------------------------------------------ per-step metadata
def build_meta(positions, query_start_loc, idx_mapping, prompt_len_by_slot, num_reqs, num_tokens,
               num_tokens_padded, segment_length):
    """Per-token routing roles for one scheduled batch. Pure torch (unit-tested without vLLM)."""
    dev = positions.device
    S = segment_length
    qsl = query_start_loc[: num_reqs + 1].long()
    counts = qsl[1:] - qsl[:-1]
    tok_req = torch.repeat_interleave(torch.arange(num_reqs, device=dev), counts, output_size=num_tokens)
    slot = idx_mapping[:num_reqs].long()[tok_req]
    pos = positions[:num_tokens].long()
    j = pos - (prompt_len_by_slot[slot].long() - 1)
    r = torch.remainder(j, S)
    is_answer = j >= 0
    anchor = is_answer & (r == 0)
    follower = is_answer & (r != 0)
    first_pos = pos[qsl[:-1]][tok_req]  # first position of this request in this step
    anchor_pos = pos - r
    follower_in = follower & (anchor_pos >= first_pos)
    from_cache = follower & ~follower_in
    t = torch.arange(num_tokens, device=dev)
    local_idx = torch.where(follower_in, t - r, t)
    # the last anchor of each request in this step updates that request's cache slot
    last = torch.full((num_reqs,), -1, dtype=torch.long, device=dev)
    last.scatter_reduce_(0, tok_req[anchor], t[anchor], reduce="amax", include_self=True)
    has = last >= 0
    write_tok = last[has]
    return {"T": num_tokens, "Tp": num_tokens_padded, "slot": slot, "follower_in": follower_in,
            "from_cache": from_cache, "local_idx": local_idx, "anchor_pos": anchor_pos,
            "write_tok": write_tok, "write_slot": slot[write_tok], "write_pos": pos[write_tok]}


def route(layer, ids, w, router_logits, meta, cache_ids, cache_w, cache_pos, mismatch, mixture):
    """Segment routing of one layer given the router's own (w, ids). Pure torch."""
    T = meta["T"]
    own = ids[:T]
    sel = own[meta["local_idx"]]  # anchors-in-batch for followers, own choice otherwise
    fc = meta["from_cache"]
    cached = cache_ids[layer][meta["slot"]].to(own.dtype)
    sel = torch.where(fc[:, None], cached, sel)
    mismatch[layer] += ((cache_pos[layer][meta["slot"]] != meta["anchor_pos"]) & fc).sum()
    logits = router_logits[:T].float()
    w_tok = torch.softmax(logits.gather(-1, sel.long()), dim=-1)
    if mixture == "segment":
        w_anchor = w_tok[meta["local_idx"]]  # a follower-in-batch takes its anchor's weights
        w_sel = torch.where(meta["follower_in"][:, None], w_anchor, w_tok)
        w_sel = torch.where(fc[:, None], cache_w[layer][meta["slot"]], w_sel)
    else:
        w_sel = w_tok
    # cache the last anchor of each request (its own choice and own weights), after all reads
    cache_ids[layer][meta["write_slot"]] = own[meta["write_tok"]].to(cache_ids.dtype)
    cache_w[layer][meta["write_slot"]] = w_tok[meta["write_tok"]]
    cache_pos[layer][meta["write_slot"]] = meta["write_pos"]
    ids_out, w_out = ids.clone(), w.clone()
    ids_out[:T] = sel
    w_out[:T] = w_sel.to(w_out.dtype)
    return w_out, ids_out


# ------------------------------------------------------------------ vLLM hooks
def _wrap_router(router, layer):
    orig = router._compute_routing

    def _compute_routing(hidden_states, router_logits, indices_type, *, input_ids=None):
        w, ids = orig(hidden_states, router_logits, indices_type, input_ids=input_ids)
        meta = STATE["meta"]
        if meta is None or router_logits.shape[0] != meta["Tp"]:
            return w, ids  # dummy / profiling / warmup run: route normally, touch no cache
        return route(layer, ids, w, router_logits, meta, STATE["cache_ids"], STATE["cache_w"],
                     STATE["cache_pos"], STATE["mismatch"], STATE["cfg"]["mixture_weights"])

    router._compute_routing = _compute_routing


def _install(runner):
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    cfg = _read_cfg(runner.vllm_config.model_config.model)
    if cfg is None:
        return
    mc = runner.vllm_config
    if not mc.model_config.enforce_eager:
        raise RuntimeError("smoe segment routing needs enforce_eager=True (routing reads per-step metadata)")
    if mc.speculative_config is not None:
        raise RuntimeError("smoe segment routing does not support speculative decoding")
    exempt = int(cfg.get("exempt_layers", 0))
    routers = []
    for name, module in runner.model.named_modules():
        router = getattr(module, "router", None)
        if isinstance(router, BaseRouter):
            m = _LAYER.search(name)
            if m is None:
                raise RuntimeError(f"cannot find the layer index of MoE module {name}")
            routers.append((int(m.group(1)), name, router))
    routers.sort()
    k = int(cfg["num_experts"])
    for layer, name, router in routers:
        if router.top_k != k:
            raise NotImplementedError(f"{name}: segment_routing num_experts={k} != model top_k={router.top_k}")
    n_layers = (max(l for l, _, _ in routers) + 1) if routers else 0
    slots = runner.req_states.max_num_reqs
    dev = runner.device
    STATE.update(cfg=cfg, layers=n_layers,
                 cache_ids=torch.zeros((n_layers, slots, k), dtype=torch.int32, device=dev),
                 cache_w=torch.zeros((n_layers, slots, k), dtype=torch.float32, device=dev),
                 cache_pos=torch.full((n_layers, slots), -1, dtype=torch.long, device=dev),
                 mismatch=torch.zeros(n_layers, dtype=torch.long, device=dev))
    patched = 0
    for layer, name, router in routers:
        if layer >= exempt:
            _wrap_router(router, layer)
            patched += 1
    _log(f"segment routing installed on {patched} of {len(routers)} MoE routers "
         f"(exempt {exempt}), cfg={cfg}, request slots={slots}")


def _set_meta(runner, input_batch):
    ib = input_batch
    if ib.num_draft_tokens:
        raise RuntimeError("smoe segment routing does not support speculative decoding")
    STATE["meta"] = build_meta(ib.positions, ib.query_start_loc, ib.idx_mapping, runner.req_states.prompt_len.gpu,
                               ib.num_reqs, ib.num_tokens, ib.num_tokens_after_padding,
                               int(STATE["cfg"]["segment_length"]))


def register():
    from vllm.v1.worker.gpu import model_runner as mr
    cls = mr.GPUModelRunner
    if getattr(cls, "_smoe_patched", False):
        return
    load_model, prepare_inputs, execute_model = cls.load_model, cls.prepare_inputs, cls.execute_model

    def load_model_(self, *args, **kwargs):
        out = load_model(self, *args, **kwargs)
        _install(self)
        return out

    def prepare_inputs_(self, *args, **kwargs):
        ib = prepare_inputs(self, *args, **kwargs)
        if STATE["cfg"] is not None:
            _set_meta(self, ib)
        return ib

    def execute_model_(self, *args, **kwargs):
        try:
            return execute_model(self, *args, **kwargs)
        finally:
            if STATE["cfg"] is not None and STATE["meta"] is not None:
                STATE["meta"] = None
                STATE["steps"] += 1
                bad = int(STATE["mismatch"].sum())
                if bad:
                    raise RuntimeError(f"smoe segment routing: {bad} followers read a stale anchor cache entry")

    cls.load_model, cls.prepare_inputs, cls.execute_model = load_model_, prepare_inputs_, execute_model_
    cls._smoe_patched = True

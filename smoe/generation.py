"""Segment routing at inference time, on top of the unmodified reference patch.

The reference (reference/segment_routing.py) only supports full-sequence forwards: it needs one
anchor per router token, so KV-cache decoding raises. This module adds (PLAN B2 step b):

- generate_segment: greedy decoding with a KV cache. Every patched router caches the experts
  chosen at its latest anchor and reuses them until the next anchor. The prefill still goes
  through the reference forward (inside routing_context), so prompt routing is the reference's.
- generate_full_prefix: the slow O(L^2) reference -- recompute the whole prefix every step with
  anchors_from_activity, as the colleague's missing "full-prefix generation helper" would.
- set_arm: switch S / exempt layers / mixture weights / OLMoE renormalization on an installed
  model without reinstalling (equivalence to install_routing(exempt=N) is tested in tests/).
- RouterTap: forward hooks that record what each router returned.

Decode semantics = anchors_from_activity with the last prompt token and every generated token
active: answer offset 0 (the last prompt token) is the first anchor, then every S-th offset.
All rows of a batch must share the answer offset, so prompts are LEFT-padded.
"""
from types import MethodType

import torch

from reference import segment_routing as sr

_gen = None  # {"phase": "prefill" | "decode", "batch": B, "offset": int} while generating


def patched_routers(model):
    """Routers that carry the reference patch, in layer order."""
    found = []
    for name, module in model.named_modules():
        if hasattr(module, "_segment_original_forward"):
            layer = int(sr._LAYER_INDEX.search(name).group(1))
            found.append((layer, name, module))
    return [(name, module) for _, name, module in sorted(found, key=lambda x: x[0])]


def _gen_forward(self, hidden_states):
    state = _gen
    if state is None:  # training / teacher-forced: the reference forward, untouched
        return self._smoe_full_forward(hidden_states)
    if state["phase"] == "prefill":
        logits, weights, selected = self._smoe_full_forward(hidden_states)
        batch, k = state["batch"], selected.shape[-1]
        # The last prompt token is active and starts the span, so it is its own anchor.
        self._smoe_cache = (selected.view(batch, -1, k)[:, -1], weights.view(batch, -1, k)[:, -1])
        return logits, weights, selected
    # Decode: one new token per row, all rows at the same answer offset.
    logits, weights, indices = self._segment_original_forward(hidden_states)
    if self._segment_length == 1:  # same short-circuit as the reference
        return logits, weights, indices
    if state["offset"] % self._segment_length == 0:
        # This token is an anchor: its own top-k, weights computed as the reference does.
        anchor_weights = torch.softmax(logits.gather(-1, indices), dim=-1, dtype=torch.float32).to(logits.dtype)
        self._smoe_cache = (indices, anchor_weights)
    selected, anchor_weights = self._smoe_cache
    if self._segment_mixture_weights == "segment":
        return logits, anchor_weights, selected
    weights = torch.softmax(logits.gather(-1, selected), dim=-1, dtype=torch.float32).to(logits.dtype)
    return logits, weights, selected


def install_generation(model):
    """Wrap every patched router. Call after sr.install_routing(mode="segment")."""
    routers = patched_routers(model)
    if not routers:
        raise ValueError("No patched routers; call reference install_routing(mode='segment') first")
    for _, module in routers:
        if hasattr(module, "_smoe_full_forward"):
            raise ValueError("Generation wrapper already installed")
        module._smoe_full_forward = module.forward
        module.forward = MethodType(_gen_forward, module)
    return routers


def set_arm(model, segment_length, exempt_layers=0, mixture_weights="token", renormalize=None):
    """Configure all patched routers for one experiment arm.

    segment_length=1 everywhere is token routing (the reference short-circuits S == 1 and
    returns the router's own output). Layers below exempt_layers get S=1, which is what
    install_routing(exempt_layers=N) does by not patching them. renormalize sets
    norm_topk_prob on OLMoE routers (no effect on Qwen, which always renormalizes).
    """
    for i, (_, module) in enumerate(patched_routers(model)):
        module._segment_length = 1 if i < exempt_layers else segment_length
        module._segment_mixture_weights = mixture_weights
        if renormalize is not None and hasattr(module, "norm_topk_prob"):
            module.norm_topk_prob = renormalize


class RouterTap:
    """Records (selected indices, weights) returned by every router call, keyed by layer order."""

    def __init__(self, model, keep_inputs=False):
        self.records = {}
        self.inputs = {}
        self.keep_inputs = keep_inputs
        self.handles = []
        found = []
        for name, module in model.named_modules():
            if type(module).__name__ in sr.SUPPORTED_ROUTER_CLASSES:
                found.append((int(sr._LAYER_INDEX.search(name).group(1)), module))
        for layer, module in sorted(found, key=lambda x: x[0]):
            self.handles.append(module.register_forward_hook(self._hook(layer)))

    def _hook(self, layer):
        def fn(module, args, output):
            self.records.setdefault(layer, []).append((output[2].detach(), output[1].detach()))
            if self.keep_inputs:
                self.inputs.setdefault(layer, []).append(args[0].detach())
        return fn

    def clear(self):
        self.records, self.inputs = {}, {}

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def left_pad(seqs, pad_id, device):
    length = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), length), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, length - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, length - len(s):] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def generate_segment(model, input_ids, attention_mask, max_new_tokens, eos_ids, pad_id, return_margins=False):
    """Greedy decoding with a KV cache under whatever arm is set on the model.

    Returns (tokens [B, n], logprobs [B, n], lengths [B]). lengths counts tokens up to and
    including the first EOS (or max_new_tokens); positions after that hold pad_id.
    """
    global _gen
    batch = input_ids.shape[0]
    device = input_ids.device
    eos = torch.tensor(sorted(set(eos_ids)), device=device)
    position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    active = torch.zeros_like(input_ids, dtype=torch.bool)
    active[:, -1] = True
    anchors = sr.anchors_from_activity(active, position_ids, 1)  # prompt: own routing; last token: anchor
    tokens, logprobs, margins = [], [], []
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    lengths = torch.full((batch,), max_new_tokens, dtype=torch.long, device=device)
    _gen = {"phase": "prefill", "batch": batch, "offset": 0}
    try:
        with sr.routing_context(anchors):
            out = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                        use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        next_logits = out.logits[:, -1].float()
        position = position_ids[:, -1:]
        mask = attention_mask
        for step in range(max_new_tokens):
            lp = torch.log_softmax(next_logits, dim=-1)
            tok = lp.argmax(-1)
            tok = torch.where(finished, torch.full_like(tok, pad_id), tok)
            tokens.append(tok)
            logprobs.append(lp.gather(-1, tok[:, None])[:, 0])
            if return_margins:  # top-1 minus top-2 logprob: how close greedy was to a tie
                top2 = lp.topk(2, dim=-1).values
                margins.append(top2[:, 0] - top2[:, 1])
            newly = ~finished & torch.isin(tok, eos)
            lengths = torch.where(newly, torch.full_like(lengths, step + 1), lengths)
            finished |= newly
            if bool(finished.all()) or step == max_new_tokens - 1:
                break
            _gen["phase"], _gen["offset"] = "decode", step + 1
            position = position + 1
            mask = torch.cat([mask, torch.ones((batch, 1), dtype=mask.dtype, device=device)], dim=-1)
            out = model(input_ids=tok[:, None], attention_mask=mask, position_ids=position,
                        past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_logits = out.logits[:, -1].float()
    finally:
        _gen = None
    if return_margins:
        return torch.stack(tokens, 1), torch.stack(logprobs, 1), lengths, torch.stack(margins, 1)
    return torch.stack(tokens, 1), torch.stack(logprobs, 1), lengths


@torch.no_grad()
def generate_full_prefix(model, prompt_ids, max_new_tokens, segment_length, eos_ids):
    """Reference generation for ONE unpadded prompt: re-run the whole prefix every step."""
    device = prompt_ids.device
    seq = prompt_ids.view(1, -1)
    prompt_len = seq.shape[1]
    tokens, logprobs = [], []
    for _ in range(max_new_tokens):
        length = seq.shape[1]
        position_ids = torch.arange(length, device=device)[None]
        active = torch.zeros((1, length), dtype=torch.bool, device=device)
        active[:, prompt_len - 1:] = True
        anchors = sr.anchors_from_activity(active, position_ids, segment_length)
        with sr.routing_context(anchors):
            logits = model(input_ids=seq, position_ids=position_ids, use_cache=False).logits[:, -1].float()
        lp = torch.log_softmax(logits, dim=-1)
        tok = lp.argmax(-1)
        tokens.append(int(tok))
        logprobs.append(float(lp[0, tok]))
        seq = torch.cat([seq, tok[:, None]], dim=1)
        if int(tok) in eos_ids:
            break
    return tokens, logprobs


def teacher_forced_batch(prompts, answers, pad_id, device):
    """Right-padded batch: prompt + answer tokens, labels only on the answer (unshifted)."""
    seqs = [p + a for p, a in zip(prompts, answers)]
    length = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), length), pad_id, dtype=torch.long)
    labels = torch.full((len(seqs), length), -100, dtype=torch.long)
    mask = torch.zeros((len(seqs), length), dtype=torch.long)
    for i, (p, a) in enumerate(zip(prompts, answers)):
        ids[i, : len(p) + len(a)] = torch.tensor(p + a, dtype=torch.long)
        labels[i, len(p): len(p) + len(a)] = torch.tensor(a, dtype=torch.long)
        mask[i, : len(p) + len(a)] = 1
    position_ids = torch.arange(length)[None].expand(len(seqs), -1).contiguous()
    return ids.to(device), labels.to(device), mask.to(device), position_ids.to(device)


class original_routing:
    """Temporarily restore every patched router's own forward (e.g. to run HF generate)."""

    def __init__(self, model):
        self.saved = [(m, m.forward) for _, m in patched_routers(model)]

    def __enter__(self):
        for module, _ in self.saved:
            module.forward = module._segment_original_forward

    def __exit__(self, *exc):
        for module, forward in self.saved:
            module.forward = forward

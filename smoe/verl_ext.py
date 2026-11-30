"""verl extension: Stepped-MoE segment routing inside verl's VeOmni engine (DAPO training side).

Loaded in every Ray worker with `actor_rollout_ref.model.external_lib=smoe.verl_ext`: verl imports
it in HFModelConfig.__post_init__ (verl/workers/config/model.py:149), and each worker rebuilds that
config (verl/workers/engine_workers.py:580) before its engine builds the model. verl's source is not
modified. Both hooks key off the checkpoint, so our own SFT checkpoints and the lab's go through the
same path (docs/1-design.md §1.5).

1. Build. Right after VeOmni's build_foundation_model (verl transformer_impl.py `_build_model_optimizer`)
   and before build_parallelize_model (FSDP2/EP wrapping, as the reference install_routing requires),
   read `segment_routing` from <config_path>/config.json. If present, install the reference patch
   with RoutingConfig(**segment_routing). Optionally SMOE_TRAINABLE=router_only|router_ffn|full freezes
   the rest with the reference's set_trainable_parameters (VeOmni's optimizer drops frozen params).
   No `segment_routing` field -> nothing is installed (plain token routing).

2. Forward. VeOmniEngineWithLMHead.prepare_model_inputs packs a micro-batch into one row: each sample
   is its unpadded prompt followed by its unpadded response (verl/workers/utils/padding.py), plus an
   optional static pad suffix. The response length r_i is response_mask[i].sum() (single-turn:
   response_mask[i, :r_i] all ones). We build SFT-style labels (only the last r_i tokens of sample i
   supervised), per-sample positions, and set the reference's module-level anchors from
   prediction_anchors(labels, positions, S). verl runs forward_step and loss.backward() per micro-batch
   back to back (transformer_impl.py forward_backward_batch), so the anchors stay valid through backward
   and gradient-checkpoint recomputation until the next micro-batch replaces them.

Not supported (raises): Ulysses SP > 1 (the reference itself refuses), multi-turn response masks.
"""
import json
import os

import torch


def _sr():
    """The Stepped-MoE routing patch (reference/segment_routing.py). Imported only when needed, so that
    token-routed models train without it; see reference/README.md if it is missing."""
    from reference import segment_routing as sr
    return sr


STATE = {"config": None, "routers": 0, "micro_batches": 0, "trainable": None}
_PATCHED = False


def _log(msg):
    print(f"[smoe.verl_ext pid={os.getpid()}] {msg}", flush=True)


def read_segment_routing(config_path):
    if isinstance(config_path, str):
        path = os.path.join(config_path, "config.json")
        if os.path.isfile(path):
            with open(path) as f:
                return json.load(f).get("segment_routing")
    return None


def _wrap_build(orig):
    def build_foundation_model(*args, **kwargs):
        model = orig(*args, **kwargs)
        config_path = kwargs.get("config_path", args[0] if args else None)
        seg = read_segment_routing(config_path)
        if seg is None:
            _log(f"no segment_routing in {config_path}/config.json -> token routing, nothing installed")
        else:
            sr = _sr()
            routers = sr.install_routing(model, sr.RoutingConfig(**seg))
            STATE.update(config=dict(seg), routers=len(routers))
        # The trainable policy applies with or without segment routing (token-routing control runs too).
        trainable = os.environ.get("SMOE_TRAINABLE")
        if trainable:
            report = _sr().set_trainable_parameters(model, trainable)
            STATE["trainable"] = {"mode": trainable, "numel": report["trainable_numel"], "total": report["total_numel"]}
        if seg is not None:
            _log(f"installed segment routing on {STATE['routers']} routers: {seg}; trainable={STATE['trainable']}")
        elif trainable:
            _log(f"trainable={STATE['trainable']} (token routing)")
        return model
    return build_foundation_model


def _wrap_prepare(orig):
    def prepare_model_inputs(self, micro_batch):
        model_inputs, output_args = orig(self, micro_batch)
        cfg = STATE["config"]
        if cfg is not None and cfg.get("mode") == "segment":
            sp = getattr(self, "ulysses_sequence_parallel_size", 1)
            if sp and sp > 1:
                raise NotImplementedError("segment routing does not support Ulysses SP > 1 (reference limitation)")
            ids = model_inputs["input_ids"]
            from smoe.packing import packed_anchors
            anchors = packed_anchors(micro_batch, ids.shape[-1], cfg["segment_length"], ids.device)
            _sr()._anchors = anchors  # stays set through this micro-batch's backward (see docstring)
            STATE["micro_batches"] += 1
            if STATE["micro_batches"] <= 3:
                active = int((anchors != torch.arange(anchors.numel(), device=anchors.device)).sum())
                _log(f"micro-batch {STATE['micro_batches']}: {ids.shape[-1]} packed tokens, "
                     f"{len(micro_batch['input_ids'].offsets()) - 1} samples, {active} tokens routed by an earlier anchor")
        return model_inputs, output_args
    return prepare_model_inputs


def _wrap_parallelize(orig):
    def build_parallelize_model(model, *args, **kwargs):
        model = orig(model, *args, **kwargs)
        if STATE["config"] is not None or STATE["trainable"] is not None:
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            patched = sum(1 for m in model.modules() if hasattr(m, "_segment_original_forward"))
            _log(f"after parallelize: {patched} patched routers, {n_train} trainable elements (global; DTensor.numel)")
        return model
    return build_parallelize_model


def install():
    global _PATCHED
    if _PATCHED:
        return
    from verl.workers.engine.veomni import transformer_impl as ti
    ti.build_foundation_model = _wrap_build(ti.build_foundation_model)
    ti.build_parallelize_model = _wrap_parallelize(ti.build_parallelize_model)
    ti.VeOmniEngineWithLMHead.prepare_model_inputs = _wrap_prepare(ti.VeOmniEngineWithLMHead.prepare_model_inputs)
    _PATCHED = True
    _log("hooks installed on verl VeOmni engine (build_foundation_model, build_parallelize_model, prepare_model_inputs)")


install()

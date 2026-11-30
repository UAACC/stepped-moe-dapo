# `reference/segment_routing.py`: the Stepped-MoE routing patch

The Stepped-MoE routing patch is **not distributed with this repository**. Copy your copy of it to
`reference/segment_routing.py`. That file is git-ignored here, so it cannot be committed by accident.

**What needs it:**
- training a segment checkpoint, i.e. one whose `config.json` has `segment_routing`;
- `SMOE_TRAINABLE`;
- the segment-routing checks (`tests/run_l0_checks.py`, `tests/check_veomni_ep.py`, `tests/check_ep_grad.py`,
  `tests/check_vllm_segment.py`).

**What runs without it:** token-routed models (no `segment_routing` field) train without it, and the DAPO
self-test (`dapo/selftest.sh`) does not need it.

**API used by this package:**
- `RoutingConfig`, `install_routing`, `prediction_anchors`, `routing_context`, `set_trainable_parameters`;
- module attributes `_LAYER_INDEX`, `_anchors`, `SUPPORTED_ROUTER_CLASSES`;
- `anchors_from_activity`.

**The verified version.** All results in `docs/` were obtained with the file whose SHA-256 is
`2b660f34eef0426a2e568c895fbac4ec485ac6e497129d72f948d656238a74fd`. `dapo/train.sh` (preflight) warns if your copy
differs. In that case, run the segment-routing checks (`python tests/run_l0_checks.py --out <dir>`, GPU) before
training.

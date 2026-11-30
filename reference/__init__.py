"""Holds the Stepped-MoE routing patch, `reference/segment_routing.py` (see reference/README.md)."""
import os

_PATCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "segment_routing.py")


def __getattr__(name):
    # `from reference import segment_routing` consults this before importing the submodule: stay out of the
    # way when the file exists, and explain what is missing when it does not.
    if name == "segment_routing" and not os.path.isfile(_PATCH):
        raise ImportError(
            "reference/segment_routing.py is missing. It is the Stepped-MoE routing patch, which is not distributed "
            "with this package: copy your copy of it to " + _PATCH + " (see reference/README.md). Token-routed "
            "models train without it; segment checkpoints, SMOE_TRAINABLE and the segment-routing checks need it.")
    raise AttributeError(name)

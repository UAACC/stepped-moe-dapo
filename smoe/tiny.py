"""L0 models (PLAN §1): tiny random models built from the same HF classes as the targets.

tiny_qwen  -> Qwen3_5MoeForCausalLM (model_type qwen3_5_moe_text): 3 GDN layers + 1 full
              attention layer, routed experts + shared expert, the same router class as
              Qwen3.6-35B-A3B.
tiny_olmoe -> OlmoeForCausalLM (model_type olmoe), norm_topk_prob=False like the real model.

Random routers have near-uniform logits, so their top-k is decided by tiny margins. For
equivalence tests we widen the router weights (sharpen_routers) so that numerical noise
between two code paths does not flip expert choices.
"""
import torch
from transformers.models.olmoe.configuration_olmoe import OlmoeConfig
from transformers.models.olmoe.modeling_olmoe import OlmoeForCausalLM
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

from reference import segment_routing as sr

VOCAB = 512
HIDDEN = 128


def tiny_qwen_config(num_experts=16, top_k=4):
    return Qwen3_5MoeTextConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        max_position_embeddings=4096,
        # Same layout as Qwen3.6 (partial rotary 0.25, interleaved mrope); head_dim 64 * 0.25
        # gives 16 rotary dims = 8 frequencies = 3 + 3 + 2.
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        },
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )


def tiny_olmoe_config(num_experts=16, top_k=4):
    return OlmoeConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        norm_topk_prob=False,
        max_position_embeddings=4096,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )


def build(kind, seed=0, dtype=torch.float32, device="cpu", router_std=None):
    torch.manual_seed(seed)
    if kind == "qwen":
        model = Qwen3_5MoeForCausalLM(tiny_qwen_config())
    elif kind == "olmoe":
        model = OlmoeForCausalLM(tiny_olmoe_config())
    else:
        raise ValueError(kind)
    if router_std is not None:
        sharpen_routers(model, router_std, seed)
    return model.to(device=device, dtype=dtype).eval()


def routers(model):
    """Router modules in layer order."""
    found = []
    for name, module in model.named_modules():
        if type(module).__name__ in sr.SUPPORTED_ROUTER_CLASSES:
            layer = int(sr._LAYER_INDEX.search(name).group(1))
            found.append((layer, name, module))
    return [(name, module) for _, name, module in sorted(found, key=lambda x: x[0])]


@torch.no_grad()
def sharpen_routers(model, std, seed=0):
    g = torch.Generator().manual_seed(seed + 1)
    for _, module in routers(model):
        module.weight.copy_(torch.randn(module.weight.shape, generator=g) * std)

# Environment

DAPO training needs three components in **one Python environment**:

- **verl** orchestrates DAPO;
- **VeOmni** is verl's training backend (FSDP2 + expert parallelism);
- **vLLM** generates the rollouts.

verl places training and rollout in the same Ray workers, so the three cannot live in separate environments.
The versions follow **verl's `uv.lock`** at the pinned commit, the combination verl's own CI uses. The DAPO
verification ([2-verification.md](2-verification.md)) was carried out with exactly these versions. With any other
version, run `dapo/selftest.sh` before training.

## 1. Versions

| Package | Version | Why |
|---|---|---|
| Python | 3.12 | VeOmni requires `>=3.11,<3.13`; verl requires `<3.13` |
| verl | commit `8612d0292c38dbe7b104a8c783594f5c57119fa7` (editable, `--no-deps`) | The verified version. Several of our checks pin its internals (reward-loop manager, replay-buffer filter) |
| VeOmni | git rev `3336c403bc86e68927bbc1259571402333e0facb` (0.1.12, `--no-deps`) | Locked by verl's `uv.lock`. Has `qwen3_5_moe` with the router class `Qwen3_5MoeTopKRouter`, which the segment-routing patch targets |
| vLLM | 0.34.0 | **Hard requirement.** verl's weight sync calls `vllm.model_executor.model_loader.reload.start_reload` / `finish_reload` (`verl/workers/rollout/vllm_rollout/utils.py:366,443`), which do not exist in vLLM 0.32 |
| torch / torchvision / torchaudio | 2.14.0 / 0.29.0 / 2.11.0, CUDA 13.0 build (`+cu130`) | vLLM 0.34.0 pins `torch==2.14.0`; its PyPI wheel is built against the cu130 build of torch. The NVIDIA driver must support CUDA 13 |
| transformers | 5.18.0 | verl requires `<5.19`; vLLM 0.34 requires `>=5.16.1,<5.23` |
| flashinfer-python | 0.7.3 | Required by vLLM 0.34 |
| flash-attn | 2.8.3, **built from source** | No wheel exists for torch 2.14. verl's VeOmni engine uses `flash_attention_2` by default |
| flash-linear-attention | 0.5.2 | Kernels for the 30 GatedDeltaNet layers of Qwen3.5/3.6; without it they fall back to a very slow pure-torch path |
| Everything else | `env/requirements-train.txt` | Versions from verl's lock (ray 2.55.1, tensordict 0.10.0, datasets 5.2.0, liger-kernel 0.8.4, ...). The full resolved list of the verified environment is `env/freeze-train.txt` |

## 2. Build

`scripts/build_env.sh <venv_dir>` performs all the steps below. You need:
- Python 3.12;
- a CUDA 13.x toolkit (`nvcc`) to compile flash-attn;
- access to PyPI, the PyTorch cu130 index and GitHub, or mirrors set through `PIP_INDEX_URL` and `TORCH_INDEX_URL`.

The steps:

1. **Create the venv and install the pinned requirements** from PyPI plus `https://download.pytorch.org/whl/cu130`:
   `pip install -r env/requirements-train.txt`.
2. **Build flash-attn 2.8.3 from its source distribution.**
   - Its `setup.py` hard-codes `-std=c++17`, but torch 2.14's headers need C++20 (`std::strong_ordering`),
     so the flag is changed to `-std=c++20` before building.
   - Set `FLASH_ATTN_CUDA_ARCHS` to your GPU: `80` for A100 and L40S (sm_80 code runs on sm_89), `90` for H100.
   - One architecture takes about 30-60 minutes to compile. `MAX_JOBS` bounds memory use: each nvcc job needs
     about 4-6 GB of RAM.
3. **Install VeOmni and verl with `--no-deps`.** Their dependencies were already installed in step 1 according to
   verl's lock. VeOmni's own metadata declares `datasets<=2.21`, while the lock uses 5.2.0; this is expected.
4. **Install this package (editable, `--no-deps`).** This makes `smoe` and `dapo_check` importable in every process,
   including Ray and vLLM workers. It also registers the vLLM plugin `smoe.vllm_seg`.
   **If you skip this step, nothing fails: vLLM silently routes per token** and the rollout/training gap grows
   from about 3e-4 to about 0.17. `dapo/train.sh` refuses to start a segment checkpoint without the plugin.

**No internet on the training cluster.** Build on a machine with internet and the same OS, glibc and CUDA
major version, then move it over:
- either copy the whole venv to the same path on the target;
- or collect wheels with `pip download -r env/requirements-train.txt` plus the built flash-attn wheel
  (`pip wheel`), and install them offline with `--no-index --find-links`.

Models and data must be present locally. Set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

**uv.** verl suggests `uv sync --extra veomni --extra vllm`, but those extras also pull in packages that must be
compiled and that are not used here (deep-ep, apex, transformer-engine, megatron-bridge). The pip route above
installs only what is needed.

## 3. Verify

```bash
source <venv_dir>/bin/activate
bash dapo/selftest.sh --mutants   # must print SELFTEST PASSED
```

There are also optional GPU checks:
- `tests/check_veomni_ep.py`: segment routing inside VeOmni FSDP2 + EP, compared with the Hugging Face reference;
- `tests/check_ep_grad.py`: the DAPO gradient under EP. Usage is in its docstring; run it with `torchrun --nproc_per_node=2`.

## 4. Kernel settings

On GPUs below compute capability 9.0 (A100, L40S), VeOmni needs these settings. `dapo/train.sh` applies them
by default.

```
actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2
actor_rollout_ref.actor.veomni.moe_implementation=fused_triton
actor_rollout_ref.actor.veomni.causal_conv1d_implementation=fla
actor_rollout_ref.actor.veomni.chunk_gated_delta_rule_implementation=fla
actor_rollout_ref.actor.veomni.rms_norm_gated_implementation=fla
```

## 5. Pitfalls

1. **The MoE kernel on A100/L40S must be `fused_triton`.**
   - VeOmni resolves the default `moe_implementation="fused"` to `fused_quack` on NVIDIA GPUs. That kernel needs
     compute capability ≥ 9.0, and on older GPUs it fails with `GpuKernelRequirement is not satisfied`.
   - `fused_triton` works from SM70 up. On H100 the default can be kept, but only `fused_triton` is verified here.
2. **The Qwen3.5/3.6 GatedDeltaNet layers need the `fla` kernels in packed training.** verl's default `"eager"`
   implementations do not support the variable-length (`cu_seqlens`) layout of packed micro-batches.
3. **vLLM 0.32 does not work with this verl.** See the vLLM row in §1.
4. **verl's `uv.lock` cannot be reproduced exactly with pip.** uv's `override-dependencies` ignores some
   declared constraints, and pip does not. One case: `mistral-common` requires `numpy<2.4` on Python ≤ 3.12, so
   the requirements pin `numpy>=2.0,<2.4` instead of the lock's 2.4.6.
5. **`ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` both set.** Some job schedulers export the AMD variable
   next to the CUDA one, and verl's workers then refuse to start. `dapo/train.sh` unsets the AMD variables.
6. **The published DAPO-Math-17k parquet repeats each prompt about 100 times (1.79M rows).** Deduplicate it with
   `scripts/prepare_dapo_data.py` (17,398 prompts remain).
7. **vLLM's `routed_experts` output, which R3 needs, requires prefix caching.** Otherwise vLLM fails with
   `AuxOutput Connector requires prefix caching`. The segment-routing plugin supports prefix caching; see the
   docstring of `smoe/vllm_seg.py`.
8. **The vLLM context length.** vLLM defaults `max_model_len` to the model's 262,144 tokens, whose KV cache does
   not fit. `dapo/train.sh` sets it to `MAX_PROMPT + MAX_RESP`.
9. **Out of memory at the first weight sync** (35B on 48 GB GPUs). Keep the actor parameters on the CPU with
   `FSDP_OFFLOAD=True OFFLOAD=False` and use a smaller `BUCKET_MB`. The 35B preset does this.
10. **Code that runs at Ray worker start-up must not import verl.** `verl/utils/device.py` calls
    `torch.cuda.is_available()` on import. At worker start-up Ray has not yet set `CUDA_VISIBLE_DEVICES`, so every
    rank ends up on GPU 0. The probes in this package therefore patch their targets lazily.

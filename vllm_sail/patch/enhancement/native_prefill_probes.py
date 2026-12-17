# SPDX-License-Identifier: Apache-2.0
"""Keep CUDA-compatible PPU devices on implemented prefill paths."""

import sys

from vllm import _custom_ops as ops
from vllm.model_executor.layers.mamba.ops import gdn_prefill_conv as gdn
from vllm.platforms import current_platform

from vllm_sail.patch.utils import patch

try:
    import torch as _torch

    from vllm_sail import _custom_ops as _sail_ops
except ImportError:
    _torch = None
    _sail_ops = None

_GDN_STATE_LEN = 3

_original_gdn = gdn.gdn_prefill_conv_supported
_original_gdn_conv_cpp = gdn._gdn_conv_cpp
_original_ihc = ops.hy_v4_ihc_boundary_supported
_gdn_meta = dict(
    reason="PPU dispatches GDN prefill conv to native _ppu_C::gdn_prefill_conv when built and falls back to separate conv/post-conv kernels otherwise.",
    remove_when="Upstream GDN prefill conv checks for a device implementation and exposes a platform dispatch hook.",
)


def _ppu_gdn_tensors_supported(x, weight, conv_states, head_k_dim, head_v_dim) -> bool:
    if _torch is None or x is None or weight is None or conv_states is None:
        return False
    return (
        x.is_cuda
        and weight.device == conv_states.device == x.device
        and x.dim() == 2
        and x.size(1) > 0
        and x.stride(1) == 1
        and x.dtype == _torch.bfloat16
        and conv_states.dtype == x.dtype
        and weight.dtype == x.dtype
        and weight.dim() == 2
        and weight.size(0) == x.size(1)
        and weight.size(1) == _GDN_STATE_LEN + 1
        and conv_states.dim() == 3
        and (x.size(0) == 0 or conv_states.size(0) > 0)
        and conv_states.size(1) == x.size(1)
        and conv_states.size(2) >= _GDN_STATE_LEN
        and head_k_dim == head_v_dim == 128
        and x.size(1) % head_k_dim == 0
        and weight.stride(1) == 1
        and weight.stride(0) == 4
        and (x.stride(0) * x.element_size()) % 8 == 0
        # Dynamo cannot trace data_ptr. The binding checks alignment at launch.
        and (_torch.compiler.is_compiling() or x.data_ptr() % 8 == 0)
    )


@patch(
    "vllm.model_executor.layers.mamba.ops.gdn_prefill_conv",
    "gdn_prefill_conv_supported",
    **_gdn_meta,
)
def gdn_prefill_conv_supported(x, weight, conv_states, head_k_dim, head_v_dim):
    if not current_platform.is_ppu():
        return _original_gdn(x, weight, conv_states, head_k_dim, head_v_dim)
    if _sail_ops is None or not _sail_ops.ensure_gdn_prefill_conv_initialized():
        return False
    return _ppu_gdn_tensors_supported(x, weight, conv_states, head_k_dim, head_v_dim)


@patch(
    "vllm.model_executor.layers.mamba.ops.gdn_prefill_conv",
    "_gdn_conv_cpp",
    **_gdn_meta,
)
def _gdn_conv_cpp(
    x,
    weight,
    conv_states,
    query_start_loc,
    cache_indices,
    has_initial_state,
    a,
    b,
    A_log,
    dt_bias,
    q,
    k,
    v,
    g,
    beta,
    num_k_heads,
    head_dim,
    output_g_exp,
    beta_scale,
    null_block_id,
):
    dispatch = _original_gdn_conv_cpp
    if (
        current_platform.is_ppu()
        and _sail_ops is not None
        and _sail_ops.ensure_gdn_prefill_conv_initialized()
    ):
        dispatch = _sail_ops.gdn_prefill_conv
    dispatch(
        x,
        weight,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        a,
        b,
        A_log,
        dt_bias,
        q,
        k,
        v,
        g,
        beta,
        num_k_heads,
        head_dim,
        output_g_exp,
        beta_scale,
        null_block_id,
    )


_consumer = sys.modules.get("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
if getattr(_consumer, "gdn_prefill_conv_supported", None) is _original_gdn:
    patch(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
        "gdn_prefill_conv_supported",
        **_gdn_meta,
    )(gdn_prefill_conv_supported)


@patch(
    "vllm._custom_ops",
    "hy_v4_ihc_boundary_supported",
    reason="HY V4 treats the PPU IHC boundary schema as a fused CUDA implementation.",
    remove_when="HY V4 checks for a device implementation or the fused boundary is ported to PPU.",
)
def hy_v4_ihc_boundary_supported(hc_mult, hidden_size):
    return not current_platform.is_ppu() and _original_ihc(hc_mult, hidden_size)

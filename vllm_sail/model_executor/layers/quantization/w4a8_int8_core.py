# SPDX-License-Identifier: Apache-2.0
"""Shared W4A8-INT8 building blocks for the two checkpoint layouts.

Both supported checkpoints are INT4-per-channel weights with INT8-per-token
activations; they differ only in how the expert weights are byte-ordered and
in which container dtype they are stored:

- ``mixed_precision_w4`` (``MixedPrecisionW4Config``): signed INT4 in an
  ``int8`` container, K32-group 2-byte transpose (T) order, acext-compatible.
- ``w4a8_int8`` (``W4A8Int8Config``): signed INT4 in a ``uint8`` container,
  portable plain order, DeepGemm-compatible.

Everything that is identical across the two layouts lives here as module-level
functions: config-field parsing and the int8-channelwise method used for dense
layers and for ignored / non-quantized experts. They are functions rather than a
shared base class so that each quantization method owns its own public type and
its own layout contract, instead of inheriting behaviour it does not describe.

The layout-dependent parts (packed container dtype, the ``T^-1`` preprocessing
decision and the modular-kernel assembly) stay in the two MoE method classes.
"""

from typing import TYPE_CHECKING, Any

import torch
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEQuantConfig,
    FusedMoEQuantDesc,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase,
    )

W4_WEIGHT_BITS = 4
PACK_FACTOR = 8 // W4_WEIGHT_BITS


def parse_w4_config_fields(
    cls: type, config: dict[str, Any]
) -> tuple[list[int] | None, list[str] | None, list[str] | None]:
    """Read the three checkpoint-declared fields both layouts share.

    Takes the calling config class so the lookup stays ``cls.get_from_keys_or``,
    exactly as each ``from_config`` did before: a subclass that narrows the
    field lookup keeps that narrowing. No free names, so the source locks can
    exec it without a vllm stub.
    """
    weight_block_size = cls.get_from_keys_or(config, ["weight_block_size"], None)
    ignored_layers = cls.get_from_keys_or(
        config, ["ignore", "ignored_layers", "modules_to_not_convert"], None
    )
    int8_channelwise_layers = cls.get_from_keys_or(
        config, ["int8_channelwise_layers"], None
    )
    return weight_block_size, ignored_layers, int8_channelwise_layers


def int8_channelwise_quant_method(
    layer: torch.nn.Module, prefix: str
) -> "QuantizeMethodBase":
    """INT8 weight / INT8 activation method for dense layers and skipped experts.

    Both checkpoints store dense layers and per-channel fp32 scales identically
    (verified against real checkpoint bytes), so the compressed-tensors
    description below is shared rather than duplicated per layout.
    """
    compressed_config = {
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": True,
                    "group_size": None,
                    "num_bits": 8,
                    "observer": None,
                    "observer_kwargs": {},
                    "strategy": "token",
                    "symmetric": True,
                    "type": "int",
                },
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": None,
                    "num_bits": 8,
                    "observer": "minmax",
                    "observer_kwargs": {},
                    "strategy": "channel",
                    "symmetric": True,
                    "type": "int",
                },
            }
        },
        "format": "int-quantized",
        "global_compression_ratio": None,
        "ignore": [],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    return CompressedTensorsConfig.from_config(compressed_config).get_quant_method(
        layer, prefix
    )


def build_w4a8_moe_quant_config(
    layer: torch.nn.Module,
) -> FusedMoEQuantConfig:
    """Quant description shared by both layouts: INT8 per-token activations.

    Declaring INT8 here is what turns on the fused INT8 dispatch: the DeepEP
    low-latency factory reads ``quant_dtype`` (== ``_a1.dtype``) and passes
    ``use_int8=True``, so the dispatch kernel quantizes the tokens it sends
    (channel-wise, scale == amax/127, one fp32 scale per token row) and ships
    ``int8`` + scales. The experts class consumes those directly, so no
    per-token quantization runs over the padded ``[E, BNT x EP, K]`` receive
    buffer. ``PER_TOKEN`` keeps ``block_shape`` None, i.e. channel-wise quant,
    which is exactly what ``int8_int4_m_grouped_gemm_nt_masked`` expects:
    ``[E, T, K]`` int8 with ``[E, T, 1]`` fp32 scales.
    """
    return FusedMoEQuantConfig(
        _a1=FusedMoEQuantDesc(dtype=torch.int8, shape=GroupShape.PER_TOKEN),
        _a2=FusedMoEQuantDesc(dtype=torch.int8, shape=GroupShape.PER_TOKEN),
        _w1=FusedMoEQuantDesc(
            dtype=None,
            shape=GroupShape.PER_CHANNEL,
            scale=layer.w13_weight_scale,
        ),
        _w2=FusedMoEQuantDesc(
            dtype=None,
            shape=GroupShape.PER_CHANNEL,
            scale=layer.w2_weight_scale,
        ),
    )

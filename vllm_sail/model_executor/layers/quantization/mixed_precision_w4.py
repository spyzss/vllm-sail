from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoeWeightScaleSupported,
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.layer import (
    FusedMoEConfig,
    RoutedExperts,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    should_ignore_layer,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.model_executor.utils import replace_parameter, set_weight_attrs

from vllm_sail.compat import fused_moe_use_batched
from vllm_sail.model_executor.layers.quantization.w4a8_int8_core import (
    PACK_FACTOR,
    W4_WEIGHT_BITS,
    build_w4a8_moe_quant_config,
    int8_channelwise_quant_method,
    parse_w4_config_fields,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

logger = init_logger(__name__)


class MixedPrecisionW4Config(QuantizationConfig):
    """Config class for W4 Mixed Precision quantization.

    This quantization method supports:
    - INT4 weights for expert layers (using TensorRT-LLM unpack)
    - Block INT8 for other layers
    - Mixed precision activation schemes
    """

    # Checkpoint expert-weight layout discriminator. The
    # mixed_precision_w4 checkpoint stores signed-INT4-in-int8 bytes in the
    # K32-group 2-byte transpose (T) order consumed by acext; the sibling
    # w4a8_int8 checkpoint (W4A8Int8Config) stores signed-INT4-in-uint8 bytes
    # in portable plain order consumed by DeepGemm. Verified against real
    # checkpoint bytes (layers.3 experts.0 gate/down, 4096/4096 value match).
    weight_layout = "acext_t_order"

    def __init__(
        self,
        weight_block_size: list[int] = None,
        ignored_layers: list[str] | None = None,
        int8_channelwise_layers: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.weight_block_size = weight_block_size
        self.ignored_layers = ignored_layers or []
        self.int8_channelwise_layers = int8_channelwise_layers or []

        # W4 quantization parameters: shared with the sibling layout
        self.weight_bits = W4_WEIGHT_BITS
        self.pack_factor = PACK_FACTOR

    @classmethod
    def get_name(cls) -> str:
        return "mixed_precision_w4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper"):
        if self.ignored_layers:
            self.ignored_layers = hf_to_vllm_mapper.apply_list(self.ignored_layers)
        if self.int8_channelwise_layers:
            self.int8_channelwise_layers = hf_to_vllm_mapper.apply_list(
                self.int8_channelwise_layers
            )

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MixedPrecisionW4Config":
        weight_block_size, ignored_layers, int8_channelwise_layers = (
            parse_w4_config_fields(cls, config)
        )
        return cls(
            weight_block_size=weight_block_size,
            ignored_layers=ignored_layers,
            int8_channelwise_layers=int8_channelwise_layers,
        )

    def get_int8_channelwise_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase:
        return int8_channelwise_quant_method(layer, prefix)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            if should_ignore_layer(
                prefix,
                ignore=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            if self.weight_block_size is not None:
                raise NotImplementedError
            else:
                return self.get_int8_channelwise_quant_method(layer, prefix)
        elif isinstance(layer, RoutedExperts):
            if is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            if should_ignore_layer(
                prefix,
                ignore=self.int8_channelwise_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return self.get_int8_channelwise_quant_method(layer, prefix)
            logger.info_once("Using PPU W4AInt8MoEMethod")
            return W4AInt8MoEMethod(self, layer.moe_config)
        return None


class W4AInt8MoEMethod(FusedMoEMethodBase):
    """MoE method for W4 quantization.
    Supports INT4 weights for expert layers with TensorRT-LLM unpacking.
    """

    def __init__(self, quant_config: MixedPrecisionW4Config, moe: FusedMoEConfig):
        super().__init__(moe)
        self.quant_config = quant_config
        self.ep_size = moe.ep_size
        self.ep_rank = moe.ep_rank
        # PPU MODIFICATION: begin — MK-only attributes must NOT exist on the
        # legacy path. Upstream FusedMoEMethodBase.is_monolithic does
        # `if self.moe_kernel is None: if hasattr(self, "experts_cls"):
        # return self.experts_cls.is_monolithic()`. Initialising experts_cls=None
        # unconditionally makes hasattr True and crashes legacy (non-DeepEP)
        # deployments with None.is_monolithic(). Only create backend/experts_cls
        # when the MK path is actually assembled. moe_kernel itself is owned by
        # the base __init__ (None), so it is intentionally not touched here.
        if self._mk_enabled():
            # Resolve after plugin installation, never capture an unpatched
            # oracle callable while quantization configs are being registered.
            from vllm.model_executor.layers.fused_moe.oracle import w4a8_int8 as oracle
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                kInt4W4A8StaticChannelSym,
                kInt8DynamicTokenSym,
            )

            self.backend, self.experts_cls = oracle.select_w4a8_int8_moe_backend(
                config=self.moe,
                weight_key=kInt4W4A8StaticChannelSym,
                activation_key=kInt8DynamicTokenSym,
                weight_layout=self.quant_config.weight_layout,
            )
        # PPU MODIFICATION: end

    def _mk_enabled(self) -> bool:
        """Whether to assemble the modular-kernel path (DeepEP low-latency).

        Eligibility comes from config fields that are already fixed when
        FusedMoEConfig is built, so it never depends on
        get_current_vllm_config() being available at RoutedExperts construction
        time. Non-DeepEP deployments keep the original direct-acext path.
        use_batched_activation_format moved from FusedMoEParallelConfig
        (vLLM <=0.33) to FusedMoEConfig (>=0.34); read it through the compat
        helper so both homes work.

        The portable plain-order layout is served by its own method class
        (W4A8Int8MoEMethod), which always assembles the modular kernel; this
        class only handles the acext T-order checkpoint.
        """
        return (
            self.moe.moe_parallel_config.use_deepep_ll_kernels
            and fused_moe_use_batched(self.moe)
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # This method only serves the T-order checkpoint, which stores
        # signed-INT4 bytes in an int8 container. The portable plain-order
        # checkpoint uses uint8 and has its own method class
        # (W4A8Int8MoEMethod); shapes and per-channel fp32 scales are
        # identical across the two layouts.
        packed_dtype = torch.int8
        # INT4 packed weights for w13 (gate_up_proj) - column parallel
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.quant_config.pack_factor,
                dtype=packed_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        # INT4 packed weights for w2 (down_proj) - row parallel
        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.quant_config.pack_factor,
                dtype=packed_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts, 2 * intermediate_size_per_partition, 1, dtype=torch.float32
            ),
            requires_grad=False,
        )
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(num_experts, hidden_size, 1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.CHANNEL.value}
        )
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        layer.w13_input_scale = None
        layer.w2_input_scale = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """for quant model with acext a8w4 preprocessing"""
        if not self._mk_enabled():
            # Legacy direct-acext path: byte-preserving view relabel, unchanged.
            w13_weight = layer.w13_weight
            w13_weight_shape = w13_weight.shape
            w13_weight = w13_weight.view(
                w13_weight_shape[0],
                w13_weight_shape[2] * self.quant_config.pack_factor,
                w13_weight_shape[1] // self.quant_config.pack_factor,
            )
            # [E, hidden_size, 2 * intermediate // 2]
            layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)

            w2_weight = layer.w2_weight
            w2_weight_shape = w2_weight.shape
            w2_weight = w2_weight.view(
                w2_weight_shape[0],
                w2_weight_shape[2] * self.quant_config.pack_factor,
                w2_weight_shape[1] // self.quant_config.pack_factor,
            )
            # [E, intermediate, hidden_size // 2]
            layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
            return

        from vllm.model_executor.layers.fused_moe.oracle import w4a8_int8 as oracle

        # MK path: the PPU branch of the patched conversion is a pass-through
        # that preserves the checkpoint's packed [E, N, K/2] int8 shape and the
        # 6-tuple contract. The selected experts class then applies its own
        # weight transform (native: uint8 view + preprocess_a8w4_weight;
        # fallback: the legacy acext view relabel).
        (
            w13,
            w2,
            w13_scale,
            w2_scale,
            _unused1,
            _unused2,
        ) = oracle.convert_to_w4a8_int8_moe_format(
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            group_size=-1,
        )
        # Keep the original parameter names: the modular kernel reads
        # layer.w13_weight / layer.w2_weight, so introducing new names here
        # would leave the kernel on stale tensors.
        replace_parameter(layer, "w13_weight", w13)
        replace_parameter(layer, "w2_weight", w2)
        replace_parameter(layer, "w13_weight_scale", w13_scale)
        replace_parameter(layer, "w2_weight_scale", w2_scale)

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.moe_quant_config is not None
        self.moe_kernel = oracle.make_w4a8_int8_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
            weight_layout=self.quant_config.weight_layout,
        )
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        if not self._mk_enabled():
            return None
        # The INT8 activation declaration that enables the fused INT8 dispatch
        # is shared with the plain-order layout; see the core module.
        return build_w4a8_moe_quant_config(layer)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None",
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.moe_kernel is not None:
            return self.moe_kernel.apply(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                expert_map=layer.expert_map,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

        from vllm_sail.utils.acext import load_acext

        load_acext()
        from acext import (
            fusedmoe_wrapper,
            get_enum_from_booleans,
            pad_to_multiple_of_16,
        )

        assert layer.activation == MoEActivation.SILU, (
            f"Only SiLU activation is supported, not {layer.activation}."
        )

        output = torch.empty_like(x)
        expanded_source_row_to_dest_size = pad_to_multiple_of_16(
            num_tokens=x.shape[0], topk=topk_ids.shape[1]
        )
        Q_type = get_enum_from_booleans(
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            use_fp8_w8a16=False,
            use_int8_w4a8=True,
        )

        fusedmoe_wrapper(
            x,
            layer.w13_weight,
            layer.w2_weight,
            topk_weights,
            topk_ids,
            output,
            expanded_source_row_to_dest_size,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            None,
            None,
            None,
            None,
            self.ep_rank,
            self.ep_size,
            Q_type,
        )

        return output

# SPDX-License-Identifier: Apache-2.0
"""PPU patch: sequence parallelism with pipeline parallelism for Kimi K3.1.

On by default (``VLLM_SAIL_KIMI_K3_SP_WITH_PP=1``, a ``vllm_sail.envs`` bool;
``VLLM_PPU_KIMI_K3_SP_WITH_PP`` is its legacy alias; set ``0`` to restore
upstream). With the flag off, or with PP == 1, the ``__init__`` and ``forward``
replacements delegate verbatim to upstream, so those paths are unchanged.

Upstream disables SP whenever PP > 1 (the ``pipeline_parallel_size == 1`` term
in ``KimiLinearModel.__init__``'s SP gate) and asserts in
``KimiLinearModel.forward`` that SP and PP never meet. With TP8+EP8+PP2 the
layer boundary therefore runs the full-token layout: every decoder layer ends
in an o_proj tensor-parallel AllReduce that synchronises all 8 ranks, so EP
routing imbalance (MegaMoE scatter_reduce 2838-3009us per rank in the 1202
in100k trace) is absorbed into AllReduce desync on every layer (68.3% of comm
time in the vllm report, vs sglang CP8's 5.2%), while attn_res, shared-expert
and router work is replicated 8x.

The boundary contract PP needs is the one DeepSeek V3.2's MoE-local
sequence parallel already meets in this tree: keep the token shard inside
the stage and all-gather only at the stage boundary, because "PP send/recv
needs full-token, TP-replicated tensors". (DSv32's residual-stream SP is
still PP-gated and folds its residual into one boundary tensor; this patch
goes further by carrying the residual stream itself, 2-D or the 3-D attn_res
bank, across the boundary.) This patch imports the pattern into Kimi K3.1:

1. ``KimiLinearModel.__init__``: when the env flag is on (default) and every
   other SP condition holds, build with ``pipeline_parallel_size`` temporarily
   seen as 1 so upstream's SP gate clears. The temporary only feeds the gate and
   a handful of constructor-time branches; the layer split comes from
   ``get_pp_group()`` (the distributed world, already initialised), and the
   real value is restored in a ``finally``.
2. ``KimiLinearModel.forward`` (SP active): non-first PP ranks shard the
   incoming full-token ``hidden_states``/``residual`` from
   ``IntermediateTensors`` (upstream asserts here); non-last ranks
   all-gather ``hidden_states`` (plus ``prefix_sum`` and each aux hidden
   state) and ``residual`` back to the full-token TP-replicated tensors the
   generic PP send expects. ``residual`` crossing the boundary is 3-D
   (``[T, num_blocks, H]``, the attn_res bank) so it is flattened to 2-D for
   the gather and restored afterwards. The Send payload size is unchanged;
   the generic PP machinery is untouched.
3. No decoder-layer change: with SP active the layer's o_proj is built with
   ``reduce_results=False`` and every step must run the SP body (AG before
   attention, RS after o_proj). The model-level forward therefore shards
   *every* batch including small decodes; padded AG/RS on decode steps is
   the accepted cost of this first version (decode profiling is a separate
   concern -- this patch targets prefill).

Not modified: MoE (MegaMoE already satisfies the SP contract,
``max_num_tokens=cdiv(..., tp)``), ShardQ (orthogonal: attention-internal
Ulysses exchange; it receives the AG'd full-token tensor), the last-rank
epilogue (upstream already gathers), and MTP (``mtp.py``'s SP branch follows
the block's gate and runs on the full-token draft input, as upstream).

Verified plan: gsm8k + long-prompt parity against the unpatched server, then
the in100k con1 prefill trace -- watch Comm_Summary (101.4ms baseline),
AllReduce desync (68.3% baseline) and the attn_res/native percentages.
"""

from __future__ import annotations

import torch
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.sequence import IntermediateTensors
from vllm_sail import envs as sail_envs
from vllm_sail.patch.utils import patch

import vllm.models.kimi_k3.nvidia.model as _model

logger = init_logger(__name__)

_MODULE = _model.__name__

# Captured before any patch is installed (kda.py convention), so the wrappers
# below delegate to the real upstream bodies, not to themselves.
_upstream_model_init = _model.KimiLinearModel.__init__
_upstream_model_forward = _model.KimiLinearModel.forward

_ENV_KEY = "VLLM_SAIL_KIMI_K3_SP_WITH_PP"
_META = dict(
    reason=(
        "With TP+EP+PP the Kimi K3.1 layer boundary degenerates to a "
        "full-token o_proj AllReduce per layer, a TP-wide barrier that turns "
        "EP routing imbalance into desync (68.3% of comm time on the 1202 "
        "in100k trace) while attention-residual, shared-expert and router "
        "work is replicated 8x. Upstream's only reason to disable SP under "
        "PP was the stage boundary's full-token tensors; DeepSeek V3.2 in "
        "the same tree solves that by all-gathering at the boundary. On by "
        "default via VLLM_SAIL_KIMI_K3_SP_WITH_PP (set 0 to restore "
        "upstream); when disabled every replacement delegates verbatim to "
        "upstream."
    ),
    remove_when=(
        "upstream Kimi K3 supports sequence parallelism with "
        "pipeline_parallel_size > 1 (sharding intermediate tensors on "
        "non-first ranks and all-gathering at the PP boundary)."
    ),
)


def _sp_with_pp() -> bool:
    return bool(getattr(sail_envs, "VLLM_SAIL_KIMI_K3_SP_WITH_PP", False))


def _init(
    self,
    *,
    vllm_config,
    prefix: str = "",
) -> None:
    parallel_config = vllm_config.parallel_config
    if _sp_with_pp() and parallel_config.pipeline_parallel_size > 1:
        use_mega_moe = vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe"
        if (
            parallel_config.enable_expert_parallel
            and parallel_config.tensor_parallel_size > 1
            and (use_mega_moe or parallel_config.data_parallel_size > 1)
        ):
            # Clear only the gate's PP term for the constructor call. The
            # layer split comes from get_pp_group() (the distributed world),
            # not from this object, so the temporary cannot move layers.
            # Relies on ParallelConfig being a non-frozen pydantic dataclass
            # without validate_assignment; either would raise here.
            real_pp = parallel_config.pipeline_parallel_size
            try:
                parallel_config.pipeline_parallel_size = 1
                _upstream_model_init(
                    self, vllm_config=vllm_config, prefix=prefix
                )
            finally:
                parallel_config.pipeline_parallel_size = real_pp
            logger.info_once(
                "Kimi K3.1 SP enabled with PP=%d (%s).",
                real_pp,
                _ENV_KEY,
            )
            return
    _upstream_model_init(self, vllm_config=vllm_config, prefix=prefix)


def _gather_residual(residual: torch.Tensor, full_num_tokens: int) -> torch.Tensor:
    """All-gather the boundary residual, 2-D or the 3-D attn_res bank.

    ``sp_all_gather`` gathers along dim 0 and requires 2-D input, so the 3-D
    bank ``[T, num_blocks, H]`` is flattened, gathered and restored.
    """
    shape = residual.shape
    flat = residual.reshape(shape[0], -1)
    gathered = sp_all_gather(flat)[:full_num_tokens]
    return gathered.reshape(full_num_tokens, *shape[1:])


# Verbatim copy of upstream KimiLinearModel.forward (vLLM 0.35.0 base) with
# the two "SP is not supported with PP" asserts replaced; re-diff against
# upstream whenever its SP / attn_res / aux-capture code moves.
def _model_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None = None,
    inputs_embeds: torch.Tensor | None = None,
    **kwargs,
):
    pp_group = get_pp_group()
    # SP under PP > 1 only exists when this patch's __init__ turned it on, i.e.
    # with the flag on (default). Every other configuration (flag off, or
    # PP == 1 where upstream supports SP natively) delegates verbatim to
    # upstream.
    if not self.use_sequence_parallel or pp_group.world_size < 2:
        return _upstream_model_forward(
            self,
            input_ids,
            positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    is_first = pp_group.is_first_rank
    is_last = pp_group.is_last_rank
    full_num_tokens = positions.shape[0]

    if is_first:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None
    else:
        assert intermediate_tensors is not None
        hidden_states = intermediate_tensors["hidden_states"]
        residual = intermediate_tensors["residual"]
    assert hidden_states is not None

    from vllm import envs
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )
    from vllm.models.common.ops.sequence_parallel import sp_padding_mask

    # Upstream's SP entry, minus the PP asserts, on every rank. The padding
    # mask is re-sharded on non-first stages too, while hidden_states is still
    # full-token (sp_padding_mask reads its row count): otherwise stage >= 1's
    # MoE mask is the head of the full-batch mask and the SP / CUDA-graph pad
    # rows of its shard are routed as real tokens instead of skipped.
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        forward_context = get_forward_context()
        forward_context.is_padding = sp_padding_mask(
            forward_context.is_padding, hidden_states
        )
    hidden_states = sp_shard(hidden_states)
    if not is_first:
        # FIX (upstream asserts residual is None here): shard the incoming
        # full-token residual. The attn_res bank build below copies from the
        # sharded residual, and every row of the bank is independent, so the
        # block_write_idx / prev_valid_blocks bookkeeping is unchanged.
        residual = sp_shard(residual.reshape(full_num_tokens, -1)).reshape(
            -1, *residual.shape[1:]
        )

    aux_hidden_states: list[torch.Tensor] = []
    if is_first and self.start_layer in self.aux_hidden_state_layers:
        if self.use_attn_res or residual is None:
            aux_hidden_states.append(hidden_states)
        else:
            aux_hidden_states.append(hidden_states + residual)

    prefix_sum = None
    if self.use_attn_res:
        block_residual = hidden_states.new_empty(
            hidden_states.size(0),
            self.num_attn_res_blocks,
            hidden_states.size(1),
        )
        if residual is not None:
            block_residual[:, : residual.size(1), :].copy_(residual)
        prefix_sum = hidden_states
        hidden_states = None
        residual = block_residual

    for layer_idx, layer in enumerate(
        self.layers[self.start_layer : self.end_layer],
        start=self.start_layer,
    ):
        hidden_states, prefix_sum, residual = layer(
            positions=positions,
            hidden_states=hidden_states,
            prefix_sum=prefix_sum,
            residual=residual,
        )
        if (layer_idx + 1) in self.aux_hidden_state_layers:
            if self.use_attn_res:
                assert prefix_sum is not None
                assert residual is not None
                aux_hidden_state = self._capture_aux_hidden_stream(
                    layer_idx, prefix_sum, hidden_states, residual
                )
            else:
                assert residual is not None
                aux_hidden_state = hidden_states + residual
            aux_hidden_states.append(aux_hidden_state)

    assert hidden_states is not None
    assert residual is not None
    if not is_last:
        # FIX (upstream asserts "not self.use_sequence_parallel" here):
        # gather back to the full-token, TP-replicated tensors the generic
        # PP send expects (the DeepSeek V3.2 boundary pattern).
        if prefix_sum is not None:
            hidden_states = hidden_states + prefix_sum
        if aux_hidden_states:
            hidden_size = hidden_states.shape[-1]
            packed = torch.cat([hidden_states, *aux_hidden_states], dim=-1)
            packed = sp_all_gather(packed)[:full_num_tokens]
            # split() views stride the gathered buffer; the NCCL PP send
            # (isend_tensor_dict) passes tensors to torch.distributed.isend
            # as-is, so hand it dense tensors.
            hidden_states, *aux_hidden_states = [
                t.contiguous() for t in packed.split(hidden_size, dim=-1)
            ]
        else:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        residual = _gather_residual(residual, full_num_tokens)
        return IntermediateTensors(
            {
                "hidden_states": hidden_states,
                "residual": residual,
                **self.pack_local_aux_hidden_states(aux_hidden_states),
            }
        )

    # Last rank: upstream tail, already SP-aware.
    if self.use_attn_res:
        assert prefix_sum is not None
        hidden_states = _model.attn_res(
            prefix_sum,
            hidden_states,
            residual,
            self.output_attn_res_norm.weight,
            self.output_attn_res_proj.weight.squeeze(0),
            None,
            num_blocks=self.num_attn_res_blocks,
            block_write_idx=-1,
            eps=self.output_attn_res_norm.variance_epsilon,
            output_norm_eps=0.0,
        )
    else:
        hidden_states = hidden_states + residual

    if aux_hidden_states:
        hidden_size = hidden_states.shape[-1]
        packed_hidden_states = torch.cat(
            [hidden_states, *aux_hidden_states], dim=-1
        )
        packed_hidden_states = sp_all_gather(packed_hidden_states)
        packed_hidden_states = packed_hidden_states[:full_num_tokens]
        # Dense tensors, matching the PP-boundary branch: the MTP shared
        # head and downstream consumers may assume a contiguous layout.
        hidden_states, *aux_hidden_states = [
            t.contiguous() for t in packed_hidden_states.split(
                hidden_size, dim=-1
            )
        ]
    else:
        hidden_states = sp_all_gather(hidden_states)
        hidden_states = hidden_states[:full_num_tokens]

    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states


patch(_MODULE, "KimiLinearModel.__init__", **_META)(_init)
patch(_MODULE, "KimiLinearModel.forward", **_META)(_model_forward)

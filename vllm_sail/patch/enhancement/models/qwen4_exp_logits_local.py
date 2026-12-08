# SPDX-License-Identifier: Apache-2.0
"""Teach Qwen4Exp about batch-sharded sampling on the 0.34 pin.

``--enable-batch-sharded-sampling`` (vLLM PR #50465) shards the sampling
batch across tensor-parallel ranks and asks the served model for
``compute_logits_local()`` instead of the gather-based
``compute_logits()``. The 0.34 pin ships the flag, but
``Qwen4ExpForCausalLM`` never learned the method: the served wrapper
resolves it while its language model does not, and serving dies with
``AttributeError: 'Qwen4ExpForCausalLM' object has no attribute
'compute_logits_local'``.

Upstream fix vLLM PR #61018 (open at the time of writing) adds the same
three lines as Qwen3.5, MiniMax-M3 and GPT-OSS: the logits processor is
simply invoked with ``skip_gather=True`` so each rank keeps only its
vocab shard. This patch ports that method ahead of the pin advance.

The method probe doubles as the version gate: once the pin carries
upstream #61018 (or an equivalent), ``compute_logits_local`` already
exists on the class and the install returns early.
"""

from __future__ import annotations

from vllm.models.qwen4_exp.nvidia import model as _qwen4_exp_model

from vllm_sail.patch.utils import PATCH_REGISTRY, PatchRecord

_AFFECTED = ">=0.34.0,<0.36.0"
_CLS = _qwen4_exp_model.Qwen4ExpForCausalLM

_REASON = (
    "--enable-batch-sharded-sampling requires the served model to expose "
    "compute_logits_local (PR #50465); Qwen4ExpForCausalLM on the 0.34 pin "
    "lacks the method, so enabling the flag crashes at first sample."
)
_REMOVE_WHEN = (
    "The vLLM pin advances past upstream PR #61018 ([Bugfix][Model] "
    "Qwen4Exp: implement compute_logits_local for batch-sharded sampling), "
    "which adds the method to Qwen4ExpForCausalLM."
)


def install() -> None:
    """Add ``compute_logits_local`` to ``Qwen4ExpForCausalLM``.

    The attribute probe doubles as the version gate: 0.36+ installs that
    already carry upstream #61018 return early, so nothing is double
    installed when the pin advances.
    """
    if hasattr(_CLS, "compute_logits_local"):
        return

    def _compute_logits_local(self, hidden_states):
        """Compute this rank's logits shard without the TP gather."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    _compute_logits_local.__name__ = "compute_logits_local"

    setattr(_CLS, "compute_logits_local", _compute_logits_local)
    PATCH_REGISTRY.append(
        PatchRecord(
            target=(
                "vllm.models.qwen4_exp.nvidia.model.Qwen4ExpForCausalLM"
                ".compute_logits_local"
            ),
            reason=_REASON,
            affected_versions=_AFFECTED,
            remove_when=_REMOVE_WHEN,
            kind="value",
            was_missing=True,
        )
    )


install()

# SPDX-License-Identifier: Apache-2.0
"""Accept ``qwen4_moe`` checkpoints (Qwen4-35B-A3B v1.0) on the 0.34 pin.

The Qwen4-35B-A3B v1.0 checkpoints ship a config whose ``model_type`` is
``qwen4_moe`` and whose ``architectures`` is
``Qwen4MoeForConditionalGeneration``, while the vLLM 0.34 pin only knows
``qwen4_exp`` / ``Qwen4ExpForConditionalGeneration``. Upstream added the
Qwen4 MoE alias in vLLM PR #71659 as a thin adapter on top of the existing
Qwen4Exp implementation: the nested ``text_config`` / ``vision_config``
``model_type`` strings are rewritten to ``qwen4_exp_*`` and the top-level
type to ``qwen4_exp`` before ``Qwen4ExpConfig`` parses the dict, and the
architecture maps to the same model class.

This patch ports the three Python-side pieces of that PR ahead of the pin
advance:

* ``HFConfigParser.parse`` rewrites a ``qwen4_moe`` config dict in place and
  parses it through ``Qwen4ExpConfig``. Any other model type passes through
  to the captured upstream parser unchanged.
* ``ModelRegistry`` gains ``Qwen4MoeForConditionalGeneration`` pointing at
  ``vllm.models.qwen4_exp`` (a lazy-registered entry mirroring the upstream
  registry line).
* ``MODELS_CONFIG_MAP`` gains the same architecture mapped to
  ``Qwen4ExpForConditionalGenerationConfig``.

The registry/map entries are plain dict additions rather than
``@patch``/``patch_value`` targets: both are plain module-level dicts the
patch framework cannot replace wholesale, so the additions are recorded
directly in ``PATCH_REGISTRY`` with full metadata. vLLM 0.35+ installs
return early — upstream #71659 already registers the architecture, and the
early return's import probe doubles as the version gate.
"""

from __future__ import annotations

from vllm.model_executor.models import config as _models_config
from vllm.model_executor.models import registry as _models_registry
from vllm.transformers_utils.config import HFConfigParser

from vllm_sail.patch.utils import PATCH_REGISTRY, PatchRecord

_AFFECTED = ">=0.34.0,<0.35.0"
_ARCH = "Qwen4MoeForConditionalGeneration"

_REASON_PARSE = (
    "Qwen4-35B-A3B v1.0 checkpoints declare model_type 'qwen4_moe'; the 0.34 "
    "pin only parses 'qwen4_exp', so serving one fails at config load."
)
_REASON_REG = (
    "Qwen4-35B-A3B v1.0 checkpoints declare architecture "
    "'Qwen4MoeForConditionalGeneration', which the 0.34 pin does not "
    "register; the model is the existing Qwen4Exp implementation."
)
_REMOVE_WHEN = (
    "The vLLM pin advances past upstream PR #71659 ([Model] Add Qwen4 MoE, "
    "merged 2026-12-04), which adds the qwen4_moe config adapter and "
    "registers Qwen4MoeForConditionalGeneration."
)


def install() -> None:
    """Port the upstream qwen4_moe alias onto the 0.34 pin.

    The registry probe doubles as the version gate: vLLM 0.35+ installs
    already carry the entry from upstream #71659 and return early, so
    nothing is double installed when the pin advances.
    """
    if _ARCH in _models_registry.ModelRegistry.models:
        return

    _original_parse = HFConfigParser.parse

    def _parse(self, model, trust_remote_code: bool, *args, **kwargs):
        """Rewrite ``qwen4_moe`` configs, then parse as ``Qwen4ExpConfig``.

        Mirrors the upstream #71659 adapter: nested ``text_config`` /
        ``vision_config`` model types become ``qwen4_exp_*`` and the
        top-level type becomes ``qwen4_exp``, after which the pinned
        ``Qwen4ExpConfig`` parses the dict natively.
        """
        try:
            from transformers import PreTrainedConfig

            config_dict, _ = PreTrainedConfig.get_config_dict(
                model, **kwargs
            )
        except Exception:
            return _original_parse(self, model, trust_remote_code, *args, **kwargs)
        if not isinstance(config_dict, dict) or (
            config_dict.get("model_type") != "qwen4_moe"
        ):
            return _original_parse(self, model, trust_remote_code, *args, **kwargs)

        for section in ("text", "vision"):
            if f"{section}_config" in config_dict:
                config_dict[f"{section}_config"]["model_type"] = (
                    f"qwen4_exp_{section}"
                )
        config_dict["model_type"] = "qwen4_exp"
        kwargs.setdefault("name_or_path", str(model))
        from transformers import Qwen4ExpConfig

        config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)
        return config_dict, config

    # --- 1. HFConfigParser.parse ------------------------------------------

    HFConfigParser.parse = _parse
    PATCH_REGISTRY.append(
        PatchRecord(
            target="vllm.transformers_utils.config.HFConfigParser.parse",
            reason=_REASON_PARSE,
            affected_versions=_AFFECTED,
            remove_when=_REMOVE_WHEN,
            kind="class",
            was_missing=False,
        )
    )

    # --- 2. ModelRegistry entry ---------------------------------------------

    _models_registry.ModelRegistry.models[_ARCH] = (
        _models_registry._LazyRegisteredModel(
            module_name="vllm.models.qwen4_exp",
            class_name="Qwen4ExpForConditionalGeneration",
        )
    )
    PATCH_REGISTRY.append(
        PatchRecord(
            target=(
                "vllm.model_executor.models.registry.ModelRegistry"
                f".models[{_ARCH!r}]"
            ),
            reason=_REASON_REG,
            affected_versions=_AFFECTED,
            remove_when=_REMOVE_WHEN,
            kind="value",
            was_missing=True,
        )
    )

    # --- 3. MODELS_CONFIG_MAP entry ------------------------------------------

    if _ARCH not in _models_config.MODELS_CONFIG_MAP:
        _models_config.MODELS_CONFIG_MAP[_ARCH] = (
            _models_config.Qwen4ExpForConditionalGenerationConfig
        )
    PATCH_REGISTRY.append(
        PatchRecord(
            target=(
                "vllm.model_executor.models.config.MODELS_CONFIG_MAP"
                f"[{_ARCH!r}]"
            ),
            reason=_REASON_REG,
            affected_versions=_AFFECTED,
            remove_when=_REMOVE_WHEN,
            kind="value",
            was_missing=True,
        )
    )

install()

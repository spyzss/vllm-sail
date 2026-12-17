# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for native PPU GDN prefill conv registration and dispatch."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from tests.support.modules import load_patch
from vllm_sail.native import plugin_manifest

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeTensor:
    """Minimal Tensor stand-in for CPU-only guard/dispatch unit tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: str = "bf16",
        is_cuda: bool = True,
        device: str = "cuda:0",
        strides: tuple[int, ...] | None = None,
        elem_size: int = 2,
        ptr: int = 0x1000,
    ) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        self._elem_size = elem_size
        self._ptr = ptr
        if strides is None:
            st = [1] * len(shape)
            for i in range(len(shape) - 2, -1, -1):
                st[i] = st[i + 1] * max(shape[i + 1], 1)
            self._strides = tuple(st)
        else:
            self._strides = tuple(strides)

    def dim(self) -> int:
        return len(self.shape)

    def size(self, i: int) -> int:
        return self.shape[i]

    def stride(self, i: int) -> int:
        return self._strides[i]

    def element_size(self) -> int:
        return self._elem_size

    def data_ptr(self) -> int:
        return self._ptr


def test_plugin_manifest_registers_gdn_prefill_conv_sources() -> None:
    extensions = {ext.name: ext for ext in plugin_manifest.load()}
    core = extensions["_C"]
    assert "csrc/plugin/mamba/gdn_prefill_conv.hg" in core.device_sources
    assert "csrc/plugin/mamba/gdn_prefill_conv_ops.cpp" in core.bindings


def test_custom_ops_gdn_prefill_conv_init_and_forward(monkeypatch) -> None:
    registered: list[str] = []
    recorded_args: list[tuple] = []

    def register_fake(op_name: str):
        def decorator(fn):
            registered.append(op_name)
            return fn

        return decorator

    fake_ns = types.SimpleNamespace(
        gdn_prefill_conv=lambda *args: recorded_args.append(args),
    )
    fake_torch = types.SimpleNamespace(
        Tensor=object,
        compiler=types.SimpleNamespace(is_compiling=lambda: False),
        _C=types.SimpleNamespace(
            _dispatch_has_kernel_for_dispatch_key=lambda name, key: (
                name == "_ppu_C::gdn_prefill_conv" and key == "CUDA"
            ),
        ),
        ops=types.SimpleNamespace(_ppu_C=fake_ns),
        library=types.SimpleNamespace(register_fake=register_fake),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm_sail._C", types.ModuleType("vllm_sail._C"))

    custom_ops = _load_module("_test_custom_ops_gdn", "vllm_sail/_custom_ops.py")
    fake_torch.compiler.is_compiling = lambda: True
    assert custom_ops.ensure_gdn_prefill_conv_initialized() is False
    assert not registered
    fake_torch.compiler.is_compiling = lambda: False
    assert custom_ops.ensure_gdn_prefill_conv_initialized() is True
    fake_torch.compiler.is_compiling = lambda: True
    assert registered == ["_ppu_C::gdn_prefill_conv"]
    # Second call fast-paths via cached boolean and does not re-register.
    assert custom_ops.ensure_gdn_prefill_conv_initialized() is True
    assert len(registered) == 1

    sentinel_args = tuple(range(20))
    custom_ops.gdn_prefill_conv(*sentinel_args)
    assert recorded_args == [sentinel_args]


def test_custom_ops_gdn_prefill_conv_missing_returns_false(monkeypatch) -> None:
    fake_torch = types.SimpleNamespace(
        Tensor=object,
        compiler=types.SimpleNamespace(is_compiling=lambda: False),
        ops=types.SimpleNamespace(_ppu_C=types.SimpleNamespace()),
        library=types.SimpleNamespace(register_fake=lambda name: lambda fn: fn),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "vllm_sail._C", raising=False)

    custom_ops = _load_module(
        "_test_custom_ops_gdn_missing", "vllm_sail/_custom_ops.py"
    )
    assert custom_ops.ensure_gdn_prefill_conv_initialized() is False
    fake_torch.ops._ppu_C.gdn_prefill_conv = object()
    fake_torch._C = types.SimpleNamespace(
        _dispatch_has_kernel_for_dispatch_key=lambda name, key: False,
    )
    assert custom_ops.ensure_gdn_prefill_conv_initialized() is False


def test_native_prefill_probes_tensor_guards_and_dispatch(modules) -> None:
    platform = types.SimpleNamespace(ppu=True)
    ready = {"ok": True}
    dispatched: list[tuple[str, tuple]] = []

    compiler = types.SimpleNamespace(is_compiling=lambda: False)
    modules(
        "torch",
        compiler=compiler,
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
    )
    modules(
        "vllm.platforms",
        current_platform=types.SimpleNamespace(is_ppu=lambda: platform.ppu),
    )
    provider = modules(
        "vllm.model_executor.layers.mamba.ops.gdn_prefill_conv",
        gdn_prefill_conv_supported=lambda x, w, s, k, v: False,
        _gdn_conv_cpp=lambda *args: dispatched.append(("upstream", args)),
    )
    modules(
        "vllm._custom_ops",
        hy_v4_ihc_boundary_supported=lambda mult, size: True,
    )
    modules(
        "vllm_sail._custom_ops",
        ensure_gdn_prefill_conv_initialized=lambda: ready["ok"],
        gdn_prefill_conv=lambda *args: dispatched.append(("ppu", args)),
    )

    load_patch("vllm_sail/patch/enhancement/native_prefill_probes.py")

    dim = (2 * 4 + 8) * 128  # H=4, HV=8, D=128 -> 2048
    x = _FakeTensor((32, dim), dtype="bf16", strides=(dim + 1024, 1))
    w = _FakeTensor((dim, 4), dtype="bf16")
    state_ds = _FakeTensor((16, dim, 3), dtype="bf16")
    state_sd = _FakeTensor((16, dim, 6), dtype="bf16", strides=(6 * dim, 1, dim))

    # Supported DS and SD layouts pass even when upstream probe returns False
    # (e.g. when _C::gdn_prefill_conv is absent).
    assert provider.gdn_prefill_conv_supported(x, w, state_ds, 128, 128) is True
    assert provider.gdn_prefill_conv_supported(x, w, state_sd, 128, 128) is True

    # Unsupported constraints return False cleanly.
    assert provider.gdn_prefill_conv_supported(x, w, state_ds, 64, 128) is False
    assert (
        provider.gdn_prefill_conv_supported(
            _FakeTensor((32, dim), dtype="fp16"), w, state_ds, 128, 128
        )
        is False
    )
    assert (
        provider.gdn_prefill_conv_supported(
            _FakeTensor((32, dim), dtype="bf16", is_cuda=False),
            w,
            state_ds,
            128,
            128,
        )
        is False
    )
    assert (
        provider.gdn_prefill_conv_supported(
            _FakeTensor((32, dim), dtype="bf16", ptr=0x1002), w, state_ds, 128, 128
        )
        is False
    )
    assert (
        provider.gdn_prefill_conv_supported(
            _FakeTensor((32, dim), dtype="bf16", strides=(dim + 2, 1)),
            w,
            state_ds,
            128,
            128,
        )
        is False
    )
    assert (
        provider.gdn_prefill_conv_supported(
            x, _FakeTensor((dim, 3), dtype="bf16"), state_ds, 128, 128
        )
        is False
    )
    assert (
        provider.gdn_prefill_conv_supported(
            x, w, _FakeTensor((16, dim, 2), dtype="bf16"), 128, 128
        )
        is False
    )

    other = _FakeTensor((dim, 4), device="cuda:1")
    assert not provider.gdn_prefill_conv_supported(x, other, state_ds, 128, 128)
    assert not provider.gdn_prefill_conv_supported(x, w, None, 128, 128)

    compiler.is_compiling = lambda: True
    x.data_ptr = lambda: pytest.fail("data_ptr cannot run in a fullgraph trace")
    assert provider.gdn_prefill_conv_supported(x, w, state_sd, 128, 128)

    # Dispatch goes to PPU when ready, upstream when unavailable or non-PPU.
    args = tuple(range(20))
    provider._gdn_conv_cpp(*args)
    assert dispatched == [("ppu", args)]

    dispatched.clear()
    ready["ok"] = False
    assert provider.gdn_prefill_conv_supported(x, w, state_ds, 128, 128) is False
    provider._gdn_conv_cpp(*args)
    assert dispatched == [("upstream", args)]

    dispatched.clear()
    ready["ok"] = True
    platform.ppu = False
    assert provider.gdn_prefill_conv_supported(x, w, state_ds, 128, 128) is False
    provider._gdn_conv_cpp(*args)
    assert dispatched == [("upstream", args)]

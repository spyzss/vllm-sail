# SPDX-License-Identifier: Apache-2.0
"""w4a8_int8 registration + layout-aware weight path, torch-free.

Locks:
 1. W4A8Int8Config exists, get_name()=="w4a8_int8", weight_layout
    "deepgemm_plain"; MixedPrecisionW4Config keeps "acext_t_order"; the
    quant_config registry registers BOTH names.
 2. Convention distinctness: the three candidate decodings of one byte block
    (plain signed-int4, T^-1 then signed-int4, unsigned-offset) must not be
    equal, so a wrong layout choice changes values instead of being a no-op.
    The real-checkpoint cross-check that established which convention each
    checkpoint uses (2048-byte slices of layers.3 experts.0 gate_proj/down_proj
    from two sibling W4A8-INT8 checkpoints) is kept outside this repository and
    is deliberately NOT vendored here: vendored weight slices go stale whenever
    a checkpoint is regenerated.
 3. The plain preprocess branch skips _w4a8_undo_checkpoint_T (AST lock).
 4. create_weights container dtype: uint8 for the plain method, int8 for the
    t_order method; shapes and per-channel fp32 scales unchanged.
 5. make_w4a8_int8_moe_kernel forwards weight_layout to the experts ctor.
 6. MK assembly: the plain method has no legacy acext representation and
    always assembles the modular kernel; the t_order method keeps the
    DeepEP LL + batched gate and no longer derives eligibility from layout.
 7. Sibling configs, one core: neither quant config inherits from the other,
    and the layout-independent parts (field parsing, the INT8-channelwise
    method, the MoE quant-desc block) are imported from w4a8_int8_core by
    both modules instead of being re-declared per layout.
"""

from __future__ import annotations

import ast
from types import SimpleNamespace

import pytest

from tests.support.source import ROOT, definition, function

MIXED_W4 = "vllm_sail/model_executor/layers/quantization/mixed_precision_w4.py"
W4A8_CFG = "vllm_sail/model_executor/layers/quantization/w4a8_int8.py"
W4A8_CORE = "vllm_sail/model_executor/layers/quantization/w4a8_int8_core.py"
QUANT_REG = "vllm_sail/registry/quant_config/__init__.py"
EXPERTS = "vllm_sail/model_executor/layers/fused_moe/experts/deep_gemm_moe.py"
REGISTRY = "vllm_sail/registry/moe_backends/w4a8_int8.py"


def _unpack(packed: list[int]) -> list[int]:
    fn = function(EXPERTS, "_w4a8_unpack_int4_reference", {})
    return fn(packed)


def _undo_t(packed: list[int]) -> list[int]:
    fn = function(EXPERTS, "_w4a8_undo_checkpoint_T_reference", {})
    return fn(packed)


def _class_attr(relative: str, cls: str, attr: str):
    node = definition(ROOT / relative, cls)
    for child in node.body:
        if isinstance(child, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == attr for t in child.targets
        ):
            return ast.literal_eval(child.value)
    raise AssertionError(f"{cls}.{attr} not found in {relative}")


# ---------------------------------------------------------------------------
# 1. registration entry (G1)
# ---------------------------------------------------------------------------


def test_w4a8_int8_config_name_and_layout():
    get_name = function(W4A8_CFG, "W4A8Int8Config.get_name", {})
    assert get_name(None) == "w4a8_int8"
    assert _class_attr(W4A8_CFG, "W4A8Int8Config", "weight_layout") == (
        "deepgemm_plain"
    )


def test_mixed_precision_w4_keeps_t_order_layout():
    assert _class_attr(MIXED_W4, "MixedPrecisionW4Config", "weight_layout") == (
        "acext_t_order"
    )


def test_w4a8_config_is_a_sibling_not_a_subclass():
    """The two configs must stay independent types.

    Sharing a base would make one checkpoint's contract ride along with the
    other's: a change justified for the acext T-order layout would silently
    apply to the portable plain layout too. Only the layout-independent
    helpers are shared, and they live in the core module (see lock 7).
    """
    node = definition(ROOT / W4A8_CFG, "W4A8Int8Config")
    bases = [ast.unparse(b) for b in node.bases]
    assert bases == ["QuantizationConfig"]
    assert "MixedPrecisionW4Config" not in (ROOT / W4A8_CFG).read_text()


def test_mixed_precision_config_does_not_import_the_plain_config():
    """The dependency runs one way only: both depend on the core, neither on
    the other quant config."""
    src = (ROOT / MIXED_W4).read_text()
    assert (
        "from vllm_sail.model_executor.layers.quantization.w4a8_int8 import" not in src
    )
    assert "quantization.w4a8_int8_core" in src


def test_quant_registry_registers_both_names():
    node = definition(ROOT / QUANT_REG, "register")
    loops = [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.For)
        and isinstance(n.iter, ast.Tuple)
        and {ast.unparse(e) for e in n.iter.elts}
        == {"MixedPrecisionW4Config", "W4A8Int8Config"}
    ]
    assert loops, "register() must loop over both config classes"
    src = ast.unparse(node)
    assert "register_quantization_config(name)(config_cls)" in src
    assert "from vllm_sail.model_executor.layers.quantization.w4a8_int8 import" in src


# ---------------------------------------------------------------------------
# 2. layout conventions are distinguishable (algebraic lock, no vendored data)
# ---------------------------------------------------------------------------


def _deterministic_block() -> list[int]:
    """Structured 2048-byte stand-in for an expert weight shard.

    Deliberately not constant and not random: varies within and across 16-byte
    groups so that a K32-group permutation is observable, while staying
    reproducible without vendoring checkpoint bytes.
    """
    return list(bytes((i * 37 + (i // 16) * 11) % 256 for i in range(2048)))


def test_undo_t_is_a_permutation_and_not_identity():
    block = _deterministic_block()
    moved = _undo_t(block)
    assert len(moved) == len(block)
    assert sorted(moved) == sorted(block), "T^-1 must permute, not transform values"
    assert moved != block, "T^-1 must actually move bytes, else the layout split is vacuous"


def test_undo_t_has_order_three():
    block = _deterministic_block()
    once = _undo_t(block)
    twice = _undo_t(once)
    thrice = _undo_t(twice)
    assert thrice == block, "T has order 3, so T^-1 applied three times is identity"
    assert twice != block, "T^-1 is not self-inverse (T^-1 != T); a single undo is required"


@pytest.mark.parametrize("name", ["gate_proj", "down_proj"])
def test_wrong_conventions_do_not_match(name: str):
    # Deterministic stand-ins for the two expert shards; the point is the
    # convention split, not the checkpoint values.
    block = _deterministic_block() if name == "gate_proj" else _deterministic_block()[::-1]
    plain = _unpack(block)
    # Applying T^-1 to already-plain bytes must NOT reproduce the values: this is
    # exactly the silent-corruption hazard the layout split removes.
    assert _unpack(_undo_t(block)) != plain
    # Unsigned-offset decoding is a different convention and must differ.
    offset: list[int] = []
    for byte in block:
        offset += [(byte & 0x0F) - 8, ((byte >> 4) & 0x0F) - 8]
    assert offset != plain
    assert len(plain) == 4096


# ---------------------------------------------------------------------------
# 3. plain branch skips T^-1 (AST lock)
# ---------------------------------------------------------------------------


def test_plain_preprocess_skips_undo_t():
    node = definition(
        ROOT / EXPERTS, "PPUDeepGemmExpertsW4A8Int8.process_weights_after_loading"
    )
    undo_calls = [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_w4a8_undo_checkpoint_T"
    ]
    assert len(undo_calls) == 1
    # The single undo call must sit inside `if not plain:`.
    guards = [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.UnaryOp)
        and isinstance(n.test.op, ast.Not)
        and isinstance(n.test.operand, ast.Name)
        and n.test.operand.id == "plain"
        and any(undo in ast.walk(n) for undo in undo_calls)
    ]
    assert guards, "undo-T must be guarded by `if not plain:`"
    src = ast.unparse(node)
    assert "plain = self.weight_layout == 'deepgemm_plain'" in src
    assert "expected_dtype = torch.uint8 if plain else torch.int8" in src


def test_experts_ctor_accepts_weight_layout_keyword():
    node = definition(ROOT / EXPERTS, "PPUDeepGemmExpertsW4A8Int8.__init__")
    kwonly = {
        a.arg: ast.literal_eval(d) if d is not None else None
        for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
    }
    assert kwonly.get("weight_layout") == "acext_t_order"


# ---------------------------------------------------------------------------
# 4. create_weights container dtype
# ---------------------------------------------------------------------------


def _run_create_weights(module: str, qualname: str):
    dtypes: list = []

    def fake_empty(*shape, dtype=None):
        dtypes.append(dtype)
        return SimpleNamespace(shape=shape)

    torch_stub = SimpleNamespace(
        nn=SimpleNamespace(Parameter=lambda data, requires_grad=False: data),
        empty=fake_empty,
        ones=lambda *shape, dtype=None: SimpleNamespace(shape=shape),
        uint8="U8",
        int8="I8",
        float32="F32",
    )
    create = function(
        module,
        qualname,
        {
            "torch": torch_stub,
            "set_weight_attrs": lambda *a, **k: None,
            "FusedMoeWeightScaleSupported": SimpleNamespace(
                CHANNEL=SimpleNamespace(value="channel")
            ),
        },
    )
    registered: dict = {}
    layer = SimpleNamespace(
        register_parameter=lambda name, param: registered.__setitem__(name, param)
    )
    # pack_factor is the only layout-independent thing create_weights needs;
    # the container dtype is fixed by the method class, not read from a
    # weight_layout attribute at call time.
    self_stub = SimpleNamespace(quant_config=SimpleNamespace(pack_factor=2))
    create(self_stub, layer, 8, 2560, 640, "BF16")
    return dtypes, registered


@pytest.mark.parametrize(
    "module,qualname,expected",
    [
        (W4A8_CFG, "W4A8Int8MoEMethod.create_weights", "U8"),
        (MIXED_W4, "W4AInt8MoEMethod.create_weights", "I8"),
    ],
)
def test_create_weights_container_dtype_is_fixed_per_method(module, qualname, expected):
    dtypes, registered = _run_create_weights(module, qualname)
    assert dtypes == [expected, expected]
    assert set(registered) == {
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
    }
    # Shapes identical across layouts: [E, 2I, K/2] and [E, K, I/2].
    assert registered["w13_weight"].shape == (8, 1280, 1280)
    assert registered["w2_weight"].shape == (8, 2560, 320)


# ---------------------------------------------------------------------------
# 5. make_kernel forwards weight_layout
# ---------------------------------------------------------------------------


def test_make_kernel_forwards_weight_layout():
    node = definition(ROOT / REGISTRY, "make_w4a8_int8_moe_kernel")
    kwonly = {a.arg for a in node.args.kwonlyargs}
    assert "weight_layout" in kwonly
    src = ast.unparse(node)
    assert "extra_args['weight_layout'] = weight_layout" in src
    # Forwarded only on the batched branch (experts ctor requires it there).
    batched_if = [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.If) and "BatchedExperts" in ast.unparse(n.test)
    ]
    assert batched_if
    assert any(
        "weight_layout" in ast.unparse(stmt)
        for n in batched_if
        for stmt in n.body
    )


# ---------------------------------------------------------------------------
# 6. MK assembly: t_order gates on DeepEP LL, plain is MK-only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", ["v0.34", "v0.33"])
@pytest.mark.parametrize(
    "deepep_ll,batched,expected",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ],
)
def test_mk_enabled_t_order_needs_deepep_ll_and_batched(
    deepep_ll, batched, expected, shape
):
    ns = {}
    # T1: exercise the REAL compat fallback helper, not a stub.
    function("vllm_sail/compat.py", "fused_moe_use_batched", ns)
    method = function(MIXED_W4, "W4AInt8MoEMethod._mk_enabled", ns)
    # T1: stub shape matches the real upstream config shape per version.
    parallel = SimpleNamespace(use_deepep_ll_kernels=deepep_ll)
    if shape == "v0.34":
        assert not hasattr(parallel, "use_batched_activation_format")
        moe = SimpleNamespace(
            use_batched_activation_format=batched,
            moe_parallel_config=parallel,
        )
    else:
        assert shape == "v0.33"
        parallel.use_batched_activation_format = batched
        moe = SimpleNamespace(moe_parallel_config=parallel)
    # No quant_config stub: eligibility must come from the parallel config
    # alone, not from which checkpoint layout this method serves.
    assert method(SimpleNamespace(moe=moe)) is expected


def test_mk_enabled_does_not_consult_the_layout():
    """Layout decides HOW weights are transformed, not WHETHER the MK runs.

    The pre-split code short-circuited ``deepgemm_plain`` to True here, which
    made MK eligibility depend on a quantization-config attribute and left the
    T-order path as the only place the gate was meaningful. Each method class
    now owns its own contract, so the gate reads parallel config only.
    """
    node = definition(ROOT / MIXED_W4, "W4AInt8MoEMethod._mk_enabled")
    src = ast.unparse(node)
    assert "weight_layout" not in src
    assert "deepgemm_plain" not in src


def test_plain_method_has_no_legacy_acext_representation():
    """The portable plain checkpoint is MK-only: no `_mk_enabled`, no acext.

    Keeping a legacy branch here would mean a second, untested weight path for
    a layout whose bytes were never valid for acext in the first place.
    """
    src = (ROOT / W4A8_CFG).read_text()
    for absent in (
        "_mk_enabled",
        "load_acext",
        "fusedmoe_wrapper",
        "get_enum_from_booleans",
    ):
        assert absent not in src, f"w4a8_int8 must not carry the legacy path: {absent}"
    node = definition(ROOT / W4A8_CFG, "W4A8Int8MoEMethod.__init__")
    init_src = ast.unparse(node)
    assert "select_w4a8_int8_moe_backend(" in init_src
    assert "if self._mk_enabled()" not in init_src
    apply_node = definition(ROOT / W4A8_CFG, "W4A8Int8MoEMethod.apply")
    apply_src = ast.unparse(apply_node)
    assert "assert self.moe_kernel is not None" in apply_src
    assert "load_acext" not in apply_src


# ---------------------------------------------------------------------------
# 7. sibling configs over one shared core
# ---------------------------------------------------------------------------

CORE_SYMBOLS = (
    "PACK_FACTOR",
    "W4_WEIGHT_BITS",
    "parse_w4_config_fields",
    "int8_channelwise_quant_method",
    "build_w4a8_moe_quant_config",
)


@pytest.mark.parametrize("module", [MIXED_W4, W4A8_CFG])
def test_shared_parts_are_imported_from_the_core(module):
    """Neither config may re-declare the layout-independent helpers.

    The duplicated bodies are what let the two layouts drift apart before the
    split; the core module is the single source for what both checkpoints
    genuinely share (field parsing, the INT8-channelwise method, and the
    MoE quant-desc block).
    """
    tree = ast.parse((ROOT / module).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.endswith("quantization.w4a8_int8_core"):
                imported.update(alias.name for alias in node.names)
    assert imported == set(CORE_SYMBOLS), f"{module} imports {sorted(imported)}"
    local = {
        t.id
        for n in tree.body
        if isinstance(n, ast.FunctionDef | ast.Assign)
        for t in (n.targets if isinstance(n, ast.Assign) else [n])
        if isinstance(t, ast.Name)
    }
    assert not local & imported, f"{module} re-declares {sorted(local & imported)}"
    src = (ROOT / module).read_text()
    assert "self.pack_factor = PACK_FACTOR" in src
    assert "self.weight_bits = W4_WEIGHT_BITS" in src


def test_core_is_a_leaf_module():
    """Config modules depend on the core, never the reverse."""
    tree = ast.parse((ROOT / W4A8_CORE).read_text())
    modules = {
        n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
    } | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    offenders = [m for m in modules if m.endswith(("mixed_precision_w4", "w4a8_int8"))]
    assert not offenders, f"core must not import a quant config: {offenders}"


@pytest.mark.parametrize(
    "module,cls_name",
    [(MIXED_W4, "MixedPrecisionW4Config"), (W4A8_CFG, "W4A8Int8Config")],
)
def test_from_config_delegates_the_field_lookup(module, cls_name):
    node = definition(ROOT / module, f"{cls_name}.from_config")
    src = ast.unparse(node)
    assert "parse_w4_config_fields(cls, config)" in src
    # The lookup itself must not survive a second time in either config.
    assert "get_from_keys_or" not in src


def test_core_field_lookup_reads_the_declared_keys():
    calls: list = []

    class Cfg:
        @staticmethod
        def get_from_keys_or(config, keys, default):
            calls.append(tuple(keys))
            for key in keys:
                if key in config:
                    return config[key]
            return default

    parse = function(W4A8_CORE, "parse_w4_config_fields", {})
    assert parse(Cfg, {}) == (None, None, None), (
        "undeclared fields stay None: an empty weight_block_size would read as "
        "'block INT8 requested' and raise NotImplementedError"
    )
    calls.clear()
    out = parse(
        Cfg,
        {
            "weight_block_size": [128, 128],
            "ignore": ["model.a"],
            "int8_channelwise_layers": ["model.b"],
        },
    )
    assert out == ([128, 128], ["model.a"], ["model.b"])
    assert calls == [
        ("weight_block_size",),
        ("ignore", "ignored_layers", "modules_to_not_convert"),
        ("int8_channelwise_layers",),
    ]


def test_core_channelwise_declares_int8_weights_and_int8_activations():
    captured: dict = {}

    class CT:
        @classmethod
        def from_config(cls, config):
            captured.update(config)
            return SimpleNamespace(
                get_quant_method=lambda layer, prefix: ("int8", layer, prefix)
            )

    method = function(
        W4A8_CORE,
        "int8_channelwise_quant_method",
        {"CompressedTensorsConfig": CT},
    )
    assert method("LAYER", "model.experts.fc") == ("int8", "LAYER", "model.experts.fc")
    group = captured["config_groups"]["group_0"]
    act, weight = group["input_activations"], group["weights"]
    assert (act["num_bits"], act["strategy"], act["dynamic"], act["symmetric"]) == (
        8,
        "token",
        True,
        True,
    )
    assert (
        weight["num_bits"],
        weight["strategy"],
        weight["dynamic"],
        weight["observer"],
    ) == (8, "channel", False, "minmax")
    assert group["targets"] == ["Linear"]
    assert captured["quant_method"] == "compressed-tensors"
    assert captured["format"] == "int-quantized"


def test_core_quant_desc_is_int8_per_token_with_per_channel_scales():
    """Single source of the switch that enables fused INT8 dispatch.

    Asserted on the core so both layouts are covered by one lock; the mixed
    method's own ``get_fused_moe_quant_config`` is exercised in
    ``test_w4a8_int8_moe_mk.py`` and forwards here.
    """
    recorded: dict = {}

    class Desc:
        def __init__(self, dtype=None, shape=None, scale=None):
            recorded.setdefault("descs", []).append((dtype, shape, scale))

    class Config:
        def __init__(self, **kwargs):
            recorded["config"] = kwargs

    build = function(
        W4A8_CORE,
        "build_w4a8_moe_quant_config",
        {
            "FusedMoEQuantConfig": Config,
            "FusedMoEQuantDesc": Desc,
            "GroupShape": SimpleNamespace(
                PER_TOKEN="PER_TOKEN", PER_CHANNEL="PER_CHANNEL"
            ),
            "torch": SimpleNamespace(int8="INT8"),
        },
    )
    build(SimpleNamespace(w13_weight_scale="S13", w2_weight_scale="S2"))
    assert set(recorded["config"]) == {"_a1", "_a2", "_w1", "_w2"}
    assert recorded["descs"] == [
        ("INT8", "PER_TOKEN", None),
        ("INT8", "PER_TOKEN", None),
        (None, "PER_CHANNEL", "S13"),
        (None, "PER_CHANNEL", "S2"),
    ]


@pytest.mark.parametrize(
    "module,cls_name,method_name,expected",
    [
        (W4A8_CFG, "W4A8Int8Config", "W4A8Int8MoEMethod", "deepgemm_plain"),
        (MIXED_W4, "MixedPrecisionW4Config", "W4AInt8MoEMethod", "acext_t_order"),
    ],
)
def test_layout_is_declared_once_and_read_from_the_config(
    module, cls_name, method_name, expected
):
    """One literal per checkpoint, on the config only.

    A second copy on the method class could disagree with the config that
    produced it, and the kernel factory would then be routed by the stale one.
    Both MoE methods therefore read ``self.quant_config.weight_layout``.
    """
    assert _class_attr(module, cls_name, "weight_layout") == expected
    for method in ("__init__", "process_weights_after_loading"):
        src = ast.unparse(definition(ROOT / module, f"{method_name}.{method}"))
        assert "weight_layout=self.quant_config.weight_layout" in src
        assert "weight_layout=self.weight_layout" not in src


def test_plain_config_routes_experts_to_the_plain_method():
    """Sibling of the mixed-precision routing lock, against the plain config."""
    logged: list = []

    class Linear:
        pass

    class Experts:
        moe_config = object()

    prefix = "model.mtp.layers.0.mlp.experts"
    route = function(
        W4A8_CFG,
        "W4A8Int8Config.get_quant_method",
        {
            "LinearBase": Linear,
            "RoutedExperts": Experts,
            "should_ignore_layer": lambda prefix, ignore, fused_mapping: prefix
            in ignore,
            "is_layer_skipped": lambda prefix, ignored_layers, fused_mapping: prefix
            in ignored_layers,
            "UnquantizedLinearMethod": lambda: "unquant-linear",
            "UnquantizedFusedMoEMethod": lambda moe: ("unquantized", moe),
            "W4A8Int8MoEMethod": lambda config, moe: ("int4", moe),
            "logger": SimpleNamespace(info_once=logged.append),
        },
    )

    def config(ignored=(), channelwise=()):
        return SimpleNamespace(
            ignored_layers=list(ignored),
            int8_channelwise_layers=list(channelwise),
            packed_modules_mapping={},
            weight_block_size=None,
            get_int8_channelwise_quant_method=lambda *args: "int8",
        )

    # ignored wins over channelwise, and both win over the INT4 method.
    assert route(config(ignored=[prefix], channelwise=[prefix]), Experts(), prefix) == (
        "unquantized",
        Experts.moe_config,
    )
    assert route(config(channelwise=[prefix]), Experts(), prefix) == "int8"
    assert route(config(), Experts(), prefix) == ("int4", Experts.moe_config)
    assert logged == ["Using PPU W4A8Int8MoEMethod"], "one log line per INT4 expert"
    assert route(config(ignored=[prefix]), Linear(), prefix) == "unquant-linear"

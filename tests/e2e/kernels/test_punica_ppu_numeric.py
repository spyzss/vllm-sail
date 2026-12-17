# SPDX-License-Identifier: Apache-2.0
"""Device numerical and torch.compile checks for native PPU Multi-LoRA Punica."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("requires a real PPU/CUDA device", allow_module_level=True)

from vllm_sail import _custom_ops as sail_ops  # noqa: E402

pytestmark = [pytest.mark.ppu]


@pytest.fixture(scope="module")
def ppu_lora_ops():
    if not sail_ops.ensure_lora_ops_initialized():
        pytest.skip("vllm_sail._C Multi-LoRA ops are not built in this environment")
    return sail_ops


def _build_segment_meta(
    token_lora_ids: torch.Tensor,
    *,
    pad_tokens: int = 0,
    idx_dtype: torch.dtype = torch.int32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct V1 LoRAKernelMeta-style segment tensors with optional padding."""
    device = token_lora_ids.device
    ids_cpu = token_lora_ids.cpu().tolist()
    m_total = len(ids_cpu)

    groups: dict[int, list[int]] = {}
    for tok_idx, lid in enumerate(ids_cpu):
        groups.setdefault(int(lid), []).append(tok_idx)

    active_ids = sorted(k for k in groups if k >= 0)
    sorted_indices: list[int] = []
    seg_indptr: list[int] = []
    seg_lens: list[int] = []
    lora_indices: list[int] = []

    cursor = 0
    for lid in active_ids:
        toks = groups[lid]
        seg_indptr.append(cursor)
        seg_lens.append(len(toks))
        lora_indices.append(lid)
        sorted_indices.extend(toks)
        cursor += len(toks)

    # Append inactive (-1) and stale padding slots beyond active segments to
    # emulate V1 CUDA-graph padded metadata.
    if -1 in groups:
        seg_indptr.append(cursor)
        seg_lens.append(len(groups[-1]))
        lora_indices.append(-1)
        sorted_indices.extend(groups[-1])
        cursor += len(groups[-1])

    while len(sorted_indices) < m_total + pad_tokens:
        # Deliberately point stale padding entries at token 0 so any bug that
        # touches inactive/padding segments immediately corrupts row 0.
        sorted_indices.append(0)

    if pad_tokens > 0:
        seg_indptr.append(cursor)
        seg_lens.append(pad_tokens)
        lora_indices.append(-1)

    no_lora = len(active_ids) == 0
    return (
        torch.tensor(seg_indptr, dtype=idx_dtype, device=device),
        torch.tensor(seg_lens, dtype=idx_dtype, device=device),
        torch.tensor(lora_indices, dtype=idx_dtype, device=device),
        torch.tensor(sorted_indices, dtype=idx_dtype, device=device),
        torch.tensor([no_lora], dtype=torch.bool, device="cpu"),
    )


def _ref_shrink(
    x: torch.Tensor,
    lora_a_list: list[torch.Tensor],
    y_init_list: list[torch.Tensor],
    lora_indices: torch.Tensor,
    scale: float,
    add_inputs: bool,
) -> list[torch.Tensor]:
    outs = []
    ids = lora_indices.cpu().tolist()
    for a, y0 in zip(lora_a_list, y_init_list, strict=True):
        a3 = a.squeeze(1) if a.dim() == 4 else a
        ref = y0.clone() if add_inputs else torch.zeros_like(y0)
        for t, lid in enumerate(ids):
            if 0 <= lid < a3.size(0):
                acc = scale * (x[t].float() @ a3[lid].float().T)
                if add_inputs:
                    acc = acc + y0[t].float()
                ref[t] = acc.to(y0.dtype)
        outs.append(ref)
    return outs


def _ref_expand(
    x_list: list[torch.Tensor],
    lora_b_list: list[torch.Tensor],
    y_init: torch.Tensor,
    lora_indices: torch.Tensor,
    offsets: list[int],
    sizes: list[int],
    scale: float,
    add_inputs: bool,
    cast_acc_before_add: bool,
) -> torch.Tensor:
    ref = y_init.clone()
    ids = lora_indices.cpu().tolist()
    for s, (xs, b) in enumerate(zip(x_list, lora_b_list, strict=True)):
        b3 = b.squeeze(1) if b.dim() == 4 else b
        off, sz = offsets[s], sizes[s]
        for t, lid in enumerate(ids):
            if 0 <= lid < b3.size(0):
                x_eff = xs[t].to(y_init.dtype).float()
                acc = scale * (x_eff @ b3[lid].float().T)
                if cast_acc_before_add:
                    acc_cast = acc.to(y_init.dtype)
                    if add_inputs:
                        ref[t, off : off + sz] = (
                            y_init[t, off : off + sz].float() + acc_cast.float()
                        ).to(y_init.dtype)
                    else:
                        ref[t, off : off + sz] = acc_cast
                else:
                    if add_inputs:
                        acc = acc + y_init[t, off : off + sz].float()
                    ref[t, off : off + sz] = acc.to(y_init.dtype)
    return ref


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["bgmv", "sgmv"])
def test_multislice_asymmetric_shrink_and_expand_parity(ppu_lora_ops, dtype, mode):
    torch.manual_seed(42)
    device = torch.device("cuda")
    m, h, r, num_loras = 37, 256, 16, 4
    slice_sizes = [128, 64, 64]
    offsets = [0, 128, 192]
    h_out = sum(slice_sizes) + 16  # trailing untouched columns

    x = torch.randn((m, h), dtype=dtype, device=device) * 0.25
    lora_a = [
        torch.randn((num_loras, 1, r, h), dtype=dtype, device=device) * 0.25
        for _ in range(3)
    ]
    lora_b = [
        torch.randn((num_loras, 1, sz, r), dtype=dtype, device=device) * 0.25
        for sz in slice_sizes
    ]
    # Mix active LoRA IDs and base-only (-1) tokens across the batch.
    token_lora_ids = torch.tensor(
        [0, -1, 2, 1, 3, -1, 0, 2, -1] * 4 + [1], dtype=torch.int32, device=device
    )
    assert token_lora_ids.numel() == m

    sentinel_shrink = [
        torch.full((m, r), 123.0, dtype=torch.float32, device=device) for _ in range(3)
    ]
    y_shrink = [t.clone() for t in sentinel_shrink]
    scale = 0.5

    if mode == "bgmv":
        no_lora = torch.tensor([False], dtype=torch.bool, device="cpu")
        ppu_lora_ops.ppu_bgmv_shrink(
            x, lora_a, y_shrink, token_lora_ids, no_lora, scale, add_inputs=False
        )
    else:
        seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
            token_lora_ids, pad_tokens=8
        )
        ppu_lora_ops.ppu_sgmv_shrink(
            x,
            lora_a,
            y_shrink,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            scale,
            add_inputs=False,
        )

    ref_shrink = _ref_shrink(
        x, lora_a, sentinel_shrink, token_lora_ids, scale, add_inputs=False
    )
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    base_mask = token_lora_ids == -1
    for ys, rs in zip(y_shrink, ref_shrink, strict=True):
        torch.testing.assert_close(ys, rs, rtol=tol, atol=tol)
        # Base-only (-1) rows must be exact zeros when add_inputs=False.
        assert torch.equal(ys[base_mask], torch.zeros_like(ys[base_mask]))

    # Expand with BOTH pre-cast input AND direct zero-copy FP32 input; verify
    # bit-exact parity between them and zero extra GPU allocation.
    y_init = torch.randn((m, h_out), dtype=dtype, device=device) * 0.5
    y_out_cast = y_init.clone()
    y_out_fp32 = y_init.clone()
    x_exp = [ys.to(dtype) for ys in y_shrink]

    if mode == "bgmv":
        ppu_lora_ops.ppu_bgmv_expand_slice(
            x_exp,
            lora_b,
            y_out_cast,
            token_lora_ids,
            no_lora,
            offsets,
            slice_sizes,
            1.0,
            add_inputs=True,
            cast_acc_before_add=True,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        ppu_lora_ops.ppu_bgmv_expand_slice(
            y_shrink,
            lora_b,
            y_out_fp32,
            token_lora_ids,
            no_lora,
            offsets,
            slice_sizes,
            1.0,
            add_inputs=True,
            cast_acc_before_add=True,
        )
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == base_mem
    else:
        ppu_lora_ops.ppu_sgmv_expand_slice(
            x_exp,
            lora_b,
            y_out_cast,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            offsets,
            slice_sizes,
            1.0,
            add_inputs=True,
            cast_acc_before_add=True,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        ppu_lora_ops.ppu_sgmv_expand_slice(
            y_shrink,
            lora_b,
            y_out_fp32,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            offsets,
            slice_sizes,
            1.0,
            add_inputs=True,
            cast_acc_before_add=True,
        )
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == base_mem

    ref_out = _ref_expand(
        y_shrink,
        lora_b,
        y_init,
        token_lora_ids,
        offsets,
        slice_sizes,
        1.0,
        add_inputs=True,
        cast_acc_before_add=True,
    )
    torch.testing.assert_close(y_out_fp32, ref_out, rtol=tol, atol=tol)
    # Fused on-the-fly FP32->dtype register rounding matches pre-cast bit-for-bit!
    assert torch.equal(y_out_fp32, y_out_cast)
    # Bit-exact preservation for base-only (-1) rows and out-of-slice columns.
    assert torch.equal(y_out_fp32[base_mask], y_init[base_mask])
    assert torch.equal(y_out_fp32[:, sum(slice_sizes) :], y_init[:, sum(slice_sizes) :])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rank", [5, 13, 32, 64])
@pytest.mark.parametrize("mode", ["bgmv", "sgmv"])
def test_zero_copy_fp32_expand_unaligned_and_multi_rank(
    ppu_lora_ops, dtype, rank, mode
):
    """Verify fused FP32-input expand across odd/aligned ranks and unaligned dims."""
    torch.manual_seed(123 + rank)
    device = torch.device("cuda")
    m, num_loras = 73, 4
    slice_sizes = [67, 133]
    offsets = [4, 71]
    h_out = offsets[-1] + slice_sizes[-1] + 5

    x_fp32 = [
        torch.randn((m, rank), dtype=torch.float32, device=device) * 0.3
        for _ in range(2)
    ]
    lora_b = [
        torch.randn((num_loras, 1, sz, rank), dtype=dtype, device=device) * 0.25
        for sz in slice_sizes
    ]
    token_lora_ids = torch.tensor(
        [(i % num_loras) if (i % 5 != 2) else -1 for i in range(m)],
        dtype=torch.int32,
        device=device,
    )
    y_init = torch.randn((m, h_out), dtype=dtype, device=device) * 0.5
    y_out = y_init.clone()
    y_precast = y_init.clone()
    x_cast = [t.to(dtype) for t in x_fp32]

    if mode == "bgmv":
        no_lora = torch.tensor([False], dtype=torch.bool, device="cpu")
        ppu_lora_ops.ppu_bgmv_expand_slice(
            x_fp32,
            lora_b,
            y_out,
            token_lora_ids,
            no_lora,
            offsets,
            slice_sizes,
            0.75,
            True,
            True,
        )
        ppu_lora_ops.ppu_bgmv_expand_slice(
            x_cast,
            lora_b,
            y_precast,
            token_lora_ids,
            no_lora,
            offsets,
            slice_sizes,
            0.75,
            True,
            True,
        )
    else:
        seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
            token_lora_ids, pad_tokens=5
        )
        ppu_lora_ops.ppu_sgmv_expand_slice(
            x_fp32,
            lora_b,
            y_out,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            offsets,
            slice_sizes,
            0.75,
            True,
            True,
        )
        ppu_lora_ops.ppu_sgmv_expand_slice(
            x_cast,
            lora_b,
            y_precast,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            offsets,
            slice_sizes,
            0.75,
            True,
            True,
        )

    assert torch.equal(y_out, y_precast)
    ref = _ref_expand(
        x_fp32, lora_b, y_init, token_lora_ids, offsets, slice_sizes, 0.75, True, True
    )
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(y_out, ref, rtol=tol, atol=tol)
    assert torch.equal(y_out[:, :4], y_init[:, :4])
    assert torch.equal(
        y_out[:, offsets[-1] + slice_sizes[-1] :],
        y_init[:, offsets[-1] + slice_sizes[-1] :],
    )
    assert torch.equal(y_out[token_lora_ids == -1], y_init[token_lora_ids == -1])


def test_sgmv_active_segment_padding_and_no_lora_fast_exit(ppu_lora_ops):
    device = torch.device("cuda")
    m, h, r = 16, 64, 8
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    lora_a = [torch.randn((2, r, h), dtype=torch.bfloat16, device=device)]
    lora_b = [torch.randn((2, h, r), dtype=torch.bfloat16, device=device)]

    # All-inactive (-1) batch: no_lora_flag_cpu=True must exit cleanly without
    # modifying y_shrink or y_expand.
    all_base = torch.full((m,), -1, dtype=torch.int32, device=device)
    seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
        all_base, pad_tokens=4
    )
    assert bool(no_lora.item()) is True

    y_shrink_init = torch.full((m, r), 7.5, dtype=torch.float32, device=device)
    y_shrink = y_shrink_init.clone()
    ppu_lora_ops.ppu_sgmv_shrink(
        x,
        lora_a,
        [y_shrink],
        seg_indptr,
        seg_lens,
        seg_loras,
        tok_sorted,
        no_lora,
        1.0,
        add_inputs=False,
    )
    assert torch.equal(y_shrink, y_shrink_init)

    y_exp_init = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    y_exp = y_exp_init.clone()
    ppu_lora_ops.ppu_sgmv_expand_slice(
        [y_shrink],
        lora_b,
        y_exp,
        seg_indptr,
        seg_lens,
        seg_loras,
        tok_sorted,
        no_lora,
        [0],
        [h],
        1.0,
        add_inputs=True,
        cast_acc_before_add=True,
    )
    assert torch.equal(y_exp, y_exp_init)


@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["bgmv", "sgmv"])
def test_expand_fp32_cancellation_exact(ppu_lora_ops, x_dtype, mode):
    """Verify FP32 inner-product accumulation avoids half-precision cancellation."""
    device = torch.device("cuda")
    m, r, n = 20, 16, 32
    x = torch.zeros((m, r), dtype=x_dtype, device=device)
    x[:, 0] = 4096.0
    x[:, 1] = -4096.0
    x[:, 2] = 1.0

    w = torch.zeros((1, n, r), dtype=torch.bfloat16, device=device)
    w[0, :, 0] = 1.0
    w[0, :, 1] = 1.0
    w[0, :, 2] = 1.0

    y = torch.zeros((m, n), dtype=torch.bfloat16, device=device)
    token_lora_ids = torch.zeros((m,), dtype=torch.int32, device=device)
    if mode == "bgmv":
        no_lora = torch.tensor([False], dtype=torch.bool, device="cpu")
        ppu_lora_ops.ppu_bgmv_expand_slice(
            [x], [w], y, token_lora_ids, no_lora, [0], [n], 1.0, False, True
        )
    else:
        seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
            token_lora_ids
        )
        ppu_lora_ops.ppu_sgmv_expand_slice(
            [x],
            [w],
            y,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            [0],
            [n],
            1.0,
            add_inputs=False,
            cast_acc_before_add=True,
        )
    assert torch.equal(y, torch.ones_like(y))


def test_sgmv_int64_overflow_segment_bounds_safe(ppu_lora_ops):
    """Overflowing int64 seg_lens must clamp cleanly to M_total without OOB."""
    device = torch.device("cuda")
    m, h, r = 8, 64, 8
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    lora_a = [torch.randn((2, r, h), dtype=torch.bfloat16, device=device) * 0.25]
    y = torch.zeros((m, r), dtype=torch.float32, device=device)

    seg_indptr = torch.tensor([2], dtype=torch.int64, device=device)
    seg_lens = torch.tensor([(1 << 63) - 1], dtype=torch.int64, device=device)
    seg_loras = torch.tensor([0], dtype=torch.int64, device=device)
    tok_sorted = torch.arange(m, dtype=torch.int64, device=device)
    no_lora = torch.tensor([False], dtype=torch.bool, device="cpu")

    ppu_lora_ops.ppu_sgmv_shrink(
        x,
        lora_a,
        [y],
        seg_indptr,
        seg_lens,
        seg_loras,
        tok_sorted,
        no_lora,
        1.0,
        add_inputs=False,
    )
    torch.cuda.synchronize()
    # Rows 0..1 were outside [seg_start=2, M=8) so they remain zero; rows 2..7
    # match the FP32 reference for adapter 0.
    assert torch.equal(y[:2], torch.zeros_like(y[:2]))
    expected = x[2:].float() @ lora_a[0][0].float().T
    torch.testing.assert_close(y[2:], expected, rtol=2e-2, atol=2e-2)


def test_bgmv_shrink_rejects_overlapping_outputs(ppu_lora_ops):
    """Aliased output slices must be rejected before launching the shrink kernel."""
    device = torch.device("cuda")
    m, h, r = 8, 64, 8
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    lora_a = [
        torch.randn((2, r, h), dtype=torch.bfloat16, device=device),
        torch.randn((2, r, h), dtype=torch.bfloat16, device=device),
    ]
    shared = torch.zeros((m, r), dtype=torch.float32, device=device)
    lora_indices = torch.zeros((m,), dtype=torch.int32, device=device)
    no_lora = torch.tensor([False], dtype=torch.bool, device="cpu")

    with pytest.raises(RuntimeError, match="overlapping|aliased"):
        ppu_lora_ops.ppu_bgmv_shrink(
            x,
            lora_a,
            [shared, shared],
            lora_indices,
            no_lora,
            1.0,
            add_inputs=False,
        )


def test_expand_rejects_overlapping_slices(ppu_lora_ops):
    """Overlapping output column ranges must be rejected cleanly."""
    device = torch.device("cuda")
    m, r = 8, 8
    x = [
        torch.randn((m, r), dtype=torch.float32, device=device),
        torch.randn((m, r), dtype=torch.float32, device=device),
    ]
    lora_b = [
        torch.randn((2, 32, r), dtype=torch.bfloat16, device=device),
        torch.randn((2, 32, r), dtype=torch.bfloat16, device=device),
    ]
    y = torch.zeros((m, 64), dtype=torch.bfloat16, device=device)
    lora_indices = torch.zeros((m,), dtype=torch.int32, device=device)
    seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
        lora_indices
    )

    with pytest.raises(RuntimeError, match="overlap"):
        ppu_lora_ops.ppu_bgmv_expand_slice(
            x, lora_b, y, lora_indices, no_lora, [0, 16], [32, 32], 1.0, True, True
        )
    with pytest.raises(RuntimeError, match="overlap"):
        ppu_lora_ops.ppu_sgmv_expand_slice(
            x,
            lora_b,
            y,
            seg_indptr,
            seg_lens,
            seg_loras,
            tok_sorted,
            no_lora,
            [0, 16],
            [32, 32],
            1.0,
            True,
            True,
        )


@pytest.mark.parametrize("is_prefill", [False, True])
def test_torch_compile_fullgraph_zero_breaks(ppu_lora_ops, is_prefill):
    """Both decode (BGMV) and prefill/V1 (SGMV) zero-copy FP32 paths trace fullgraph=True."""
    device = torch.device("cuda")
    m, h, r, num_loras = 16, 128, 8, 2
    slice_sizes = [64, 64]
    offsets = [0, 64]

    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    lora_a = [
        torch.randn((num_loras, 1, r, h), dtype=torch.bfloat16, device=device) * 0.25
        for _ in range(2)
    ]
    lora_b = [
        torch.randn((num_loras, 1, sz, r), dtype=torch.bfloat16, device=device) * 0.25
        for sz in slice_sizes
    ]
    y_init = torch.randn((m, sum(slice_sizes)), dtype=torch.bfloat16, device=device)
    token_lora_ids = torch.tensor([0, 1, -1, 0] * 4, dtype=torch.int32, device=device)
    seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
        token_lora_ids, pad_tokens=4
    )

    def run_lora(inp: torch.Tensor, base_y: torch.Tensor) -> torch.Tensor:
        out = base_y.clone()
        buf = torch.empty((2, inp.size(0), r), dtype=torch.float32, device=inp.device)
        y_list = [buf[0], buf[1]]
        if not is_prefill:
            ppu_lora_ops.ppu_bgmv_shrink(
                inp, lora_a, y_list, token_lora_ids, no_lora, 0.5, add_inputs=False
            )
            ppu_lora_ops.ppu_bgmv_expand_slice(
                y_list,
                lora_b,
                out,
                token_lora_ids,
                no_lora,
                offsets,
                slice_sizes,
                1.0,
                add_inputs=True,
                cast_acc_before_add=True,
            )
        else:
            ppu_lora_ops.ppu_sgmv_shrink(
                inp,
                lora_a,
                y_list,
                seg_indptr,
                seg_lens,
                seg_loras,
                tok_sorted,
                no_lora,
                0.5,
                add_inputs=False,
            )
            ppu_lora_ops.ppu_sgmv_expand_slice(
                y_list,
                lora_b,
                out,
                seg_indptr,
                seg_lens,
                seg_loras,
                tok_sorted,
                no_lora,
                offsets,
                slice_sizes,
                1.0,
                add_inputs=True,
                cast_acc_before_add=True,
            )
        return out

    eager_out = run_lora(x, y_init)
    compiled_fn = torch.compile(run_lora, fullgraph=True, backend="eager")
    compiled_out = compiled_fn(x, y_init)
    torch.testing.assert_close(compiled_out, eager_out, rtol=1e-3, atol=1e-3)


def test_punica_wrapper_ppu_e2e_and_compile(ppu_lora_ops):
    """Exercise PunicaWrapperPPU linear, embedding, and logits (eager + fullgraph compile)."""
    pytest.importorskip("vllm")
    from vllm_sail.lora.punica_ppu import PunicaWrapperPPU

    device = torch.device("cuda")
    m, h, r, num_loras = 12, 128, 8, 2
    m_logits, vocab = 6, 192
    slice_sizes = (64, 32, 32)
    h_out = sum(slice_sizes)

    x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.25
    lora_a = tuple(
        torch.randn((num_loras, 1, r, h), dtype=torch.bfloat16, device=device) * 0.25
        for _ in range(3)
    )
    lora_b = tuple(
        torch.randn((num_loras, 1, sz, r), dtype=torch.bfloat16, device=device) * 0.25
        for sz in slice_sizes
    )
    token_lora_ids = torch.tensor(
        [0, -1, 1, 0, 1, -1] * 2, dtype=torch.int32, device=device
    )
    seg_indptr, seg_lens, seg_loras, tok_sorted, no_lora = _build_segment_meta(
        token_lora_ids, pad_tokens=4
    )
    seg_start_loc = torch.cat(
        [seg_indptr, torch.tensor([m], dtype=torch.int32, device=device)]
    )

    sampler_lora_ids = torch.tensor(
        [1, -1, 0, 1, -1, 0], dtype=torch.int32, device=device
    )
    p_indptr, p_lens, p_loras, p_sorted, p_no_lora = _build_segment_meta(
        sampler_lora_ids, pad_tokens=2
    )
    p_start_loc = torch.cat(
        [p_indptr, torch.tensor([m_logits], dtype=torch.int32, device=device)]
    )

    wrapper = object.__new__(PunicaWrapperPPU)
    wrapper._token_lora_indices = token_lora_ids
    wrapper._sampler_indices = sampler_lora_ids
    wrapper.indices_len = [m, m_logits, m_logits, m]
    wrapper.token_mapping_meta = types.SimpleNamespace(
        lora_token_start_loc=seg_start_loc,
        num_tokens_per_lora=seg_lens,
        active_lora_ids=seg_loras,
        token_indices_sorted_by_lora_ids=tok_sorted,
        no_lora_flag_cpu=no_lora,
    )
    wrapper.prompt_mapping_meta = types.SimpleNamespace(
        lora_token_start_loc=p_start_loc,
        num_tokens_per_lora=p_lens,
        active_lora_ids=p_loras,
        token_indices_sorted_by_lora_ids=p_sorted,
        no_lora_flag_cpu=p_no_lora,
    )

    # 1. add_lora_linear
    y_init = torch.randn((m, h_out), dtype=torch.bfloat16, device=device) * 0.5
    ref_shrink = _ref_shrink(
        x,
        list(lora_a),
        [torch.zeros((m, r), dtype=torch.float32, device=device) for _ in range(3)],
        token_lora_ids,
        0.5,
        add_inputs=False,
    )
    ref_out = _ref_expand(
        ref_shrink,
        list(lora_b),
        y_init,
        token_lora_ids,
        [0, 64, 96],
        list(slice_sizes),
        1.0,
        add_inputs=True,
        cast_acc_before_add=True,
    )

    # 2. add_lora_embedding
    x_emb = torch.randn((m, r), dtype=torch.bfloat16, device=device) * 0.25
    lora_b_emb = (
        torch.randn((num_loras, 1, h, r), dtype=torch.bfloat16, device=device) * 0.25
    )
    y_emb_init = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.5
    ref_emb = _ref_expand(
        [x_emb],
        [lora_b_emb],
        y_emb_init,
        token_lora_ids,
        [0],
        [h],
        1.0,
        add_inputs=True,
        cast_acc_before_add=True,
    )

    # 3. add_lora_logits
    x_log = torch.randn((m_logits, h), dtype=torch.bfloat16, device=device) * 0.25
    lora_a_log = (
        torch.randn((num_loras, 1, r, h), dtype=torch.bfloat16, device=device) * 0.25
    )
    lora_b_log = (
        torch.randn((num_loras, 1, vocab, r), dtype=torch.bfloat16, device=device)
        * 0.25
    )
    y_log_init = (
        torch.randn((m_logits, vocab), dtype=torch.bfloat16, device=device) * 0.5
    )
    ref_log_shrink = _ref_shrink(
        x_log,
        [lora_a_log],
        [torch.zeros((m_logits, r), dtype=torch.float32, device=device)],
        sampler_lora_ids,
        0.25,
        add_inputs=False,
    )
    ref_log = _ref_expand(
        ref_log_shrink,
        [lora_b_log],
        y_log_init,
        sampler_lora_ids,
        [0],
        [vocab],
        1.0,
        add_inputs=True,
        cast_acc_before_add=True,
    )

    for is_prefill in (False, True):
        wrapper.is_prefill = is_prefill

        def forward_linear(inp: torch.Tensor, base_y: torch.Tensor) -> torch.Tensor:
            out = base_y.clone()
            wrapper.add_lora_linear(out, inp, lora_a, lora_b, 0.5, slice_sizes)
            return out

        eager = forward_linear(x, y_init)
        torch.testing.assert_close(eager, ref_out, rtol=2e-2, atol=2e-2)
        compiled = torch.compile(forward_linear, fullgraph=True, backend="eager")(
            x, y_init
        )
        torch.testing.assert_close(compiled, eager, rtol=1e-3, atol=1e-3)

        def forward_emb(inp: torch.Tensor, base_y: torch.Tensor) -> torch.Tensor:
            out = base_y.clone()
            wrapper.add_lora_embedding(out, inp, lora_b_emb, add_inputs=True)
            return out

        eager_emb = forward_emb(x_emb, y_emb_init)
        torch.testing.assert_close(eager_emb, ref_emb, rtol=2e-2, atol=2e-2)
        assert torch.equal(
            eager_emb[token_lora_ids == -1], y_emb_init[token_lora_ids == -1]
        )
        compiled_emb = torch.compile(forward_emb, fullgraph=True, backend="eager")(
            x_emb, y_emb_init
        )
        torch.testing.assert_close(compiled_emb, eager_emb, rtol=1e-3, atol=1e-3)

        def forward_logits(inp: torch.Tensor, base_y: torch.Tensor) -> torch.Tensor:
            out = base_y.clone()
            wrapper.add_lora_logits(out, inp, lora_a_log, lora_b_log, 0.25)
            return out

        eager_log = forward_logits(x_log, y_log_init)
        torch.testing.assert_close(eager_log, ref_log, rtol=2e-2, atol=2e-2)
        assert torch.equal(
            eager_log[sampler_lora_ids == -1], y_log_init[sampler_lora_ids == -1]
        )
        compiled_log = torch.compile(forward_logits, fullgraph=True, backend="eager")(
            x_log, y_log_init
        )
        torch.testing.assert_close(compiled_log, eager_log, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("mode", ["bgmv", "sgmv"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rank,shift", [(5, 1), (13, 0), (32, 1), (33, 0), (517, 1)])
def test_expand_rounding_and_inactive_rows(ppu_lora_ops, mode, dtype, rank, shift):
    # One long segment exercises both smOut passes, followed by a singleton.
    ids = torch.tensor([0] * 67 + [-1, 1, 2], device="cuda", dtype=torch.int32)
    m, width = ids.numel(), 65
    x = torch.zeros(m, rank + shift, device="cuda")[:, shift:]
    eps = torch.finfo(dtype).eps
    x[:, 0] = 1 + eps / 2
    x[:, -1] = eps / 2
    w = torch.ones(2, width, rank, dtype=dtype, device="cuda")
    if mode == "bgmv":
        expand = ppu_lora_ops.ppu_bgmv_expand_slice
        meta = (ids, torch.tensor([False]))
    else:
        expand = ppu_lora_ops.ppu_sgmv_expand_slice
        meta = _build_segment_meta(ids, pad_tokens=3)
    for add, cast in [(False, True), (True, True), (True, False)]:
        storage = torch.full((m, width + 5), -1.0, dtype=dtype, device="cuda")
        y = storage[:, 1:-1]
        expected = storage.clone()
        # Round the input tie to 1, then optionally round the dot product
        # before adding -1. The unrounded residual is exactly eps / 2.
        expected[(ids >= 0) & (ids < 2), 2 : width + 2] = (
            (0.0 if cast else eps / 2) if add else 1.0
        )
        expand([x], [w], y, *meta, [1], [width], 1.0, add, cast)
        torch.testing.assert_close(storage, expected, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["bgmv", "sgmv"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_expand_nonfinite_and_subnormal_precast_parity(ppu_lora_ops, mode, dtype):
    tiny = torch.finfo(dtype).tiny
    values = [float("nan"), float("inf"), -float("inf"), tiny / 2, -tiny / 2, 1.0]
    x = torch.zeros(len(values), 16, device="cuda")
    x[:, 0] = torch.tensor(values, device="cuda")
    ids = torch.zeros(len(values), device="cuda", dtype=torch.int32)
    w = torch.ones(1, 9, 16, dtype=dtype, device="cuda")
    if mode == "bgmv":
        expand = ppu_lora_ops.ppu_bgmv_expand_slice
        meta = (ids, torch.tensor([False]))
    else:
        expand = ppu_lora_ops.ppu_sgmv_expand_slice
        meta = _build_segment_meta(ids)
    fused = torch.zeros(len(values), 9, dtype=dtype, device="cuda")
    precast = torch.zeros_like(fused)
    for inp, out in [(x, fused), (x.to(dtype), precast)]:
        expand([inp], [w], out, *meta, [0], [9], 1.0, False, True)
    torch.testing.assert_close(fused, precast, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(
        fused[:3, 0], x[:3, 0].to(dtype), atol=0, rtol=0, equal_nan=True
    )


@pytest.mark.parametrize("add", [False, True])
def test_sgmv_invalid_segments_and_indices(ppu_lora_ops, add):
    def idx(values):
        return torch.tensor(values, device="cuda", dtype=torch.int64)

    # Only positions 0, 1, 2 and 6 belong to a valid active segment.
    # Positions 1 and 2 have invalid row indices and must be skipped.
    meta = (
        idx([-1, 8, 4, 0, 3, 4, 6]),
        idx([1, 1, 0, 3, 1, 2, 2**63 - 1]),
        idx([0, 0, 0, 0, -1, 1, 0]),
        idx([5, -1, 2**32, 0, 1, 2, 3]),
        torch.tensor([False]),
    )
    x = torch.arange(1, 8, device="cuda", dtype=torch.float16)[:, None]
    w = torch.ones(1, 5, 1, device="cuda", dtype=x.dtype)
    for op in ["shrink", "expand"]:
        y = torch.full((7, 5), -2.0, device="cuda", dtype=x.dtype)
        expected = torch.zeros_like(y) if op == "shrink" and not add else y.clone()
        expected[5] = 6 - 2 * add
        expected[3] = 4 - 2 * add
        if op == "shrink":
            ppu_lora_ops.ppu_sgmv_shrink(x, [w], [y], *meta, 1.0, add)
        else:
            ppu_lora_ops.ppu_sgmv_expand_slice(
                [x.float()], [w], y, *meta, [0], [5], 1.0, add, True
            )
        assert torch.equal(y, expected)


@pytest.mark.parametrize(
    "mode,m,r",
    [("bgmv", 65537, 9), ("sgmv", 1, 5), ("sgmv", 1025, 23), ("sgmv", 2113, 67)],
)
def test_strided_shrink_and_grid_tails(ppu_lora_ops, mode, m, r):
    h = 65
    x = torch.ones(m, h, dtype=torch.float16, device="cuda")
    w = torch.ones(1, r, h, dtype=x.dtype, device="cuda")
    ids = torch.arange(m, device="cuda", dtype=torch.int32) % 3 - 1
    ids[-1] = 0
    storage = torch.full((m, 2, r + 2), 17.0, device="cuda")
    ys = [storage[:, i, 1:-1] for i in range(2)]
    if mode == "bgmv":
        flag = torch.tensor([False])
        ppu_lora_ops.ppu_bgmv_shrink(x, [w, w], ys, ids, flag, 1.0, False)
        y = torch.full((m, 1), -2.0, device="cuda", dtype=x.dtype)
        b = torch.ones(1, 1, r, dtype=x.dtype, device="cuda")
        ppu_lora_ops.ppu_bgmv_expand_slice(
            [ys[0]], [b], y, ids, flag, [0], [1], 1.0, False, False
        )
        assert torch.equal(y[:, 0], torch.where(ids == 0, h * r, -2).to(x.dtype))
    else:
        ppu_lora_ops.ppu_sgmv_shrink(
            x, [w, w], ys, *_build_segment_meta(ids), 1.0, False
        )
    expected = ((ids == 0).float() * h)[:, None].expand(m, r)
    for out in ys:
        assert torch.equal(out, expected)
    assert (storage[:, :, 0] == 17).all() and (storage[:, :, -1] == 17).all()


@pytest.mark.parametrize("mode", ["bgmv", "sgmv"])
def test_empty_shrink_and_alias_checks(ppu_lora_ops, mode):
    for m, r in [(0, 8), (3, 0), (3, 8)]:
        x = torch.ones((m, 8), dtype=torch.float16, device="cuda")
        w = torch.ones((1, r, 8), device="cuda", dtype=x.dtype)
        ids = torch.zeros(m, dtype=torch.int32, device="cuda")
        if mode == "bgmv":
            shrink = ppu_lora_ops.ppu_bgmv_shrink
            expand = ppu_lora_ops.ppu_bgmv_expand_slice
            meta = (ids, torch.tensor([False]))
        else:
            shrink = ppu_lora_ops.ppu_sgmv_shrink
            expand = ppu_lora_ops.ppu_sgmv_expand_slice
            meta = _build_segment_meta(ids)
        if m == 0 or r == 0:
            shrink(x, [w], [x[:, :r]], *meta, 1.0, False)
            continue
        with pytest.raises(RuntimeError, match="overlap"):
            shrink(x, [w], [x], *meta, 1.0, False)
        with pytest.raises(RuntimeError, match="overlap"):
            expand([x], [w], x, *meta, [0], [8], 1.0, False, True)
        with pytest.raises(RuntimeError, match="row stride"):
            expand([x], [w], x[:1].expand_as(x), *meta, [0], [8], 1.0, True, True)
        assert torch.equal(x, torch.ones_like(x))


@pytest.mark.parametrize("mode", ["bgmv", "sgmv"])
def test_mixed_half_expand_uses_weight_precision(ppu_lora_ops, mode):
    # The fp16 increment vanishes when converted to the bf16 MMA operand.
    x = torch.tensor([[1.0 + 2**-9, -1.0]], device="cuda", dtype=torch.float16)
    b = torch.ones(1, 1, 2, dtype=torch.bfloat16, device="cuda")
    y = torch.ones(1, 1, device="cuda", dtype=b.dtype)
    ids = torch.zeros(1, device="cuda", dtype=torch.int32)
    if mode == "bgmv":
        ppu_lora_ops.ppu_bgmv_expand_slice(
            [x], [b], y, ids, torch.tensor([False]), [0], [1], 1.0, False, True
        )
    else:
        ppu_lora_ops.ppu_sgmv_expand_slice(
            [x], [b], y, *_build_segment_meta(ids), [0], [1], 1.0, False, True
        )
    assert torch.equal(y, torch.zeros_like(y))


def test_sgmv_invalid_dtype_does_not_zero_output(ppu_lora_ops):
    ids = torch.zeros(2, device="cuda", dtype=torch.int32)
    x = torch.ones(2, 5, dtype=torch.float32, device="cuda")
    w = torch.ones(1, 5, 5, dtype=x.dtype, device="cuda")
    y = torch.full_like(x, 17.0)
    with pytest.raises(RuntimeError, match="fp16 or bf16"):
        ppu_lora_ops.ppu_sgmv_shrink(x, [w], [y], *_build_segment_meta(ids), 1.0, False)
    assert torch.equal(y, torch.full_like(x, 17.0))


def test_current_stream_and_device_restoration(ppu_lora_ops):
    previous = torch.cuda.current_device()
    target = (previous + 1) % torch.cuda.device_count()
    with torch.cuda.stream(torch.cuda.Stream(device=target)):
        device = torch.device("cuda", target)
        x = torch.ones(2, 5, dtype=torch.float16, device=device)
        w = torch.ones(1, 5, 5, dtype=x.dtype, device=device)
        ids = torch.tensor([0, -1], dtype=torch.int32, device=device)
        meta = _build_segment_meta(ids)
        buf = torch.full_like(x, 17.0, dtype=torch.float32)
        y = torch.zeros_like(x)
        with torch.cuda.device(previous):
            for shrink, expand, route in (
                (
                    ppu_lora_ops.ppu_bgmv_shrink,
                    ppu_lora_ops.ppu_bgmv_expand_slice,
                    (ids, meta[-1]),
                ),
                (
                    ppu_lora_ops.ppu_sgmv_shrink,
                    ppu_lora_ops.ppu_sgmv_expand_slice,
                    meta,
                ),
            ):
                shrink(x, [w], [buf], *route, 1.0, False)
                assert torch.cuda.current_device() == previous
                expand([buf], [w], y, *route, [0], [5], 1.0, True, True)
                assert torch.cuda.current_device() == previous
        assert y.cpu().tolist() == [[50.0] * 5, [0.0] * 5]

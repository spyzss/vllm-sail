# SPDX-License-Identifier: Apache-2.0
"""Device numerical, edge-case, torch.compile, and latency checks for native
PPU GDN prefill conv (`_ppu_C::gdn_prefill_conv`)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("requires a real PPU/CUDA device", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

from vllm_sail import _custom_ops as sail_ops  # noqa: E402

pytestmark = [pytest.mark.ppu]


@pytest.fixture(scope="module")
def ppu_gdn_conv_ops():
    if not sail_ops.ensure_gdn_prefill_conv_initialized():
        pytest.skip("vllm_sail._C gdn_prefill_conv op is not built in this environment")
    return sail_ops


def ref_gdn_prefill_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    head_dim: int,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
    null_block_id: int = 0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Exact FP32 reference matching upstream causal_conv1d_fn + fused_post_conv_prep."""
    num_tokens, dim = x.shape
    H = num_k_heads
    HV = A_log.shape[0]
    D = head_dim
    assert dim == (2 * H + HV) * D

    device = x.device
    new_state = conv_states.clone()
    q = torch.zeros(num_tokens, H, D, dtype=torch.bfloat16, device=device)
    k = torch.zeros(num_tokens, H, D, dtype=torch.bfloat16, device=device)
    v = torch.zeros(num_tokens, HV, D, dtype=torch.bfloat16, device=device)
    g = torch.zeros(num_tokens, HV, dtype=torch.float32, device=device)
    beta = torch.zeros(num_tokens, HV, dtype=torch.float32, device=device)

    num_seqs = query_start_loc.shape[0] - 1
    if num_tokens == 0 or num_seqs == 0:
        return q, k, v, g, beta, new_state

    w_f32 = weight.float()  # (dim, 4)
    A_log_f32 = A_log.float()
    dt_bias_f32 = dt_bias.float()
    qsl_cpu = query_start_loc.cpu().tolist()
    slots = cache_indices[:, 0] if cache_indices.dim() > 1 else cache_indices
    slots_cpu = slots.cpu().tolist()
    init_cpu = has_initial_state.cpu().tolist()

    for s in range(num_seqs):
        start, end = qsl_cpu[s], qsl_cpu[s + 1]
        seqlen = end - start
        if seqlen <= 0:
            continue
        slot = slots_cpu[s]
        if null_block_id >= 0 and slot == null_block_id:
            continue

        x_seq = x[start:end]  # (seqlen, dim)
        if init_cpu[s]:
            hist = new_state[slot, :, :3].transpose(0, 1).clone()  # (3, dim)
        else:
            hist = torch.zeros(3, dim, dtype=torch.bfloat16, device=device)

        x_padded = torch.cat([hist, x_seq], dim=0)  # (seqlen + 3, dim)
        # Update conv_states with last 3 raw inputs (bit-exact bf16).
        new_state[slot, :, :3] = x_padded[-3:].transpose(0, 1)

        xp = x_padded.float()
        conv = (
            xp[0:seqlen] * w_f32[:, 0]
            + xp[1 : seqlen + 1] * w_f32[:, 1]
            + xp[2 : seqlen + 2] * w_f32[:, 2]
            + xp[3 : seqlen + 3] * w_f32[:, 3]
        )
        act = F.silu(conv)

        q_seq = act[:, : H * D].view(seqlen, H, D)
        k_seq = act[:, H * D : 2 * H * D].view(seqlen, H, D)
        v_seq = act[:, 2 * H * D :].view(seqlen, HV, D)

        q_seq = q_seq * torch.rsqrt((q_seq * q_seq).sum(dim=-1, keepdim=True) + 1e-6)
        k_seq = k_seq * torch.rsqrt((k_seq * k_seq).sum(dim=-1, keepdim=True) + 1e-6)

        q[start:end] = q_seq.to(torch.bfloat16)
        k[start:end] = k_seq.to(torch.bfloat16)
        v[start:end] = v_seq.to(torch.bfloat16)

        xg = a[start:end].float() + dt_bias_f32
        sp = F.softplus(xg, beta=1.0, threshold=20.0)
        gv = -torch.exp(A_log_f32) * sp
        if output_g_exp:
            gv = torch.exp(gv)
        g[start:end] = gv
        beta[start:end] = beta_scale * torch.sigmoid(b[start:end].float())

    return q, k, v, g, beta, new_state


def _run_case(
    ppu_gdn_conv_ops,
    seqlens: list[int],
    *,
    H: int = 4,
    HV: int = 8,
    dim_first: bool = True,
    output_g_exp: bool = False,
    num_spec: int = 0,
    beta_scale: float = 1.0,
    dt_bias_dtype: torch.dtype = torch.float32,
    null_block_id: int = 0,
    use_2d_cache_indices: bool = False,
    qsl_offset: int = 0,
    strided_metadata: bool = False,
    seed: int = 42,
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    D = 128
    width = 4
    state_len = width - 1 + num_spec
    dim = (2 * H + HV) * D
    num_tokens = qsl_offset + sum(seqlens)
    num_seqs = len(seqlens)
    num_lines = 2 * max(num_seqs, 1) + 4

    # Row-strided views of wider projections, matching QwenGatedDeltaNetAttention.
    proj = torch.randn(
        num_tokens, dim + HV * D, device=device, dtype=torch.bfloat16, generator=gen
    )
    x = proj[:, :dim]
    ba = torch.randn(
        num_tokens, 2 * HV, device=device, dtype=torch.bfloat16, generator=gen
    )
    b, a = ba[:, :HV], ba[:, HV:]
    weight = (
        torch.randn(dim, width, device=device, dtype=torch.bfloat16, generator=gen)
        * 0.5
    )
    A_log = torch.randn(HV, device=device, dtype=torch.float32, generator=gen) * 0.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32, generator=gen).to(
        dt_bias_dtype
    )

    if dim_first:
        state = torch.randn(num_lines, dim, state_len, device=device, generator=gen).to(
            torch.bfloat16
        )
    else:
        state = (
            torch.randn(num_lines, state_len, dim, device=device, generator=gen)
            .transpose(-1, -2)
            .to(torch.bfloat16)
        )

    qsl = torch.full((num_seqs + 1,), qsl_offset, dtype=torch.int32, device=device)
    if num_seqs > 0:
        qsl[1:] = qsl_offset + torch.tensor(
            seqlens, dtype=torch.int32, device=device
        ).cumsum(0)

    lines = torch.randperm(num_lines - 1, device=device, generator=gen)[:num_seqs] + 1
    if num_seqs > 2 and null_block_id >= 0:
        lines[-1] = null_block_id
    if num_seqs and null_block_id < 0:
        lines[0] = 0
    cache_indices = lines.to(torch.int32)
    if use_2d_cache_indices:
        cache_indices = torch.stack(
            [cache_indices, torch.full_like(cache_indices, 999)], dim=1
        )
    has_init = torch.rand(num_seqs, device=device, generator=gen) < 0.6
    if num_seqs > 1:
        has_init[0] = True
        has_init[1] = False

    if strided_metadata:
        cache_indices = torch.stack((cache_indices, -cache_indices), dim=-1)[..., 0]
        has_init = torch.stack((~has_init, has_init), dim=1).byte()[:, 1]

    ref_q, ref_k, ref_v, ref_g, ref_beta, ref_state = ref_gdn_prefill_conv(
        x,
        weight,
        state,
        qsl,
        cache_indices,
        has_init,
        a,
        b,
        A_log,
        dt_bias,
        H,
        D,
        output_g_exp=output_g_exp,
        beta_scale=beta_scale,
        null_block_id=null_block_id,
    )

    got_state = state.clone()
    got_q = torch.empty(num_tokens, H, D, dtype=torch.bfloat16, device=device)
    got_k = torch.empty(num_tokens, H, D, dtype=torch.bfloat16, device=device)
    got_v = torch.empty(num_tokens, HV, D, dtype=torch.bfloat16, device=device)
    got_g = torch.empty(num_tokens, HV, dtype=torch.float32, device=device)
    got_beta = torch.empty(num_tokens, HV, dtype=torch.float32, device=device)

    ppu_gdn_conv_ops.gdn_prefill_conv(
        x,
        weight,
        got_state,
        qsl,
        cache_indices,
        has_init,
        a,
        b,
        A_log,
        dt_bias,
        got_q,
        got_k,
        got_v,
        got_g,
        got_beta,
        H,
        D,
        output_g_exp,
        beta_scale,
        null_block_id,
    )
    torch.cuda.synchronize()

    valid = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    qsl_cpu = qsl.cpu().tolist()
    slots_cpu = lines.cpu().tolist()
    for i in range(num_seqs):
        if null_block_id >= 0 and slots_cpu[i] == null_block_id:
            continue
        valid[qsl_cpu[i] : qsl_cpu[i + 1]] = True

    if valid.any():
        torch.testing.assert_close(got_q[valid], ref_q[valid], atol=0.0125, rtol=2**-7)
        torch.testing.assert_close(got_k[valid], ref_k[valid], atol=0.0125, rtol=2**-7)
        torch.testing.assert_close(got_v[valid], ref_v[valid], atol=0.032, rtol=2**-7)
        torch.testing.assert_close(got_g[valid], ref_g[valid], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(
            got_beta[valid], ref_beta[valid], atol=1e-5, rtol=1e-4
        )
    # Conv state writeback must be bit-exact (including untouched null & spec slots).
    torch.testing.assert_close(got_state, ref_state, atol=0, rtol=0)


@pytest.mark.parametrize(
    "seqlens,H,HV,dim_first,output_g_exp,num_spec,beta_scale,dt_bias_dtype,use_2d_ci,qsl_offset",
    [
        ([1], 2, 4, True, False, 0, 1.0, torch.float32, False, 0),
        ([2, 1, 3], 2, 6, True, False, 3, 1.0, torch.float32, False, 0),
        ([5, 64, 1, 2, 33, 100], 4, 8, True, False, 3, 2.0, torch.bfloat16, True, 0),
        ([4096, 3, 2047], 4, 8, False, True, 3, 2.0, torch.float32, False, 0),
        ([0, 7, 0, 19, 2], 2, 4, True, False, 1, 0.5, torch.bfloat16, False, 0),
        (
            [1] * 300 + [70] + [2] * 40 + [129],
            2,
            6,
            True,
            False,
            0,
            1.0,
            torch.float32,
            False,
            0,
        ),
        (
            [1] * 600 + [2] * 400 + [3] * 100,
            2,
            4,
            True,
            False,
            0,
            1.0,
            torch.float32,
            False,
            0,
        ),
        ([17, 35, 64], 16, 32, True, False, 0, 1.0, torch.bfloat16, False, 4),
        ([512, 1024], 16, 48, False, True, 0, 1.5, torch.float32, True, 0),
    ],
)
@torch.inference_mode()
def test_gdn_prefill_conv_ppu_numeric_parity(
    ppu_gdn_conv_ops,
    seqlens,
    H,
    HV,
    dim_first,
    output_g_exp,
    num_spec,
    beta_scale,
    dt_bias_dtype,
    use_2d_ci,
    qsl_offset,
):
    _run_case(
        ppu_gdn_conv_ops,
        seqlens,
        H=H,
        HV=HV,
        dim_first=dim_first,
        output_g_exp=output_g_exp,
        num_spec=num_spec,
        beta_scale=beta_scale,
        dt_bias_dtype=dt_bias_dtype,
        use_2d_cache_indices=use_2d_ci,
        qsl_offset=qsl_offset,
    )


@torch.inference_mode()
def test_gdn_prefill_conv_zero_tokens_and_null_block_disabled(ppu_gdn_conv_ops):
    # Zero tokens: must succeed cleanly without touching state.
    _run_case(ppu_gdn_conv_ops, [], H=2, HV=4, null_block_id=0)
    _run_case(ppu_gdn_conv_ops, [0, 0], H=1, HV=1)
    # null_block_id = -1: slot 0 is a valid active slot, not skipped.
    _run_case(ppu_gdn_conv_ops, [4, 9], H=2, HV=4, null_block_id=-1)


@pytest.mark.parametrize("two_dimensional", [False, True])
@torch.inference_mode()
def test_gdn_prefill_short_strided_metadata(ppu_gdn_conv_ops, two_dimensional):
    for length in (1, 2, 3):
        _run_case(
            ppu_gdn_conv_ops,
            [length, length, 0],
            H=1,
            HV=1,
            dim_first=two_dimensional,
            num_spec=2,
            use_2d_cache_indices=two_dimensional,
            strided_metadata=True,
            null_block_id=-1,
        )


def _small_args(device="cuda"):
    # Single-token sequence, H = 1, HV = 2. Sentinels detect skipped stores.
    def full(*shape, value=0, dtype=torch.bfloat16):
        return torch.full(shape, value, dtype=dtype, device=device)

    return [
        full(1, 512, value=1),
        full(512, 4, value=1),
        full(2, 512, 3, value=2),
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        full(1, value=1, dtype=torch.int32),
        full(1, dtype=torch.bool),
        full(1, 2),
        full(1, 2),
        full(2, dtype=torch.float32),
        full(2),
        full(1, 1, 128, value=-3),
        full(1, 1, 128, value=-3),
        full(1, 2, 128, value=-3),
        full(1, 2, value=-3, dtype=torch.float32),
        full(1, 2, value=-3, dtype=torch.float32),
        1,
        128,
        False,
        1.0,
        0,
    ]


@pytest.mark.parametrize("exp_gate", [False, True])
@torch.inference_mode()
def test_gdn_prefill_extreme_gates(ppu_gdn_conv_ops, exp_gate):
    args = _small_args()
    args[6][0, 0], args[6][0, 1] = -20, -100
    args[7][0, 0], args[7][0, 1] = -100, 100
    args[8][0], args[8][1] = 20, 100
    args[0][:, 256:] = -torch.finfo(torch.bfloat16).max
    args[1][:, 3] = 2
    args[17:19] = [exp_gate, 2.0]
    ppu_gdn_conv_ops.gdn_prefill_conv(*args)
    assert args[12].eq(0).all()
    # exp(t) * softplus(-t) is 1 to fp32 precision for t = 20 and 100.
    want = torch.full_like(args[13], -1.0)
    torch.testing.assert_close(args[13], want.exp() if exp_gate else want)
    torch.testing.assert_close(args[14].cpu(), torch.tensor([[0.0, 2.0]]))


@pytest.mark.parametrize(
    "bounds,slot",
    [
        ([0], 1),
        ([-1, 1], 1),
        ([0, 2], 1),
        ([1, 0], 1),
        ([0, 1], -1),
        ([0, 1], 2),
        ([0, 1], 0),
    ],
)
@torch.inference_mode()
def test_gdn_prefill_skips_invalid_spans_and_slots(ppu_gdn_conv_ops, bounds, slot):
    args = _small_args()
    args[3] = torch.tensor(bounds, dtype=torch.int32, device="cuda")
    args[4].fill_(slot)
    ppu_gdn_conv_ops.gdn_prefill_conv(*args)
    assert args[2].eq(2).all()
    for out in args[10:15]:
        assert out.eq(-3).all()


@torch.inference_mode()
def test_gdn_prefill_binding_checks(ppu_gdn_conv_ops):
    args = _small_args()
    for index, invalid, message in (
        (1, args[1][:, :3], "weight"),
        (2, args[2][:1].expand_as(args[2]), "conv_states"),
        (3, args[3].long(), "query_start_loc"),
        (4, args[4].view(1, 1)[:, :0], "cache_indices"),
        (4, args[4].view(1, 1, 1), "cache_indices"),
        (5, args[5].int(), "has_initial_state"),
        (8, args[8].bfloat16(), "A_log"),
        (9, args[9].half(), "dt_bias"),
        (9, args[9].cpu(), "same PPU device"),
        (10, args[10].float(), "q must be bfloat16"),
        (15, 0, "num_k_heads"),
        (15, 2**62 + 1, "num_k_heads"),
        (16, 64, "head_dim"),
        (19, 2**32, "null_block_id"),
    ):
        with pytest.raises(RuntimeError, match=message):
            ppu_gdn_conv_ops.gdn_prefill_conv(
                *args[:index], invalid, *args[index + 1 :]
            )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two PPUs")
@torch.inference_mode()
def test_gdn_prefill_restores_active_device(ppu_gdn_conv_ops):
    with torch.cuda.device(0), torch.cuda.stream(torch.cuda.Stream(device=1)):
        args = _small_args("cuda:1")
        with torch.cuda.device(0):
            ppu_gdn_conv_ops.gdn_prefill_conv(*args)
            assert torch.cuda.current_device() == 0
        assert args[2][1, :, -1].eq(1).all()
        assert args[14].eq(0.5).all()


@torch.inference_mode()
def test_gdn_prefill_conv_torch_compile_fullgraph(ppu_gdn_conv_ops):
    device = torch.device("cuda")
    H, HV, D = 4, 8, 128
    dim = (2 * H + HV) * D
    num_tokens = 27

    x = torch.randn(num_tokens, dim, dtype=torch.bfloat16, device=device)
    weight = torch.randn(dim, 4, dtype=torch.bfloat16, device=device) * 0.5
    state_init = torch.randn(8, dim, 3, dtype=torch.bfloat16, device=device)
    qsl = torch.tensor([0, 5, 24, 27], dtype=torch.int32, device=device)
    cache_indices = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    has_init = torch.tensor([True, False, True], dtype=torch.bool, device=device)
    a = torch.randn(num_tokens, HV, dtype=torch.bfloat16, device=device)
    b = torch.randn(num_tokens, HV, dtype=torch.bfloat16, device=device)
    A_log = torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = torch.randn(HV, dtype=torch.bfloat16, device=device)

    def run_op(inp, st_in):
        st = st_in.clone()
        q = torch.empty(num_tokens, H, D, dtype=torch.bfloat16, device=inp.device)
        k = torch.empty(num_tokens, H, D, dtype=torch.bfloat16, device=inp.device)
        v = torch.empty(num_tokens, HV, D, dtype=torch.bfloat16, device=inp.device)
        g = torch.empty(num_tokens, HV, dtype=torch.float32, device=inp.device)
        beta = torch.empty(num_tokens, HV, dtype=torch.float32, device=inp.device)
        ppu_gdn_conv_ops.gdn_prefill_conv(
            inp,
            weight,
            st,
            qsl,
            cache_indices,
            has_init,
            a,
            b,
            A_log,
            dt_bias,
            q,
            k,
            v,
            g,
            beta,
            H,
            D,
            False,
            1.0,
            0,
        )
        return q, k, v, g, beta, st

    eager_out = run_op(x, state_init)
    compiled_out = torch.compile(run_op, fullgraph=True, backend="eager")(x, state_init)
    for got, want in zip(compiled_out, eager_out, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@torch.inference_mode()
def test_gdn_prefill_conv_ppu_microbenchmark(ppu_gdn_conv_ops):
    """Verify fused HGGC kernel outperforms unfused PyTorch baseline on PPU."""
    device = torch.device("cuda")
    L, H, HV, D = 4096, 16, 32, 128
    dim = (2 * H + HV) * D

    x = torch.randn(L, dim, dtype=torch.bfloat16, device=device)
    weight = torch.randn(dim, 4, dtype=torch.bfloat16, device=device) * 0.5
    weight_c1d = weight.unsqueeze(1).contiguous()
    state = torch.zeros(4, dim, 3, dtype=torch.bfloat16, device=device)
    qsl = torch.tensor([0, L], dtype=torch.int32, device=device)
    ci = torch.tensor([1], dtype=torch.int32, device=device)
    hi = torch.tensor([False], dtype=torch.bool, device=device)
    a = torch.randn(L, HV, dtype=torch.bfloat16, device=device)
    b = torch.randn(L, HV, dtype=torch.bfloat16, device=device)
    A_log = torch.randn(HV, dtype=torch.float32, device=device)
    dt_bias = torch.randn(HV, dtype=torch.float32, device=device)
    q = torch.empty(L, H, D, dtype=torch.bfloat16, device=device)
    k = torch.empty(L, H, D, dtype=torch.bfloat16, device=device)
    v = torch.empty(L, HV, D, dtype=torch.bfloat16, device=device)
    g = torch.empty(L, HV, dtype=torch.float32, device=device)
    beta = torch.empty(L, HV, dtype=torch.float32, device=device)

    def run_fused():
        ppu_gdn_conv_ops.gdn_prefill_conv(
            x,
            weight,
            state,
            qsl,
            ci,
            hi,
            a,
            b,
            A_log,
            dt_bias,
            q,
            k,
            v,
            g,
            beta,
            H,
            D,
            False,
            1.0,
            0,
        )

    def run_unfused():
        x_pad = F.pad(x.transpose(0, 1).unsqueeze(0), (3, 0))
        act = F.silu(F.conv1d(x_pad, weight_c1d, groups=dim)).squeeze(0).transpose(0, 1)
        state[1, :, :3] = x[-3:].transpose(0, 1)
        qf = act[:, : H * D].reshape(L, H, D).float()
        kf = act[:, H * D : 2 * H * D].reshape(L, H, D).float()
        _ = (qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)).to(
            torch.bfloat16
        )
        _ = (kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)).to(
            torch.bfloat16
        )
        _ = act[:, 2 * H * D :].reshape(L, HV, D).contiguous()
        _ = -torch.exp(A_log) * F.softplus(a.float() + dt_bias, threshold=20.0)
        _ = torch.sigmoid(b.float())

    def time_ms(fn, warmup=5, iters=20):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    fused_ms = time_ms(run_fused)
    unfused_ms = time_ms(run_unfused)
    assert fused_ms < unfused_ms, (
        f"Expected fused kernel ({fused_ms:.3f} ms) to beat unfused ({unfused_ms:.3f} ms)"
    )

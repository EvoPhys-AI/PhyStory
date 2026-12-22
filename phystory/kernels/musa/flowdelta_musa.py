"""Forward-only Moore Threads MUSA (MP31 / MTT S5000) FlowDelta & P4-D TileLang kernels.

Provides:
  1. TileLang-MUSA Async-TME FullCol SQMMA forward P4-D kernel (`p4_bf16_fwd_mp31`, 96 KiB SMEM)
     for BF16 memory operands.
  2. TileLang-MUSA 2-term BF16-Ozaki SQMMA forward P4-D kernel (`p4_fp32_ozaki_fwd_mp31`)
     for FP32 target operands (exact 12-nine precision without GPU FP64).
  3. Clean fallback to native muBLAS/PyTorch FP32/BF16 FlowDelta recurrence when TileLang
     is not installed or disabled via `PHYSTORY_MUSA_TILELANG=0`.
"""

from functools import lru_cache
from typing import Optional

import torch

from phystory.attention.flowdelta import (
    framewise_scan_reference,
    p4_transform,
    prepare_flowdelta_qkv,
)
from phystory.config import DEFAULT_P4_COEFFICIENTS
from .backend_policy import tilelang_available


_A1, _A2, _A3, _A4 = DEFAULT_P4_COEFFICIENTS
_D = 128

_MP31_BF16_COMPILE_FLAGS = [
    "-fmusa-flush-denormals-to-zero",
    "-fno-signed-zeros",
    "-fno-strict-aliasing",
    "-mllvm", "-misched=mtgpu-max-ilp",
    "-mllvm", "-mtgpu-tiny-offset-hint=1",
    "-mllvm", "-misched-recompute-slotindex=1",
    "-mllvm", "-mtgpu-if-convert=1",
    "-mllvm", "-mtgpu-combine-fop-instr=1",
]

_MP31_OZAKI_COMPILE_FLAGS = [
    "-O3",
    "-fno-signed-zeros",
    "-fmusa-flush-denormals-to-zero",
    "-mllvm", "-mtgpu-if-convert=1",
    "-mllvm", "-misched=mtgpu-max-ilp",
    "-mllvm", "-mtgpu-tiny-offset-hint=1",
    "-mllvm", "-misched-recompute-slotindex=1",
    "-mllvm", "-mtgpu-combine-fop-instr=1",
]


def _canon_contig(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    if x.ndim > 1 and any(d == 1 for d in x.shape):
        expected = 1
        ok = True
        for d, st in zip(reversed(x.shape), reversed(x.stride())):
            if st != expected:
                ok = False
                break
            expected *= d
        if not ok:
            x = x.reshape(-1).reshape(x.shape)
    return x


@lru_cache(maxsize=1)
def _get_bf16_fwd_kernel():
    import tilelang
    import tilelang.language as T

    pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    }

    @tilelang.jit(
        target="musa",
        out_idx=[],
        pass_configs=pass_configs,
        compile_flags=_MP31_BF16_COMPILE_FLAGS,
    )
    def _factory():
        M = T.dynamic("M")
        D = _D
        POL = T.GemmWarpPolicy.FullCol

        @T.prim_func
        def p4_bf16_fwd_mp31(
            C: T.Tensor((M, D, D), "bfloat16"),
            A: T.Tensor((M, D, D), "bfloat16"),
            G: T.Tensor((M, D), "float32"),
            Ce: T.Tensor((M, D, D), "bfloat16"),
            U: T.Tensor((M, D, D), "bfloat16"),
        ):
            with T.Kernel(M, threads=512) as (m,):
                K_buf = T.alloc_shared((D, D), "bfloat16")
                MN_buf = T.alloc_shared((D, D), "bfloat16")
                A_buf = T.alloc_shared((D, D), "bfloat16")

                bar_c = T.alloc_barrier(arrive_count=512)
                bar_a = T.alloc_barrier(arrive_count=512)
                T.sync_threads()

                acc = T.alloc_fragment((D, D), "float32")
                N_bf = T.alloc_fragment((D, D), "bfloat16")
                g_loc = T.alloc_fragment((D,), "float32")

                T.copy(C[m, 0:D, 0:D], K_buf, barrier=bar_c)
                T.barrier_arrive(bar_c)
                T.copy(A[m, 0:D, 0:D], A_buf, barrier=bar_a)
                T.barrier_arrive(bar_a)
                for j in T.Parallel(D):
                    g_loc[j] = G[m, j]

                T.barrier_wait(bar_c, 0)
                for i, j in T.Parallel(D, D):
                    gj = g_loc[j]
                    acc[i, j] = T.cast(K_buf[i, j], "float32") * gj + T.if_then_else(i == j, gj - 1.0, 0.0)
                T.copy(acc, N_bf)
                T.sync_threads()
                T.copy(N_bf, K_buf)
                T.copy(N_bf, MN_buf)
                T.sync_threads()

                # GEMM 1: T2 = N @ N; R = A3 * N + A4 * T2
                T.gemm(K_buf, MN_buf, acc, clear_accum=True, policy=POL)
                T.sync_threads()
                T.copy(acc, K_buf)
                for i, j in T.Parallel(D, D):
                    acc[i, j] = _A3 * T.cast(N_bf[i, j], "float32") + _A4 * acc[i, j]
                T.copy(acc, MN_buf)
                T.sync_threads()

                # GEMM 2: TR = T2 @ R; P = A1 * N + A2 * T2 + TR
                T.gemm(K_buf, MN_buf, acc, clear_accum=True, policy=POL)
                for i, j in T.Parallel(D, D):
                    acc[i, j] = (
                        _A1 * T.cast(N_bf[i, j], "float32")
                        + _A2 * T.cast(K_buf[i, j], "float32")
                        + acc[i, j]
                    )
                T.sync_threads()
                T.copy(acc, K_buf)
                T.copy(N_bf, MN_buf)
                T.sync_threads()

                # GEMM 3: PN = P @ N
                T.gemm(K_buf, MN_buf, acc, clear_accum=True, policy=POL)
                T.barrier_wait(bar_a, 0)

                for i, j in T.Parallel(D, D):
                    Ce[m, i, j] = T.cast(T.cast(N_bf[i, j], "float32") + acc[i, j], "bfloat16")
                T.gemm(K_buf, A_buf, acc, clear_accum=True, policy=POL, wg_wait=-1)
                T.wait_wgmma(0)
                for i, j in T.Parallel(D, D):
                    U[m, i, j] = T.cast(T.cast(A_buf[i, j], "float32") + acc[i, j], "bfloat16")

        return p4_bf16_fwd_mp31

    return _factory()


@lru_cache(maxsize=1)
def _get_fp32_ozaki_fwd_kernel():
    import tilelang
    import tilelang.language as T

    pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    }

    @tilelang.jit(
        target="musa",
        out_idx=[],
        pass_configs=pass_configs,
        compile_flags=_MP31_OZAKI_COMPILE_FLAGS,
    )
    def _factory():
        M = T.dynamic("M")
        D = _D
        POL = T.GemmWarpPolicy.FullCol

        @T.prim_func
        def p4_fp32_ozaki_fwd_mp31(
            C: T.Tensor((M, D, D), "float32"),
            A: T.Tensor((M, D, D), "float32"),
            G: T.Tensor((M, D), "float32"),
            Ce: T.Tensor((M, D, D), "float32"),
            U: T.Tensor((M, D, D), "float32"),
        ):
            with T.Kernel(M, threads=512) as (m,):
                K_hi = T.alloc_shared((D, D), "bfloat16")
                K_lo = T.alloc_shared((D, D), "bfloat16")
                M_hi = T.alloc_shared((D, D), "bfloat16")
                M_lo = T.alloc_shared((D, D), "bfloat16")
                S_fp = T.alloc_shared((D, D), "float32")

                acc = T.alloc_fragment((D, D), "float32")
                N_reg = T.alloc_fragment((D, D), "float32")
                g_loc = T.alloc_fragment((D,), "float32")

                T.copy(C[m, 0:D, 0:D], S_fp)
                for j in T.Parallel(D):
                    g_loc[j] = G[m, j]
                T.sync_threads()

                for i, j in T.Parallel(D, D):
                    gj = g_loc[j]
                    v = S_fp[i, j] * gj + T.if_then_else(i == j, gj - 1.0, 0.0)
                    N_reg[i, j] = v
                    hi = T.cast(v, "bfloat16")
                    K_hi[i, j] = hi
                    K_lo[i, j] = T.cast(v - T.cast(hi, "float32"), "bfloat16")
                for i, j in T.Parallel(D, D):
                    v = N_reg[i, j]
                    hi = T.cast(v, "bfloat16")
                    M_hi[i, j] = hi
                    M_lo[i, j] = T.cast(v - T.cast(hi, "float32"), "bfloat16")
                T.sync_threads()

                # Ozaki GEMM 1: T2 = N @ N
                T.gemm(K_hi, M_lo, acc, clear_accum=True, policy=POL)
                T.gemm(K_lo, M_hi, acc, clear_accum=False, policy=POL)
                T.gemm(K_hi, M_hi, acc, clear_accum=False, policy=POL)
                T.sync_threads()

                for i, j in T.Parallel(D, D):
                    v = acc[i, j]
                    hi = T.cast(v, "bfloat16")
                    K_hi[i, j] = hi
                    K_lo[i, j] = T.cast(v - T.cast(hi, "float32"), "bfloat16")
                for i, j in T.Parallel(D, D):
                    r = _A3 * N_reg[i, j] + _A4 * acc[i, j]
                    hi = T.cast(r, "bfloat16")
                    M_hi[i, j] = hi
                    M_lo[i, j] = T.cast(r - T.cast(hi, "float32"), "bfloat16")
                T.sync_threads()

                # Ozaki GEMM 2: TR = T2 @ R
                T.gemm(K_hi, M_lo, acc, clear_accum=True, policy=POL)
                T.gemm(K_lo, M_hi, acc, clear_accum=False, policy=POL)
                T.gemm(K_hi, M_hi, acc, clear_accum=False, policy=POL)
                T.sync_threads()

                for i, j in T.Parallel(D, D):
                    t2 = T.cast(K_hi[i, j], "float32") + T.cast(K_lo[i, j], "float32")
                    p = _A1 * N_reg[i, j] + _A2 * t2 + acc[i, j]
                    hi = T.cast(p, "bfloat16")
                    K_hi[i, j] = hi
                    K_lo[i, j] = T.cast(p - T.cast(hi, "float32"), "bfloat16")
                for i, j in T.Parallel(D, D):
                    v = N_reg[i, j]
                    hi = T.cast(v, "bfloat16")
                    M_hi[i, j] = hi
                    M_lo[i, j] = T.cast(v - T.cast(hi, "float32"), "bfloat16")
                T.sync_threads()

                # Ozaki GEMM 3: PN = P @ N -> Ce = N + PN
                T.gemm(K_hi, M_lo, acc, clear_accum=True, policy=POL)
                T.gemm(K_lo, M_hi, acc, clear_accum=False, policy=POL)
                T.gemm(K_hi, M_hi, acc, clear_accum=False, policy=POL)
                for i, j in T.Parallel(D, D):
                    S_fp[i, j] = N_reg[i, j] + acc[i, j]
                T.sync_threads()
                T.copy(S_fp, Ce[m, 0:D, 0:D])
                T.sync_threads()

                # Ozaki GEMM 4: PA = P @ A -> U = A + PA
                T.copy(A[m, 0:D, 0:D], S_fp)
                T.sync_threads()
                for i, j in T.Parallel(D, D):
                    v = S_fp[i, j]
                    N_reg[i, j] = v
                    hi = T.cast(v, "bfloat16")
                    M_hi[i, j] = hi
                    M_lo[i, j] = T.cast(v - T.cast(hi, "float32"), "bfloat16")
                T.sync_threads()

                T.gemm(K_hi, M_lo, acc, clear_accum=True, policy=POL)
                T.gemm(K_lo, M_hi, acc, clear_accum=False, policy=POL)
                T.gemm(K_hi, M_hi, acc, clear_accum=False, policy=POL)
                for i, j in T.Parallel(D, D):
                    S_fp[i, j] = N_reg[i, j] + acc[i, j]
                T.sync_threads()
                T.copy(S_fp, U[m, 0:D, 0:D])

        return p4_fp32_ozaki_fwd_mp31

    return _factory()


@torch.no_grad()
def p4_transform_mp31_forward(
    correction: torch.Tensor,
    additive: torch.Tensor,
    decay: torch.Tensor,
    coefficients: tuple[float, float, float, float] = DEFAULT_P4_COEFFICIENTS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch forward P4-D transform to MP31 TileLang SQMMA (BF16 or FP32 Ozaki)."""
    if (
        correction.device.type == "musa"
        and correction.shape[-1] == 128
        and coefficients == DEFAULT_P4_COEFFICIENTS
        and tilelang_available()
    ):
        orig_shape = correction.shape
        m = int(correction.numel() // (_D * _D))
        c_flat = _canon_contig(correction.reshape(m, _D, _D))
        a_flat = _canon_contig(additive.reshape(m, _D, _D))
        g_flat = _canon_contig(decay.float().reshape(m, _D))
        ce = torch.empty_like(c_flat)
        u = torch.empty_like(a_flat)
        if correction.dtype == torch.bfloat16:
            _get_bf16_fwd_kernel()(c_flat, a_flat, g_flat, ce, u)
            return ce.reshape(orig_shape), u.reshape(orig_shape)
        if correction.dtype == torch.float32:
            _get_fp32_ozaki_fwd_kernel()(c_flat, a_flat, g_flat, ce, u)
            return ce.reshape(orig_shape), u.reshape(orig_shape)
    return p4_transform(correction, additive, decay, coefficients=coefficients)


@torch.no_grad()
def flowdelta_core_musa(
    qkv: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    frames: int,
    spatial: int,
    *,
    initial: Optional[torch.Tensor] = None,
    target: bool = False,
    state_only: bool = False,
    forward_only: bool = False,
    coefficients: tuple[float, float, float, float] = DEFAULT_P4_COEFFICIENTS,
):
    """Forward-only FlowDelta recurrence on Moore Threads MTT S5000 (MUSA MP31)."""
    batch, tokens, _, heads, dim = qkv.shape
    low = not target

    q, k, v = prepare_flowdelta_qkv(qkv, qw, kw, cos, sin, frames, spatial, low_precision=low)
    coeff = beta.reshape(batch * heads, frames, spatial, 1).to(k.dtype)
    correction = -(k.transpose(-1, -2) @ (coeff * k))
    additive = k.transpose(-1, -2) @ (coeff * v)

    gates = decay.reshape(batch * heads, frames, dim).float().contiguous()
    state = (
        torch.zeros(batch * heads, dim, dim, device=qkv.device, dtype=torch.float32)
        if initial is None
        else initial.transpose(-1, -2).reshape(batch * heads, dim, dim).float().contiguous()
    )

    c_eff, a_eff = p4_transform_mp31_forward(correction, additive, gates, coefficients=coefficients)
    mf, mr, last = framewise_scan_reference(
        c_eff.to(correction.dtype),
        a_eff.to(additive.dtype),
        torch.ones_like(gates),
        state,
        low_precision=low,
        forward_only=forward_only,
    )
    final = last.reshape(batch, heads, dim, dim).transpose(-1, -2).contiguous()
    if state_only:
        return None, final

    def _read(history: torch.Tensor) -> torch.Tensor:
        val = q @ history.to(q.dtype)
        return val.reshape(batch, heads, tokens, dim).permute(0, 2, 1, 3).contiguous()

    nf = _read(mf).to(torch.bfloat16)
    if forward_only:
        return nf.float(), final
    nr = _read(mr).to(torch.bfloat16)
    return nf.float() + nr.float(), final

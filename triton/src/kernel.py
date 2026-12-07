# Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file
# of https://github.com/Dao-AILab/flash-attention. All rights reserved.
#
# This file is derived from flash_attn/flash_attn_triton.py in flash-attention and is
# distributed under the BSD 3-Clause License; see third_party/flash-attention-LICENSE.
#
# Modified by Jungmin Ko et al., 2026:
# - Fused Orthogonal Negative Guidance into the attention forward kernel.

"""
Triton FlashAttention implementation with fused Orthogonal Negative Guidance.

Adapted from:
https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_triton.py

The custom forward kernel fuses orthogonal negative guidance into the attention
computation.
"""
import math
import os

import torch
import triton
import triton.language as tl


# Disabling autotune for now, set num_warps=4 if headdim=64 and num_warps=8 if headdim=128
# @triton.autotune(
#     configs=[
#         triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=4, num_stages=1),
#         # This config has a race condition when EVEN_M == False, disabling it for now.
#         # triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
#     ],
#     key=['CACHE_KEY_SEQLEN_Q', 'CACHE_KEY_SEQLEN_K', 'BIAS_TYPE', 'IS_CAUSAL', 'BLOCK_HEADDIM']
# )
@triton.heuristics(
    {
        "EVEN_M": lambda args: args["seqlen_q"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["seqlen_k"] % args["BLOCK_N"] == 0,
        "EVEN_HEADDIM": lambda args: args["headdim"] == args["BLOCK_HEADDIM"],
    }
)
@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    Bias,
    Out,
    Lse,
    TMP,  # NOTE: TMP is a scratchpad buffer to workaround a compiler bug
    softmax_scale,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_ob,
    stride_oh,
    stride_om,
    nheads,
    seqlen_q,
    seqlen_k,
    seqlen_q_rounded,
    headdim,
    CACHE_KEY_SEQLEN_Q,
    CACHE_KEY_SEQLEN_K,
    BIAS_TYPE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hb = tl.program_id(1)
    off_b = off_hb // nheads
    off_h = off_hb % nheads
    # off_b = tl.program_id(1)
    # off_h = tl.program_id(2)
    # off_hb = off_b * nheads + off_h
    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    # Initialize pointers to Q, K, V
    # Adding parenthesis around indexing might use int32 math instead of int64 math?
    # https://github.com/openai/triton/issues/741
    # I'm seeing a tiny bit of difference (5-7us)
    q_ptrs = (
        Q + off_b * stride_qb + off_h * stride_qh + (offs_m[:, None] * stride_qm + offs_d[None, :])
    )
    k_ptrs = (
        K + off_b * stride_kb + off_h * stride_kh + (offs_n[:, None] * stride_kn + offs_d[None, :])
    )
    v_ptrs = (
        V + off_b * stride_vb + off_h * stride_vh + (offs_n[:, None] * stride_vn + offs_d[None, :])
    )
    if BIAS_TYPE == "vector":
        b_ptrs = Bias + off_b * stride_bb + off_h * stride_bh + offs_n
    elif BIAS_TYPE == "matrix":
        b_ptrs = (
            Bias
            + off_b * stride_bb
            + off_h * stride_bh
            + (offs_m[:, None] * stride_bm + offs_n[None, :])
        )
    # initialize pointer to m and l
    t_ptrs = TMP + off_hb * seqlen_q_rounded + offs_m
    lse_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    acc_o = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)
    # load q: it will stay in SRAM throughout
    # [2022-10-30] TD: Triton bug - in the case of EVEN_M=True and EVEN_N=False, if we just call
    # tl.load(q_ptrs), we get the wrong output!
    if EVEN_M & EVEN_N:
        if EVEN_HEADDIM:
            q = tl.load(q_ptrs)
        else:
            q = tl.load(q_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
    else:
        if EVEN_HEADDIM:
            q = tl.load(q_ptrs, mask=offs_m[:, None] < seqlen_q, other=0.0)
        else:
            q = tl.load(
                q_ptrs, mask=(offs_m[:, None] < seqlen_q) & (offs_d[None, :] < headdim), other=0.0
            )
    # loop over k, v and update accumulator
    end_n = seqlen_k if not IS_CAUSAL else tl.minimum((start_m + 1) * BLOCK_M, seqlen_k)
    for start_n in range(0, end_n, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        # -- compute qk ----
        if EVEN_N & EVEN_M:  # If we just do "if EVEN_N", there seems to be some race condition
            if EVEN_HEADDIM:
                k = tl.load(k_ptrs + start_n * stride_kn)
            else:
                k = tl.load(k_ptrs + start_n * stride_kn, mask=offs_d[None, :] < headdim, other=0.0)
        else:
            if EVEN_HEADDIM:
                k = tl.load(
                    k_ptrs + start_n * stride_kn,
                    mask=(start_n + offs_n)[:, None] < seqlen_k,
                    other=0.0,
                )
            else:
                k = tl.load(
                    k_ptrs + start_n * stride_kn,
                    mask=((start_n + offs_n)[:, None] < seqlen_k) & (offs_d[None, :] < headdim),
                    other=0.0,
                )
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, tl.trans(k))
        # Trying to combine the two masks seem to make the result wrong
        if not EVEN_N:  # Need to mask out otherwise the softmax is wrong
            qk += tl.where((start_n + offs_n)[None, :] < seqlen_k, 0, float("-inf"))
        if IS_CAUSAL:
            qk += tl.where(offs_m[:, None] >= (start_n + offs_n)[None, :], 0, float("-inf"))
        if BIAS_TYPE != "none":
            if BIAS_TYPE == "vector":
                if EVEN_N:
                    bias = tl.load(b_ptrs + start_n).to(tl.float32)
                else:
                    bias = tl.load(
                        b_ptrs + start_n, mask=(start_n + offs_n) < seqlen_k, other=0.0
                    ).to(tl.float32)
                bias = bias[None, :]
            elif BIAS_TYPE == "matrix":
                if EVEN_M & EVEN_N:
                    bias = tl.load(b_ptrs + start_n).to(tl.float32)
                else:
                    bias = tl.load(
                        b_ptrs + start_n,
                        mask=(offs_m[:, None] < seqlen_q)
                        & ((start_n + offs_n)[None, :] < seqlen_k),
                        other=0.0,
                    ).to(tl.float32)
            # Slightly faster to multiply the softmax_scale in the tl.exp below since the compiler
            # can then fuse the mult and add into an fma instruction. But if we have bias we need to
            # to multiply with softmax_scale here.
            qk = qk * softmax_scale + bias
            m_ij = tl.maximum(tl.max(qk, 1), lse_i)
            p = tl.exp(qk - m_ij[:, None])
        else:
            m_ij = tl.maximum(tl.max(qk, 1) * softmax_scale, lse_i)
            p = tl.exp(qk * softmax_scale - m_ij[:, None])
        l_ij = tl.sum(p, 1)

        # scale acc_o
        acc_o_scale = tl.exp(m_i - m_ij)

        # # -- update output accumulator --
        # BUG: have to store and immediately load
        tl.store(t_ptrs, acc_o_scale)
        acc_o_scale = tl.load(t_ptrs)
        acc_o = acc_o * acc_o_scale[:, None]
        # update acc_o
        if EVEN_N & EVEN_M:  # If we just do "if EVEN_N", there seems to be some race condition
            if EVEN_HEADDIM:
                v = tl.load(v_ptrs + start_n * stride_vn)
            else:
                v = tl.load(v_ptrs + start_n * stride_vn, mask=offs_d[None, :] < headdim, other=0.0)
        else:
            if EVEN_HEADDIM:
                v = tl.load(
                    v_ptrs + start_n * stride_vn,
                    mask=(start_n + offs_n)[:, None] < seqlen_k,
                    other=0.0,
                )
            else:
                v = tl.load(
                    v_ptrs + start_n * stride_vn,
                    mask=((start_n + offs_n)[:, None] < seqlen_k) & (offs_d[None, :] < headdim),
                    other=0.0,
                )
        p = p.to(v.dtype)
        acc_o += tl.dot(p, v)

        # -- update statistics
        m_i = m_ij
        l_i_new = tl.exp(lse_i - m_ij) + l_ij
        lse_i = m_ij + tl.log(l_i_new)

    o_scale = tl.exp(m_i - lse_i)
    # BUG: have to store and immediately load
    tl.store(t_ptrs, o_scale)
    o_scale = tl.load(t_ptrs)
    acc_o = acc_o * o_scale[:, None]
    # rematerialize offsets to save registers
    start_m = tl.program_id(0)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # write back l and m
    lse_ptrs = Lse + off_hb * seqlen_q_rounded + offs_m
    tl.store(lse_ptrs, lse_i)
    # initialize pointers to output
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    out_ptrs = (
        Out
        + off_b * stride_ob
        + off_h * stride_oh
        + (offs_m[:, None] * stride_om + offs_d[None, :])
    )
    if EVEN_M:
        if EVEN_HEADDIM:
            tl.store(out_ptrs, acc_o)
        else:
            tl.store(out_ptrs, acc_o, mask=offs_d[None, :] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.store(out_ptrs, acc_o, mask=offs_m[:, None] < seqlen_q)
        else:
            tl.store(
                out_ptrs, acc_o, mask=(offs_m[:, None] < seqlen_q) & (offs_d[None, :] < headdim)
            )


@triton.jit
def _bwd_preprocess_do_o_dot(
    Out,
    DO,
    Delta,
    stride_ob,
    stride_oh,
    stride_om,
    stride_dob,
    stride_doh,
    stride_dom,
    nheads,
    seqlen_q,
    seqlen_q_rounded,
    headdim,
    BLOCK_M: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hb = tl.program_id(1)
    off_b = off_hb // nheads
    off_h = off_hb % nheads
    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    # load
    o = tl.load(
        Out + off_b * stride_ob + off_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :],
        mask=(offs_m[:, None] < seqlen_q) & (offs_d[None, :] < headdim),
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO
        + off_b * stride_dob
        + off_h * stride_doh
        + offs_m[:, None] * stride_dom
        + offs_d[None, :],
        mask=(offs_m[:, None] < seqlen_q) & (offs_d[None, :] < headdim),
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    # write-back
    tl.store(Delta + off_hb * seqlen_q_rounded + offs_m, delta)


@triton.jit
def _bwd_store_dk_dv(
    dk_ptrs,
    dv_ptrs,
    dk,
    dv,
    offs_n,
    offs_d,
    seqlen_k,
    headdim,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
):
    # [2022-11-01] TD: Same bug. In the case of EVEN_N=True and EVEN_M=False,
    # if we just call tl.store(dv_ptrs), there's a race condition
    if EVEN_N & EVEN_M:
        if EVEN_HEADDIM:
            tl.store(dv_ptrs, dv)
            tl.store(dk_ptrs, dk)
        else:
            tl.store(dv_ptrs, dv, mask=offs_d[None, :] < headdim)
            tl.store(dk_ptrs, dk, mask=offs_d[None, :] < headdim)
    else:
        if EVEN_HEADDIM:
            tl.store(dv_ptrs, dv, mask=offs_n[:, None] < seqlen_k)
            tl.store(dk_ptrs, dk, mask=offs_n[:, None] < seqlen_k)
        else:
            tl.store(dv_ptrs, dv, mask=(offs_n[:, None] < seqlen_k) & (offs_d[None, :] < headdim))
            tl.store(dk_ptrs, dk, mask=(offs_n[:, None] < seqlen_k) & (offs_d[None, :] < headdim))


@triton.jit
def _bwd_kernel_one_col_block(
    start_n,
    Q,
    K,
    V,
    Bias,
    DO,
    DQ,
    DK,
    DV,
    LSE,
    D,
    softmax_scale,
    stride_qm,
    stride_kn,
    stride_vn,
    stride_bm,
    stride_dom,
    stride_dqm,
    stride_dkn,
    stride_dvn,
    seqlen_q,
    seqlen_k,
    headdim,
    ATOMIC_ADD: tl.constexpr,
    BIAS_TYPE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # We need to make sure begin_m is a multiple of BLOCK_M (not BLOCK_N)
    begin_m = 0 if not IS_CAUSAL else ((start_n * BLOCK_N) // BLOCK_M) * BLOCK_M
    # initialize row/col offsets
    offs_qm = begin_m + tl.arange(0, BLOCK_M)
    offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    # initialize pointers to value-like data
    q_ptrs = Q + (offs_qm[:, None] * stride_qm + offs_d[None, :])
    k_ptrs = K + (offs_n[:, None] * stride_kn + offs_d[None, :])
    v_ptrs = V + (offs_n[:, None] * stride_vn + offs_d[None, :])
    do_ptrs = DO + (offs_qm[:, None] * stride_dom + offs_d[None, :])
    dq_ptrs = DQ + (offs_qm[:, None] * stride_dqm + offs_d[None, :])
    if BIAS_TYPE == "vector":
        b_ptrs = Bias + offs_n
    elif BIAS_TYPE == "matrix":
        b_ptrs = Bias + (offs_qm[:, None] * stride_bm + offs_n[None, :])
    # initialize dv and dk
    dv = tl.zeros([BLOCK_N, BLOCK_HEADDIM], dtype=tl.float32)
    dk = tl.zeros([BLOCK_N, BLOCK_HEADDIM], dtype=tl.float32)
    # There seems to be some problem with Triton pipelining that makes results wrong for
    # headdim=64, seqlen=(113, 255), bias_type='matrix'. In this case the for loop
    # may have zero step, and pipelining with the bias matrix could screw it up.
    # So we just exit early.
    if begin_m >= seqlen_q:
        dv_ptrs = DV + (offs_n[:, None] * stride_dvn + offs_d[None, :])
        dk_ptrs = DK + (offs_n[:, None] * stride_dkn + offs_d[None, :])
        _bwd_store_dk_dv(
            dk_ptrs,
            dv_ptrs,
            dk,
            dv,
            offs_n,
            offs_d,
            seqlen_k,
            headdim,
            EVEN_M=EVEN_M,
            EVEN_N=EVEN_N,
            EVEN_HEADDIM=EVEN_HEADDIM,
        )
        return
    # k and v stay in SRAM throughout
    # [2022-10-30] TD: Same bug as the fwd. In the case of EVEN_N=True and EVEN_M=False,
    # if we just call tl.load(k_ptrs), we get the wrong output!
    if EVEN_N & EVEN_M:
        if EVEN_HEADDIM:
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        else:
            k = tl.load(k_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
            v = tl.load(v_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
    else:
        if EVEN_HEADDIM:
            k = tl.load(k_ptrs, mask=offs_n[:, None] < seqlen_k, other=0.0)
            v = tl.load(v_ptrs, mask=offs_n[:, None] < seqlen_k, other=0.0)
        else:
            k = tl.load(
                k_ptrs, mask=(offs_n[:, None] < seqlen_k) & (offs_d[None, :] < headdim), other=0.0
            )
            v = tl.load(
                v_ptrs, mask=(offs_n[:, None] < seqlen_k) & (offs_d[None, :] < headdim), other=0.0
            )
    # loop over rows
    num_block_m = tl.cdiv(seqlen_q, BLOCK_M)
    for start_m in range(begin_m, num_block_m * BLOCK_M, BLOCK_M):
        start_m = tl.multiple_of(start_m, BLOCK_M)
        offs_m_curr = start_m + offs_m
        # load q, k, v, do on-chip
        # Same bug as below. Otherwise gives wrong result for headdim=40, seqlen=(128, 117)
        if EVEN_M & EVEN_HEADDIM:
            q = tl.load(q_ptrs)
        else:
            if EVEN_HEADDIM:
                q = tl.load(q_ptrs, mask=offs_m_curr[:, None] < seqlen_q, other=0.0)
            else:
                q = tl.load(
                    q_ptrs,
                    mask=(offs_m_curr[:, None] < seqlen_q) & (offs_d[None, :] < headdim),
                    other=0.0,
                )
        # recompute p = softmax(qk, dim=-1).T
        qk = tl.dot(q, tl.trans(k))
        # Trying to combine the two masks seem to make the result wrong
        if not EVEN_N:  # Need to mask out otherwise the softmax is wrong
            qk = tl.where(offs_n[None, :] < seqlen_k, qk, float("-inf"))
        if IS_CAUSAL:
            qk = tl.where(offs_m_curr[:, None] >= (offs_n[None, :]), qk, float("-inf"))
        if BIAS_TYPE != "none":
            tl.debug_barrier()  # Race condition otherwise
            if BIAS_TYPE == "vector":
                if EVEN_N:
                    bias = tl.load(b_ptrs).to(tl.float32)
                else:
                    bias = tl.load(b_ptrs, mask=offs_n < seqlen_k, other=0.0).to(tl.float32)
                bias = bias[None, :]
            elif BIAS_TYPE == "matrix":
                if EVEN_M & EVEN_N:
                    bias = tl.load(b_ptrs).to(tl.float32)
                else:
                    bias = tl.load(
                        b_ptrs,
                        mask=(offs_m_curr[:, None] < seqlen_q) & (offs_n[None, :] < seqlen_k),
                        other=0.0,
                    ).to(tl.float32)
            qk = qk * softmax_scale + bias
        # There seems to be a race condition when headdim=48/96, and dq, dk, dv are wrong.
        # Also wrong for headdim=64.
        if not (EVEN_M & EVEN_HEADDIM):
            tl.debug_barrier()
        lse_i = tl.load(LSE + offs_m_curr)
        if BIAS_TYPE == "none":
            p = tl.exp(qk * softmax_scale - lse_i[:, None])
        else:
            p = tl.exp(qk - lse_i[:, None])
        # compute dv
        # [2022-10-30] TD: A Triton bug: if EVEN_M=True and EVEN_HEADDIM=False, if we call
        # do = tl.load(do_ptrs, mask=offs_d[None, :] < headdim, other=0.0), we get wrong outputs
        # in the case of headdim=48/96, seqlen_q & seqlen_k >= 512. If headdim=40 or seqlen < 512,
        # the output is correct.
        if EVEN_M & EVEN_HEADDIM:
            do = tl.load(do_ptrs)
        else:
            # [2022-11-01] TD: Triton bug, there's a race condition if we just use m_mask and not d_mask.
            do = tl.load(
                do_ptrs,
                mask=(offs_m_curr[:, None] < seqlen_q) & (offs_d[None, :] < headdim),
                other=0.0,
            )
        # if EVEN_M:
        #     if EVEN_HEADDIM:
        #         do = tl.load(do_ptrs)
        #     else:
        #         do = tl.load(do_ptrs, mask=offs_d[None, :] < headdim, other=0.0)
        # else:
        #     if EVEN_HEADDIM:
        #         do = tl.load(do_ptrs, mask=offs_m_curr[:, None] < seqlen_q, other=0.0)
        #     else:
        #         do = tl.load(do_ptrs, mask=(offs_m_curr[:, None] < seqlen_q)
        #                                    & (offs_d[None, :] < headdim), other=0.0)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
        # compute dp = dot(v, do)
        # There seems to be a race condition when headdim=48/96, and dq, dk are wrong.
        # Also wrong for headdim=128, seqlen=(108, 256), and ATOMIC_ADD=True
        # Also wrong for headdim=64, seqlen=(1023, 1024), and ATOMIC_ADD=False
        if not (EVEN_M & EVEN_HEADDIM):
            tl.debug_barrier()
        dp = tl.dot(do, tl.trans(v))
        # There's a race condition for headdim=48
        if not EVEN_HEADDIM:
            tl.debug_barrier()
        # compute ds = p * (dp - delta[:, None])
        # Putting the subtraction after the dp matmul (instead of before) is slightly faster
        Di = tl.load(D + offs_m_curr)
        # Converting ds to q.dtype here reduces register pressure and makes it much faster
        # for BLOCK_HEADDIM=128
        ds = (p * (dp - Di[:, None]) * softmax_scale).to(q.dtype)
        # compute dk = dot(ds.T, q)
        dk += tl.dot(tl.trans(ds), q)
        # compute dq
        if not (
            EVEN_M & EVEN_HEADDIM
        ):  # Otherewise there's a race condition when BIAS_TYPE='matrix'
            tl.debug_barrier()
        if not ATOMIC_ADD:
            if EVEN_M & EVEN_HEADDIM:  # Race condition if we just do EVEN_M
                dq = tl.load(dq_ptrs, eviction_policy="evict_last")
                dq += tl.dot(ds, k)
                tl.store(dq_ptrs, dq, eviction_policy="evict_last")
            else:
                if EVEN_HEADDIM:
                    dq = tl.load(
                        dq_ptrs,
                        mask=offs_m_curr[:, None] < seqlen_q,
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    dq += tl.dot(ds, k)
                    tl.store(
                        dq_ptrs,
                        dq,
                        mask=offs_m_curr[:, None] < seqlen_q,
                        eviction_policy="evict_last",
                    )
                else:
                    dq = tl.load(
                        dq_ptrs,
                        mask=(offs_m_curr[:, None] < seqlen_q) & (offs_d[None, :] < headdim),
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    dq += tl.dot(ds, k)
                    tl.store(
                        dq_ptrs,
                        dq,
                        mask=(offs_m_curr[:, None] < seqlen_q) & (offs_d[None, :] < headdim),
                        eviction_policy="evict_last",
                    )
        else:  # If we're parallelizing across the seqlen_k dimension
            dq = tl.dot(ds, k)
            if EVEN_M & EVEN_HEADDIM:  # Race condition if we just do EVEN_M
                tl.atomic_add(dq_ptrs, dq)
            else:
                if EVEN_HEADDIM:
                    tl.atomic_add(dq_ptrs, dq, mask=offs_m_curr[:, None] < seqlen_q)
                else:
                    tl.atomic_add(
                        dq_ptrs,
                        dq,
                        mask=(offs_m_curr[:, None] < seqlen_q) & (offs_d[None, :] < headdim),
                    )
        # increment pointers
        dq_ptrs += BLOCK_M * stride_dqm
        q_ptrs += BLOCK_M * stride_qm
        do_ptrs += BLOCK_M * stride_dom
        if BIAS_TYPE == "matrix":
            b_ptrs += BLOCK_M * stride_bm
    # write-back
    dv_ptrs = DV + (offs_n[:, None] * stride_dvn + offs_d[None, :])
    dk_ptrs = DK + (offs_n[:, None] * stride_dkn + offs_d[None, :])
    _bwd_store_dk_dv(
        dk_ptrs,
        dv_ptrs,
        dk,
        dv,
        offs_n,
        offs_d,
        seqlen_k,
        headdim,
        EVEN_M=EVEN_M,
        EVEN_N=EVEN_N,
        EVEN_HEADDIM=EVEN_HEADDIM,
    )


def init_to_zero(name):
    return lambda nargs: nargs[name].zero_()


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "SEQUENCE_PARALLEL": False},
            num_warps=8,
            num_stages=1,
            pre_hook=init_to_zero("DQ"),
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "SEQUENCE_PARALLEL": True},
            num_warps=8,
            num_stages=1,
            pre_hook=init_to_zero("DQ"),
        ),
        # Other configs seem to give wrong results when seqlen_q % 128 != 0, disabling them for now
        # # Kernel is buggy (give wrong result) if we set BLOCK_m=128, BLOCK_n=64, num_warps=*4*
        # triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "SEQUENCE_PARALLEL": False}, num_warps=8, num_stages=1, pre_hook=init_to_zero('DQ')),
        # triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "SEQUENCE_PARALLEL": True}, num_warps=8, num_stages=1, pre_hook=init_to_zero('DQ')),
        # triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "SEQUENCE_PARALLEL": False}, num_warps=4, num_stages=1, pre_hook=init_to_zero('DQ')),
        # triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "SEQUENCE_PARALLEL": True}, num_warps=4, num_stages=1, pre_hook=init_to_zero('DQ')),
    ],
    key=["CACHE_KEY_SEQLEN_Q", "CACHE_KEY_SEQLEN_K", "BIAS_TYPE", "IS_CAUSAL", "BLOCK_HEADDIM"],
)
@triton.heuristics(
    {
        "EVEN_M": lambda args: args["seqlen_q"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["seqlen_k"] % args["BLOCK_N"] == 0,
        "EVEN_HEADDIM": lambda args: args["headdim"] == args["BLOCK_HEADDIM"],
    }
)
@triton.jit
def _bwd_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    DQ,
    DK,
    DV,
    LSE,
    D,
    softmax_scale,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_dob,
    stride_doh,
    stride_dom,
    stride_dqb,
    stride_dqh,
    stride_dqm,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    nheads,
    seqlen_q,
    seqlen_k,
    seqlen_q_rounded,
    headdim,
    CACHE_KEY_SEQLEN_Q,
    CACHE_KEY_SEQLEN_K,
    BIAS_TYPE: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BLOCK_HEADDIM: tl.constexpr,
    SEQUENCE_PARALLEL: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    off_hb = tl.program_id(1)
    off_b = off_hb // nheads
    off_h = off_hb % nheads
    # offset pointers for batch/head
    Q += off_b * stride_qb + off_h * stride_qh
    K += off_b * stride_kb + off_h * stride_kh
    V += off_b * stride_vb + off_h * stride_vh
    DO += off_b * stride_dob + off_h * stride_doh
    DQ += off_b * stride_dqb + off_h * stride_dqh
    DK += off_b * stride_dkb + off_h * stride_dkh
    DV += off_b * stride_dvb + off_h * stride_dvh
    if BIAS_TYPE != "none":
        Bias += off_b * stride_bb + off_h * stride_bh
    # pointer to row-wise quantities in value-like data
    D += off_hb * seqlen_q_rounded
    LSE += off_hb * seqlen_q_rounded
    if not SEQUENCE_PARALLEL:
        num_block_n = tl.cdiv(seqlen_k, BLOCK_N)
        for start_n in range(0, num_block_n):
            _bwd_kernel_one_col_block(
                start_n,
                Q,
                K,
                V,
                Bias,
                DO,
                DQ,
                DK,
                DV,
                LSE,
                D,
                softmax_scale,
                stride_qm,
                stride_kn,
                stride_vn,
                stride_bm,
                stride_dom,
                stride_dqm,
                stride_dkn,
                stride_dvn,
                seqlen_q,
                seqlen_k,
                headdim,
                ATOMIC_ADD=False,
                BIAS_TYPE=BIAS_TYPE,
                IS_CAUSAL=IS_CAUSAL,
                BLOCK_HEADDIM=BLOCK_HEADDIM,
                EVEN_M=EVEN_M,
                EVEN_N=EVEN_N,
                EVEN_HEADDIM=EVEN_HEADDIM,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )
    else:
        start_n = tl.program_id(0)
        _bwd_kernel_one_col_block(
            start_n,
            Q,
            K,
            V,
            Bias,
            DO,
            DQ,
            DK,
            DV,
            LSE,
            D,
            softmax_scale,
            stride_qm,
            stride_kn,
            stride_vn,
            stride_bm,
            stride_dom,
            stride_dqm,
            stride_dkn,
            stride_dvn,
            seqlen_q,
            seqlen_k,
            headdim,
            ATOMIC_ADD=True,
            BIAS_TYPE=BIAS_TYPE,
            IS_CAUSAL=IS_CAUSAL,
            BLOCK_HEADDIM=BLOCK_HEADDIM,
            EVEN_M=EVEN_M,
            EVEN_N=EVEN_N,
            EVEN_HEADDIM=EVEN_HEADDIM,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )


def _flash_attn_forward(q, k, v, bias=None, causal=False, softmax_scale=None):
    # shape constraints
    batch, seqlen_q, nheads, d = q.shape
    _, seqlen_k, _, _ = k.shape
    assert k.shape == (batch, seqlen_k, nheads, d)
    assert v.shape == (batch, seqlen_k, nheads, d)
    assert d <= 128, "FlashAttention only support head dimensions up to 128"
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same type"
    assert q.dtype in [torch.float16, torch.bfloat16], "Only support fp16 and bf16"
    assert q.is_cuda and k.is_cuda and v.is_cuda
    softmax_scale = softmax_scale or 1.0 / math.sqrt(d)

    has_bias = bias is not None
    bias_type = "none"
    if has_bias:
        assert bias.dtype in [q.dtype, torch.float]
        assert bias.is_cuda
        assert bias.dim() == 4
        if bias.stride(-1) != 1:
            bias = bias.contiguous()
        if bias.shape[2:] == (1, seqlen_k):
            bias_type = "vector"
        elif bias.shape[2:] == (seqlen_q, seqlen_k):
            bias_type = "matrix"
        else:
            raise RuntimeError(
                "Last 2 dimensions of bias must be (1, seqlen_k)" " or (seqlen_q, seqlen_k)"
            )
        bias = bias.expand(batch, nheads, seqlen_q, seqlen_k)
    bias_strides = (bias.stride(0), bias.stride(1), bias.stride(2)) if has_bias else (0, 0, 0)

    seqlen_q_rounded = math.ceil(seqlen_q / 128) * 128
    lse = torch.empty((batch, nheads, seqlen_q_rounded), device=q.device, dtype=torch.float32)
    tmp = torch.empty((batch, nheads, seqlen_q_rounded), device=q.device, dtype=torch.float32)
    o = torch.empty_like(q)

    BLOCK_HEADDIM = max(triton.next_power_of_2(d), 16)
    BLOCK = 128
    num_warps = 4 if d <= 64 else 8
    grid = lambda META: (triton.cdiv(seqlen_q, META["BLOCK_M"]), batch * nheads)
    _fwd_kernel[grid](
        q,
        k,
        v,
        bias,
        o,
        lse,
        tmp,
        softmax_scale,
        q.stride(0),
        q.stride(2),
        q.stride(1),
        k.stride(0),
        k.stride(2),
        k.stride(1),
        v.stride(0),
        v.stride(2),
        v.stride(1),
        *bias_strides,
        o.stride(0),
        o.stride(2),
        o.stride(1),
        nheads,
        seqlen_q,
        seqlen_k,
        seqlen_q_rounded,
        d,
        seqlen_q // 32,
        seqlen_k // 32,  # key for triton cache (limit number of compilations)
        # Can't use kwargs here because triton autotune expects key to be args, not kwargs
        # IS_CAUSAL=causal, BLOCK_HEADDIM=d,
        bias_type,
        causal,
        BLOCK_HEADDIM,
        BLOCK_M=BLOCK,
        BLOCK_N=BLOCK,
        num_warps=num_warps,
        num_stages=1,
    )
    return o, lse, softmax_scale  # softmax_scale could have been updated


def _flash_attn_backward(
    do, q, k, v, o, lse, dq, dk, dv, bias=None, causal=False, softmax_scale=None
):
    # Make sure that the last dimension is contiguous
    if do.stride(-1) != 1:
        do = do.contiguous()
    batch, seqlen_q, nheads, d = q.shape
    _, seqlen_k, _, _ = k.shape
    # assert d in {16, 32, 64, 128}
    assert d <= 128
    seqlen_q_rounded = math.ceil(seqlen_q / 128) * 128
    assert lse.shape == (batch, nheads, seqlen_q_rounded)
    assert q.stride(-1) == k.stride(-1) == v.stride(-1) == o.stride(-1) == 1
    assert dq.stride(-1) == dk.stride(-1) == dv.stride(-1) == 1
    softmax_scale = softmax_scale or 1.0 / math.sqrt(d)
    # dq_accum = torch.zeros_like(q, dtype=torch.float32)
    dq_accum = torch.empty_like(q, dtype=torch.float32)
    delta = torch.empty_like(lse)
    # delta = torch.zeros_like(lse)

    BLOCK_HEADDIM = max(triton.next_power_of_2(d), 16)
    grid = lambda META: (triton.cdiv(seqlen_q, META["BLOCK_M"]), batch * nheads)
    _bwd_preprocess_do_o_dot[grid](
        o,
        do,
        delta,
        o.stride(0),
        o.stride(2),
        o.stride(1),
        do.stride(0),
        do.stride(2),
        do.stride(1),
        nheads,
        seqlen_q,
        seqlen_q_rounded,
        d,
        BLOCK_M=128,
        BLOCK_HEADDIM=BLOCK_HEADDIM,
    )

    has_bias = bias is not None
    bias_type = "none"
    if has_bias:
        assert bias.dtype in [q.dtype, torch.float]
        assert bias.is_cuda
        assert bias.dim() == 4
        assert bias.stride(-1) == 1
        if bias.shape[2:] == (1, seqlen_k):
            bias_type = "vector"
        elif bias.shape[2:] == (seqlen_q, seqlen_k):
            bias_type = "matrix"
        else:
            raise RuntimeError(
                "Last 2 dimensions of bias must be (1, seqlen_k)" " or (seqlen_q, seqlen_k)"
            )
        bias = bias.expand(batch, nheads, seqlen_q, seqlen_k)
    bias_strides = (bias.stride(0), bias.stride(1), bias.stride(2)) if has_bias else (0, 0, 0)

    # BLOCK_M = 128
    # BLOCK_N = 64
    # num_warps = 4
    grid = lambda META: (
        triton.cdiv(seqlen_k, META["BLOCK_N"]) if META["SEQUENCE_PARALLEL"] else 1,
        batch * nheads,
    )
    _bwd_kernel[grid](
        q,
        k,
        v,
        bias,
        do,
        dq_accum,
        dk,
        dv,
        lse,
        delta,
        softmax_scale,
        q.stride(0),
        q.stride(2),
        q.stride(1),
        k.stride(0),
        k.stride(2),
        k.stride(1),
        v.stride(0),
        v.stride(2),
        v.stride(1),
        *bias_strides,
        do.stride(0),
        do.stride(2),
        do.stride(1),
        dq_accum.stride(0),
        dq_accum.stride(2),
        dq_accum.stride(1),
        dk.stride(0),
        dk.stride(2),
        dk.stride(1),
        dv.stride(0),
        dv.stride(2),
        dv.stride(1),
        nheads,
        seqlen_q,
        seqlen_k,
        seqlen_q_rounded,
        d,
        seqlen_q // 32,
        seqlen_k // 32,  # key for triton cache (limit number of compilations)
        # Can't use kwargs here because triton autotune expects key to be args, not kwargs
        # IS_CAUSAL=causal, BLOCK_HEADDIM=d,
        bias_type,
        causal,
        BLOCK_HEADDIM,
        # SEQUENCE_PARALLEL=False,
        # BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        # num_warps=num_warps,
        # num_stages=1,
    )
    dq.copy_(dq_accum)


class FlashAttnQKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, bias=None, causal=False, softmax_scale=None):
        """
        qkv: (batch, seqlen, 3, nheads, headdim)
        bias: optional, shape broadcastible to (batch, nheads, seqlen, seqlen).
            For example, ALiBi mask for causal would have shape (1, nheads, 1, seqlen).
            ALiBi mask for non-causal would have shape (1, nheads, seqlen, seqlen)
        """
        # Make sure that the last dimension is contiguous
        if qkv.stride(-1) != 1:
            qkv = qkv.contiguous()
        o, lse, ctx.softmax_scale = _flash_attn_forward(
            qkv[:, :, 0],
            qkv[:, :, 1],
            qkv[:, :, 2],
            bias=bias,
            causal=causal,
            softmax_scale=softmax_scale,
        )
        ctx.save_for_backward(qkv, o, lse, bias)
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        qkv, o, lse, bias = ctx.saved_tensors
        assert not ctx.needs_input_grad[1], "FlashAttention does not support bias gradient yet"
        # Triton's autotune causes the Tensor._version to change, and so Pytorch autograd
        # does a memcpy. To avoid this we run in inference_mode, which doesn't track the version.
        with torch.inference_mode():
            dqkv = torch.empty_like(qkv)
            _flash_attn_backward(
                do,
                qkv[:, :, 0],
                qkv[:, :, 1],
                qkv[:, :, 2],
                o,
                lse,
                dqkv[:, :, 0],
                dqkv[:, :, 1],
                dqkv[:, :, 2],
                bias=bias,
                causal=ctx.causal,
                softmax_scale=ctx.softmax_scale,
            )
        return dqkv, None, None, None


flash_attn_qkvpacked_func = FlashAttnQKVPackedFunc.apply


class FlashAttnKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, bias=None, causal=False, softmax_scale=None):
        """
        q: (batch, seqlen_q, nheads, headdim)
        kv: (batch, seqlen_k, 2, nheads, headdim)
        bias: optional, shape broadcastible to (batch, nheads, seqlen_q, seqlen_k).
            For example, ALiBi mask for causal would have shape (1, nheads, 1, seqlen_k).
            ALiBi mask for non-causal would have shape (1, nheads, seqlen_q, seqlen_k)
        """
        # Make sure that the last dimension is contiguous
        q, kv = [x if x.stride(-1) == 1 else x.contiguous() for x in [q, kv]]
        o, lse, ctx.softmax_scale = _flash_attn_forward(
            q, kv[:, :, 0], kv[:, :, 1], bias=bias, causal=causal, softmax_scale=softmax_scale
        )
        ctx.save_for_backward(q, kv, o, lse, bias)
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, kv, o, lse, bias = ctx.saved_tensors
        if len(ctx.needs_input_grad) >= 3:
            assert not ctx.needs_input_grad[2], "FlashAttention does not support bias gradient yet"
        # Triton's autotune causes the Tensor._version to change, and so Pytorch autograd
        # does a memcpy. To avoid this we run in inference_mode, which doesn't track the version.
        with torch.inference_mode():
            dq = torch.empty_like(q)
            dkv = torch.empty_like(kv)
            _flash_attn_backward(
                do,
                q,
                kv[:, :, 0],
                kv[:, :, 1],
                o,
                lse,
                dq,
                dkv[:, :, 0],
                dkv[:, :, 1],
                bias=bias,
                causal=ctx.causal,
                softmax_scale=ctx.softmax_scale,
            )
        return dq, dkv, None, None, None


flash_attn_kvpacked_func = FlashAttnKVPackedFunc.apply


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias=None, causal=False, softmax_scale=None):
        """
        q: (batch_size, seqlen_q, nheads, headdim)
        k, v: (batch_size, seqlen_k, nheads, headdim)
        bias: optional, shape broadcastible to (batch, nheads, seqlen_q, seqlen_k).
            For example, ALiBi mask for causal would have shape (1, nheads, 1, seqlen_k).
            ALiBi mask for non-causal would have shape (1, nheads, seqlen_q, seqlen_k)
        """
        # Make sure that the last dimension is contiguous
        q, k, v = [x if x.stride(-1) == 1 else x.contiguous() for x in [q, k, v]]
        o, lse, ctx.softmax_scale = _flash_attn_forward(
            q, k, v, bias=bias, causal=causal, softmax_scale=softmax_scale
        )
        ctx.save_for_backward(q, k, v, o, lse, bias)
        ctx.causal = causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, bias = ctx.saved_tensors
        assert not ctx.needs_input_grad[3], "FlashAttention does not support bias gradient yet"
        # Triton's autotune causes the Tensor._version to change, and so Pytorch autograd
        # does a memcpy. To avoid this we run in inference_mode, which doesn't track the version.
        with torch.inference_mode():
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)
            _flash_attn_backward(
                do,
                q,
                k,
                v,
                o,
                lse,
                dq,
                dk,
                dv,
                bias=bias,
                causal=ctx.causal,
                softmax_scale=ctx.softmax_scale,
            )
        return dq, dk, dv, None, None, None


flash_attn_func = FlashAttnFunc.apply


def _validate_bhnd_attention_inputs(q, k, v):
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k, and v must have shape (batch, heads, sequence, head_dim)")
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, and v must have matching shapes")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have matching dtypes")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")


def _supports_custom_flash_attention(q, k, v):
    return (
        q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[-1] <= 128
    )


@triton.heuristics(
    {
        "EVEN_M": lambda args: args["seqlen"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["seqlen"] % args["BLOCK_N"] == 0,
        "EVEN_HEADDIM": lambda args: args["headdim"] == args["BLOCK_HEADDIM"],
    }
)
@triton.jit
def _flash_attn_orth_i2t_fwd_kernel(
    QPos,
    KPos,
    VPos,
    QSupText,
    KSupText,
    VSupText,
    OutPos,
    OutSupText,
    softmax_scale,
    guidance_scale,
    eps,
    stride_qh,
    stride_qm,
    stride_kh,
    stride_kn,
    stride_vh,
    stride_vn,
    stride_qsh,
    stride_qsn,
    stride_ksh,
    stride_ksn,
    stride_vsh,
    stride_vsn,
    stride_oph,
    stride_opm,
    stride_osh,
    stride_osm,
    nheads,
    seqlen,
    text_seq_len,
    headdim,
    CACHE_KEY_SEQLEN,
    BLOCK_HEADDIM: tl.constexpr,
    COMPUTE_NEG_TEXT: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_HEADDIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_h = tl.program_id(1)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_HEADDIM)
    row_mask = offs_m < seqlen
    row_text_mask = offs_m < text_seq_len
    row_image_mask = offs_m >= text_seq_len
    dim_mask = offs_d < headdim

    q_pos_ptrs = QPos + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :]
    if EVEN_M & EVEN_HEADDIM:
        q_pos = tl.load(q_pos_ptrs)
    else:
        q_pos = tl.load(q_pos_ptrs, mask=row_mask[:, None] & dim_mask[None, :], other=0.0)
    if COMPUTE_NEG_TEXT:
        q_sup_ptrs = QSupText + off_h * stride_qsh + offs_m[:, None] * stride_qsn + offs_d[None, :]
        q_sup = tl.load(q_sup_ptrs, mask=row_text_mask[:, None] & dim_mask[None, :], other=0.0)

    has_text_rows = start_m * BLOCK_M < text_seq_len
    has_image_rows = (start_m + 1) * BLOCK_M > text_seq_len

    m_pos = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_pos = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc_pos = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)
    txt_pos = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)

    m_guidance = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_guidance = tl.zeros([BLOCK_M], dtype=tl.float32)
    txt_guidance = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)

    if COMPUTE_NEG_TEXT:
        m_sup = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_sup = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc_sup = tl.zeros([BLOCK_M, BLOCK_HEADDIM], dtype=tl.float32)

    for start_n in range(0, seqlen, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cols = start_n + offs_n
        col_mask = cols < seqlen
        col_is_text = cols < text_seq_len
        block_has_text_cols = start_n < text_seq_len
        block_all_text_cols = start_n + BLOCK_N <= text_seq_len

        k_pos_ptrs = KPos + off_h * stride_kh + cols[:, None] * stride_kn + offs_d[None, :]
        v_pos_ptrs = VPos + off_h * stride_vh + cols[:, None] * stride_vn + offs_d[None, :]
        k_sup_ptrs = KSupText + off_h * stride_ksh + cols[:, None] * stride_ksn + offs_d[None, :]
        v_sup_ptrs = VSupText + off_h * stride_vsh + cols[:, None] * stride_vsn + offs_d[None, :]

        full_kv_mask = col_mask[:, None] & dim_mask[None, :]
        text_kv_mask = col_is_text[:, None] & dim_mask[None, :]
        if EVEN_N & EVEN_HEADDIM:
            k_pos = tl.load(k_pos_ptrs)
            v_pos = tl.load(v_pos_ptrs)
        else:
            k_pos = tl.load(k_pos_ptrs, mask=full_kv_mask, other=0.0)
            v_pos = tl.load(v_pos_ptrs, mask=full_kv_mask, other=0.0)
        k_neg_text = k_pos
        v_neg_text = v_pos
        if block_has_text_cols:
            k_neg_text = tl.load(k_sup_ptrs, mask=text_kv_mask, other=0.0)
            v_neg_text = tl.load(v_sup_ptrs, mask=text_kv_mask, other=0.0)
            k_sup = tl.where(col_is_text[:, None], k_neg_text, k_pos)
            if COMPUTE_NEG_TEXT:
                v_sup = tl.where(col_is_text[:, None], v_neg_text, v_pos)
        else:
            k_sup = k_pos
            if COMPUTE_NEG_TEXT:
                v_sup = v_pos

        qk_pos = tl.dot(q_pos, tl.trans(k_pos)) * softmax_scale
        if not EVEN_M:
            qk_pos = tl.where(row_mask[:, None], qk_pos, -float("inf"))
        if not EVEN_N:
            qk_pos = tl.where(col_mask[None, :], qk_pos, -float("inf"))

        m_pos_new = tl.maximum(m_pos, tl.max(qk_pos, axis=1))
        p_pos = tl.exp(qk_pos - m_pos_new[:, None])
        alpha_pos = tl.exp(m_pos - m_pos_new)
        acc_pos = acc_pos * alpha_pos[:, None] + tl.dot(p_pos.to(v_pos.dtype), v_pos)
        if has_image_rows:
            if block_has_text_cols:
                if block_all_text_cols:
                    txt_pos = txt_pos * alpha_pos[:, None] + tl.dot(p_pos.to(v_pos.dtype), v_pos)
                else:
                    p_pos_text = tl.where(col_is_text[None, :], p_pos, 0.0)
                    txt_pos = txt_pos * alpha_pos[:, None] + tl.dot(p_pos_text.to(v_pos.dtype), v_pos)
            else:
                txt_pos = txt_pos * alpha_pos[:, None]
        l_pos = l_pos * alpha_pos + tl.sum(p_pos, axis=1)
        m_pos = m_pos_new

        if has_image_rows:
            if block_has_text_cols:
                qk_guidance_text = tl.dot(q_pos, tl.trans(k_neg_text)) * softmax_scale
                if block_all_text_cols:
                    qk_guidance = qk_guidance_text
                else:
                    qk_guidance = tl.where(col_is_text[None, :], qk_guidance_text, qk_pos)
            else:
                qk_guidance = qk_pos
            if not EVEN_M:
                qk_guidance = tl.where(row_mask[:, None], qk_guidance, -float("inf"))
            if not EVEN_N:
                qk_guidance = tl.where(col_mask[None, :], qk_guidance, -float("inf"))

            m_guidance_new = tl.maximum(m_guidance, tl.max(qk_guidance, axis=1))
            p_guidance = tl.exp(qk_guidance - m_guidance_new[:, None])
            alpha_guidance = tl.exp(m_guidance - m_guidance_new)
            if block_has_text_cols:
                if block_all_text_cols:
                    txt_guidance = txt_guidance * alpha_guidance[:, None] + tl.dot(
                        p_guidance.to(v_neg_text.dtype), v_neg_text
                    )
                else:
                    p_guidance_text = tl.where(col_is_text[None, :], p_guidance, 0.0)
                    txt_guidance = txt_guidance * alpha_guidance[:, None] + tl.dot(
                        p_guidance_text.to(v_neg_text.dtype), v_neg_text
                    )
            else:
                txt_guidance = txt_guidance * alpha_guidance[:, None]
            l_guidance = l_guidance * alpha_guidance + tl.sum(p_guidance, axis=1)
            m_guidance = m_guidance_new

        if COMPUTE_NEG_TEXT:
            if has_text_rows:
                qk_sup = tl.dot(q_sup, tl.trans(k_sup)) * softmax_scale
                qk_sup = tl.where(row_text_mask[:, None], qk_sup, -float("inf"))
                if not EVEN_N:
                    qk_sup = tl.where(col_mask[None, :], qk_sup, -float("inf"))

                m_sup_new = tl.maximum(m_sup, tl.max(qk_sup, axis=1))
                p_sup = tl.exp(qk_sup - m_sup_new[:, None])
                alpha_sup = tl.exp(m_sup - m_sup_new)
                acc_sup = acc_sup * alpha_sup[:, None] + tl.dot(p_sup.to(v_sup.dtype), v_sup)
                l_sup = l_sup * alpha_sup + tl.sum(p_sup, axis=1)
                m_sup = m_sup_new

    acc_pos = acc_pos / l_pos[:, None]
    txt_pos = txt_pos / l_pos[:, None]
    txt_guidance = txt_guidance / l_guidance[:, None]
    if COMPUTE_NEG_TEXT:
        acc_sup = acc_sup / l_sup[:, None]

    # Paper Eq. "Orthogonal Guidance", fused into the kernel. Accumulated above:
    # txt_pos = Z_I2T^+ (positive image->text output), txt_guidance = Z_I2T^-
    # (negative image->text output). e_orth is the part of Z_I2T^- orthogonal to
    # Z_I2T^+:  Z_I2T^- - proj_{Z_I2T^+}(Z_I2T^-), projection along the hidden dim.
    dot_sb = tl.sum(txt_guidance * txt_pos, axis=1)      # <Z_I2T^-, Z_I2T^+>
    norm_b = tl.sum(txt_pos * txt_pos, axis=1) + eps      # ||Z_I2T^+||^2
    e_orth = txt_guidance - (dot_sb / norm_b)[:, None] * txt_pos
    # Z_I2T^+_hat = Z_I2T^+ - alpha * e_orth, applied to image rows only
    # (the image-to-image part carried in acc_pos is left unchanged).
    out_pos = tl.where(row_image_mask[:, None], acc_pos - guidance_scale * e_orth, acc_pos)

    out_pos_ptrs = OutPos + off_h * stride_oph + offs_m[:, None] * stride_opm + offs_d[None, :]
    tl.store(out_pos_ptrs, out_pos, mask=row_mask[:, None] & dim_mask[None, :])
    if COMPUTE_NEG_TEXT:
        out_sup_ptrs = OutSupText + off_h * stride_osh + offs_m[:, None] * stride_osm + offs_d[None, :]
        tl.store(out_sup_ptrs, acc_sup, mask=row_text_mask[:, None] & dim_mask[None, :])


def attention_forward_bhnd(q, k, v, *, use_flash=True, softmax_scale=None):
    """Run attention only for tensors in (batch, heads, sequence, head_dim) layout."""
    _validate_bhnd_attention_inputs(q, k, v)

    if use_flash and _supports_custom_flash_attention(q, k, v):
        out = flash_attn_func(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            None,
            False,
            softmax_scale,
        )
        return out.transpose(1, 2)

    kwargs = {"dropout_p": 0.0, "is_causal": False}
    if softmax_scale is not None:
        kwargs["scale"] = softmax_scale
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)


def _flux_i2i_orth_attention_reference(
    q,
    k,
    v,
    *,
    text_seq_len,
    guidance_scale,
    eps,
    use_flash=False,
    softmax_scale=None,
):
    output = flux_i2i_attention_forward(
        q, k, v, text_seq_len=text_seq_len, use_flash=use_flash, softmax_scale=softmax_scale
    )
    o_b_raw = output[0, :, text_seq_len:, :]
    o_s_raw = output[1, :, text_seq_len:, :]
    e_b_norm_sq = (o_b_raw * o_b_raw).sum(dim=-1, keepdim=True) + eps
    projection_coeff = (o_s_raw * o_b_raw).sum(dim=-1, keepdim=True) / e_b_norm_sq
    e_s_orth = o_s_raw - projection_coeff * o_b_raw
    output[:, :, text_seq_len:] -= guidance_scale * e_s_orth
    return output


def flux_i2i_orth_attention_forward(
    q,
    k,
    v,
    *,
    text_seq_len=512,
    guidance_scale=4.0,
    eps=1e-12,
    use_mega=True,
    softmax_scale=None,
):
    """Compatibility wrapper for FLUX text/image branch sharing."""
    _validate_bhnd_attention_inputs(q, k, v)
    if q.shape[0] != 2:
        raise ValueError("FLUX i2i orth attention expects exactly two branches")
    if not 0 < text_seq_len < q.shape[2]:
        raise ValueError("text_seq_len must split the sequence into text and image tokens")

    return _flux_i2i_orth_attention_reference(
        q,
        k,
        v,
        text_seq_len=text_seq_len,
        guidance_scale=guidance_scale,
        eps=eps,
        use_flash=use_mega,
        softmax_scale=softmax_scale,
    )


def _flux_orth_i2t_attention_reference(
    q,
    k,
    v,
    *,
    text_seq_len,
    guidance_scale,
    eps,
    softmax_scale=None,
):
    scale = softmax_scale or q.shape[-1] ** -0.5
    attn_probs = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
    output = torch.matmul(attn_probs, v)
    ca_base = attn_probs[0, :, text_seq_len:, :text_seq_len]
    ca_sup = attn_probs[1, :, text_seq_len:, :text_seq_len]
    v_base = v[0, :, :text_seq_len]
    v_sup = v[1, :, :text_seq_len]
    # Readable reference for paper Eq. "Orthogonal Guidance" (matches the fused kernel).
    o_b = torch.einsum("hnk,hkd->hnd", ca_base, v_base)   # Z_I2T^+  (positive i2t)
    o_s = torch.einsum("hnk,hkd->hnd", ca_sup, v_sup)     # Z_I2T^-  (negative i2t)
    # e_s_orth = Z_I2T^- - proj_{Z_I2T^+}(Z_I2T^-), along the hidden dim.
    e_b_norm_sq = (o_b * o_b).sum(dim=-1, keepdim=True) + eps
    projection_coeff = (o_s * o_b).sum(dim=-1, keepdim=True) / e_b_norm_sq
    e_s_orth = o_s - projection_coeff * o_b
    # Z_I2T^+_hat = Z_I2T^+ - alpha * e_s_orth, on image rows only.
    output[0, :, text_seq_len:] -= guidance_scale * e_s_orth
    return output


def flux_orth_i2t_attention_forward(
    q,
    k,
    v,
    *,
    text_seq_len=512,
    guidance_scale=4.0,
    eps=1e-12,
    use_mega=True,
    softmax_scale=None,
):
    """Compatibility wrapper for legacy batch-2 FLUX orth_i2t attention."""
    _validate_bhnd_attention_inputs(q, k, v)
    if q.shape[0] != 2:
        raise ValueError("FLUX orth_i2t attention expects exactly two branches")
    if not 0 < text_seq_len < q.shape[2]:
        raise ValueError("text_seq_len must split the sequence into text and image tokens")

    return _flux_orth_i2t_attention_reference(
        q,
        k,
        v,
        text_seq_len=text_seq_len,
        guidance_scale=guidance_scale,
        eps=eps,
        softmax_scale=softmax_scale,
    )


def _validate_single_branch_orth_i2t_inputs(q_pos, k_pos, v_pos, k_neg_text, v_neg_text):
    _validate_bhnd_attention_inputs(q_pos, k_pos, v_pos)
    if q_pos.shape[0] != 1:
        raise ValueError("single-branch FLUX orth_i2t attention expects q_pos batch size 1")
    if k_neg_text.dim() != 4 or v_neg_text.dim() != 4:
        raise ValueError("k_neg_text and v_neg_text must have shape (1, heads, text_seq_len, head_dim)")
    if k_neg_text.shape != v_neg_text.shape:
        raise ValueError("k_neg_text and v_neg_text must have matching shapes")
    if k_neg_text.shape[0] != 1:
        raise ValueError("single-branch FLUX orth_i2t attention expects negative text batch size 1")
    if k_neg_text.shape[1] != q_pos.shape[1] or k_neg_text.shape[-1] != q_pos.shape[-1]:
        raise ValueError("negative text tensors must match q_pos heads and head_dim")
    if k_neg_text.dtype != q_pos.dtype or v_neg_text.dtype != q_pos.dtype:
        raise ValueError("all attention tensors must have matching dtypes")
    if k_neg_text.device != q_pos.device or v_neg_text.device != q_pos.device:
        raise ValueError("all attention tensors must be on the same device")


def _supports_flux_single_branch_mega_attention(q_pos, k_pos, v_pos, k_neg_text, v_neg_text):
    return (
        q_pos.is_cuda
        and k_pos.is_cuda
        and v_pos.is_cuda
        and k_neg_text.is_cuda
        and v_neg_text.is_cuda
        and q_pos.dtype in (torch.float16, torch.bfloat16)
        and q_pos.shape[0] == 1
        and k_neg_text.shape[0] == 1
        and q_pos.shape[-1] <= 128
    )


def _flux_orth_i2t_single_branch_attention_reference(
    q_pos,
    k_pos,
    v_pos,
    k_neg_text,
    v_neg_text,
    *,
    text_seq_len,
    guidance_scale,
    eps,
    softmax_scale=None,
):
    scale = softmax_scale or q_pos.shape[-1] ** -0.5
    attn_probs_pos = torch.softmax(torch.matmul(q_pos, k_pos.transpose(-2, -1)) * scale, dim=-1)
    output = torch.matmul(attn_probs_pos, v_pos)

    k_sup = torch.cat([k_neg_text, k_pos[:, :, text_seq_len:]], dim=2)
    attn_probs_sup = torch.softmax(
        torch.matmul(q_pos[:, :, text_seq_len:], k_sup.transpose(-2, -1)) * scale,
        dim=-1,
    )
    o_b = torch.einsum(
        "bhnk,bhkd->bhnd",
        attn_probs_pos[:, :, text_seq_len:, :text_seq_len],
        v_pos[:, :, :text_seq_len],
    )
    o_s = torch.einsum("bhnk,bhkd->bhnd", attn_probs_sup[:, :, :, :text_seq_len], v_neg_text)
    # Paper Eq. "Orthogonal Guidance" (single-branch reference for the fused kernel):
    # o_b = Z_I2T^+, o_s = Z_I2T^-; subtract from image rows the part of Z_I2T^-
    # orthogonal to Z_I2T^+, scaled by alpha (guidance_scale).
    e_b_norm_sq = (o_b * o_b).sum(dim=-1, keepdim=True) + eps
    projection_coeff = (o_s * o_b).sum(dim=-1, keepdim=True) / e_b_norm_sq
    e_s_orth = o_s - projection_coeff * o_b
    output[:, :, text_seq_len:] -= guidance_scale * e_s_orth
    return output


def flux_orth_i2t_single_branch_attention_forward(
    q_pos,
    k_pos,
    v_pos,
    k_neg_text,
    v_neg_text,
    *,
    text_seq_len=512,
    guidance_scale=4.0,
    eps=1e-12,
    use_mega=True,
    softmax_scale=None,
):
    """Positive-branch attention plus orth_i2t guidance from suppression text only.

    This returns only the positive branch attention output in (1, heads, sequence,
    head_dim) layout. The suppression side contributes K/V for text tokens to
    compute the orthogonal guidance term; no negative branch output is
    materialized or projected.
    """
    _validate_single_branch_orth_i2t_inputs(q_pos, k_pos, v_pos, k_neg_text, v_neg_text)
    if k_neg_text.shape[2] != text_seq_len:
        raise ValueError("k_neg_text sequence length must equal text_seq_len")
    if not 0 < text_seq_len < q_pos.shape[2]:
        raise ValueError("text_seq_len must split the sequence into text and image tokens")

    return _flux_orth_i2t_single_branch_attention_reference(
        q_pos,
        k_pos,
        v_pos,
        k_neg_text,
        v_neg_text,
        text_seq_len=text_seq_len,
        guidance_scale=guidance_scale,
        eps=eps,
        softmax_scale=softmax_scale,
    )


def _validate_negative_text_attention_inputs(q_neg_text, k_neg_text, v_neg_text, k_pos, v_pos):
    _validate_bhnd_attention_inputs(q_neg_text, k_neg_text, v_neg_text)
    _validate_bhnd_attention_inputs(k_pos, k_pos, v_pos)
    if q_neg_text.shape[0] != 1 or k_neg_text.shape[0] != 1 or k_pos.shape[0] != 1:
        raise ValueError("negative text attention expects batch size 1")
    if k_neg_text.shape != v_neg_text.shape:
        raise ValueError("negative K/V text tensors must have matching shapes")
    if k_pos.shape != v_pos.shape:
        raise ValueError("positive K/V tensors must have matching shapes")
    if q_neg_text.shape[1] != k_pos.shape[1] or q_neg_text.shape[-1] != k_pos.shape[-1]:
        raise ValueError("negative and positive tensors must match heads and head_dim")
    if q_neg_text.shape[2] != k_neg_text.shape[2]:
        raise ValueError("negative Q/K/V text tensors must have matching sequence length")
    if q_neg_text.dtype != k_neg_text.dtype or q_neg_text.dtype != v_neg_text.dtype:
        raise ValueError("negative Q/K/V tensors must have matching dtype")
    if q_neg_text.dtype != k_pos.dtype or q_neg_text.dtype != v_pos.dtype:
        raise ValueError("all attention tensors must have matching dtype")
    if q_neg_text.device != k_neg_text.device or q_neg_text.device != v_neg_text.device:
        raise ValueError("negative text tensors must be on the same device")
    if q_neg_text.device != k_pos.device or q_neg_text.device != v_pos.device:
        raise ValueError("all attention tensors must be on the same device")


def _supports_negative_text_mega_attention(q_neg_text, k_neg_text, v_neg_text, k_pos, v_pos):
    return (
        q_neg_text.is_cuda
        and k_neg_text.is_cuda
        and v_neg_text.is_cuda
        and k_pos.is_cuda
        and v_pos.is_cuda
        and q_neg_text.dtype in (torch.float16, torch.bfloat16)
        and q_neg_text.shape[0] == 1
        and q_neg_text.shape[-1] <= 128
    )


def _negative_text_attention_reference(
    q_neg_text,
    k_neg_text,
    v_neg_text,
    k_pos,
    v_pos,
    *,
    text_seq_len,
    softmax_scale=None,
):
    k_full = torch.cat([k_neg_text, k_pos[:, :, text_seq_len:]], dim=2)
    v_full = torch.cat([v_neg_text, v_pos[:, :, text_seq_len:]], dim=2)
    kwargs = {"dropout_p": 0.0, "is_causal": False}
    if softmax_scale is not None:
        kwargs["scale"] = softmax_scale
    return torch.nn.functional.scaled_dot_product_attention(q_neg_text, k_full, v_full, **kwargs)


def flux_negative_text_attention_forward(
    q_neg_text,
    k_neg_text,
    v_neg_text,
    k_pos,
    v_pos,
    *,
    text_seq_len=512,
    use_mega=True,
    softmax_scale=None,
):
    """Attention output for propagated suppression text only.

    Computes Q=suppression text against logical K/V=[suppression text, positive image]
    and returns only the suppression text rows in (1, heads, text_seq_len, head_dim)
    layout. The positive image K/V are reused for non-text columns, matching eager
    branch-copy semantics without materializing a negative image branch.
    """
    _validate_negative_text_attention_inputs(q_neg_text, k_neg_text, v_neg_text, k_pos, v_pos)
    if q_neg_text.shape[2] != text_seq_len:
        raise ValueError("q_neg_text sequence length must equal text_seq_len")
    if not 0 < text_seq_len < k_pos.shape[2]:
        raise ValueError("text_seq_len must split the positive sequence into text and image tokens")

    return _negative_text_attention_reference(
        q_neg_text,
        k_neg_text,
        v_neg_text,
        k_pos,
        v_pos,
        text_seq_len=text_seq_len,
        softmax_scale=softmax_scale,
    )


def _sdpa_no_dropout(q, k, v, *, softmax_scale=None):
    kwargs = {"dropout_p": 0.0, "is_causal": False}
    if softmax_scale is not None:
        kwargs["scale"] = softmax_scale
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, **kwargs)


def _orth_i2t_triton_config():
    block_m = int(os.environ.get("ORTH_I2T_BLOCK_M", "32"))
    block_n = int(os.environ.get("ORTH_I2T_BLOCK_N", "32"))
    num_warps = int(os.environ.get("ORTH_I2T_NUM_WARPS", "4"))
    num_stages = int(os.environ.get("ORTH_I2T_NUM_STAGES", "3"))
    return block_m, block_n, num_warps, num_stages


def _orth_i2t_positive_triton_config():
    block_m = int(os.environ.get("ORTH_I2T_POSITIVE_BLOCK_M", os.environ.get("ORTH_I2T_BLOCK_M", "32")))
    block_n = int(os.environ.get("ORTH_I2T_POSITIVE_BLOCK_N", os.environ.get("ORTH_I2T_BLOCK_N", "32")))
    num_warps = int(os.environ.get("ORTH_I2T_POSITIVE_NUM_WARPS", os.environ.get("ORTH_I2T_NUM_WARPS", "4")))
    num_stages = int(os.environ.get("ORTH_I2T_POSITIVE_NUM_STAGES", os.environ.get("ORTH_I2T_NUM_STAGES", "3")))
    return block_m, block_n, num_warps, num_stages


def sdpa_orth_i2t(
    q_pos,
    k_pos,
    v_pos,
    q_neg_text,
    k_neg_text,
    v_neg_text,
    *,
    text_seq_len=512,
    guidance_scale=4.0,
    eps=1e-12,
    softmax_scale=None,
):
    """SDPA implementation of attention-only orth_i2t dual-branch guidance.

    This avoids materializing attention probabilities by using SDPA with masked
    value tensors to recover the I2T components needed for orthogonal guidance.
    """
    _validate_single_branch_orth_i2t_inputs(q_pos, k_pos, v_pos, k_neg_text, v_neg_text)
    _validate_negative_text_attention_inputs(q_neg_text, k_neg_text, v_neg_text, k_pos, v_pos)
    if q_neg_text.shape[2] != text_seq_len or k_neg_text.shape[2] != text_seq_len:
        raise ValueError("suppression Q/K/V text sequence length must equal text_seq_len")
    if not 0 < text_seq_len < q_pos.shape[2]:
        raise ValueError("text_seq_len must split the positive sequence into text and image tokens")

    positive_out = _sdpa_no_dropout(q_pos, k_pos, v_pos, softmax_scale=softmax_scale)

    q_image = q_pos[:, :, text_seq_len:]
    v_pos_text_only = torch.zeros_like(v_pos)
    v_pos_text_only[:, :, :text_seq_len] = v_pos[:, :, :text_seq_len]
    positive_i2t = _sdpa_no_dropout(
        q_image,
        k_pos,
        v_pos_text_only,
        softmax_scale=softmax_scale,
    )

    k_sup_full = torch.cat([k_neg_text, k_pos[:, :, text_seq_len:]], dim=2)
    image_zeros = torch.zeros_like(v_pos[:, :, text_seq_len:])
    v_neg_text_only = torch.cat([v_neg_text, image_zeros], dim=2)
    negative_i2t = _sdpa_no_dropout(
        q_image,
        k_sup_full,
        v_neg_text_only,
        softmax_scale=softmax_scale,
    )

    e_b_norm_sq = (positive_i2t * positive_i2t).sum(dim=-1, keepdim=True) + eps
    projection_coeff = (negative_i2t * positive_i2t).sum(dim=-1, keepdim=True) / e_b_norm_sq
    e_orth = negative_i2t - projection_coeff * positive_i2t
    positive_out[:, :, text_seq_len:] -= guidance_scale * e_orth

    negative_text_out = _sdpa_no_dropout(
        q_neg_text,
        k_sup_full,
        torch.cat([v_neg_text, v_pos[:, :, text_seq_len:]], dim=2),
        softmax_scale=softmax_scale,
    )
    return positive_out, negative_text_out


def flash_attn_orth_i2t(
    q_pos,
    k_pos,
    v_pos,
    q_neg_text,
    k_neg_text,
    v_neg_text,
    *,
    text_seq_len=512,
    guidance_scale=4.0,
    eps=1e-12,
    use_mega=True,
    softmax_scale=None,
):
    """Attention-only orthogonal image-to-text operator.

    Returns the positive-branch attention output together with the negative-branch
    text attention output before the output projection. The negative branch uses
    negative text features and positive image features without materializing
    negative-branch image outputs.
    """
    _validate_single_branch_orth_i2t_inputs(q_pos, k_pos, v_pos, k_neg_text, v_neg_text)
    _validate_negative_text_attention_inputs(q_neg_text, k_neg_text, v_neg_text, k_pos, v_pos)
    if q_neg_text.shape[2] != text_seq_len or k_neg_text.shape[2] != text_seq_len:
        raise ValueError("suppression Q/K/V text sequence length must equal text_seq_len")
    if not 0 < text_seq_len < q_pos.shape[2]:
        raise ValueError("text_seq_len must split the positive sequence into text and image tokens")

    if not use_mega or not (
        _supports_flux_single_branch_mega_attention(q_pos, k_pos, v_pos, k_neg_text, v_neg_text)
        and _supports_negative_text_mega_attention(q_neg_text, k_neg_text, v_neg_text, k_pos, v_pos)
    ):
        positive_out = _flux_orth_i2t_single_branch_attention_reference(
            q_pos,
            k_pos,
            v_pos,
            k_neg_text,
            v_neg_text,
            text_seq_len=text_seq_len,
            guidance_scale=guidance_scale,
            eps=eps,
            softmax_scale=softmax_scale,
        )
        negative_text_out = _negative_text_attention_reference(
            q_neg_text,
            k_neg_text,
            v_neg_text,
            k_pos,
            v_pos,
            text_seq_len=text_seq_len,
            softmax_scale=softmax_scale,
        )
        return positive_out, negative_text_out

    tensors = (q_pos, k_pos, v_pos, q_neg_text, k_neg_text, v_neg_text)
    if any(x.stride(-1) != 1 for x in tensors):
        q_pos, k_pos, v_pos, q_neg_text, k_neg_text, v_neg_text = [
            x.contiguous() for x in tensors
        ]

    _, nheads, seqlen, headdim = q_pos.shape
    softmax_scale = softmax_scale or 1.0 / math.sqrt(headdim)
    positive_out = torch.empty_like(q_pos)
    negative_text_out = torch.empty_like(q_neg_text)
    block_headdim = max(triton.next_power_of_2(headdim), 16)
    block_m, block_n, num_warps, num_stages = _orth_i2t_triton_config()
    grid = lambda META: (triton.cdiv(seqlen, META["BLOCK_M"]), nheads)
    _flash_attn_orth_i2t_fwd_kernel[grid](
        q_pos,
        k_pos,
        v_pos,
        q_neg_text,
        k_neg_text,
        v_neg_text,
        positive_out,
        negative_text_out,
        softmax_scale,
        float(guidance_scale),
        float(eps),
        q_pos.stride(1),
        q_pos.stride(2),
        k_pos.stride(1),
        k_pos.stride(2),
        v_pos.stride(1),
        v_pos.stride(2),
        q_neg_text.stride(1),
        q_neg_text.stride(2),
        k_neg_text.stride(1),
        k_neg_text.stride(2),
        v_neg_text.stride(1),
        v_neg_text.stride(2),
        positive_out.stride(1),
        positive_out.stride(2),
        negative_text_out.stride(1),
        negative_text_out.stride(2),
        nheads,
        seqlen,
        text_seq_len,
        headdim,
        seqlen // 32,
        block_headdim,
        True,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return positive_out, negative_text_out


def flash_attn_orth_i2t_positive(
    q_pos,
    k_pos,
    v_pos,
    k_neg_text,
    v_neg_text,
    *,
    text_seq_len=512,
    guidance_scale=4.0,
    eps=1e-12,
    use_mega=True,
    softmax_scale=None,
):
    """Positive-branch attention with orthogonal image-to-text guidance.

    Computes and returns the positive-branch attention output after applying
    orthogonal image-to-text guidance. The negative-branch text attention output
    is computed separately by the caller using SDPA.
    """
    _validate_single_branch_orth_i2t_inputs(q_pos, k_pos, v_pos, k_neg_text, v_neg_text)
    if k_neg_text.shape[2] != text_seq_len:
        raise ValueError("suppression K/V text sequence length must equal text_seq_len")
    if not 0 < text_seq_len < q_pos.shape[2]:
        raise ValueError("text_seq_len must split the positive sequence into text and image tokens")

    if not use_mega or not _supports_flux_single_branch_mega_attention(
        q_pos, k_pos, v_pos, k_neg_text, v_neg_text
    ):
        return _flux_orth_i2t_single_branch_attention_reference(
            q_pos,
            k_pos,
            v_pos,
            k_neg_text,
            v_neg_text,
            text_seq_len=text_seq_len,
            guidance_scale=guidance_scale,
            eps=eps,
            softmax_scale=softmax_scale,
        )

    tensors = (q_pos, k_pos, v_pos, k_neg_text, v_neg_text)
    if any(x.stride(-1) != 1 for x in tensors):
        q_pos, k_pos, v_pos, k_neg_text, v_neg_text = [x.contiguous() for x in tensors]

    _, nheads, seqlen, headdim = q_pos.shape
    softmax_scale = softmax_scale or 1.0 / math.sqrt(headdim)
    positive_out = torch.empty_like(q_pos)
    unused_negative_text_out = torch.empty_like(k_neg_text)
    block_headdim = max(triton.next_power_of_2(headdim), 16)
    block_m, block_n, num_warps, num_stages = _orth_i2t_positive_triton_config()
    grid = lambda META: (triton.cdiv(seqlen, META["BLOCK_M"]), nheads)
    _flash_attn_orth_i2t_fwd_kernel[grid](
        q_pos,
        k_pos,
        v_pos,
        k_neg_text,
        k_neg_text,
        v_neg_text,
        positive_out,
        unused_negative_text_out,
        softmax_scale,
        float(guidance_scale),
        float(eps),
        q_pos.stride(1),
        q_pos.stride(2),
        k_pos.stride(1),
        k_pos.stride(2),
        v_pos.stride(1),
        v_pos.stride(2),
        k_neg_text.stride(1),
        k_neg_text.stride(2),
        k_neg_text.stride(1),
        k_neg_text.stride(2),
        v_neg_text.stride(1),
        v_neg_text.stride(2),
        positive_out.stride(1),
        positive_out.stride(2),
        unused_negative_text_out.stride(1),
        unused_negative_text_out.stride(2),
        nheads,
        seqlen,
        text_seq_len,
        headdim,
        seqlen // 32,
        block_headdim,
        False,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return positive_out


def flux_orth_i2t_dual_attention_forward(
    q_pos,
    k_pos,
    v_pos,
    q_neg_text,
    k_neg_text,
    v_neg_text,
    *,
    text_seq_len=512,
    guidance_scale=4.0,
    eps=1e-12,
    use_mega=True,
    softmax_scale=None,
):
    return flash_attn_orth_i2t(
        q_pos,
        k_pos,
        v_pos,
        q_neg_text,
        k_neg_text,
        v_neg_text,
        text_seq_len=text_seq_len,
        guidance_scale=guidance_scale,
        eps=eps,
        use_mega=use_mega,
        softmax_scale=softmax_scale,
    )


def flux_i2i_attention_forward(q, k, v, *, text_seq_len=512, use_flash=True, softmax_scale=None):
    """Attention-only FLUX branch sharing used by FLUXSuppression_orth_i2t_i2i.

    The positive branch is kept unchanged. The negative branch uses its own text
    tokens and the positive branch image tokens before attention. Output linear
    projections remain outside this helper in the attention processor.
    """
    _validate_bhnd_attention_inputs(q, k, v)
    if q.shape[0] != 2:
        raise ValueError("FLUX i2i shared attention expects exactly two branches")
    if not 0 < text_seq_len < q.shape[2]:
        raise ValueError("text_seq_len must split the sequence into text and image tokens")

    q_base = q[:1]
    k_base = k[:1]
    v_base = v[:1]

    q_negative = torch.cat([q[1, :, :text_seq_len], q[0, :, text_seq_len:]], dim=1).unsqueeze(0)
    k_negative = torch.cat([k[1, :, :text_seq_len], k[0, :, text_seq_len:]], dim=1).unsqueeze(0)
    v_negative = torch.cat([v[1, :, :text_seq_len], v[0, :, text_seq_len:]], dim=1).unsqueeze(0)

    return attention_forward_bhnd(
        torch.cat([q_base, q_negative], dim=0),
        torch.cat([k_base, k_negative], dim=0),
        torch.cat([v_base, v_negative], dim=0),
        use_flash=use_flash,
        softmax_scale=softmax_scale,
    )

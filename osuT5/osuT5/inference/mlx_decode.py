"""Apple-silicon inference backend built on MLX.

The stock path on a Mac is ``model.generate`` on the PyTorch MPS device, which
spends almost all of its time on per-token framework overhead (dynamic graph
dispatch, host syncs in the logits processors, a 2560-slot static cache attended
in full every step). ``compiled_decode.py`` removes that overhead with CUDA
graphs, which do not exist on Metal. This module is the Metal equivalent: the
network is re-expressed in MLX and driven by a purpose-built loop.

  * encoder  — all windows of a song, batched (``precompute_encoder_outputs_mlx``).
  * prefill  — the whole prompt of a window in one traced forward; prompts are
               padded to fixed sizes so buffers and traces are reused.
  * round    — the forward over the newest token plus a tree of guessed
               continuations (``_round``), traced once per cache size and row
               count with ``mx.compile``. It is a pure function: it reads the
               K/V caches and returns the new rows; the rows attend to the cache
               and to each other through a two-part softmax, so the cache is
               never copied. The cache lives in rotating copies (``write_rows``).
               Its linear layers and attention products run in custom Metal
               kernels (``_row_linear``, ``_self_scores``, ``_cross_scores``,
               ``_attn_values``): a round is one long chain of small dependent
               kernels, where MLX's general matmul is latency-bound.
  * sampling — the logits processors, top-k/top-p filter and the categorical
               draw are part of the same compiled graph, for all rows at once.
  * speculation — which continuations to try comes from ``_Speculator``, a small
               statistical model of the token stream. A guess is kept only when
               the model samples exactly that token, so one round usually yields
               several tokens and the output distribution is unchanged.

The weights are read from the already-loaded PyTorch model, so gamemode
fine-tunes and merged LoRAs carry over. The sampling rules are the ones in
``server.build_logits_processors`` / ``compiled_decode._sample``; their constants
are read off those processor objects so the two cannot drift apart.

Classifier-free guidance runs as a second cache over the negative prompt, fed the
same rows in the same step. One deliberate difference from the stock loop: when the
two prompts differ in length the stock loop left-pads the shorter one and, for the
negative prompt, attends to the pad tokens (its mask is not applied); here the
padding is dropped, which is what the mask asks for.

Requests this backend does not cover fall back to the stock loop on their own:
beam search, batches larger than one, padded prompts without guidance, and
backbones other than VarWhisper with global attention. Models with ``types_first`` (conditional temperatures) and unknown
logits processors use the same MLX network with host-side sampling.
"""
from __future__ import annotations

import bisect
import copy
import heapq
import math
import operator
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LogitsProcessorList, TemperatureLogitsWarper

from .server import get_eos_token_id, _build_generation_stats, build_logits_processors, model_generate
from ..event import ContextType, EventType
from .logit_processors import MonotonicTimeShiftLogitsProcessor, TimeshiftBias, LookbackBiasLogitsWarper

try:  # MLX only exists on Apple silicon
    import mlx.core as mx
    import mlx.nn as mnn

    MLX_AVAILABLE = True
except Exception:  # pragma: no cover - non-Apple platforms
    mx = None
    mnn = None
    MLX_AVAILABLE = False

# Self-attention cache capacities. A step attends over the whole capacity (masked),
# so smaller is cheaper; each distinct capacity costs one trace of the step graph.
_CACHE_BUCKETS = (256, 384, 512, 768, 1024, 1280, 1536, 2048, 2560)
# Room reserved for generated tokens beyond the prompt when picking a capacity.
# Running out is harmless: the buffer is grown instead of restarting the window.
_GEN_HEADROOM = 192

_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "float16", "amp": "float16"}

# Prompts are right-padded to a multiple of this before prefill. Causal attention
# keeps the real positions unaffected, and identical shapes from window to window
# let MLX reuse its buffers (and the traced prefill graph) instead of allocating
# a new set of temporaries for every prompt length.
_PROMPT_PAD = 32
# Number of rotating copies of the self-attention cache (see MLXDecoder.write_rows).
_N_BUFFERS = 2
# Speculative rounds (see _Speculator). A round carries the known token plus a tree of
# guessed continuations. A guess is added while the probability that the model samples
# its whole path stays above the floor, up to _MAX_ROWS rows with up to _MAX_BRANCH
# alternatives per position. A wrong guess costs one cheap extra row in a step; a right
# one saves a whole step. Row counts are rounded up to _ROW_SIZES (with further, less
# likely guesses) so that only a few step graphs are ever traced.
_MAX_ROWS = 16
_MAX_BRANCH = 3
_GUESS_FLOOR = 0.05
_ROW_SIZES = (1, 4, 8, 16, 24, 32)
# MLX keeps freed buffers for reuse without bound by default. Left alone, a song's
# worth of differently-sized temporaries grows the cache to tens of GB and pushes
# the machine into paging; this bound is plenty for the largest live working set.
_CACHE_LIMIT_BYTES = 3 * 1024 ** 3
_configured = False


def _configure_mlx():
    global _configured
    if not _configured:
        mx.set_cache_limit(_CACHE_LIMIT_BYTES)
        _configured = True


def _pick_bucket(need: int, model_max: int) -> int:
    need = min(need, model_max)
    for b in _CACHE_BUCKETS:
        if b >= need:
            return min(b, model_max)
    return model_max


def mlx_supported(model) -> str | None:
    """Return None if `model` can run on this backend, else the reason it cannot."""
    if not MLX_AVAILABLE:
        return "mlx is not installed"
    cfg = getattr(model, "config", None)
    if cfg is None or not str(getattr(cfg, "backbone_model_name", "")).startswith("OliBomby/varwhisper"):
        return "backbone is not VarWhisper"
    b = model.transformer.config
    if b.global_attn_every_n_layers != 1:
        return "local attention layers are not supported"
    if b.scale_embedding:
        return "scaled embeddings are not supported"
    if not model.embed_decoder_input:
        return "decoder input embedding layout is not supported"
    if b.activation_function != "gelu":
        return f"activation {b.activation_function} is not supported"
    return None


def _np(t):
    return np.ascontiguousarray(t.detach().to("cpu", torch.float32).numpy())


def _rope_tables(rot, n_pos, dtype):
    """cos / signed-sin tables matching VarWhisperRotaryEmbedding + apply_rotary_pos_emb.

    rotate_half(x) * sin == x[perm] * signed_sin with perm swapping the two halves
    and signed_sin = [-sin, +sin], which needs one gather instead of a concat.
    """
    inv_freq = _np(rot.inv_freq)
    freqs = np.arange(n_pos, dtype=np.float32)[:, None] * inv_freq[None, :]
    scaling = float(getattr(rot, "attention_scaling", 1.0))
    cos = np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1) * scaling
    sin = np.concatenate([-np.sin(freqs), np.sin(freqs)], axis=-1) * scaling
    half = freqs.shape[1]
    perm = np.concatenate([np.arange(half, 2 * half), np.arange(half)]).astype(np.int32)
    return mx.array(cos).astype(dtype), mx.array(sin).astype(dtype), mx.array(perm)


_row_linear_kernels: dict = {}


def _row_linear(x, w, b, res=None, n_out=None):
    """y = x @ w.T + b (+ res) for a handful of rows, as one Metal kernel.

    x: (k, n_in), w: (w_out, n_in) row-major, b: (w_out,), res: (k, n_out). For k >= 16
    (multiple of 8) with 16-aligned weight dims, uses Metal simdgroup_float8x8 matrix
    instructions (split-K across 2 SIMD groups per 16-column tile), which cuts 16-row
    projection time by ~21% on Apple Silicon while keeping fp32 accuracy. Smaller row
    counts use one SIMD group per output column. The residual add is folded in.
    """
    k = x.shape[0]
    out_cols = w.shape[0] if n_out is None else n_out
    has_res = res is not None
    if k >= 16 and k % 8 == 0 and w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0:
        key = ("sg", k, has_res, out_cols if out_cols != w.shape[0] else 0)
        kern = _row_linear_kernels.get(key)
        if kern is None:
            MT = k // 8
            BN, KS, KU = 16, 2, 16
            NT = BN // 8
            out_expr = f"{out_cols}" if out_cols != w.shape[0] else "w_shape[0]"
            res_add = "sum += r_in[rr * n_out + col];" if has_res else ""
            source = f"""
                uint bn = threadgroup_position_in_grid.x;
                uint tid = thread_position_in_threadgroup.x;
                uint sg = tid >> 5;
                uint n_in = w_shape[1];
                uint n_out = {out_expr};
                uint col0 = bn * {BN};

                simdgroup_float8x8 acc[{MT}][{NT}];
                for (uint mi = 0; mi < {MT}; mi++)
                    for (uint ni = 0; ni < {NT}; ni++)
                        acc[mi][ni] = simdgroup_float8x8(0.0f);

                uint k0 = (sg * (n_in / 8) / {KS}) * 8;
                uint k1 = ((sg + 1) * (n_in / 8) / {KS}) * 8;
                simdgroup_float8x8 ax[{MT}], bw[{NT}];
                uint kk_i = k0;
                for (; kk_i + {KU} <= k1; kk_i += {KU}) {{
                    for (uint s = 0; s < {KU}; s += 8) {{
                        uint kk = kk_i + s;
                        for (uint mi = 0; mi < {MT}; mi++)
                            simdgroup_load(ax[mi], x + mi * 8 * n_in + kk, n_in);
                        for (uint ni = 0; ni < {NT}; ni++)
                            simdgroup_load(bw[ni], w + (col0 + ni * 8) * n_in + kk, n_in, ulong2(0, 0), true);
                        for (uint mi = 0; mi < {MT}; mi++)
                            for (uint ni = 0; ni < {NT}; ni++)
                                simdgroup_multiply_accumulate(acc[mi][ni], ax[mi], bw[ni], acc[mi][ni]);
                    }}
                }}
                for (; kk_i < k1; kk_i += 8) {{
                    for (uint mi = 0; mi < {MT}; mi++)
                        simdgroup_load(ax[mi], x + mi * 8 * n_in + kk_i, n_in);
                    for (uint ni = 0; ni < {NT}; ni++)
                        simdgroup_load(bw[ni], w + (col0 + ni * 8) * n_in + kk_i, n_in, ulong2(0, 0), true);
                    for (uint mi = 0; mi < {MT}; mi++)
                        for (uint ni = 0; ni < {NT}; ni++)
                            simdgroup_multiply_accumulate(acc[mi][ni], ax[mi], bw[ni], acc[mi][ni]);
                }}
                threadgroup float buf[{KS}][{k}][{BN}];
                for (uint mi = 0; mi < {MT}; mi++)
                    for (uint ni = 0; ni < {NT}; ni++)
                        simdgroup_store(acc[mi][ni], &buf[sg][mi * 8][ni * 8], {BN});
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < {k * BN}; idx += {KS * 32}) {{
                    uint rr = idx / {BN};
                    uint cc = idx % {BN};
                    uint col = col0 + cc;
                    if (col < n_out) {{
                        float sum = b[col] + buf[0][rr][cc] + buf[1][rr][cc];
                        {res_add}
                        y[rr * n_out + col] = sum;
                    }}
                }}
            """
            kern = mx.fast.metal_kernel(
                name=f"sg_linear_k{k}_r{int(has_res)}_{key[3]}",
                input_names=["x", "w", "b"] + (["r_in"] if has_res else []),
                output_names=["y"],
                header="#include <metal_stdlib>\nusing namespace metal;\n",
                source=source,
            )
            _row_linear_kernels[key] = kern
        inputs = [x, w, b] if not has_res else [x, w, b, res]
        return kern(inputs=inputs, grid=((w.shape[0] // 16) * 64, 1, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(k, out_cols)], output_dtypes=[mx.float32])[0]

    key = ("row", k, has_res, out_cols if out_cols != w.shape[0] else 0)
    kern = _row_linear_kernels.get(key)
    if kern is None:
        rows = range(k)
        out_expr = f"{out_cols}" if out_cols != w.shape[0] else "w_shape[0]"
        decl = " ".join(f"float a{m} = 0.0f;" for m in rows)
        acc = " ".join(f"a{m} += wv * (float) x[{m} * n_in + i];" for m in rows)
        red = " ".join(f"float s{m} = simd_sum(a{m});" for m in rows)
        out = " ".join(f"y[{m} * n_out + j] = s{m} + bj" + (f" + (float) r[{m} * n_out + j];" if has_res else ";")
                       for m in rows)
        source = f"""
            uint lane = thread_position_in_grid.x;
            uint j = thread_position_in_grid.y;
            uint n_in = w_shape[1];
            uint n_out = {out_expr};
            {decl}
            uint base = j * n_in;
            for (uint i = lane; i < n_in; i += 32) {{
                float wv = (float) w[base + i];
                {acc}
            }}
            {red}
            if (lane == 0) {{
                float bj = (float) b[j];
                {out}
            }}
        """
        kern = mx.fast.metal_kernel(name=f"row_linear_k{k}_r{int(has_res)}_{key[3]}",
                                    input_names=["x", "w", "b"] + (["r"] if has_res else []),
                                    output_names=["y"], source=source)
        _row_linear_kernels[key] = kern
    inputs = [x, w, b] if not has_res else [x, w, b, res]
    return kern(inputs=inputs, grid=(32, out_cols, 1), threadgroup=(32, 8, 1),
                output_shapes=[(k, out_cols)], output_dtypes=[mx.float32])[0]


# ---- attention kernels for the decode round ---------------------------------
# The caches are stored "d-major", (2, n, H, D, slots): for a fixed head and feature the
# slots are contiguous. Each kernel below is laid out so that the 32 lanes of a SIMD
# group read 32 consecutive floats per iteration; that is what lets a single dependent
# chain of small kernels run near the memory bandwidth. (MLX's general matmul has good
# throughput but poor latency for a left operand of 2-32 rows, which is exactly what a
# round is, and a round is one long dependency chain.) Row loops are unrolled per row count.
_round_kernels: dict = {}


def _rope_rows(qkv, cosr, sinr, n_heads):
    """Split (R, 3*H*D) projections into rotated q, rotated k and v, each (H, D, R)."""
    kern = _round_kernels.get("rope")
    if kern is None:
        kern = _round_kernels["rope"] = mx.fast.metal_kernel(
            name="round_rope", input_names=["qkv", "cosr", "sinr"], output_names=["qT", "kT", "vT"], source="""
            uint m = thread_position_in_grid.x;
            uint e = thread_position_in_grid.y;
            uint R = qkv_shape[0];
            uint D = cosr_shape[1];
            uint HD = qkv_shape[1] / 3;
            uint d = e % D;
            uint ep = (d < D / 2) ? e + D / 2 : e - D / 2;
            float c = cosr[m * D + d];
            float s = sinr[m * D + d];
            uint row = m * 3 * HD;
            qT[e * R + m] = qkv[row + e] * c + qkv[row + ep] * s;
            kT[e * R + m] = qkv[row + HD + e] * c + qkv[row + HD + ep] * s;
            vT[e * R + m] = qkv[row + 2 * HD + e];
        """)
    R, D = qkv.shape[0], cosr.shape[1]
    shape = (n_heads, D, R)
    return kern(inputs=[qkv, cosr, sinr], grid=(R, qkv.shape[1] // 3, 1), threadgroup=(min(R, 32), 8, 1),
                output_shapes=[shape, shape, shape], output_dtypes=[mx.float32] * 3)


def _rope_split(qkv, cos, sin, n_heads):
    """(B, P, 3*H*D) projections -> rotated q, rotated k and v, each (B, H, P, D), in one pass.
    Replaces reshape + transpose + gather-based RoPE (three passes over the data and a gather)
    in the encoder and the prefill. cos / sin: (P, D) tables, sin already signed."""
    kern = _round_kernels.get("rope_split")
    if kern is None:
        kern = _round_kernels["rope_split"] = mx.fast.metal_kernel(
            name="rope_split", input_names=["qkv", "cosp", "sinp"], output_names=["q", "k", "v"], source="""
            uint d = thread_position_in_grid.x;
            uint p = thread_position_in_grid.y;
            uint bh = thread_position_in_grid.z;
            uint D = cosp_shape[1];
            uint P = qkv_shape[1];
            uint HD = qkv_shape[2] / 3;
            uint H = HD / D;
            uint b = bh / H;
            uint h = bh % H;
            uint dp = (d < D / 2) ? d + D / 2 : d - D / 2;
            uint src = (b * P + p) * 3 * HD + h * D;
            uint dst = (bh * P + p) * D + d;
            float c = cosp[p * D + d];
            float s = sinp[p * D + d];
            q[dst] = qkv[src + d] * c + qkv[src + dp] * s;
            k[dst] = qkv[src + HD + d] * c + qkv[src + HD + dp] * s;
            v[dst] = qkv[src + 2 * HD + d];
        """)
    B, P = qkv.shape[0], qkv.shape[1]
    D = cos.shape[1]
    shape = (B, n_heads, P, D)
    return kern(inputs=[qkv, cos, sin], grid=(D, P, B * n_heads), threadgroup=(32, 8, 1),
                output_shapes=[shape, shape, shape], output_dtypes=[mx.float32] * 3)


def _self_scores(qT, kT, kv, layer, pos0, mask):
    """Attention scores of R rows against the cache and against each other, (R, H, T + R).
    Cache slots >= pos0 are not written yet (-inf); `mask` (R, R) is the tree mask."""
    H, D, R = qT.shape
    kern = _round_kernels.get(("self_scores", R))
    if kern is None:
        rows = range(R)
        kern = _round_kernels[("self_scores", R)] = mx.fast.metal_kernel(
            name=f"round_self_scores_{R}", input_names=["qT", "kT", "kv", "layer", "pos0", "mask"],
            output_names=["S"], source=f"""
            uint t = thread_position_in_grid.x;
            uint h = thread_position_in_grid.y;
            uint H = qT_shape[0];
            uint D = qT_shape[1];
            uint T = kv_shape[4];
            uint TR = T + {R};
            if (t >= TR) return;
            uint o = h * TR + t;
            uint HTR = H * TR;
            if (t < T && t >= (uint) pos0[0]) {{
                {" ".join(f"S[{m} * HTR + o] = -INFINITY;" for m in rows)}
                return;
            }}
            {" ".join(f"float a{m} = 0.0f;" for m in rows)}
            if (t < T) {{
                uint kb = (((uint) layer[0] * H + h) * D) * T + t;
                for (uint d = 0; d < D; d++) {{
                    float kval = kv[kb + d * T];
                    uint qb = (h * D + d) * {R};
                    {" ".join(f"a{m} += kval * qT[qb + {m}];" for m in rows)}
                }}
                {" ".join(f"S[{m} * HTR + o] = a{m};" for m in rows)}
            }} else {{
                uint j = t - T;
                for (uint d = 0; d < D; d++) {{
                    uint qb = (h * D + d) * {R};
                    float kval = kT[qb + j];
                    {" ".join(f"a{m} += kval * qT[qb + {m}];" for m in rows)}
                }}
                {" ".join(f"S[{m} * HTR + o] = a{m} + mask[{m} * {R} + j];" for m in rows)}
            }}
        """)
    T = kv.shape[4]
    return kern(inputs=[qT, kT, kv, layer, pos0, mask], grid=(-(-(T + R) // 32) * 32, H, 1), threadgroup=(32, 1, 1),
                output_shapes=[(R, H, T + R)], output_dtypes=[mx.float32])[0]


def _cross_scores(q, ckv, layer):
    """Cross-attention scores of R rows (R, H*D) against the encoder keys, (R, H, S)."""
    R = q.shape[0]
    kern = _round_kernels.get(("cross_scores", R))
    if kern is None:
        rows = range(R)
        kern = _round_kernels[("cross_scores", R)] = mx.fast.metal_kernel(
            name=f"round_cross_scores_{R}", input_names=["q", "ckv", "layer"], output_names=["S"], source=f"""
            uint s = thread_position_in_grid.x;
            uint h = thread_position_in_grid.y;
            uint H = ckv_shape[2];
            uint D = ckv_shape[3];
            uint N = ckv_shape[4];
            uint HD = H * D;
            uint kb = (((uint) layer[0] * H + h) * D) * N + s;
            {" ".join(f"float a{m} = 0.0f;" for m in rows)}
            for (uint d = 0; d < D; d++) {{
                float kval = ckv[kb + d * N];
                uint qb = h * D + d;
                {" ".join(f"a{m} += kval * q[{m} * HD + qb];" for m in rows)}
            }}
            uint o = h * N + s;
            {" ".join(f"S[{m} * H * N + o] = a{m};" for m in rows)}
        """)
    H, N = ckv.shape[2], ckv.shape[4]
    return kern(inputs=[q, ckv, layer], grid=(N, H, 1), threadgroup=(32, 1, 1),
                output_shapes=[(R, H, N)], output_dtypes=[mx.float32])[0]


def _attn_values(w, kv, layer, pos0=None, vT=None):
    """Attention output (R, H*D) from weights w (R, H, N) and cached values. For
    self-attention (pos0, vT given) only slots < pos0 are read and the rows' own values
    vT (H, D, R) are weighted by the last R columns of w."""
    R = w.shape[0]
    own = vT is not None
    kern = _round_kernels.get(("values", R, own))
    if kern is None:
        rows = range(R)
        tail = ""
        if own:
            tail = (f"if (lane < {R}) {{ float vv = vT[e * {R} + lane]; "
                    + " ".join(f"a{m} += vv * w[{m} * HN + wb + T + lane];" for m in rows) + " }")
        kern = _round_kernels[("values", R, own)] = mx.fast.metal_kernel(
            name=f"round_values_{R}_{int(own)}", input_names=["w", "kv", "layer"] + (["pos0", "vT"] if own else []),
            output_names=["o"], source=f"""
            uint lane = thread_position_in_grid.x;
            uint e = thread_position_in_grid.y;
            uint n = kv_shape[1];
            uint H = kv_shape[2];
            uint D = kv_shape[3];
            uint T = kv_shape[4];
            uint N = w_shape[2];
            uint lim = {"(uint) pos0[0]" if own else "T"};
            uint vb = ((n + (uint) layer[0]) * H * D + e) * T;
            uint wb = (e / D) * N;
            uint HN = H * N;
            {" ".join(f"float a{m} = 0.0f;" for m in rows)}
            for (uint t = lane; t < lim; t += 32) {{
                float vv = kv[vb + t];
                {" ".join(f"a{m} += vv * w[{m} * HN + wb + t];" for m in rows)}
            }}
            {tail}
            {" ".join(f"float s{m} = simd_sum(a{m});" for m in rows)}
            if (lane == 0) {{
                uint HD = H * D;
                {" ".join(f"o[{m} * HD + e] = s{m};" for m in rows)}
            }}
        """)
    hd = kv.shape[2] * kv.shape[3]
    return kern(inputs=[w, kv, layer] + ([pos0, vT] if own else []), grid=(32, hd, 1), threadgroup=(32, 8, 1),
                output_shapes=[(R, hd)], output_dtypes=[mx.float32])[0]


class _Layer:
    # weights are kept in nn.Linear's own (out, in) layout
    __slots__ = ("sa_norm", "qkv_w", "qkv_b", "sa_o_w", "sa_o_b", "ca_norm", "ca_q_w", "ca_q_b",
                 "ca_o_w", "ca_o_b", "fin_norm", "fc1_w", "fc1_b", "fc2_w", "fc2_b")


class _Net:
    """Shared helpers: dtype handling, norms, softmax."""

    def _setup(self, precision):
        self.precision = precision
        self.dtype = getattr(mx, _DTYPES.get(precision, "float32"))
        self.half = self.dtype != mx.float32
        # nn.RMSNorm(eps=None) uses the epsilon of the input dtype; norms run in fp32 here.
        self.eps = float(torch.finfo(torch.float32).eps)

    def _arr(self, a, dtype=None):
        return mx.array(a).astype(dtype if dtype is not None else self.dtype)

    def _lin(self, lin, scale_rows=None, scale=1.0):
        """nn.Linear -> (W, b) with W in its native (out, in) layout: the round kernels read
        it row by row, and the batched matmuls use the transposed view `W.T`, which MLX
        multiplies without copying. Optionally scales the first `scale_rows` outputs."""
        w, b = _np(lin.weight), _np(lin.bias)
        if scale_rows:
            w, b = w.copy(), b.copy()
            w[:scale_rows] *= scale
            b[:scale_rows] *= scale
        return self._arr(w), self._arr(b)

    def _rms(self, x, w):
        if self.half:
            return mx.fast.rms_norm(x.astype(mx.float32), w, self.eps).astype(self.dtype)
        return mx.fast.rms_norm(x, w, self.eps)

    def _softmax(self, s):
        if self.half:
            return mx.softmax(s.astype(mx.float32), axis=-1).astype(self.dtype)
        return mx.softmax(s, axis=-1)

    def _attend(self, q, k, v, mask=None):
        """softmax(q @ k^T (+ mask)) @ v over (..., L, D) blocks; q already carries the scale."""
        if self.half:   # keep the softmax in fp32
            s = q @ k.swapaxes(-1, -2)
            return self._softmax(s if mask is None else s + mask) @ v
        if q.ndim == 3:   # the fused op wants (batch, heads, L, D)
            return mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=1.0, mask=mask)[0]
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)


class MLXEncoder(_Net):
    """MLX re-implementation of the VarWhisper encoder (conv stem + transformer)."""

    def __init__(self, model, precision: str = "fp32"):
        _configure_mlx()
        self._setup(precision)
        enc = model.transformer.model.encoder
        bcfg = model.transformer.config
        self.n_heads = bcfg.encoder_attention_heads
        self.head_dim = bcfg.d_model // self.n_heads
        scale = self.head_dim ** -0.5
        hd = self.n_heads * self.head_dim
        # torch Conv1d weight is (out, in, k); MLX wants (out, k, in)
        self.c1_w, self.c1_b = self._arr(_np(enc.conv1.weight).transpose(0, 2, 1)), self._arr(_np(enc.conv1.bias))
        self.c2_w, self.c2_b = self._arr(_np(enc.conv2.weight).transpose(0, 2, 1)), self._arr(_np(enc.conv2.bias))
        self.layers = []
        for tl in enc.layers:
            L = _Layer()
            L.sa_norm = self._arr(_np(tl.self_attn_layer_norm.weight), mx.float32)
            L.qkv_w, L.qkv_b = self._lin(tl.self_attn.Wqkv, hd, scale)  # attention scale folded into q
            L.sa_o_w, L.sa_o_b = self._lin(tl.self_attn.Wo)
            L.fin_norm = self._arr(_np(tl.final_layer_norm.weight), mx.float32)
            L.fc1_w, L.fc1_b = self._lin(tl.fc1)
            L.fc2_w, L.fc2_b = self._lin(tl.fc2)
            self.layers.append(L)
        self.final_norm = self._arr(_np(enc.layer_norm.weight), mx.float32)
        self.cos_tab, self.sin_tab, self.perm = _rope_tables(
            enc.layers[0].self_attn.rotary_emb, bcfg.max_source_positions, self.dtype)
        mx.eval([getattr(L, n) for L in self.layers for n in _Layer.__slots__ if hasattr(L, n)],
                self.c1_w, self.c1_b, self.c2_w, self.c2_b, self.final_norm, self.cos_tab, self.sin_tab)

    def __call__(self, mel):
        """mel: (B, frames, n_mels) -> (B, frames // 2, d_model), fp32."""
        H, D = self.n_heads, self.head_dim
        x = mnn.gelu(mx.conv1d(mel.astype(self.dtype), self.c1_w, stride=1, padding=1) + self.c1_b)
        x = mnn.gelu(mx.conv1d(x, self.c2_w, stride=2, padding=1) + self.c2_b)
        B, P, _ = x.shape
        cos, sin = self.cos_tab[:P], self.sin_tab[:P]
        for L in self.layers:
            h = self._rms(x, L.sa_norm)
            qkv = mx.addmm(L.qkv_b, h, L.qkv_w.T)                        # (B, P, 3*H*D)
            if self.half:
                qkv = qkv.reshape(B, P, 3, H, D).transpose(2, 0, 3, 1, 4)  # (3, B, H, P, D)
                qk = qkv[:2]
                qk = qk * cos + qk[..., self.perm] * sin
                q, k, v = qk[0], qk[1], qkv[2]
            else:
                q, k, v = _rope_split(qkv, cos, sin, H)
            o = self._attend(q, k, v).transpose(0, 2, 1, 3).reshape(B, P, H * D)
            x = x + mx.addmm(L.sa_o_b, o, L.sa_o_w.T)
            h = self._rms(x, L.fin_norm)
            h = mnn.gelu(mx.addmm(L.fc1_b, h, L.fc1_w.T))
            x = x + mx.addmm(L.fc2_b, h, L.fc2_w.T)
        return self._rms(x, self.final_norm).astype(mx.float32)


class MLXDecoder(_Net):
    """MLX re-implementation of the VarWhisper decoder (batch 1, cached decode)."""

    def __init__(self, model, precision: str = "fp32"):
        reason = mlx_supported(model)
        if reason is not None:
            raise RuntimeError(reason)
        _configure_mlx()
        self._setup(precision)
        # Custom Metal kernels for the linear layers of a decode step (fp32 path).
        self.custom = not self.half
        dec = model.transformer.model.decoder
        bcfg = model.transformer.config
        self.n_layers = len(dec.layers)
        self.n_heads = bcfg.decoder_attention_heads
        self.d_model = bcfg.d_model
        self.head_dim = self.d_model // self.n_heads
        self.max_positions = bcfg.max_target_positions
        self.vocab = model.config.vocab_size
        # The attention scale is folded into the query projections. For head_dim 64 it
        # is 1/8, a power of two, so the scores are bit-identical to scaling afterwards.
        scale = self.head_dim ** -0.5
        hd = self.n_heads * self.head_dim

        self.layers, kv_w, kv_b = [], [], []
        for tl in dec.layers:
            L = _Layer()
            L.sa_norm = self._arr(_np(tl.self_attn_layer_norm.weight), mx.float32)
            L.qkv_w, L.qkv_b = self._lin(tl.self_attn.Wqkv, hd, scale)
            L.sa_o_w, L.sa_o_b = self._lin(tl.self_attn.Wo)
            L.ca_norm = self._arr(_np(tl.cross_attn_layer_norm.weight), mx.float32)
            L.ca_q_w, L.ca_q_b = self._lin(tl.cross_attn.Wq, hd, scale)
            L.ca_o_w, L.ca_o_b = self._lin(tl.cross_attn.Wo)
            L.fin_norm = self._arr(_np(tl.final_layer_norm.weight), mx.float32)
            L.fc1_w, L.fc1_b = self._lin(tl.fc1)
            L.fc2_w, L.fc2_b = self._lin(tl.fc2)
            self.layers.append(L)
            kv_w.append(np.ascontiguousarray(_np(tl.cross_attn.Wkv.weight).T))
            kv_b.append(_np(tl.cross_attn.Wkv.bias))
        # Cross-attention K/V projections of every layer, stacked for one batched matmul.
        self.ca_kv_w = self._arr(np.stack(kv_w))            # (n, d, 2*H*D)
        self.ca_kv_b = self._arr(np.stack(kv_b)[:, None])   # (n, 1, 2*H*D)
        self.final_norm = self._arr(_np(dec.layer_norm.weight), mx.float32)
        self.embed = self._arr(_np(model.decoder_embedder.weight))
        pw_np = _np(model.transformer.proj_out.weight)
        self.proj_w = self._arr(pw_np)                                    # (vocab, d)
        v_pad = -(-self.vocab // 16) * 16
        if v_pad > self.vocab:
            pw_pad = np.zeros((v_pad, self.d_model), dtype=np.float32)
            pw_pad[:self.vocab] = pw_np
            self.proj_w_pad = self._arr(pw_pad)
        else:
            self.proj_w_pad = self.proj_w
        self.proj_b = mx.zeros((v_pad,), dtype=mx.float32)
        self.cos_tab, self.sin_tab, self.perm = _rope_tables(
            dec.layers[0].self_attn.rotary_emb, self.max_positions, self.dtype)
        self.rot_tab = None
        if not self.custom:
            # The same rotation as a (D, D) matrix per position, for the MLX-op round:
            # (x @ R)[j] = x[j]*cos[j] + x[perm[j]]*sin[j].
            D = self.head_dim
            cos_np, sin_np, perm_np = (np.array(t.astype(mx.float32)) for t in (self.cos_tab, self.sin_tab, self.perm))
            rot = np.zeros((self.max_positions, D, D), dtype=np.float32)
            cols = np.arange(D)
            rot[:, cols, cols] = cos_np
            rot[:, perm_np.astype(np.int64), cols] += sin_np
            self.rot_tab = self._arr(rot)
        self.arange = mx.arange(self.max_positions, dtype=mx.int32)
        self.vocab_ids = mx.arange(self.vocab, dtype=mx.int32)
        self.layer_ids = [mx.array([i], dtype=mx.int32) for i in range(self.n_layers)]
        self.one_row_mask = mx.zeros((1, 1), dtype=mx.float32)
        mx.eval([getattr(L, n) for L in self.layers for n in _Layer.__slots__ if hasattr(L, n)],
                self.proj_b, self.ca_kv_w, self.ca_kv_b,
                self.final_norm, self.embed, self.proj_w, self.proj_w_pad, self.cos_tab, self.sin_tab, self.arange,
                self.vocab_ids)

        self._step_fn = mx.compile(self._step)
        self._prefill_fn = mx.compile(self._prefill)
        self._samplers: dict = {}
        self._sampler_parts: dict = {}
        self._guided: dict = {}
        self._guessers: dict = {}
        # Self-attention keys (rotated) and values, d-major (2, n, H, D, capacity), in
        # _N_BUFFERS rotating copies (see write_rows); `kv` is the copy the next step reads.
        self.kvs: list = []
        self._recent: list = []   # K/V rows of the last tokens, not yet in every copy
        self._turn = 0
        self.ckv = None           # (2, n, H, D, S): cross-attention keys and values, d-major
        self.capacity = 0
        self.pos = 0

    # ---- linear layers of a step ----------------------------------------
    def _linear(self, x, L, name, res=None):
        """Bias-ed projection `name` of layer L on (k, n_in) rows, plus an optional residual."""
        w, b = getattr(L, name + "_w"), getattr(L, name + "_b")
        if self.custom:
            return _row_linear(x, w, b, res)
        y = mx.addmm(b, x, w.T)
        return y if res is None else res + y

    def _head(self, x):
        h = self._rms(x, self.final_norm)
        if self.custom:
            return _row_linear(h, self.proj_w_pad, self.proj_b, n_out=self.vocab)
        return (h @ self.proj_w.T).astype(mx.float32)

    # ---- prefill ---------------------------------------------------------
    def _prefill(self, ids, last, enc):
        """ids: (P,) int32 prompt (right-padded), last: (1,) index of the final real token,
        enc: (S, d). Returns next-position logits (1, vocab), self K/V (2, n, H, D, P) and
        cross K/V (2, n, H, D, S)."""
        n, H, D = self.n_layers, self.n_heads, self.head_dim
        P, S = ids.shape[0], enc.shape[0]
        ckv = enc @ self.ca_kv_w + self.ca_kv_b                                      # (n, S, 2HD)
        ckv = mx.contiguous(ckv.reshape(n, S, 2, H, D).transpose(2, 0, 3, 1, 4))     # (2, n, H, S, D)
        x = self.embed[ids]                                                          # (P, d)
        cos, sin = self.cos_tab[:P], self.sin_tab[:P]
        causal = mx.triu(mx.full((P, P), mx.array(-float("inf"), dtype=mx.float32)), k=1)
        ks, vs = [], []
        for i, L in enumerate(self.layers):
            h = self._rms(x, L.sa_norm)
            qkv = mx.addmm(L.qkv_b, h, L.qkv_w.T)                        # (P, 3*H*D)
            if self.half:
                qkv = qkv.reshape(P, 3, H, D).transpose(1, 2, 0, 3)       # (3, H, P, D)
                qk = qkv[:2]
                qk = qk * cos + qk[..., self.perm] * sin
                q, k, v = qk[0], qk[1], qkv[2]
            else:
                q, k, v = (t.reshape(H, P, D) for t in _rope_split(qkv[None], cos, sin, H))
            o = self._attend(q, k, v, causal).transpose(1, 0, 2).reshape(P, H * D)
            x = x + mx.addmm(L.sa_o_b, o, L.sa_o_w.T)
            ks.append(k)
            vs.append(v)

            h = self._rms(x, L.ca_norm)
            q = mx.addmm(L.ca_q_b, h, L.ca_q_w.T).reshape(P, H, D).transpose(1, 0, 2)  # (H, P, D)
            o = self._attend(q, ckv[0, i], ckv[1, i]).transpose(1, 0, 2).reshape(P, H * D)
            x = x + mx.addmm(L.ca_o_b, o, L.ca_o_w.T)

            h = self._rms(x, L.fin_norm)
            h = mnn.gelu(mx.addmm(L.fc1_b, h, L.fc1_w.T))
            x = x + mx.addmm(L.fc2_b, h, L.fc2_w.T)
        kv = mx.stack([mx.stack(ks), mx.stack(vs)]).swapaxes(-1, -2)                 # (2, n, H, D, P)
        logits = (self._rms(x[last], self.final_norm) @ self.proj_w.T).astype(mx.float32)
        return logits, kv, mx.contiguous(ckv.swapaxes(-1, -2))                       # (2, n, H, D, S)

    def shadow(self) -> "MLXDecoder":
        """A second cache over the same weights: the negative-prompt stream of classifier-free guidance."""
        s = self.__dict__.get("_shadow")
        if s is None:
            s = copy.copy(self)
            s.kvs, s._recent, s._turn, s.capacity, s.pos, s.ckv = [], [], 0, 0, 0, None
            self._shadow = s
        return s

    def prefill(self, ids: np.ndarray, enc_hidden, capacity: int, ckv=None):
        """Run the prompt, fill the caches, return (1, vocab) logits for the next position.
        ckv: cross-attention K/V already computed for this window (they are then not recomputed)."""
        n, H, D = self.n_layers, self.n_heads, self.head_dim
        P = int(ids.shape[0])
        padded = min(-(-P // _PROMPT_PAD) * _PROMPT_PAD, self.max_positions)
        capacity = max(capacity, _pick_bucket(padded, self.max_positions))
        buf = np.zeros(padded, dtype=np.int32)
        buf[:P] = ids
        enc = enc_hidden.astype(self.dtype).reshape(enc_hidden.shape[-2], self.d_model)
        logits, kv, new_ckv = self._prefill_fn(mx.array(buf), mx.array([P - 1], dtype=mx.int32), enc)
        if ckv is None:
            ckv = new_ckv
        # Rows past the prompt hold pad-token garbage: steps mask slots >= pos and
        # overwrite them as generation proceeds.
        pad = mx.zeros((2, n, H, D, capacity - padded + 1), dtype=self.dtype)
        kvs = [mx.concatenate([kv, pad[..., 1:]], axis=4) for _ in range(_N_BUFFERS)]
        mx.eval(logits, kvs, ckv)
        self.kvs, self.ckv, self.capacity, self.pos = kvs, ckv, capacity, P
        self._recent, self._turn = [], 0
        return logits

    # ---- decode round (traced once per capacity and row count) ----------
    def _round(self, toks, row_pos, pos0, self_mask, kv, ckv):
        """A forward over R rows that extend the cached sequence as a tree.

        toks: (R,) int32; row_pos: (R,) absolute position of each row; pos0: (1,) number
        of valid cache slots; self_mask: (R, R) additive, 0 where the column row is the
        row itself or one of its ancestors, -inf elsewhere (a plain chain is the causal
        triangle; a single token is [[0]]). The rows attend to the cache and to each other
        through a two-part softmax, so the cache is never rewritten inside the step.
        Returns (R, vocab) logits and the rows' K/V (2, n, H, D, R)."""
        n, H, D = self.n_layers, self.n_heads, self.head_dim
        k, T, S = toks.shape[0], kv.shape[4], ckv.shape[4]
        x = self.embed[toks]                                  # (k, d)
        if self.custom:
            cosr, sinr = self.cos_tab[row_pos], self.sin_tab[row_pos]
        else:
            rot = self.rot_tab[row_pos]                       # (k, D, D)
            mask = mx.where(self.arange[:T] < pos0, mx.array(0.0, dtype=mx.float32),
                            mx.array(-float("inf"), dtype=mx.float32))
        ks, vs = [], []
        for i, L in enumerate(self.layers):
            h = self._rms(x, L.sa_norm)
            qkv = self._linear(h, L, "qkv")                   # (k, 3 * H * D)
            if self.custom:
                qT, keyT, vT = _rope_rows(qkv, cosr, sinr, H)
                w = mx.softmax(_self_scores(qT, keyT, kv, self.layer_ids[i], pos0, self_mask), axis=-1)
                o = _attn_values(w, kv, self.layer_ids[i], pos0, vT)
            else:
                # Range slices + reshape are views; integer indexing would copy the blocks.
                skT, svT = kv[0:1, i:i + 1].reshape(H, D, T), kv[1:2, i:i + 1].reshape(H, D, T)
                qkv = qkv.reshape(k, 3, H, D)
                qk = (qkv[:, 0:2].reshape(k, 2 * H, D) @ rot).reshape(k, 2, H, D)   # RoPE per position
                q = qk[:, 0:1].reshape(k, H, D).transpose(1, 0, 2)                  # (H, k, D)
                key = qk[:, 1:2].reshape(k, H, D).transpose(1, 0, 2)
                v = qkv[:, 2:3].reshape(k, H, D).transpose(1, 0, 2)
                s_buf = (q @ skT + mask).astype(mx.float32)   # (H, k, T)
                s_self = (q @ key.swapaxes(-1, -2)).astype(mx.float32) + self_mask
                w = self._softmax(mx.concatenate([s_buf, s_self], axis=-1))
                o = (w[..., :T] @ svT.swapaxes(-1, -2) + w[..., T:] @ v).transpose(1, 0, 2).reshape(k, H * D)
                keyT, vT = key.swapaxes(-1, -2), v.swapaxes(-1, -2)
            x = self._linear(o, L, "sa_o", x)

            h = self._rms(x, L.ca_norm)
            q = self._linear(h, L, "ca_q")                    # (k, H * D)
            if self.custom:
                w = mx.softmax(_cross_scores(q, ckv, self.layer_ids[i]), axis=-1)
                o = _attn_values(w, ckv, self.layer_ids[i])
            else:
                ckT, cvT = ckv[0:1, i:i + 1].reshape(H, D, S), ckv[1:2, i:i + 1].reshape(H, D, S)
                q = q.reshape(k, H, D).transpose(1, 0, 2)
                o = (self._softmax(q @ ckT) @ cvT.swapaxes(-1, -2)).transpose(1, 0, 2).reshape(k, H * D)
            x = self._linear(o, L, "ca_o", x)

            h = self._rms(x, L.fin_norm)
            x = self._linear(mnn.gelu(self._linear(h, L, "fc1")), L, "fc2", x)
            ks.append(keyT)
            vs.append(vT)
        logits = self._head(x)
        return logits, mx.stack(ks + vs).reshape(2, n, H, D, k)

    def _step(self, tok, pos, kv, ckv):
        """One token at position pos: (1, vocab) logits and its K/V rows (2, n, H, D, 1)."""
        return self._round(tok, pos, pos, self.one_row_mask, kv, ckv)

    def guesser(self, context_type, tokenizer) -> "_Speculator":
        """The guess model of one generation pass; its statistics persist across windows."""
        g = self._guessers.get(context_type)
        if g is None:
            g = self._guessers[context_type] = make_speculator(
                _token_kinds(tokenizer), tokenizer.event_start[EventType.TIME_SHIFT],
                tokenizer.event_end[EventType.TIME_SHIFT], extra_ranges=_spec_ranges(tokenizer))
        return g

    @property
    def kv(self):
        """The cache copy the next step reads."""
        return self.kvs[self._turn]

    def grow(self, capacity: int):
        """Enlarge the self-attention buffers (keeps contents)."""
        n, H, D = self.n_layers, self.n_heads, self.head_dim
        pad = mx.zeros((2, n, H, D, capacity - self.capacity), dtype=self.dtype)
        self.kvs = [mx.concatenate([kv, pad], axis=4) for kv in self.kvs]
        self.capacity = capacity

    def ensure_room(self, count: int = 1):
        if self.pos + count > self.capacity:
            self.grow(_pick_bucket(self.pos + count, self.max_positions))

    def write_rows(self, rows, count: int = 1):
        """Record the K/V rows of `count` tokens starting at the current position and advance.

        MLX can write rows into a buffer in place only when nothing else holds that
        buffer - and a step that is still running on the GPU does. With steps
        submitted ahead of the GPU, a single cache would therefore be copied whole
        (tens of MB) on every token. So the cache lives in _N_BUFFERS copies used in
        rotation: the copy the next step reads was last read _N_BUFFERS steps ago,
        long finished, and receives the rows of the tokens emitted since then.
        """
        self._recent.append((count, rows))
        if len(self._recent) > _N_BUFFERS:
            self._recent.pop(0)
        self.pos += count
        self._turn = (self._turn + 1) % _N_BUFFERS
        m = sum(c for c, _ in self._recent)
        blocks = [r for _, r in self._recent]
        block = blocks[0] if len(blocks) == 1 else mx.concatenate(blocks, axis=4)
        self.kvs[self._turn][..., self.pos - m:self.pos] = block

    def step(self, token: int):
        """Host-driven step: feed one token at the current position, return next logits."""
        self.ensure_room()
        logits, rows = self._step_fn(mx.array([token], dtype=mx.int32), mx.array([self.pos], dtype=mx.int32),
                                     self.kv, self.ckv)
        mx.eval(logits, rows)
        self.write_rows(rows)
        return logits

    # ---- sampling inside the graph ---------------------------------------
    def _sampler_fns(self, spec: "SamplerSpec"):
        """(filtered, draw, step_and_draw, round_and_draw) for a sampling configuration, compiled once."""
        if spec in self._samplers:
            return self._samplers[spec]
        ids = self.vocab_ids
        V = self.vocab
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        sos = mx.array(list(spec.sos_ids), dtype=mx.int32)
        bias = None
        if spec.timeshift_bias != 0:
            b = np.zeros(V, dtype=np.float32)
            b[spec.bias_lo:spec.bias_hi] = spec.timeshift_bias
            bias = mx.array(b)

        zero = mx.array(0.0, dtype=mx.float32)

        def process(logits, last_ts, active):
            """The logits processors of server.build_logits_processors, for R rows at once.
            logits: (R, V); last_ts: (R,) int32; active: (R,) bool. -> (R, V) scores."""
            # MonotonicTimeShiftLogitsProcessor: time cannot go backwards.
            s = mx.where((ids >= spec.ts_lo) & (ids < last_ts[:, None]) & active[:, None], neg_inf, logits)
            if bias is not None:
                s = s + bias                                  # TimeshiftBias
            s = s / spec.temperature                          # TemperatureLogitsWarper
            if spec.lookback is not None:                     # LookbackBiasLogitsWarper (time-first)
                lb_start, lb_end, ts_end, eos = spec.lookback
                time_mass = mx.logsumexp(s[:, lb_start:ts_end], axis=-1, keepdims=True)
                allowed = s[:, lb_end:ts_end]
                allowed_mass = mx.logsumexp(allowed, axis=-1, keepdims=True)
                has = mx.isfinite(allowed_mass)
                shift = mx.where(has, time_mass - allowed_mass, zero)
                eos_new = mx.where(has, s[:, eos:eos + 1], mx.logaddexp(s[:, eos:eos + 1], time_mass))
                s = mx.concatenate([s[:, :lb_start], mx.full((s.shape[0], lb_end - lb_start), neg_inf),
                                    allowed + shift, s[:, ts_end:]], axis=1)
                s = mx.where(ids == eos, eos_new, s)
            return s

        def nucleus(s):
            """top-k / top-p as in compiled_decode._sample. -> (order, kept probabilities in that order)."""
            if spec.top_k > 0:
                kth = mx.min(mx.topk(s, min(spec.top_k, V), axis=-1), axis=-1, keepdims=True)
                s = mx.where(s < kth, neg_inf, s)
            order = mx.argsort(-s, axis=-1)
            p = mx.softmax(mx.take_along_axis(s, order, axis=-1), axis=-1)
            if 0 < spec.top_p < 1.0:
                cum = mx.cumsum(p, axis=-1)
                before = mx.concatenate([mx.zeros((s.shape[0], 1), dtype=mx.float32), cum[:, :-1]], axis=1)
                p = mx.where(before <= spec.top_p, p, zero)
            return order, p

        def draw(logits, last_ts, active, u):
            """One token per row, (R,) int32; u: (R,) uniforms (inverse CDF over the nucleus)."""
            s = process(logits, last_ts, active)
            if not spec.do_sample:
                return mx.argmax(s, axis=-1).astype(mx.int32)
            order, p = nucleus(s)
            c = mx.cumsum(p, axis=-1)
            hit = (c > u[:, None] * c[:, -1:]).astype(mx.int32)
            return mx.take_along_axis(order, mx.argmax(hit, axis=-1, keepdims=True), axis=-1).reshape(-1).astype(mx.int32)

        def advance(tok, last_ts, active):
            """Monotonic-mask state after emitting `tok` (all (1,))."""
            is_ts = (tok >= spec.ts_lo) & (tok < spec.ts_hi)
            is_sos = (tok == sos).any()
            return mx.where(is_ts, tok, last_ts), is_ts | (active & mx.logical_not(is_sos))

        def filtered(logits, last_ts, active):
            """Final sampling distribution of one row in vocabulary order (for verification)."""
            order, p = nucleus(process(logits, last_ts, active))
            dense = mx.zeros((V,), dtype=mx.float32)
            dense[order[0]] = p[0] / p[0].sum()
            return dense

        def step_and_draw(tok, pos, last_ts, active, u, kv, ckv):
            logits, rows = self._step(tok, pos, kv, ckv)
            nxt = draw(logits, last_ts, active, u)
            last_ts, active = advance(nxt, last_ts, active)
            return nxt, last_ts, active, rows

        def round_and_draw(toks, row_pos, pos0, self_mask, last_ts, active, u, kv, ckv):
            """One forward over a known token plus a tree of guesses, and one sample after
            every row. A row's sample is meaningful only if the row's whole path was sampled."""
            logits, rows = self._round(toks, row_pos, pos0, self_mask, kv, ckv)
            return draw(logits, last_ts, active, u), rows

        fns = (mx.compile(filtered), mx.compile(draw), mx.compile(step_and_draw), mx.compile(round_and_draw))
        self._samplers[spec] = fns
        self._sampler_parts[spec] = (draw, advance)
        return fns

    def _guided_fns(self, spec: "SamplerSpec"):
        """(step_and_draw, round_and_draw) under classifier-free guidance: the same rows run on the
        conditional cache (kv) and on the negative-prompt cache (kv_n), and the logits are mixed as
        ClassifierFreeGuidanceLogitsProcessor does before the other processors. g: (1,) guidance scale."""
        if spec in self._guided:
            return self._guided[spec]
        self._sampler_fns(spec)
        draw, advance = self._sampler_parts[spec]

        def step_and_draw(tok, pos, pos_n, last_ts, active, u, g, kv, kv_n, ckv):
            lc, rows = self._step(tok, pos, kv, ckv)
            ln, rows_n = self._step(tok, pos_n, kv_n, ckv)
            nxt = draw(ln + (lc - ln) * g, last_ts, active, u)
            last_ts, active = advance(nxt, last_ts, active)
            return nxt, last_ts, active, rows, rows_n

        def round_and_draw(toks, row_pos, row_pos_n, pos0, pos0_n, self_mask, last_ts, active, u, g, kv, kv_n, ckv):
            lc, rows = self._round(toks, row_pos, pos0, self_mask, kv, ckv)
            ln, rows_n = self._round(toks, row_pos_n, pos0_n, self_mask, kv_n, ckv)
            return draw(ln + (lc - ln) * g, last_ts, active, u), rows, rows_n

        fns = self._guided[spec] = (mx.compile(step_and_draw), mx.compile(round_and_draw))
        return fns


class SamplerSpec(tuple):
    """Hashable description of the sampling rules of one generate call."""
    _fields = ("ts_lo", "ts_hi", "sos_ids", "timeshift_bias", "bias_lo", "bias_hi", "temperature", "lookback",
               "top_p", "top_k", "do_sample")

    def __new__(cls, **kw):
        return super().__new__(cls, tuple(kw[f] for f in cls._fields))

    def __getattr__(self, name):
        try:
            return self[self._fields.index(name)]
        except ValueError:
            raise AttributeError(name) from None


def sampler_spec(tokenizer, processors, do_sample, top_p, top_k) -> SamplerSpec | None:
    """Translate the repo's logits processors into a SamplerSpec, or None if one of
    them has no in-graph equivalent (the caller then samples on the host)."""
    ts_lo, ts_hi = tokenizer.event_start[EventType.TIME_SHIFT], tokenizer.event_end[EventType.TIME_SHIFT]
    kw = dict(ts_lo=ts_lo, ts_hi=ts_hi, timeshift_bias=0.0, bias_lo=0, bias_hi=0, temperature=1.0, lookback=None,
              sos_ids=tuple([tokenizer.sos_id] + list(getattr(tokenizer, "context_sos", {}).values())),
              top_p=float(top_p), top_k=int(top_k), do_sample=bool(do_sample))
    seen_mono = False
    for p in processors:
        if isinstance(p, MonotonicTimeShiftLogitsProcessor):
            seen_mono = True
        elif isinstance(p, TimeshiftBias):
            kw.update(timeshift_bias=float(p.timeshift_bias), bias_lo=p.time_range.start, bias_hi=p.time_range.stop)
        elif type(p) is TemperatureLogitsWarper:
            kw["temperature"] = float(p.temperature)
        elif isinstance(p, LookbackBiasLogitsWarper) and not p.types_first and p.lookback_start == ts_lo:
            kw["lookback"] = (int(p.lookback_start), int(p.lookback_end), int(p.time_shift_end), int(p.eos_id))
        else:
            return None
    return SamplerSpec(**kw) if seen_mono else None


_GAP = 1 << 20   # symbol offset: a time token is modelled as its gap from the previous time token
# Echoes (see _Speculator._echo). Sorts of echo, by what was wrong in the prefix of the row that drew it:
# its own token, one token further up with the same tokens since, or anything else as long as its own
# token is the same. The priors are the share that is right before any has been scored.
_ECHO_OWN_WRONG, _ECHO_EXACT, _ECHO_LOOSE = 0, 1, 2
_ECHO_PRIOR = (0.5, 0.8, 0.5)
_ECHO_PRIOR_WEIGHT = 4.0
_TIME_UNITS = 24


def _time_to_beat_pos(beats, tv):
    n = len(beats)
    if n < 2:
        return None
    bi = bisect.bisect_right(beats, tv) - 1
    if bi < 0:
        bl = beats[1] - beats[0]
        return (tv - beats[0]) / bl if bl > 0 else None
    if bi >= n - 1:
        bl = beats[-1] - beats[-2]
        return (n - 1) + (tv - beats[-1]) / bl if bl > 0 else None
    bl = beats[bi + 1] - beats[bi]
    return bi + (tv - beats[bi]) / bl if bl > 0 else None


def _beat_pos_to_time(beats, bpos):
    n = len(beats)
    if n < 2:
        return None
    bi = int(math.floor(bpos + 1e-6))
    frac = bpos - bi
    if frac < 1e-5:
        frac = 0.0
    if bi < 0:
        bl = beats[1] - beats[0]
        return int(math.floor(beats[0] + bpos * bl + 0.35))
    if bi >= n - 1:
        bl = beats[-1] - beats[-2]
        return int(math.floor(beats[-1] + (bpos - (n - 1)) * bl + 0.35))
    bl = beats[bi + 1] - beats[bi]
    return int(math.floor(beats[bi] + frac * bl + 0.35))


def _quantize_snap_frac(bpos, bl):
    bi = int(math.floor(bpos + 1e-6))
    frac = bpos - bi
    tol = 1.05 / (bl if bl > 1.0 else 1.0)
    if frac <= tol:
        return 1, float(bi)
    if 1.0 - frac <= tol:
        return 1, float(bi + 1)
    best = None
    for rank, d in enumerate((2, 4, 3, 6, 8, 12, 16)):
        k = int(math.floor(frac * d + 0.5))
        if 0 < k < d:
            err = abs(frac - k / d)
            if err <= tol:
                score = err * bl + 0.08 * rank
                if best is None or score < best[0]:
                    g = math.gcd(k, d)
                    best = (score, d // g, bi + k / d)
    if best is not None:
        return best[1], best[2]
    return 0, bpos


class _Speculator:
    """Guesses which tokens come next, from statistics of the sequence generated so far.

    Beatmap token streams are highly regular. An object is a short group of tokens of
    fixed kinds (time, snapping, hit sound, ...); most values repeat or follow short
    patterns, and times advance by a few recurring gaps. The model here combines two
    general context tables (next kind given the last few kinds, and next value given
    the last few values of that kind and the latest time gap) with five lightweight
    osu! beatmap features when token ranges are supplied: beat-grid snapping, beat-
    subdivision time deltas, beat-delta-conditioned hitsounds, coarse-to-fine position
    refinement memory, and context-adaptive position recency.

    Guessed continuations are fed through the network in the same step as the known
    token, as a tree. A guess is kept only if the token then sampled at its position -
    from the exact distribution, with the same random number as always - is that very
    token, so the emitted sequence is unchanged; guessing only decides how many tokens
    one step yields.
    """

    KIND_ORDERS = (8, 6, 4, 2, 1)
    VALUE_HISTORY = 3

    def __init__(self, kind_of, ts_lo, ts_hi, floor=None, branch=None, row_sizes=None, extra_ranges=None):
        self.kind_of = kind_of
        self.ts_lo, self.ts_hi = ts_lo, ts_hi
        # Tree shape: backends differ in what an extra row costs, so they set their own.
        self.floor = _GUESS_FLOOR if floor is None else floor
        self.branch = _MAX_BRANCH if branch is None else branch
        self.row_sizes = _ROW_SIZES if row_sizes is None else row_sizes
        self.time_kind = kind_of[ts_lo]
        er = tuple(extra_ranges) if extra_ranges is not None else ()
        get = lambda i: er[i] if i < len(er) else -1
        self.snap_lo, self.snap_hi = get(0), get(1)
        pos_lo, ref_lo, hs_lo = get(2), get(4), get(6)
        self.beat_lo, self.beat_hi = get(8), get(9)
        self.meas_lo, self.meas_hi = get(10), get(11)
        kind_at = lambda lo: kind_of[lo] if 0 <= lo < len(kind_of) else -2
        self.snap_kind = kind_at(self.snap_lo)
        self.pos_kind = kind_at(pos_lo)
        self.ref_kind = kind_at(ref_lo)
        self.hs_kind = kind_at(hs_lo)
        self.has_extra = any(v >= 0 for v in er)
        self.beats: list[int] = []
        self.kinds: dict = {}     # kind context -> [counts, total]
        self.values: dict = {}    # (kind, own recent values[, gap]) -> [counts, total]
        self.bdeltas: dict = {}   # (recent beat-deltas, phase, obj_kind) -> [counts, total]
        self.hs_bd: dict = {}     # (recent hitsounds, beat-delta, phase) -> [counts, total]
        self.pos_to_ref: dict = {}
        self.pos_last_ref: dict = {}
        self.pos_lag_ctx: dict = {}
        self.state = self._empty()
        self.windows = 0
        # Echoes (see _echo): the previous round's tree, and how often an echo of each sort was right.
        self._last = None
        self.echo_hits: dict = {}     # (sort, kind of the echoed token) -> [hits, tries]
        # Memos of the candidate lists per context. A table entry changes only when observe() adds to
        # it, so each memo records the table keys it read and is dropped when one of them changes:
        # the lists stay exactly what a fresh computation would give, across plans and windows.
        self._kind_memo: dict = {}
        self._value_memo: dict = {}
        self._kind_deps: dict = {}       # kinds table key -> kind memo keys that read it
        self._value_deps: dict = {}      # values table key -> value memo keys that read it

    @staticmethod
    def _empty():
        # (kinds, vals, last_time, gap, prev_tok, pos_hist, last_sb, bdelta_hist, last_obj_k)
        return ((), {}, None, None, -1, (), None, (), -1)

    def _kind(self, tok):
        return self.kind_of[tok] if 0 <= tok < len(self.kind_of) else -1

    @staticmethod
    def _add(table, key, sym):
        e = table.get(key)
        if e is None:
            table[key] = [{sym: 1}, 1]
        else:
            e[0][sym] = e[0].get(sym, 0) + 1
            e[1] += 1

    def _snap_bpos(self, tv):
        if len(self.beats) < 2:
            return None
        bp = _time_to_beat_pos(self.beats, tv)
        if bp is None:
            return None
        bi = min(max(bisect.bisect_right(self.beats, tv) - 1, 0), len(self.beats) - 2)
        return _quantize_snap_frac(bp, float(self.beats[bi + 1] - self.beats[bi]))

    def _advance(self, state, tok):
        kinds, vals, last_time, gap, _, pos_hist, last_sb, bdh, last_obj_k = state
        k = self._kind(tok)
        new_sb, new_bdh = last_sb, bdh
        if k == self.time_kind:
            sym = _GAP + tok - last_time if last_time is not None else -1
            last_time, gap = tok, sym
            if self.has_extra and len(self.beats) >= 2:
                res = self._snap_bpos(tok - self.ts_lo)
                if res is not None:
                    sb = res[1]
                    if last_sb is not None:
                        db = int(math.floor((sb - last_sb) * _TIME_UNITS + 0.5))
                        if 0 <= db <= 16 * _TIME_UNITS:
                            new_bdh = (bdh + (db,))[-3:]
                    new_sb = sb
        else:
            sym = tok
        vals = dict(vals)
        vals[k] = (vals.get(k, ()) + (sym,))[-self.VALUE_HISTORY:]
        nk = (kinds + (k,))[-self.KIND_ORDERS[0]:]
        if self.has_extra:
            nph = (pos_hist + (tok,))[-8:] if k == self.pos_kind else pos_hist
            n_obj_k = last_obj_k
            if k not in (self.time_kind, self.snap_kind, self.pos_kind, self.ref_kind, self.hs_kind):
                n_obj_k = k
        else:
            nph, n_obj_k = pos_hist, last_obj_k
        return (nk, vals, last_time, gap, tok, nph, new_sb, new_bdh, n_obj_k), k, sym

    def _value_keys(self, k, vals, gap):
        own = vals.get(k, ())
        keys = []
        for n in range(len(own), -1, -1):
            if k != self.time_kind:
                keys.append((k, own[len(own) - n:], gap))
            keys.append((k, own[len(own) - n:]))
        return keys

    @staticmethod
    def _bd_keys(bdh, last_sb, last_obj_k):
        if last_sb is not None:
            ph = int(math.floor((last_sb - math.floor(last_sb + 1e-6)) * _TIME_UNITS + 0.5)) % _TIME_UNITS
        else:
            ph = -1
        keys = []
        for n in range(len(bdh), -1, -1):
            sub = bdh[len(bdh) - n:]
            if ph >= 0 and last_obj_k >= 0 and n <= 2:
                keys.append((sub, ph, last_obj_k))
            if ph >= 0:
                keys.append((sub, ph, -1))
            keys.append((sub, -1, -1))
        return keys

    @staticmethod
    def _hs_keys(own_hs, bdh, last_sb):
        if last_sb is not None:
            ph = int(math.floor((last_sb - math.floor(last_sb + 1e-6)) * _TIME_UNITS + 0.5)) % _TIME_UNITS
        else:
            ph = -1
        db = bdh[-1] if bdh else -1
        keys = []
        for n in range(len(own_hs), -1, -1):
            sub = own_hs[len(own_hs) - n:]
            if db >= 0 and ph >= 0:
                keys.append((sub, db, ph))
            if db >= 0:
                keys.append((sub, db, -1))
            keys.append((sub, -1, -1))
        return keys

    def start_window(self, prompt):
        """Set the context to the end of `prompt`. Statistics persist across windows;
        the first prompt is also learned from."""
        self.beats = []
        if self.has_extra and (self.beat_lo >= 0 or self.meas_lo >= 0) and len(prompt) >= 2:
            bset = []
            ts_lo, ts_hi = self.ts_lo, self.ts_hi
            b_lo, b_hi, m_lo, m_hi = self.beat_lo, self.beat_hi, self.meas_lo, self.meas_hi
            for i in range(len(prompt) - 1):
                t = prompt[i]
                nxt = prompt[i + 1]
                if ts_lo <= t < ts_hi and ((b_lo >= 0 and b_lo <= nxt < b_hi) or (m_lo >= 0 and m_lo <= nxt < m_hi)):
                    bset.append(t - ts_lo)
            if bset:
                self.beats = sorted(set(bset))
        learn = self.windows == 0
        self.windows += 1
        self.state = self._empty()
        self._last = None
        for tok in prompt:
            self._observe_inner(tok, learn)

    def _observe_inner(self, tok: int, learn_main: bool):
        kinds, vals, _, gap, prev_tok, old_ph, old_sb, old_bdh, old_obj_k = self.state
        new_state, k, sym = self._advance(self.state, tok)
        if learn_main:
            n = len(kinds)
            kind_memo, kind_deps = self._kind_memo, self._kind_deps
            for o in self.KIND_ORDERS:
                if n >= o:
                    key = kinds[n - o:]
                    self._add(self.kinds, key, k)
                    for mk in kind_deps.pop(key, ()):
                        kind_memo.pop(mk, None)
            value_memo, value_deps = self._value_memo, self._value_deps
            for key in self._value_keys(k, vals, gap):
                self._add(self.values, key, sym)
                for mk in value_deps.pop(key, ()):
                    value_memo.pop(mk, None)
            if self.has_extra:
                new_sb = new_state[6]
                if k == self.time_kind and new_sb is not None and old_sb is not None:
                    db = int(math.floor((new_sb - old_sb) * _TIME_UNITS + 0.5))
                    if 0 <= db <= 16 * _TIME_UNITS:
                        for key in self._bd_keys(old_bdh, old_sb, old_obj_k):
                            self._add(self.bdeltas, key, db)
                if k == self.hs_kind and len(self.beats) >= 2:
                    for key in self._hs_keys(vals.get(k, ()), old_bdh, old_sb):
                        self._add(self.hs_bd, key, tok)
                if k == self.pos_kind and old_ph:
                    lag_hit = 0
                    for lag in range(1, len(old_ph) + 1):
                        if old_ph[-lag] == tok:
                            lag_hit = lag
                            break
                    self._add(self.pos_lag_ctx, old_obj_k, lag_hit)
                    self._add(self.pos_lag_ctx, -1, lag_hit)
        if self.has_extra and k == self.ref_kind and self._kind(prev_tok) == self.pos_kind:
            self._add(self.pos_to_ref, prev_tok, tok)
            self.pos_last_ref[prev_tok] = tok
        self.state = new_state

    def observe(self, tok: int):
        self._observe_inner(tok, True)

    @staticmethod
    def _blend(entries, limit):
        """Longest context first; a shorter context only fills in what the longer ones have not seen.
        -> (probabilities, how many of the entries were looked at)"""
        probs, w = {}, 1.0
        for i, e in enumerate(entries):
            if e is None:
                continue
            tot = e[1] + 1
            for sym, c in e[0].items():
                if sym not in probs:
                    probs[sym] = w * c / tot
            w /= tot
            if w < limit:
                return probs, i + 1
        return probs, len(entries)

    def _sym_tok(self, last_time, sym):
        if sym >= _GAP // 2:
            if last_time is None:
                return None
            tok = last_time + sym - _GAP
            return tok if self.ts_lo <= tok < self.ts_hi else None
        return None if sym < 0 else sym

    def _candidates(self, state):
        """Likely next tokens from `state` as [(token, probability)], best first."""
        kinds, vals, last_time, gap, prev_tok, pos_hist, last_sb, bdh, last_obj_k = state
        limit = self.floor * 0.5
        likely_kinds = self._kind_memo.get(kinds)
        if likely_kinds is None:
            n = len(kinds)
            keys = [kinds[n - o:] for o in self.KIND_ORDERS if n >= o]
            kind_p, used = self._blend([self.kinds.get(key) for key in keys], limit)
            likely_kinds = self._kind_memo[kinds] = [kv for kv in _top(kind_p, 2) if kv[1] >= self.floor]
            for key in keys[:used]:          # the shorter contexts were not looked at: they cannot matter
                self._kind_deps.setdefault(key, set()).add(kinds)
        if not self.has_extra and len(likely_kinds) == 1:
            # One kind: its value list is already in order and maps to distinct tokens, so it
            # needs no merging (the result is what the general path below gives).
            k, pk = likely_kinds[0]
            likely_values = self._value_list(k, vals, gap, limit)
            res = []
            for sym, pv in likely_values:
                tok = self._sym_tok(last_time, sym)
                if tok is not None:
                    res.append((tok, pk * pv))
            return res[:self.branch]
        out: dict[int, float] = {}
        for k, pk in likely_kinds:
            if self.has_extra:
                if k == self.snap_kind and len(self.beats) >= 2 and last_time is not None:
                    sb_res = self._snap_bpos(last_time - self.ts_lo)
                    if sb_res is not None and sb_res[0] > 0:
                        sg = self.snap_lo + sb_res[0]
                        if self.snap_lo <= sg < self.snap_hi:
                            val = pk * 0.94
                            cur = out.get(sg, 0.0)
                            out[sg] = val if val > cur else cur
                            for sym, pv in self._value_list(k, vals, gap, limit):
                                tok = self._sym_tok(last_time, sym)
                                if tok is not None and tok != sg:
                                    v2 = pk * pv * 0.25
                                    c2 = out.get(tok, 0.0)
                                    out[tok] = v2 if v2 > c2 else c2
                            continue
                if k == self.time_kind and len(self.beats) >= 2 and last_sb is not None:
                    bd_p, _ = self._blend([self.bdeltas.get(key) for key in self._bd_keys(bdh, last_sb, last_obj_k)], limit)
                    for db, pv in _top(bd_p, self.branch):
                        tv = _beat_pos_to_time(self.beats, last_sb + db / _TIME_UNITS)
                        if tv is not None:
                            tok = self.ts_lo + tv
                            if self.ts_lo <= tok < self.ts_hi and (last_time is None or tok >= last_time):
                                out[tok] = out.get(tok, 0.0) + pk * pv * 0.65
                    for sym, pv in self._value_list(k, vals, gap, limit):
                        tok = self._sym_tok(last_time, sym)
                        if tok is not None:
                            out[tok] = out.get(tok, 0.0) + pk * pv * 0.35
                    continue
                if k == self.hs_kind and len(self.beats) >= 2:
                    hs_p, _ = self._blend([self.hs_bd.get(key) for key in self._hs_keys(vals.get(k, ()), bdh, last_sb)], limit)
                    for sym, pv in _top(hs_p, self.branch):
                        out[sym] = out.get(sym, 0.0) + pk * pv * 0.70
                    for sym, pv in self._value_list(k, vals, gap, limit):
                        out[sym] = out.get(sym, 0.0) + pk * pv * 0.30
                    continue
                if k == self.ref_kind and self._kind(prev_tok) == self.pos_kind:
                    lr = self.pos_last_ref.get(prev_tok)
                    if lr is not None:
                        val = pk * 0.25
                        cur = out.get(lr, 0.0)
                        out[lr] = val if val > cur else cur
                    e_pr = self.pos_to_ref.get(prev_tok)
                    if e_pr is not None:
                        d, tot = e_pr
                        tot1 = tot + 1.0
                        for rtok, cnt in sorted(d.items(), key=_by_value, reverse=True)[:4]:
                            val = pk * 0.22 * cnt / tot1
                            cur = out.get(rtok, 0.0)
                            out[rtok] = val if val > cur else cur
                    own_r = vals.get(self.ref_kind, ())
                    if own_r:
                        rtok = own_r[-1]
                        val = pk * 0.085
                        cur = out.get(rtok, 0.0)
                        out[rtok] = val if val > cur else cur
                if k == self.pos_kind and pos_hist:
                    e_ctx = self.pos_lag_ctx.get(last_obj_k)
                    if e_ctx is None:
                        e_ctx = self.pos_lag_ctx.get(-1)
                    if e_ctx is not None:
                        d, tot = e_ctx
                        tot1 = tot + 1.0
                        np_len = len(pos_hist)
                        for lag, cnt in sorted(d.items(), key=_by_value, reverse=True):
                            if 1 <= lag <= np_len:
                                pw = cnt / tot1
                                ptok = pos_hist[-lag]
                                val = pk * pw
                                cur = out.get(ptok, 0.0)
                                out[ptok] = val if val > cur else cur
            for sym, pv in self._value_list(k, vals, gap, limit):
                tok = self._sym_tok(last_time, sym)
                if tok is not None:
                    out[tok] = out.get(tok, 0.0) + pk * pv
        return _top(out, self.branch)

    def _value_list(self, k, vals, gap, limit):
        memo_key = (k, vals.get(k, ()), gap)
        likely_values = self._value_memo.get(memo_key)
        if likely_values is None:
            keys = self._value_keys(k, vals, gap)
            value_p, used = self._blend([self.values.get(key) for key in keys], limit)
            likely_values = self._value_memo[memo_key] = _top(value_p, self.branch)
            for key in keys[:used]:
                self._value_deps.setdefault(key, set()).add(memo_key)
        return likely_values

    def _echo_rate(self, sort, tok):
        """The share of echoes of this sort and kind that were the token drawn."""
        e = self.echo_hits.get((sort, self._kind(tok)))
        prior = _ECHO_PRIOR[sort]
        if e is None:
            return prior
        return (e[0] + prior * _ECHO_PRIOR_WEIGHT) / (e[1] + _ECHO_PRIOR_WEIGHT)

    def _echo(self, samples, path):
        """What the previous round says about the tokens after the one it ended on.

        A round ends at a row whose sample is none of its guessed children. The rows below those
        children, and the rows of every other dead branch that reach as deep, were computed with a
        wrong token somewhere in their prefix, but each drew with the uniform of its own position
        and with the model's real view of the audio. Such a draw (an "echo") is often the token
        the model emits at that position once the prefix is right.

        samples: the token drawn at every row of the previous round (-1: not drawn).
        path: its confirmed rows.
        -> None, or (toks, parent, depth below the new known token, usable) of the previous
        round's rows and the first wrong child of the row it ended on (or -1).
        Also scores the echoes the previous plan used against what was drawn.
        """
        last = self._last
        if last is None or samples is None or not path:
            return None
        toks, parent, depth, used = last
        n_rows = min(len(toks), len(samples))
        if path[-1] >= n_rows:              # the round ended on a row it padded the plan with
            return None
        for r in path:
            if r < n_rows and used[r] is not None and samples[r] >= 0:
                key = (used[r][0], self._kind(used[r][1]))
                e = self.echo_hits.get(key)
                if e is None:
                    e = self.echo_hits[key] = [0, 0]
                e[0] += used[r][1] == samples[r]
                e[1] += 1
        end = path[-1]
        d = depth[end]
        confirmed = set(path)
        usable = [r not in confirmed and samples[r] >= 0 and depth[r] > d for r in range(n_rows)]
        wrong = next((r for r in range(1, n_rows) if usable[r] and parent[r] == end), -1)
        return toks, parent, [x - d - 1 for x in depth], usable, wrong

    def _echo_below(self, echo, old, tok):
        """The previous round's row for `tok` below its row `old`, or -1."""
        toks, parent, _, usable, _ = echo
        return next((r for r in range(1, len(usable)) if usable[r] and parent[r] == old and toks[r] == tok), -1)

    def _echo_at(self, echo, depth, tok):
        """A dead row of the previous round for `tok` at this depth below the new known token, or -1."""
        toks, _, below, usable, _ = echo
        return next((r for r in range(1, len(usable)) if usable[r] and below[r] == depth and toks[r] == tok), -1)

    def _echoed(self, cl, tok, sort):
        """The candidate list `cl` with the echo `tok` mixed in at the rate echoes of its sort are right."""
        rate = self._echo_rate(sort, tok)
        out = {tok: rate}
        for t, p in cl:
            out[t] = out.get(t, 0.0) + (1.0 - rate) * p
        return _top(out, self.branch)

    def plan(self, max_rows: int, max_depth: int, samples=None, path=None):
        """Tree of guesses under the last observed token, grown best-first by path probability.
        samples, path: the tokens drawn in the previous round of this window and its confirmed
        rows, or None. -> (tokens, parents, depths); row 0 is a placeholder for the known token."""
        toks, parent, depth, prob = [-1], [-1], [0], [1.0]
        echo = self._echo(samples, path)
        self._last = None
        if max_rows <= 1 or max_depth <= 0:
            return toks, parent, depth
        states = [self.state]              # the context after each row's token
        # per row: the old row whose draw is echoed below it and the sort of echo, then what was echoed
        src, used = [(-1, _ECHO_LOOSE)], [None]
        if echo is not None:
            if echo[4] >= 0:
                src[0] = (echo[4], _ECHO_OWN_WRONG)
            else:
                src[0] = (self._echo_at(echo, 0, self.state[4]), _ECHO_LOOSE)

        def candidates(row):
            cl = self._candidates(states[row])
            old, sort = src[row]
            if old >= 0:
                tok = samples[old]
                used[row] = (sort, tok)
                cl = self._echoed(cl, tok, sort)
            return cl

        def add(par, tok, p):
            row = len(toks)
            toks.append(tok)
            parent.append(par)
            depth.append(depth[par] + 1)
            prob.append(p)
            states.append(self._advance(states[par], tok)[0])
            used.append(None)
            at = (-1, _ECHO_LOOSE)
            if echo is not None:
                old, sort = src[par]
                r = self._echo_below(echo, old, tok) if old >= 0 else -1
                if r >= 0:
                    at = (r, _ECHO_LOOSE if sort == _ECHO_LOOSE else _ECHO_EXACT)
                else:
                    at = (self._echo_at(echo, depth[row], tok), _ECHO_LOOSE)
            src.append(at)
            return row

        heap, tie = [], 0
        cl = candidates(0)
        if cl:
            heap.append((-cl[0][1], 0, 0, cl, 0))
        target = max_rows
        while heap and len(toks) < target:
            neg_p, _, par, cl, ci = heapq.heappop(heap)
            p = -neg_p
            if p < self.floor and target == max_rows:
                # Likely guesses are exhausted: fill up to the next traced size and stop.
                target = next((sz for sz in self.row_sizes if sz >= len(toks)), max_rows)
                target = min(target, max_rows)
                if len(toks) >= target:
                    break
            if ci + 1 < len(cl):                 # the next alternative at this position
                tie += 1
                heapq.heappush(heap, (-prob[par] * cl[ci + 1][1], tie, par, cl, ci + 1))
            if depth[par] >= max_depth:
                continue
            row = add(par, cl[ci][0], p)
            if depth[row] < max_depth:
                nxt = candidates(row)
                if nxt:
                    tie += 1
                    heapq.heappush(heap, (-p * nxt[0][1], tie, row, nxt, 0))
        self._last = (toks[:], parent[:], depth[:], used)
        return toks, parent, depth


def make_speculator(kind_of, ts_lo, ts_hi, floor=None, branch=None, row_sizes=None, extra_ranges=None):
    """The guess planner: the native one (native_plan, same plans, several times faster) when its
    library is there, else the Python one above."""
    floor = _GUESS_FLOOR if floor is None else floor
    branch = _MAX_BRANCH if branch is None else branch
    row_sizes = _ROW_SIZES if row_sizes is None else row_sizes
    from . import native_plan
    if native_plan.library() is not None:
        return native_plan.NativeSpeculator(kind_of, ts_lo, ts_hi, floor, branch, row_sizes, extra_ranges=extra_ranges)
    return _Speculator(kind_of, ts_lo, ts_hi, floor=floor, branch=branch, row_sizes=row_sizes, extra_ranges=extra_ranges)


def _top(d, k):
    """The k largest values of a dict as [(key, value)], best first (ties in insertion order)."""
    if len(d) <= 1:
        return list(d.items())
    return sorted(d.items(), key=_by_value, reverse=True)[:k]


_by_value = operator.itemgetter(1)


# Set to a list to record (token, was_guessed) for every token a speculative round emits.
_trace = None
_tree_masks: dict = {}


def _tree_mask(parent):
    """(R, R) additive attention mask of a guess tree: a row sees itself and its ancestors."""
    key = tuple(parent)
    m = _tree_masks.get(key)
    if m is None:
        a = np.full((len(parent), len(parent)), -np.inf, dtype=np.float32)
        for r in range(len(parent)):
            j = r
            while j != -1:
                a[r, j] = 0.0
                j = parent[j]
        m = _tree_masks[key] = mx.array(a)
    return m


def _token_kinds(tokenizer):
    """Token id -> event-type index (covers the input vocabulary), cached on the tokenizer."""
    kinds = tokenizer.__dict__.get("_mlx_token_kinds")
    if kinds is None:
        size = max(max(tokenizer.event_end.values()), getattr(tokenizer, "vocab_size_in", 0),
                   getattr(tokenizer, "vocab_size_out", 0)) + 1
        arr = np.full(size, -1, dtype=np.int64)
        for i, (event_type, start) in enumerate(tokenizer.event_start.items()):
            arr[start:tokenizer.event_end[event_type]] = i
        kinds = arr.tolist()
        tokenizer.__dict__["_mlx_token_kinds"] = kinds
    return kinds


def _spec_ranges(tokenizer):
    """Token ranges [lo, hi) for the event types the speculator's domain features use, cached."""
    ranges = tokenizer.__dict__.get("_mlx_spec_ranges")
    if ranges is None:
        es, ee = tokenizer.event_start, tokenizer.event_end
        out = []
        for et in (EventType.SNAPPING, EventType.POS, EventType.POS_REFINE,
                   EventType.HITSOUND, EventType.BEAT, EventType.MEASURE):
            if et in es:
                out.extend((int(es[et]), int(ee[et])))
            else:
                out.extend((-1, -1))
        ranges = tuple(out)
        tokenizer.__dict__["_mlx_spec_ranges"] = ranges
    return ranges


class _MonotonicState:
    """Running state of MonotonicTimeShiftLogitsProcessor for one row (host side)."""

    def __init__(self, tokenizer):
        self.ts_start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.ts_end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.sos = set([tokenizer.sos_id] + list(getattr(tokenizer, "context_sos", {}).values()))
        self.last = 0
        self.active = False

    def init_from_prompt(self, ids):
        self.last, self.active = 0, False
        last_ts_idx, last_sos_idx = -1, -1
        for i, t in enumerate(ids):
            if self.ts_start <= t < self.ts_end:
                last_ts_idx, self.last = i, t
            elif t in self.sos:
                last_sos_idx = i
        self.active = last_ts_idx != -1 and last_ts_idx > last_sos_idx
        return self

    def apply(self, scores):
        if self.active and self.last > self.ts_start:
            scores[:, self.ts_start:self.last] = -float("inf")
        return scores

    def update(self, t):
        if self.ts_start <= t < self.ts_end:
            self.last, self.active = t, True
        elif t in self.sos:
            self.active = False

    def after(self, state, t):
        """(last, active) after emitting token t from `state`, without touching self."""
        if self.ts_start <= t < self.ts_end:
            return (t, True)
        if t in self.sos:
            return (state[0], False)
        return state


def _host_sample(logits, do_sample, top_p, top_k):
    """Same nucleus sampling as compiled_decode._sample (temperature already applied)."""
    if not do_sample:
        return int(logits.argmax(dim=-1))
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        vals, _ = torch.topk(logits, top_k)
        logits = torch.where(logits < vals[..., -1, None], torch.full_like(logits, -float("inf")), logits)
    if 0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
        logits = torch.full_like(logits, -float("inf"))
        logits.scatter_(-1, sorted_idx, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return int(torch.multinomial(probs.view(-1, probs.size(-1)), num_samples=1))


def keep_torch_weights_on_cpu(model, device):
    """Call right after loading `model` on the CPU when the MLX backend will serve it.

    The MLX backend holds its own copy of the weights, so uploading the PyTorch copy to
    `device` (about half a second per model) is wasted unless a request falls back to the
    stock loop. The spectrogram, which the encoder precompute does use, moves now; the
    rest moves on the first fallback (ensure_torch_device). Models this backend cannot
    serve are moved immediately."""
    if mlx_supported(model) is not None or not mlx_encoder_supported(model):
        model.to(device)
        return model
    model.__dict__["_mlx_torch_device"] = device
    model.spectrogram.to(device)
    return model


def ensure_torch_device(model):
    """Move a model parked by keep_torch_weights_on_cpu to its real device (idempotent)."""
    target = model.__dict__.pop("_mlx_torch_device", None)
    if target is not None:
        model.to(target)


def start_pass_mlx(model):
    """Call at the start of a generation pass: forget what the guessers learned from earlier
    passes. Guesses never change what the model is asked, but the shape of a step nudges the last
    bits of its sums, and where two candidates are equally likely to within rounding that decides
    the draw. Starting every pass the same way makes a seed give the same map late in a long-lived
    process as in a fresh one."""
    for dec in (model.__dict__.get("_mlx_decoders") or {}).values():
        dec._guessers.clear()


def get_mlx_decoder(model, precision: str = "fp32") -> "MLXDecoder":
    cache = model.__dict__.setdefault("_mlx_decoders", {})
    if precision not in cache:
        cache[precision] = MLXDecoder(model, precision)
    return cache[precision]


def get_mlx_encoder(model, precision: str = "fp32") -> "MLXEncoder":
    cache = model.__dict__.setdefault("_mlx_encoders", {})
    if precision not in cache:
        cache[precision] = MLXEncoder(model, precision)
    return cache[precision]


def mlx_encoder_supported(model) -> bool:
    return (mlx_supported(model) is None and not model.input_raw_wave and model.input_features
            and not model.project_encoder_input and not model.do_style_embed and not model.do_difficulty_embed
            and not model.do_mapper_embed and not model.do_song_position_embed)


@torch.no_grad()
def precompute_encoder_outputs_mlx(model, frames: torch.Tensor, precision: str = "fp32",
                                   batch_size: int = 8) -> torch.Tensor:
    """MLX version of server.precompute_encoder_outputs for models whose encoder takes
    only the mel spectrogram (no conditioning embeddings). Returns (N, L_enc, D) on CPU.

    The encoder saturates the GPU at any batch size; 8 windows is as fast as 32 and
    keeps the attention temporaries (and with them peak memory) small."""
    batch_size = min(batch_size, 8)
    # One-entry cache: generating several difficulties of a song in one process re-encodes
    # nothing. The key is a cheap fingerprint of the audio windows.
    step = max(1, frames.shape[-1] // 4096)
    key = (tuple(frames.shape), precision, float(frames[..., ::step].double().sum()))
    cached = model.__dict__.get("_mlx_encoder_cache")
    if cached is not None and cached[0] == key:
        return cached[1]
    enc = get_mlx_encoder(model, precision)
    spec_device = next(model.spectrogram.buffers()).device
    chunks = []
    for start in range(0, frames.shape[0], batch_size):
        mel = model.spectrogram(frames[start:start + batch_size].to(spec_device))  # (b, L_mel, M) fp32
        chunks.append(enc(mx.array(mel.to("cpu", torch.float32).numpy())))
        mx.async_eval(chunks[-1])
    out = torch.from_numpy(np.concatenate([np.array(c) for c in chunks], axis=0))
    model.__dict__["_mlx_encoder_cache"] = (key, out)
    return out


def mlx_can_generate(model, model_kwargs, generate_kwargs) -> str | None:
    """None if this request can use the MLX loop, else why not."""
    reason = mlx_supported(model)
    if reason is not None:
        return reason
    enc = model_kwargs.get("encoder_outputs")
    if not isinstance(enc, torch.Tensor) or enc.shape[0] != 1:
        return "needs precomputed encoder outputs for a single window"
    if generate_kwargs.get("num_beams", 1) != 1:
        return "beam search"
    ids = model_kwargs.get("decoder_input_ids")
    if ids is None or ids.shape[0] != 1:
        return "batched prompts"
    mask = model_kwargs.get("decoder_attention_mask")
    neg = model_kwargs.get("negative_prompt")
    if (generate_kwargs.get("cfg_scale", 1.0) > 1) != (neg is not None):
        return "guidance scale and negative prompt do not go together"
    if neg is None:
        if mask is not None and not bool(mask.all()):
            return "padded prompt"
        return None
    # Guidance: the two prompts are left-padded to a common length.
    if tuple(neg.shape) != tuple(ids.shape):
        return "negative prompt of a different shape"
    for m in (mask, model_kwargs.get("negative_prompt_attention_mask")):
        if m is not None and _left_pad(m[0]) is None:
            return "prompt padded elsewhere than on the left"
    return None


def _left_pad(mask_row) -> int | None:
    """Number of leading masked-out positions, or None if the mask is not [False.., True..] with a True."""
    m = mask_row.to("cpu").bool().tolist()
    n = m.index(True) if True in m else len(m)
    return n if n < len(m) and all(m[n:]) else None


@torch.no_grad()
def model_generate_mlx(model, tokenizer, model_kwargs, generate_kwargs):
    """Drop-in replacement for server.model_generate on Apple silicon."""
    generate_kwargs = dict(generate_kwargs)
    precision = generate_kwargs.pop("mlx_precision", "fp32")
    host_sampling = generate_kwargs.pop("mlx_host_sampling", False)
    speculate = generate_kwargs.pop("mlx_speculate", True)
    reason = mlx_can_generate(model, model_kwargs, generate_kwargs)
    if reason is not None:
        ensure_torch_device(model)
        return model_generate(model, tokenizer, model_kwargs, generate_kwargs)

    generate_kwargs.pop("precision", None)
    cfg_scale = float(generate_kwargs.pop("cfg_scale", 1.0))
    timeshift_bias = generate_kwargs.pop("timeshift_bias", 0)
    types_first = generate_kwargs.pop("types_first", False)
    temperature = generate_kwargs.pop("temperature", 1.0)
    timing_temperature = generate_kwargs.pop("timing_temperature", temperature)
    mania_column_temperature = generate_kwargs.pop("mania_column_temperature", temperature)
    taiko_hit_temperature = generate_kwargs.pop("taiko_hit_temperature", temperature)
    lookback_time = generate_kwargs.pop("lookback_time", 0.0)
    lookahead_time = generate_kwargs.pop("lookahead_time", 0.0)
    context_type = generate_kwargs.pop("context_type", None)
    do_sample = generate_kwargs.pop("do_sample", True)
    top_p = generate_kwargs.pop("top_p", 0.95)
    top_k = generate_kwargs.pop("top_k", 0)
    max_length = generate_kwargs.pop("max_length", 2560)
    if context_type is not None:
        context_type = ContextType(context_type)

    decoder = get_mlx_decoder(model, precision)
    decoder_input_ids = model_kwargs["decoder_input_ids"].to("cpu", torch.long)
    prompt = decoder_input_ids[0].numpy()
    prompt_len = int(prompt.shape[0])     # padded length: what the stock loop counts against max_length
    # Classifier-free guidance: a second stream over the negative prompt. The left padding of
    # either prompt is dropped; with rotary positions only distances matter, so each stream
    # simply counts from its own first real token.
    neg, neg_prompt = None, model_kwargs.get("negative_prompt")
    if neg_prompt is not None:
        neg = decoder.shadow()
        neg_prompt = neg_prompt.to("cpu", torch.long)[0].numpy()
        mask, neg_mask = model_kwargs.get("decoder_attention_mask"), model_kwargs.get("negative_prompt_attention_mask")
        if mask is not None:
            prompt = prompt[_left_pad(mask[0]):]
        if neg_mask is not None:
            neg_prompt = neg_prompt[_left_pad(neg_mask[0]):]
        scale = mx.array([cfg_scale], dtype=mx.float32)
    pad_token_id = getattr(tokenizer, "pad_id", None)
    hard_cap = min(max_length, decoder.max_positions)

    eos_ids = set(get_eos_token_id(tokenizer, lookback_time=lookback_time,
                                   lookahead_time=lookahead_time, context_type=context_type))
    processors = build_logits_processors(
        tokenizer, 1.0, timeshift_bias, types_first, temperature, timing_temperature,
        mania_column_temperature, taiko_hit_temperature, lookback_time, "cpu",
    )
    spec = None if host_sampling else sampler_spec(tokenizer, processors, do_sample, top_p, top_k)
    mono = _MonotonicState(tokenizer).init_from_prompt(prompt.tolist())

    start_time = time.perf_counter()
    enc = mx.array(model_kwargs["encoder_outputs"].to("cpu", torch.float32).numpy())
    capacity = _pick_bucket(len(prompt) + _GEN_HEADROOM, decoder.max_positions)
    logits = decoder.prefill(prompt, enc, capacity)
    if neg is not None:
        neg_logits = neg.prefill(neg_prompt, enc, _pick_bucket(len(neg_prompt) + _GEN_HEADROOM, decoder.max_positions),
                                 ckv=decoder.ckv)
        logits = neg_logits + (logits - neg_logits) * scale
        mx.eval(logits)
    tokens = []
    i32 = mx.int32

    def pos_of(stream, offsets=(0,)):
        return mx.array([stream.pos + d for d in offsets], dtype=i32)

    def run_step(step_fn, tok, last_ts, active, u):
        """One token through every stream. -> (next token, last_ts, active, K/V rows per stream)"""
        decoder.ensure_room()
        if neg is None:
            out = step_fn(tok, pos_of(decoder), last_ts, active, u, decoder.kv, decoder.ckv)
            return out[0], out[1], out[2], out[3:]
        neg.ensure_room()
        out = step_fn(tok, pos_of(decoder), pos_of(neg), last_ts, active, u, scale, decoder.kv, neg.kv, decoder.ckv)
        return out[0], out[1], out[2], out[3:]

    def write(rows, count=1, path=None):
        for stream, r in zip((decoder, neg), rows):
            stream.write_rows(r if path is None else mx.take(r, path, axis=4), count)

    if spec is not None and speculate and prompt_len < hard_cap:
        # Speculative rounds: the known token plus a tree of guessed continuations in one step.
        _, draw, step_and_draw, round_and_draw = decoder._sampler_fns(spec)
        if neg is not None:
            step_and_draw, round_and_draw = decoder._guided_fns(spec)
        rand = torch.rand(hard_cap - prompt_len).clamp_(max=1.0 - 1e-7).tolist()
        guesser = decoder.guesser(context_type, tokenizer)
        guesser.start_window(prompt.tolist())
        cur = draw(logits, mx.array([mono.last], dtype=i32), mx.array([mono.active]),
                   mx.array([rand[0]], dtype=mx.float32)).item()
        done = False
        samples = path = None             # the previous round, for the planner
        while not done:
            tokens.append(cur)
            mono.update(cur)
            guesser.observe(cur)
            budget = hard_cap - prompt_len - len(tokens)      # tokens that may still be emitted
            if cur in eos_ids or budget <= 0:
                break
            toks, parent, depth = guesser.plan(_MAX_ROWS, budget - 1, samples, path)
            toks[0] = cur
            if len(toks) > 1:
                # Round the row count up to a traced size with inert rows (a pad-token child of the
                # known token: if the model really samples it, its row is as valid as any guess).
                size = next((sz for sz in _ROW_SIZES if sz >= len(toks)), len(toks))
                for _ in range(size - len(toks)):
                    toks.append(pad_token_id or 0)
                    parent.append(0)
                    depth.append(1)
            n_rows, base = len(toks), len(tokens)
            if n_rows == 1:
                nxt, _, _, rows = run_step(step_and_draw, mx.array([cur], dtype=i32), mx.array([mono.last], dtype=i32),
                                           mx.array([mono.active]), mx.array([rand[base]], dtype=mx.float32))
                mx.eval(nxt, rows)
                write(rows)
                cur = nxt.item()
                samples = path = None
                if _trace is not None:
                    _trace.append((cur, False, 1))
                continue
            states = [(mono.last, mono.active)]
            for r in range(1, n_rows):
                states.append(mono.after(states[parent[r]], toks[r]))
            decoder.ensure_room(max(depth) + 1)
            sample_args = (_tree_mask(parent), mx.array([st[0] for st in states], dtype=i32),
                           mx.array([st[1] for st in states]), mx.array([rand[base + d] for d in depth], dtype=mx.float32))
            if neg is None:
                samples, *rows = round_and_draw(mx.array(toks, dtype=i32), pos_of(decoder, depth), pos_of(decoder),
                                                *sample_args, decoder.kv, decoder.ckv)
            else:
                neg.ensure_room(max(depth) + 1)
                samples, *rows = round_and_draw(
                    mx.array(toks, dtype=i32), pos_of(decoder, depth), pos_of(neg, depth), pos_of(decoder), pos_of(neg),
                    *sample_args, scale, decoder.kv, neg.kv, decoder.ckv)
            mx.eval(samples, rows)
            samples = samples.tolist()
            # Walk the tree: the sample after a row stands; if it is one of the row's
            # guessed children, that child's row was computed for the right token.
            children = {(parent[r], toks[r]): r for r in range(1, n_rows)}
            node, path = 0, [0]
            while True:
                child = children.get((node, samples[node]))
                if _trace is not None:
                    _trace.append((samples[node], child is not None, n_rows))
                if child is None:
                    break
                tok = toks[child]
                tokens.append(tok)
                mono.update(tok)
                guesser.observe(tok)
                if tok in eos_ids or hard_cap - prompt_len - len(tokens) <= 0:
                    done = True
                    break
                node = child
                path.append(child)
            if done:
                break
            partial = len(path) < n_rows or path[-1] != len(path) - 1
            write(rows, len(path), mx.array(path, dtype=i32) if partial else None)
            cur = samples[node]
    elif spec is not None and prompt_len < hard_cap:
        # Sampling lives in the graph, so each step is submitted before the previous
        # token is read back. The step submitted after an EOS token is simply dropped.
        _, draw, step_and_draw = decoder._sampler_fns(spec)[:3]
        if neg is not None:
            step_and_draw = decoder._guided_fns(spec)[0]
        rand = torch.rand(hard_cap - prompt_len).clamp_(max=1.0 - 1e-7).tolist()
        last_ts = mx.array([mono.last], dtype=mx.int32)
        active = mx.array([mono.active])
        cur = draw(logits, last_ts, active, mx.array([rand[0]], dtype=mx.float32))
        st = mono.after((mono.last, mono.active), cur.item())
        last_ts, active = mx.array([st[0]], dtype=mx.int32), mx.array([st[1]])
        while True:
            more = prompt_len + len(tokens) + 1 < hard_cap
            if more:
                nxt, last2, active2, rows = run_step(step_and_draw, cur, last_ts, active,
                                                     mx.array([rand[len(tokens) + 1]], dtype=mx.float32))
                mx.async_eval(nxt, last2, active2, rows)
            token = cur.item()
            tokens.append(token)
            if token in eos_ids or not more:
                break
            write(rows)
            cur, last_ts, active = nxt, last2, active2
    else:
        # Host-side sampling with the repo's own processor objects.
        rest = LogitsProcessorList([p for p in processors if not isinstance(p, MonotonicTimeShiftLogitsProcessor)])
        use_mono = len(rest) != len(processors)
        id_buffer = torch.empty((1, hard_cap), dtype=torch.long)
        id_buffer[0, :prompt_len] = decoder_input_ids[0]
        cur_len = prompt_len
        while cur_len < hard_cap:
            scores = torch.from_numpy(np.array(logits, copy=True)).view(1, -1)
            if use_mono:
                scores = mono.apply(scores)
            scores = rest(id_buffer[:, :cur_len], scores)
            token = _host_sample(scores, do_sample, top_p, top_k)
            id_buffer[0, cur_len] = token
            tokens.append(token)
            if use_mono:
                mono.update(token)
            cur_len += 1
            if token in eos_ids or cur_len >= hard_cap:
                break
            logits = decoder.step(token)
            if neg is not None:
                neg_logits = neg.step(token)
                logits = neg_logits + (logits - neg_logits) * scale
    elapsed = time.perf_counter() - start_time

    result = torch.cat([decoder_input_ids, torch.tensor([tokens], dtype=torch.long)], dim=1)
    stats = _build_generation_stats(result, {"decoder_input_ids": decoder_input_ids}, pad_token_id, elapsed)
    return result, stats

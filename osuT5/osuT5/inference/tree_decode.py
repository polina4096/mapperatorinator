"""Speculative tree decoding in PyTorch, built for CUDA.

The stock CUDA fast path (compiled_decode.py) replays one captured forward per
token and samples on the host. At batch 1 this small decoder is bound by the
number of kernel launches per token, not by arithmetic, so the GPU sits mostly
idle. This module spends that idle width:

  * A *round* runs the last known token plus a tree of guessed continuations
    (see mlx_decode._Speculator) through the decoder as extra rows of the same
    launches. Every row is sampled from the exact distribution with the uniform
    reserved for its position; a guess is kept only if the token sampled before
    it is that very guess. The emitted sequence is therefore the one the plain
    loop would emit with the same random numbers - guessing only decides how
    many tokens a round yields.
  * The whole round - committing the rows the previous round confirmed, the
    twelve layers, the logits processors and the nucleus draw - is one captured
    CUDA graph, so a round costs one replay and one small read-back.
  * Classifier-free guidance is a second stream in the same launches.

The decoder is re-implemented from the model's weights (RMSNorm scales and the
attention scale are folded into the following projections), which removes the
framework overhead of the HF forward from both the prompt pass and the rounds.

Layout of the self-attention cache: (streams, layers, heads, slots, head_dim),
one slot per sequence position plus a scratch slot. A round writes its rows to
the slots after the committed ones and masks what a row may see (committed
slots, itself and its ancestors in the tree); the next round first moves the
confirmed rows into place.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from .server import get_eos_token_id, _build_generation_stats, build_logits_processors, model_generate
from ..event import ContextType
from .mlx_decode import _Speculator, _token_kinds, _spec_ranges, _MonotonicState, sampler_spec, _left_pad, mlx_supported, make_speculator
from . import native_plan

# Row counts a round is captured for, and how the guess tree is grown. A round costs a fixed
# amount (reading the weights once) plus something per row. On the tensor-core rounds the rows up
# to 16 are practically free, so every round carries a full tree of 16 rows; the other rounds pay
# per row, and 12 rows and a 5% floor measured best there. (TREE_ROW_SIZES etc. override both.)
_env = os.environ.get
_TREE_TC = (tuple(int(v) for v in _env("TREE_ROW_SIZES", "16").split(",")), int(_env("TREE_MAX_ROWS", 16)),
            float(_env("TREE_FLOOR", 0.03)), int(_env("TREE_BRANCH", 4)))
_TREE_PLAIN = (tuple(int(v) for v in _env("TREE_ROW_SIZES", "1,4,8,12").split(",")), int(_env("TREE_MAX_ROWS", 12)),
               float(_env("TREE_FLOOR", 0.05)), int(_env("TREE_BRANCH", 3)))
# The same with half-precision storage (TreeDecoder.mixed): there a round of up to 8 rows is bound
# by reading the weights and anything wider by arithmetic, and 8 rows measured best on a GTX 1660 Ti.
_TREE_MIXED = (tuple(int(v) for v in _env("TREE_ROW_SIZES", "1,4,8").split(",")), int(_env("TREE_MAX_ROWS", 8)),
               float(_env("TREE_FLOOR", 0.05)), int(_env("TREE_BRANCH", 3)))
# TREE_WIDE=1 (unguided tensor-core rounds on Ampere and newer): a round takes 32 rows when the tree
# has that many likely guesses and 16 otherwise. Taiko and mania confirm about a sixth more tokens
# per round that way, but a 32-row round costs about a tenth more and the host step grows too:
# measured on a 3060 Ti and a 4080 Super the net gain was about 2% for taiko and nothing for
# standard, so it is off by default.
_TREE_TC_WIDE = ((16, 32), 32, float(_env("TREE_FLOOR", 0.05)), int(_env("TREE_BRANCH", 4)))
_MAX_ROWS = max(32, int(_env("TREE_MAX_ROWS", 16)))    # buffers are sized for this many rows
# Longest chain of guesses a round may confirm (the known token included): the width
# of the commit at the start of the next round.
_MAX_CHAIN = 16
# PyTorch-op rounds attend over a prefix of the cache, one graph per prefix length used.
# (The kernel rounds read the length from the device and need no buckets.)
_SLOT_BUCKETS = tuple(int(b) for b in os.environ.get("TREE_BUCKETS", "512,1024,1536,2048,2560").split(","))
# Vocabularies above 4096 entries (where a full sort gets slow on the GPU) take the nucleus from
# the top-k logits; rows whose nucleus does not fit are redrawn exactly on the host.
_TOPK = int(os.environ.get("TREE_TOPK", 4096))
# Hand-written kernels for the rounds (see _KERNELS); "0" keeps the PyTorch-op rounds.
_USE_KERNELS = os.environ.get("TREE_KERNELS", "1") != "0"
# The prompt pass is captured per prompt length rounded up to a multiple of this.
_PROMPT_STEP = int(os.environ.get("TREE_PROMPT_STEP", 128))
# Tensor-core rounds (see _TC_KERNELS) for fp16 storage on GPUs that have them; "0" disables.
_USE_TC = os.environ.get("TREE_TC", "1") != "0"
# Their blocking: (output groups of 8 per block, warps splitting the inputs) per projection, the
# warps and blocks sharing a head's slots in the attention kernels, and how many chunks of weights
# a warp requests before it starts multiplying.
_TC_SHAPE = dict(OB_QKV=2, KS_QKV=4, OB_OUT=1, KS_OUT=4, OB_FC1=2, KS_FC1=4, OB_FC2=1, KS_FC2=8, OB_HEAD=1, KS_HEAD=4,
                 ANW=4, ASPLIT=4, GEMM_AHEAD=12)
# GPUs with well over a hundred SMs (RTX 4090 / 5090 class). There a round is no longer bound by
# the memory bandwidth as a whole but by what one SM can request per unit of time and by the
# latency of each request, so the same work goes to more and smaller blocks and warps: measured
# on an RTX 5090, 0.51 -> 0.42 ms for a round of 16 rows.
_TC_SHAPE_MANY_SMS = dict(KS_QKV=8, KS_OUT=12, OB_FC1=1, KS_FC2=12, ASPLIT=14)
_TC_SHAPE_ENV = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in filter(None, os.environ.get("TREE_TC_SHAPE", "").split(","))}


def _tc_shape(dev) -> dict:
    sh = dict(_TC_SHAPE)
    try:
        if torch.cuda.get_device_properties(dev).multi_processor_count >= 120:
            sh.update(_TC_SHAPE_MANY_SMS)
    except Exception:
        pass
    sh.update(_TC_SHAPE_ENV)
    return sh

stats = {"rounds": 0, "rows": 0, "tokens": 0, "redraws": 0, "captures": 0, "capture_s": 0.0, "prefill_s": 0.0,
         "round_s": 0.0, "plan_s": 0.0, "native": 0}


def tree_supported(model) -> str | None:
    """None if `model` can run on this backend, else the reason it cannot."""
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


_tensor_cores: dict = {}


def _fp16_is_faster(dev) -> bool:
    """A matrix product in half precision against the same in fp32: several times faster on
    tensor cores, several times slower without them."""
    a = torch.randn(1536, 1536, device=dev)
    b = a.half()

    def best(x):
        t = float("inf")
        for _ in range(4):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            x @ x
            torch.cuda.synchronize(dev)
            t = min(t, time.perf_counter() - t0)
        return t
    return best(b) < 0.7 * best(a)


def _has_tensor_cores(dev) -> bool:
    """Volta, Turing RTX and newer. Turing also came without tensor cores (GTX 16 series, MX 450,
    Quadro T series): those cards execute the tensor-core instructions, and half precision
    arithmetic in general, slower than plain fp32. RTX and GTX cards are told by their names,
    anything else by a measurement."""
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) < (7, 0):
        return False
    if _env("TREE_TC_GTX", "0") == "1":          # (for measurements)
        return True
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    if index not in _tensor_cores:
        name = torch.cuda.get_device_name(dev)
        _tensor_cores[index] = True if "RTX" in name else False if "GTX" in name else _fp16_is_faster(dev)
    return _tensor_cores[index]


def _tc_capable(dev) -> bool:
    """Can the tensor-core rounds (_TC_KERNELS, sm_75 instructions) run here?"""
    return (_USE_KERNELS and _USE_TC and _has_tensor_cores(dev)
            and torch.cuda.get_device_capability(dev) >= (7, 5))


def _target_device(model) -> torch.device:
    """Where the model runs: its parameters' device, or - when keep_torch_weights_on_cpu_tree parked
    the PyTorch weights on the CPU - the device it was meant for."""
    parked = model.__dict__.get("_mlx_torch_device")
    return torch.device(parked) if parked is not None else next(model.parameters()).device


def keep_torch_weights_on_cpu_tree(model, device):
    """Call right after loading `model` on the CPU when the tree decoder will serve it: the tree
    decoder and encoder hold their own copies of the weights, so the PyTorch copy stays on the CPU
    (and off the GPU's memory) unless a request falls back to the stock loop (ensure_torch_device).
    The spectrogram, which the encoder pass uses, moves now. Models it cannot serve move at once."""
    if tree_supported(model) is not None or not tree_encoder_supported(model):
        model.to(device)
        return model
    model.__dict__["_mlx_torch_device"] = device
    model.spectrogram.to(device)
    return model


class _Layer:
    __slots__ = ("qkv_w", "qkv_b", "sa_o_w", "sa_o_b", "ca_q_w", "ca_q_b", "ca_o_w", "ca_o_b",
                 "fc1_w", "fc1_b", "fc2_w", "fc2_b", "qkv_t", "sa_o_t", "ca_q_t", "ca_o_t", "fc1_t", "fc2_t",
                 "qkv_s", "sa_o_s", "ca_q_s", "ca_o_s", "fc1_s", "fc2_s", "qkv_h", "sa_o_h", "ca_q_h", "ca_o_h", "fc1_h", "fc2_h")


class _Weights:
    """The decoder's weights in the form the rounds use, shared by every stream count."""

    def __init__(self, model, precision: str = "fp32"):
        dec = model.transformer.model.decoder
        bcfg = model.transformer.config
        self.device = _target_device(model)
        # fp16: weights and caches are stored in half precision (rounded once, from the fp32
        # weights with the norms folded in) and the projections run on the tensor cores.
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.half = self.dtype != torch.float32
        self.n = len(dec.layers)
        self.H = bcfg.decoder_attention_heads
        self.d = bcfg.d_model
        self.D = self.d // self.H
        self.max_positions = bcfg.max_target_positions
        self.vocab = model.config.vocab_size
        self.fc_dim = dec.layers[0].fc1.out_features
        # nn.RMSNorm(eps=None) uses the epsilon of its input dtype; norms run in fp32 here.
        self.eps = float(torch.finfo(torch.float32).eps)
        scale = self.D ** -0.5
        HD = self.H * self.D
        dv = lambda t: t.detach().to(self.device)

        def lin(layer, norm=None, scale_rows=0):
            """nn.Linear -> (W, b) with the preceding RMSNorm weight folded into W's columns and
            the attention scale into its first `scale_rows` outputs (1/8: exact)."""
            w, b = dv(layer.weight).float(), dv(layer.bias).float()
            if norm is not None:
                w = w * dv(norm.weight).float()[None, :]
            if scale_rows:
                w, b = w.clone(), b.clone()
                w[:scale_rows] *= scale
                b[:scale_rows] *= scale
            return w.to(self.dtype).contiguous(), b.to(self.dtype).contiguous()

        self.layers, kv_w, kv_b = [], [], []
        for tl in dec.layers:
            L = _Layer()
            L.qkv_w, L.qkv_b = lin(tl.self_attn.Wqkv, tl.self_attn_layer_norm, HD)
            L.sa_o_w, L.sa_o_b = lin(tl.self_attn.Wo)
            L.ca_q_w, L.ca_q_b = lin(tl.cross_attn.Wq, tl.cross_attn_layer_norm, HD)
            L.ca_o_w, L.ca_o_b = lin(tl.cross_attn.Wo)
            L.fc1_w, L.fc1_b = lin(tl.fc1, tl.final_layer_norm)
            L.fc2_w, L.fc2_b = lin(tl.fc2)
            self.layers.append(L)
            kv_w.append(dv(tl.cross_attn.Wkv.weight).t())       # (d, 2HD)
            kv_b.append(dv(tl.cross_attn.Wkv.bias))
        # Cross-attention K/V projections of every layer side by side: one matmul per window.
        self.ckv_w = torch.cat(kv_w, dim=1).to(self.dtype).contiguous()   # (d, n*2HD)
        self.ckv_b = torch.cat(kv_b).to(self.dtype).contiguous()
        self.embed = dv(model.decoder_embedder.weight).to(self.dtype)
        self.proj_w = (dv(model.transformer.proj_out.weight).float()
                       * dv(dec.layer_norm.weight).float()[None, :]).to(self.dtype).contiguous()
        # The same with zero rows up to a multiple of 64 outputs (cuBLAS takes the tensor cores for
        # multiples of 8; the round kernels want whole blocks).
        self.vocab_pad = -(-self.vocab // 64) * 64
        self.proj_wp = torch.zeros((self.vocab_pad, self.d), dtype=self.dtype, device=self.device)
        self.proj_wp[:self.vocab] = self.proj_w
        if self.half:
            # The tensor-core rounds read each weight matrix in the order their fragments use it.
            for L in self.layers:
                for name in ("qkv", "sa_o", "ca_q", "ca_o", "fc1", "fc2"):
                    setattr(L, name + "_t", self.tiled(getattr(L, name + "_w")))
            self.proj_t = self.tiled(self.proj_wp)

        # Rotary tables matching VarWhisperRotaryEmbedding + apply_rotary_pos_emb:
        # rotated = x * cos + x[perm] * sin, with perm swapping the halves and sin = [-sin, +sin].
        rot = dec.layers[0].self_attn.rotary_emb
        inv_freq = rot.inv_freq.detach().float().cpu()
        freqs = torch.arange(self.max_positions, dtype=torch.float32)[:, None] * inv_freq[None, :]
        scaling = float(getattr(rot, "attention_scaling", 1.0))
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1) * scaling
        sin = torch.cat([-freqs.sin(), freqs.sin()], dim=-1) * scaling
        half = freqs.shape[1]
        perm = torch.cat([torch.arange(half, 2 * half), torch.arange(half)])
        self.cos = cos.to(self.device, self.dtype)
        self.sin = sin.to(self.device, self.dtype)
        self.perm = perm.to(self.device)
        # The same rotation as a (D, D) matrix per position, for the rounds:
        # (x @ M)[j] = x[j] * cos[j] + x[perm[j]] * sin[j].
        m = torch.zeros(self.max_positions, self.D, self.D)
        cols = torch.arange(self.D)
        m[:, cols, cols] = cos
        m[:, perm, cols] += sin
        self.rot = m.to(self.device, self.dtype)


# Kernels of the fp16 encoder pass (residual stream in fp32): norm, rotary embedding, output norm.
_ENC_KERNELS = r'''
typedef unsigned short wt;
struct __align__(16) F4 { float a, b, c, d; };
#define HD (H * D)
__device__ __forceinline__ float LD(wt h) { float v; asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h)); return v; }
__device__ __forceinline__ wt ST(float f) { wt h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
// x += bias (when given); out = fp16(RMSNorm(x) * weight (when given)). A warp per row.
extern "C" __global__ void enc_norm(float* x, const wt* bias, const float* weight, wt* out, int rows, float eps) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    F4* xr = (F4*) (x + (size_t) r * DM);
    F4 v[DM / 128];
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) v[i] = xr[lane + 32 * i];
    if (bias) {
        #pragma unroll
        for (int i = 0; i < DM / 128; i++) {
            int at = 4 * (lane + 32 * i);
            v[i].a += LD(bias[at]); v[i].b += LD(bias[at + 1]); v[i].c += LD(bias[at + 2]); v[i].d += LD(bias[at + 3]);
            xr[lane + 32 * i] = v[i];
        }
    }
    float a = 0.f;
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) a += v[i].a * v[i].a + v[i].b * v[i].b + v[i].c * v[i].c + v[i].d * v[i].d;
    for (int k = 16; k > 0; k >>= 1) a += __shfl_xor_sync(0xffffffffu, a, k);
    float sc = rsqrtf(a / DM + eps);
    unsigned* hr = (unsigned*) (out + (size_t) r * DM);
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) {
        int at = 4 * (lane + 32 * i);
        float w0 = 1.f, w1 = 1.f, w2 = 1.f, w3 = 1.f;
        if (weight) { w0 = weight[at]; w1 = weight[at + 1]; w2 = weight[at + 2]; w3 = weight[at + 3]; }
        hr[at / 2] = (unsigned) ST(v[i].a * sc * w0) | ((unsigned) ST(v[i].b * sc * w1) << 16);
        hr[at / 2 + 1] = (unsigned) ST(v[i].c * sc * w2) | ((unsigned) ST(v[i].d * sc * w3) << 16);
    }
}
// qkv (B*P, 3 HD) fp16, bias included: rotary embedding at each row's position -> q, k, v as (B, H, P, D).
extern "C" __global__ void enc_rope(const wt* qkv, const float* cosT, const float* sinT, wt* q, wt* k, wt* v, int P) {
    int n = blockIdx.y, b = n / P, p = n % P;
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= H * (D / 2)) return;
    int h = u / (D / 2), j = u % (D / 2);
    const wt* row = qkv + (size_t) n * 3 * HD;
    int e0 = h * D + j, e1 = e0 + D / 2;
    float c0 = cosT[p * D + j], s0 = sinT[p * D + j], c1 = cosT[p * D + j + D / 2], s1 = sinT[p * D + j + D / 2];
    float q0 = LD(row[e0]), q1 = LD(row[e1]), k0 = LD(row[HD + e0]), k1 = LD(row[HD + e1]);
    size_t o = (((size_t) b * H + h) * P + p) * D;
    q[o + j] = ST(q0 * c0 + q1 * s0);
    q[o + j + D / 2] = ST(q1 * c1 + q0 * s1);
    k[o + j] = ST(k0 * c0 + k1 * s0);
    k[o + j + D / 2] = ST(k1 * c1 + k0 * s1);
    v[o + j] = row[2 * HD + e0];
    v[o + j + D / 2] = row[2 * HD + e1];
}
'''


# Exact FP32 TN SGEMM: C[M, N] = A[M, K] @ B[N, K]^T + bias[N] (mode 0), + C (mode 1), gelu (mode 2).
# Block 128x128, BK=16, 256 threads (16x16), each thread computes an 8x8 tile.
# Handles arbitrary M (bounds-checked), N multiple of 128, K multiple of 16.
_SGEMM_128_SRC = r"""
extern "C" __global__ void __launch_bounds__(256, 2)
sgemm_128x128(const float* __restrict__ A, const float* __restrict__ B,
              const float* __restrict__ bias, float* __restrict__ C,
              int M, int N, int K, int mode) {
    int grid_m = (M + 127) >> 7;
    int grid_n = N >> 7;
    int bid = blockIdx.x + blockIdx.y * gridDim.x;
    int sw = 4;
    int blk_per_grp = grid_m * sw;
    int grp = bid / blk_per_grp;
    int first_n = grp * sw;
    int cur_sw = (first_n + sw <= grid_n) ? sw : (grid_n - first_n);
    int in_grp = bid - grp * blk_per_grp;
    int bm = in_grp / cur_sw;
    int bn = first_n + (in_grp % cur_sw);

    int m0 = bm * 128;
    int n0 = bn * 128;
    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;

    __shared__ float sA[16][128 + 4];
    __shared__ float sB[16][128 + 4];

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.f;

    int lr0 = tid >> 2;
    int lk = (tid & 3) * 4;

    for (int k0 = 0; k0 < K; k0 += 16) {
        int mr0 = m0 + lr0;
        int mr1 = mr0 + 64;
        F4 a0 = (mr0 < M) ? *(const F4*) (A + (size_t) mr0 * K + k0 + lk) : F4{0.f, 0.f, 0.f, 0.f};
        F4 a1 = (mr1 < M) ? *(const F4*) (A + (size_t) mr1 * K + k0 + lk) : F4{0.f, 0.f, 0.f, 0.f};
        sA[lk + 0][lr0] = a0.a; sA[lk + 1][lr0] = a0.b; sA[lk + 2][lr0] = a0.c; sA[lk + 3][lr0] = a0.d;
        sA[lk + 0][lr0 + 64] = a1.a; sA[lk + 1][lr0 + 64] = a1.b; sA[lk + 2][lr0 + 64] = a1.c; sA[lk + 3][lr0 + 64] = a1.d;

        int nr0 = n0 + lr0;
        int nr1 = nr0 + 64;
        F4 b0 = *(const F4*) (B + (size_t) nr0 * K + k0 + lk);
        F4 b1 = *(const F4*) (B + (size_t) nr1 * K + k0 + lk);
        sB[lk + 0][lr0] = b0.a; sB[lk + 1][lr0] = b0.b; sB[lk + 2][lr0] = b0.c; sB[lk + 3][lr0] = b0.d;
        sB[lk + 0][lr0 + 64] = b1.a; sB[lk + 1][lr0 + 64] = b1.b; sB[lk + 2][lr0 + 64] = b1.c; sB[lk + 3][lr0 + 64] = b1.d;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; kk++) {
            F4 av0 = *(const F4*) (&sA[kk][ty * 4]);
            F4 av1 = *(const F4*) (&sA[kk][ty * 4 + 64]);
            F4 bv0 = *(const F4*) (&sB[kk][tx * 4]);
            F4 bv1 = *(const F4*) (&sB[kk][tx * 4 + 64]);
            float ar[8] = {av0.a, av0.b, av0.c, av0.d, av1.a, av1.b, av1.c, av1.d};
            float br[8] = {bv0.a, bv0.b, bv0.c, bv0.d, bv1.a, bv1.b, bv1.c, bv1.d};
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] = __fmaf_rn(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }

    F4 bb0 = bias ? *(const F4*) (bias + n0 + tx * 4) : F4{0.f, 0.f, 0.f, 0.f};
    F4 bb1 = bias ? *(const F4*) (bias + n0 + tx * 4 + 64) : F4{0.f, 0.f, 0.f, 0.f};
    float b_arr[8] = {bb0.a, bb0.b, bb0.c, bb0.d, bb1.a, bb1.b, bb1.c, bb1.d};

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = m0 + (i < 4 ? (ty * 4 + i) : (ty * 4 + 64 + i - 4));
        if (r >= M) continue;
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int c = n0 + tx * 4 + half * 64;
            float v0 = acc[i][half * 4 + 0] + b_arr[half * 4 + 0];
            float v1 = acc[i][half * 4 + 1] + b_arr[half * 4 + 1];
            float v2 = acc[i][half * 4 + 2] + b_arr[half * 4 + 2];
            float v3 = acc[i][half * 4 + 3] + b_arr[half * 4 + 3];
            F4* dst = (F4*) (C + (size_t) r * N + c);
            if (mode == 1) {
                F4 prev = *dst;
                v0 += prev.a; v1 += prev.b; v2 += prev.c; v3 += prev.d;
            } else if (mode == 2) {
                v0 = 0.5f * v0 * (1.f + erff(v0 * 0.70710678118654752f));
                v1 = 0.5f * v1 * (1.f + erff(v1 * 0.70710678118654752f));
                v2 = 0.5f * v2 * (1.f + erff(v2 * 0.70710678118654752f));
                v3 = 0.5f * v3 * (1.f + erff(v3 * 0.70710678118654752f));
            }
            *dst = F4{v0, v1, v2, v3};
        }
    }
}
"""

_ENC_KERNELS_F32 = r"""
struct __align__(16) F4 { float a, b, c, d; };
#define HD (H * D)
extern "C" __global__ void enc_norm_f32(const float* __restrict__ x, const float* __restrict__ weight,
                                        float* __restrict__ out, int rows, float eps) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const F4* xr = (const F4*) (x + (size_t) r * DM);
    F4 v[DM / 128];
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) v[i] = xr[lane + 32 * i];
    float a = 0.f;
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) a += v[i].a * v[i].a + v[i].b * v[i].b + v[i].c * v[i].c + v[i].d * v[i].d;
    for (int k = 16; k > 0; k >>= 1) a += __shfl_xor_sync(0xffffffffu, a, k);
    float sc = rsqrtf(a / DM + eps);
    F4* hr = (F4*) (out + (size_t) r * DM);
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) {
        int at = 4 * (lane + 32 * i);
        float w0 = 1.f, w1 = 1.f, w2 = 1.f, w3 = 1.f;
        if (weight) {
            F4 wv = *(const F4*) (weight + at);
            w0 = wv.a; w1 = wv.b; w2 = wv.c; w3 = wv.d;
        }
        hr[lane + 32 * i] = F4{v[i].a * sc * w0, v[i].b * sc * w1, v[i].c * sc * w2, v[i].d * sc * w3};
    }
}
extern "C" __global__ void enc_rope_f32(const float* __restrict__ qkv, const float* __restrict__ cosT,
                                        const float* __restrict__ sinT, float* __restrict__ q,
                                        float* __restrict__ k, float* __restrict__ v, int P) {
    int n = blockIdx.y, b = n / P, p = n % P;
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= H * (D / 2)) return;
    int h = u / (D / 2), j = u % (D / 2);
    const float* row = qkv + (size_t) n * 3 * HD;
    int e0 = h * D + j, e1 = e0 + D / 2;
    float c0 = cosT[p * D + j], s0 = sinT[p * D + j], c1 = cosT[p * D + j + D / 2], s1 = sinT[p * D + j + D / 2];
    float q0 = row[e0], q1 = row[e1], k0 = row[HD + e0], k1 = row[HD + e1];
    size_t o = (((size_t) b * H + h) * P + p) * D;
    q[o + j] = q0 * c0 + q1 * s0;
    q[o + j + D / 2] = q1 * c1 + q0 * s1;
    k[o + j] = k0 * c0 + k1 * s0;
    k[o + j + D / 2] = k1 * c1 + k0 * s1;
    v[o + j] = row[2 * HD + e0];
    v[o + j + D / 2] = row[2 * HD + e1];
}
"""

_PF_SOFT_KERNELS = r"""
struct __align__(16) F4 { float a, b, c, d; };
#ifdef C16
typedef unsigned short ct;
__device__ __forceinline__ ct STC(float f) { ct h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#else
typedef float ct;
__device__ __forceinline__ ct STC(float f) { return f; }
#endif
#define HD (H * D)

extern "C" __global__ void pf_norm_f32(const float* __restrict__ x, float* __restrict__ out, int rows, float eps) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const F4* xr = (const F4*) (x + (size_t) r * DM);
    F4 v[DM / 128];
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) v[i] = xr[lane + 32 * i];
    float a = 0.f;
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) a += v[i].a * v[i].a + v[i].b * v[i].b + v[i].c * v[i].c + v[i].d * v[i].d;
    for (int k = 16; k > 0; k >>= 1) a += __shfl_xor_sync(0xffffffffu, a, k);
    float sc = rsqrtf(a / DM + eps);
    F4* hr = (F4*) (out + (size_t) r * DM);
    #pragma unroll
    for (int i = 0; i < DM / 128; i++)
        hr[lane + 32 * i] = F4{v[i].a * sc, v[i].b * sc, v[i].c * sc, v[i].d * sc};
}
extern "C" __global__ void pf_rope_soft(const float* __restrict__ qkv, const float* __restrict__ cosT,
                                        const float* __restrict__ sinT, float* __restrict__ q,
                                        float* __restrict__ kf, float* __restrict__ vf,
                                        ct* __restrict__ Kc, ct* __restrict__ Vc, int layer, int P) {
    int n = blockIdx.y, b = n / P, p = n % P;
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= H * (D / 2)) return;
    int h = u / (D / 2), j = u % (D / 2);
    const float* row = qkv + (size_t) n * 3 * HD;
    int e0 = h * D + j, e1 = e0 + D / 2;
    float c0 = cosT[p * D + j], s0 = sinT[p * D + j], c1 = cosT[p * D + j + D / 2], s1 = sinT[p * D + j + D / 2];
    float q0 = row[e0], q1 = row[e1], k0 = row[HD + e0], k1 = row[HD + e1], v0 = row[2 * HD + e0], v1 = row[2 * HD + e1];
    float rq0 = q0 * c0 + q1 * s0, rq1 = q1 * c1 + q0 * s1;
    float rk0 = k0 * c0 + k1 * s0, rk1 = k1 * c1 + k0 * s1;
    size_t qo = (((size_t) b * H + h) * P + p) * D;
    q[qo + j] = rq0;
    q[qo + j + D / 2] = rq1;
    if (kf) {
        kf[qo + j] = rk0;
        kf[qo + j + D / 2] = rk1;
        vf[qo + j] = v0;
        vf[qo + j + D / 2] = v1;
    }
    size_t ko = ((((size_t) b * NL + layer) * H + h) * TC + p) * D;
    Kc[ko + j] = STC(rk0);
    Kc[ko + j + D / 2] = STC(rk1);
    Vc[ko + j] = STC(v0);
    Vc[ko + j + D / 2] = STC(v1);
}
extern "C" __global__ void pf_heads_f32(const float* __restrict__ y, float* __restrict__ q, int P) {
    int n = blockIdx.y, b = n / P, p = n % P;
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= HD) return;
    q[(((size_t) b * H + e / D) * P + p) * D + e % D] = y[(size_t) n * HD + e];
}
extern "C" __global__ void pf_ckv_split(const float* __restrict__ ckv, ct* __restrict__ cK, ct* __restrict__ cV,
                                        float* __restrict__ ck32, float* __restrict__ cv32, int S) {
    int s = blockIdx.x, lh = blockIdx.y, d = threadIdx.x;
    int layer = lh / H, h = lh % H;
    size_t src = ((((size_t) s * NL + layer) * 2) * H + h) * D + d;
    float kv0 = ckv[src], kv1 = ckv[src + HD];
    size_t dst = ((size_t) lh * S + s) * D + d;
    cK[dst] = STC(kv0);
    cV[dst] = STC(kv1);
    if (ck32) {
        ck32[dst] = kv0;
        cv32[dst] = kv1;
    }
}
"""


class TreeEncoder:
    """The VarWhisper encoder (conv stem + transformer) re-implemented from the model's weights.

    Unlike the rounds this is plain arithmetic throughput, which on a GPU with tensor cores
    means fp16 is several times faster. In fp16 the projections and the attention run in
    half precision; the conv stem, the norms and the residual stream stay in fp32."""

    def __init__(self, model, precision: str = "fp32"):
        enc = model.transformer.model.encoder
        bcfg = model.transformer.config
        self.device = dev = _target_device(model)
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.half = self.dtype != torch.float32
        self.H = bcfg.encoder_attention_heads
        self.D = bcfg.d_model // self.H
        self.eps = float(torch.finfo(torch.float32).eps)
        scale = self.D ** -0.5
        HD = self.H * self.D
        f32 = lambda t: t.detach().to(dev).float()
        self.c1_w, self.c1_b = f32(enc.conv1.weight), f32(enc.conv1.bias)      # the conv stem stays in fp32:
        self.c2_w, self.c2_b = f32(enc.conv2.weight), f32(enc.conv2.bias)      # in fp16 it doubles the output error

        def lin(layer, norm=None, scale_rows=0):
            w, b = f32(layer.weight), f32(layer.bias)
            if norm is not None:
                w = w * f32(norm.weight)[None, :]
            if scale_rows:
                w, b = w.clone(), b.clone()
                w[:scale_rows] *= scale
                b[:scale_rows] *= scale
            return w.to(self.dtype).contiguous(), b.to(self.dtype).contiguous()

        self.layers = []
        for tl in enc.layers:
            L = _Layer()
            L.qkv_w, L.qkv_b = lin(tl.self_attn.Wqkv, tl.self_attn_layer_norm, HD)
            L.sa_o_w, L.sa_o_b = lin(tl.self_attn.Wo)
            L.fc1_w, L.fc1_b = lin(tl.fc1, tl.final_layer_norm)
            L.fc2_w, L.fc2_b = lin(tl.fc2)
            self.layers.append(L)
        self.final_norm = f32(enc.layer_norm.weight)
        rot = enc.layers[0].self_attn.rotary_emb
        inv_freq = f32(rot.inv_freq).cpu()
        freqs = torch.arange(bcfg.max_source_positions, dtype=torch.float32)[:, None] * inv_freq[None, :]
        scaling = float(getattr(rot, "attention_scaling", 1.0))
        half = freqs.shape[1]
        self.cos = (torch.cat([freqs.cos(), freqs.cos()], dim=-1) * scaling).to(dev, self.dtype)
        self.sin = (torch.cat([-freqs.sin(), freqs.sin()], dim=-1) * scaling).to(dev, self.dtype)
        self.perm = torch.cat([torch.arange(half, 2 * half), torch.arange(half)]).to(dev)
        # fp16 on CUDA: fused kernels and fp32 residual adds (see _ENC_KERNELS)
        # fp32 on non-TC CUDA GPUs: fused norm/RoPE/unheads + exact fp32 sgemm_128x128 for N=d projections
        self.mod = None
        self.mod_f32 = None
        if self.half and dev.type == "cuda" and _USE_KERNELS and self.D == 64:
            try:
                from . import cukern
                self.mod = cukern.Module(_ENC_KERNELS, dict(H=self.H, D=self.D, DM=bcfg.d_model))
                self.gemm = cukern.Gemm()
                self.cos32 = self.cos.float().contiguous()
                self.sin32 = self.sin.float().contiguous()
                self.final_norm32 = self.final_norm.contiguous()
            except Exception as e:
                print(f"Tree encoder: fused kernels are unavailable ({e}); using PyTorch operations.")
                self.mod = None
        elif (not self.half and dev.type == "cuda" and _USE_KERNELS and not _tc_capable(dev)
              and self.D == 64 and bcfg.d_model % 128 == 0 and _env("TREE_ENC_SOFT", "1") != "0"):
            try:
                from . import cukern
                self.mod_f32 = cukern.Module(_ENC_KERNELS_F32 + _SGEMM_128_SRC,
                                             dict(H=self.H, D=self.D, DM=bcfg.d_model))
                self.cos32 = self.cos.float().contiguous()
                self.sin32 = self.sin.float().contiguous()
                self.final_norm32 = self.final_norm.contiguous()
            except Exception as e:
                print(f"Tree encoder: fp32 fused kernels are unavailable ({e}); using PyTorch operations.")
                self.mod_f32 = None

    def _scale(self, x):
        """rsqrt(mean(x^2) + eps) per row, from one pass over x."""
        n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return torch.rsqrt(n * n / x.shape[-1] + self.eps)

    def _rms(self, x):
        return (x * self._scale(x)).to(self.dtype)

    def _forward_fused(self, x):
        """The transformer part for fp16 storage with the fused kernels; x: (B, P, d) fp32."""
        B, P, d = x.shape
        H, D = self.H, self.D
        HD, rows = H * D, B * P
        k = self.mod.kernel
        x2 = x.reshape(rows, d)
        xh = torch.empty((rows, d), dtype=self.dtype, device=x.device)
        q = torch.empty((B, H, P, D), dtype=self.dtype, device=x.device)
        kk, vv = torch.empty_like(q), torch.empty_like(q)
        nblk = -(-rows // 8)
        pending = None
        for L in self.layers:
            k("enc_norm")((nblk,), (256,), x2, pending, None, xh, rows, self.eps)
            qkv = F.linear(xh, L.qkv_w, L.qkv_b)
            k("enc_rope")((-(-(H * D // 2) // 128), rows), (128,), qkv, self.cos32, self.sin32, q, kk, vv, P)
            o = F.scaled_dot_product_attention(q, kk, vv, scale=1.0)
            self.gemm(L.sa_o_w, o.transpose(1, 2).reshape(rows, HD).contiguous(), x2, accumulate=True)
            k("enc_norm")((nblk,), (256,), x2, L.sa_o_b, None, xh, rows, self.eps)
            f = F.gelu(F.linear(xh, L.fc1_w, L.fc1_b))
            self.gemm(L.fc2_w, f, x2, accumulate=True)
            pending = L.fc2_b
        out = torch.empty((rows, d), dtype=self.dtype, device=x.device)
        k("enc_norm")((nblk,), (256,), x2, pending, self.final_norm32, out, rows, self.eps)
        return out.view(B, P, d)

    def _forward_fused_f32(self, x):
        """Exact-fp32 transformer for non-TC GPUs: fused norm/RoPE/unheads, cuBLAS for wide
        projections (qkv, fc1) and sgemm_128x128 (with fused residual) for narrow ones (sa_o, fc2)."""
        B, P, d = x.shape
        H, D = self.H, self.D
        HD, rows = H * D, B * P
        k = self.mod_f32.kernel
        x2 = x.reshape(rows, d)
        xh = torch.empty((rows, d), dtype=torch.float32, device=x.device)
        q = torch.empty((B, H, P, D), dtype=torch.float32, device=x.device)
        kk, vv = torch.empty_like(q), torch.empty_like(q)
        nblk = -(-rows // 8)
        gm = -(-rows // 128)
        for L in self.layers:
            k("enc_norm_f32")((nblk,), (256,), x2, None, xh, rows, self.eps)
            qkv = F.linear(xh, L.qkv_w, L.qkv_b)
            k("enc_rope_f32")((-(-(H * D // 2) // 128), rows), (128,), qkv, self.cos32, self.sin32, q, kk, vv, P)
            o = F.scaled_dot_product_attention(q, kk, vv, scale=1.0).transpose(1, 2).reshape(rows, HD).contiguous()
            k("sgemm_128x128")((gm, d // 128), (256,), o, L.sa_o_w, L.sa_o_b, x2, rows, d, HD, 1)
            k("enc_norm_f32")((nblk,), (256,), x2, None, xh, rows, self.eps)
            f = F.gelu(F.linear(xh, L.fc1_w, L.fc1_b))
            k("sgemm_128x128")((gm, d // 128), (256,), f, L.fc2_w, L.fc2_b, x2, rows, d, L.fc2_w.shape[1], 1)
        out = torch.empty((rows, d), dtype=torch.float32, device=x.device)
        k("enc_norm_f32")((nblk,), (256,), x2, self.final_norm32, out, rows, self.eps)
        return out.view(B, P, d)

    @torch.no_grad()
    def __call__(self, mel):
        """mel: (B, frames, n_mels) fp32 -> (B, frames // 2, d_model) in the storage type."""
        if self.mod is not None or self.mod_f32 is not None:
            x = F.gelu(F.conv1d(mel.transpose(1, 2), self.c1_w, self.c1_b, padding=1))
            x = F.gelu(F.conv1d(x, self.c2_w, self.c2_b, stride=2, padding=1)).transpose(1, 2).contiguous()
            return self._forward_fused(x) if self.mod is not None else self._forward_fused_f32(x)
        H, D = self.H, self.D
        x = F.gelu(F.conv1d(mel.transpose(1, 2), self.c1_w, self.c1_b, padding=1))
        x = F.gelu(F.conv1d(x, self.c2_w, self.c2_b, stride=2, padding=1)).transpose(1, 2).contiguous()   # (B, P, d): fp32 residual
        B, P, _ = x.shape
        cos, sin = self.cos[:P], self.sin[:P]
        for L in self.layers:
            qkv = F.linear(self._rms(x), L.qkv_w, L.qkv_b).view(B, P, 3, H, D).permute(2, 0, 3, 1, 4)
            qk = qkv[:2]
            qk = qk * cos + qk[..., self.perm] * sin
            o = F.scaled_dot_product_attention(qk[0], qk[1], qkv[2], scale=1.0)
            x.add_(F.linear(o.transpose(1, 2).reshape(B, P, H * D), L.sa_o_w, L.sa_o_b))
            x.add_(F.linear(F.gelu(F.linear(self._rms(x), L.fc1_w, L.fc1_b)), L.fc2_w, L.fc2_b))
        return (x * (self._scale(x) * self.final_norm)).to(self.dtype)


def tree_encoder_supported(model) -> bool:
    return (tree_supported(model) is None and not model.input_raw_wave and model.input_features
            and not model.project_encoder_input and not model.do_style_embed and not model.do_difficulty_embed
            and not model.do_mapper_embed and not model.do_song_position_embed)


@torch.no_grad()
def precompute_encoder_outputs_tree(model, frames: torch.Tensor, precision: str = "fp32", batch_size: int = 16) -> torch.Tensor:
    """Counterpart of server.precompute_encoder_outputs for models whose encoder takes only the
    mel spectrogram. Returns (N, L_enc, D) on the model's device, in the storage type of
    `precision` (the tree decoder converts a window to what it needs)."""
    if precision == "fp16" and not _has_tensor_cores(_target_device(model)):
        precision = "fp32"        # half precision arithmetic only pays on tensor cores
    # One-entry cache: generating several difficulties of a song in one process re-encodes
    # nothing. The key is a cheap fingerprint of the audio windows.
    step = max(1, frames.shape[-1] // 4096)
    key = (tuple(frames.shape), precision, float(frames[..., ::step].double().sum()))
    pending = model.__dict__.get("_tree_encoder_pending")
    if pending is not None and pending is not threading.current_thread():
        t0 = time.perf_counter()
        pending.join()                       # a background pass is under way (start_encoder_precompute)
        stats["encoder_wait_s"] = stats.get("encoder_wait_s", 0.0) + time.perf_counter() - t0
        model.__dict__.pop("_tree_encoder_pending", None)
    cached = model.__dict__.get("_tree_encoder_cache")
    if cached is not None and cached[0] == key:
        return cached[1]
    encoders = model.__dict__.setdefault("_tree_encoders", {})
    if precision not in encoders:
        encoders[precision] = TreeEncoder(model, precision)
    enc = encoders[precision]
    batch_size = max(1, min(batch_size, 16))
    out = torch.cat([enc(model.spectrogram(frames[start:start + batch_size].to(enc.device)).float())
                     for start in range(0, frames.shape[0], batch_size)], dim=0)
    model.__dict__["_tree_encoder_cache"] = (key, out)
    return out


def start_encoder_precompute(model, frames: torch.Tensor, precision: str = "fp32", batch_size: int = 16):
    """Run precompute_encoder_outputs_tree in the background, on a CUDA stream of its own, so that
    it overlaps with whatever the caller does next (the decode of the timing pass, say). The next
    precompute_encoder_outputs_tree call for the same audio waits for it and returns its result."""
    if model.__dict__.get("_tree_encoder_pending") is not None:
        return

    def work():
        t0 = time.perf_counter()
        try:
            if frames.device.type == "cuda" or next(model.parameters()).is_cuda:
                stream = torch.cuda.Stream(priority=0)            # the lowest priority
                with torch.cuda.stream(stream):
                    precompute_encoder_outputs_tree(model, frames, precision, batch_size)
                    stream.synchronize()
            else:
                precompute_encoder_outputs_tree(model, frames, precision, batch_size)
        except Exception:        # the foreground call will redo the work and raise the real error
            model.__dict__.pop("_tree_encoder_cache", None)
        stats["encoder_bg_s"] = stats.get("encoder_bg_s", 0.0) + time.perf_counter() - t0

    thread = threading.Thread(target=work, daemon=True)
    model.__dict__["_tree_encoder_pending"] = thread
    thread.start()


def _tiled(w: torch.Tensor) -> torch.Tensor:
    """(n_out, n_in) -> the same values ordered (output group of 8, 32-input chunk, g, t, 8): the
    weights lane g*4+t of a warp needs for one chunk of one output group, back to back."""
    n_out, n_in = w.shape
    return w.view(n_out // 8, 8, n_in // 32, 4, 8).permute(0, 2, 1, 3, 4).contiguous()


_Weights.tiled = staticmethod(_tiled)


def _tiled4(w: torch.Tensor) -> torch.Tensor:
    """(n_out, n_in) -> (output group of 4, pair of inputs, 2 inputs, 4 outputs): what a lane of
    gemm_s loads at once."""
    n_out, n_in = w.shape
    return w.view(n_out // 4, 4, n_in // 2, 2).permute(0, 2, 3, 1).contiguous()


def _soft_tiles(w: _Weights, half: bool = False) -> str:
    """The projections' weights in gemm_s order, made once per set of weights: in the weights' own
    type (attributes ending in _s) or rounded to fp16 (_h). -> the suffix."""
    suffix = "_h" if half and not w.half else "_s"
    if getattr(w, "proj" + suffix, None) is None:
        cast = (lambda t: t.half()) if suffix == "_h" else (lambda t: t)
        for L in w.layers:
            for name in ("qkv", "sa_o", "ca_q", "ca_o", "fc1", "fc2"):
                setattr(L, name + suffix, _tiled4(cast(getattr(L, name + "_w"))))
        setattr(w, "proj" + suffix, _tiled4(cast(w.proj_wp)))
    return suffix


def _weights(model, precision: str = "fp32") -> _Weights:
    cache = model.__dict__.setdefault("_tree_weights", {})
    if precision not in cache:
        cache[precision] = _Weights(model, precision)
    return cache[precision]


# CUDA source of a round's glue and attention. Compiled per (rows, streams); R, NB, H, D,
# NL, TC, SE, DM, FC and the gi offsets come in as -D defines, W16 selects fp16 storage.
#
# What measurements on a desktop GPU say about a round of a handful of rows:
#   * Its linear layers are bound by reading the weights once and are best left to cuBLAS
#     (in fp16 that is the tensor cores: three to four times faster than anything in fp32).
#   * Everything else is small, and a kernel written the obvious way loses its time
#     fetching: either the same operand again and again because it does not stay in a
#     core cluster's cache, or one scattered cache line per load. So keys and values are
#     cached slot-major, (heads, slots, head_dim), and the kernels are oriented so that a
#     warp streams through consecutive cache entries while its lanes share the small
#     operand (the queries of a head; the attention weights of a segment of slots).
#   * Sums that decide the output are accumulated in fp32 whatever the storage: the
#     projections (cuBLAS returns fp32), attention scores, the softmax, the weighted
#     values, the norms and the residual stream.
#   * Rows are written to the slots after the committed ones before the scores are
#     taken, and the mask decides what a row sees: committed unpadded slots, itself and
#     its ancestors (a bit mask per row).
#   * Everything that changes between replays of a captured graph is read from gi.
_KERNELS = r'''
#define NROWS (R * NB)
#define HD (H * D)
#define QR ((R + 3) / 4 * 4)            /* rows per group, padded to whole 4-wide loads */
#define QN ((NROWS + 3) / 4 * 4)
#define SEG 64                          /* slots per block of the attention kernels; equals D */
#define INF __int_as_float(0x7f800000)
typedef long long i64;
struct __align__(16) F4 { float a, b, c, d; };
#ifdef W16
typedef unsigned short wt;
struct __align__(8) W4 { wt a, b, c, d; };
__device__ __forceinline__ float LD(wt h) { float v; asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h)); return v; }
__device__ __forceinline__ wt ST(float f) { wt h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#else
typedef float wt;
typedef F4 W4;
__device__ __forceinline__ float LD(wt v) { return v; }
__device__ __forceinline__ wt ST(float f) { return f; }
#endif
// The attention caches have a storage type of their own: C16 keeps them in fp16 next to fp32 weights.
#if defined(W16) || defined(C16)
typedef unsigned short ct;
struct __align__(8) C4 { ct a, b, c, d; };
__device__ __forceinline__ float LDC(ct h) { float v; asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h)); return v; }
__device__ __forceinline__ ct STC(float f) { ct h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#else
typedef float ct;
typedef F4 C4;
__device__ __forceinline__ float LDC(ct v) { return v; }
__device__ __forceinline__ ct STC(float f) { return f; }
#endif

// The first and last node of a captured round: copy the round's inputs from pinned host memory and
// its sampled tokens back into it. (Kernels touching host memory directly cost a fraction of what
// separate copy operations do under the Windows display driver.)
extern "C" __global__ void pull_args(const i64* hi, i64* gi, int ni, const float* hf, float* gf, int nf) {
    for (int i = threadIdx.x; i < ni; i += blockDim.x) gi[i] = hi[i];
    for (int i = threadIdx.x; i < nf; i += blockDim.x) gf[i] = hf[i];
}
extern "C" __global__ void push_out(const i64* out, volatile i64* hout, int n) {
    if ((int) threadIdx.x < n) hout[threadIdx.x] = out[threadIdx.x];
}
// The prompt pass's token ids and validity flags, host -> device.
extern "C" __global__ void pull_prompt(const i64* hids, i64* gids, const unsigned char* hvalid, unsigned char* gvalid, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { gids[i] = hids[i]; gvalid[i] = hvalid[i]; }
}

// Move the K/V of the rows the previous round confirmed into sequence order.
// gi[1] = how many, gi[2] = first destination slot, gi[O_SRC + j] = source slot (never below its destination).
extern "C" __global__ void commit(ct* Kc, ct* Vc, const i64* gi) {
    size_t c = (size_t) blockIdx.x * blockDim.x + threadIdx.x;      // (stream, layer, head, d)
    if (c >= (size_t) NB * NL * HD) return;
    int m = (int) gi[1];
    i64 base = gi[2];
    size_t at = (c / D) * TC * D + c % D;
    ct* k = Kc + at;
    ct* v = Vc + at;
    for (int j = 0; j < m; j++) {
        i64 src = gi[O_SRC + j];
        k[(base + j) * D] = k[src * D];
        v[(base + j) * D] = v[src * D];
    }
}

extern "C" __global__ void embed_rows(const wt* emb, const i64* gi, float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (i < DM) x[(size_t) n * DM + i] = LD(emb[(size_t) gi[O_TOK + n % R] * DM + i]);
}

// RMSNorm of a row (its weight is folded into the next projection): h = x * rsqrt(mean(x^2) + eps),
// stored as the projection's input.
extern "C" __global__ void scale_rows(const float* x, wt* h, float eps) {
    int n = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const float* xr = x + (size_t) n * DM;
    __shared__ float part[32];
    __shared__ float scale;
    float a = 0.f;
    for (int i = tid; i < DM; i += bd) { float v = xr[i]; a += v * v; }
    for (int k = 16; k > 0; k >>= 1) a += __shfl_down_sync(0xffffffffu, a, k);
    if ((tid & 31) == 0) part[tid >> 5] = a;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        for (int w = 0; w < (bd >> 5); w++) t += part[w];
        scale = rsqrtf(t / DM + eps);
    }
    __syncthreads();
    float s = scale;
    for (int i = tid; i < DM; i += bd) h[(size_t) n * DM + i] = ST(xr[i] * s);
}

// x[n, o] += y[n, o] + bias[o]: the residual update after a projection.
extern "C" __global__ void add_bias(const float* y, const wt* bias, float* x) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    size_t at = (size_t) blockIdx.y * DM + o;
    if (o < DM) x[at] += y[at] + LD(bias[o]);
}

// out = gelu(f + bias) over (NROWS, FC), as the next projection's input.
extern "C" __global__ void gelu_bias(const float* f, const wt* bias, wt* out) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= FC) return;
    size_t at = (size_t) blockIdx.y * FC + o;
    float v = f[at] + LD(bias[o]);
    out[at] = ST(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));
}

// Cross-attention queries: (NROWS, HD) + bias -> (H, NROWS, D).
extern "C" __global__ void tcast_bias(const float* y, const wt* bias, float* qR) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y;
    if (e < HD) qR[((size_t) (e / D) * NROWS + n) * D + e % D] = y[(size_t) n * HD + e] + LD(bias[e]);
}

// Rotary embedding of the q and k thirds of qkv (NROWS, 3 HD) (+ bias) at each row's position;
// q goes to qR (streams * H, R, D), k and v into the caches at the row's slot.
extern "C" __global__ void rope_store(const float* qkv, const wt* bias, const float* cosT, const float* sinT, const i64* gi,
                                      float* qR, ct* Kc, ct* Vc, int layer) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= HD) return;
    int n = blockIdx.y, b = n / R, r = n % R, h = e / D, d = e % D;
    i64 pos0 = gi[0];
    i64 p = pos0 + gi[O_DEP + r];
    float c = cosT[p * D + d], sn = sinT[p * D + d];
    int ep = d < D / 2 ? e + D / 2 : e - D / 2;
    const float* row = qkv + (size_t) n * 3 * HD;
    float q0 = row[e] + LD(bias[e]), q1 = row[ep] + LD(bias[ep]);
    float k0 = row[HD + e] + LD(bias[HD + e]), k1 = row[HD + ep] + LD(bias[HD + ep]);
    qR[((size_t) (b * H + h) * R + r) * D + d] = q0 * c + q1 * sn;
    size_t slot = ((((size_t) b * NL + layer) * H + h) * TC + pos0 + r) * D + d;
    Kc[slot] = STC(k0 * c + k1 * sn);
    Vc[slot] = STC(row[2 * HD + e] + LD(bias[2 * HD + e]));
}

// acc[r] = the part of q[r] . key that falls to this lane: four lanes share a slot, each owning 16 of
// the 64 features (four 4-wide loads of the key, each met by a 4-wide load of every row's query).
// Lane 0 of the four ends up with the whole sums. kp: the key, q: (RX, D) queries, row-major.
template <int RX>
__device__ __forceinline__ void key_dot(const ct* kp, const float* q, float* acc) {
    int l4 = threadIdx.x & 3;
    kp += 4 * l4;
    q += 4 * l4;
    for (int r = 0; r < RX; r++) acc[r] = 0.f;
    for (int c = 0; c < D / 16; c++) {
        C4 kw = *(const C4*) (kp + 16 * c);
        float k0 = LDC(kw.a), k1 = LDC(kw.b), k2 = LDC(kw.c), k3 = LDC(kw.d);
        for (int r = 0; r < RX; r++) {
            F4 qv = *(const F4*) (q + r * D + 16 * c);
            float a = acc[r];
            a += k0 * qv.a; a += k1 * qv.b; a += k2 * qv.c; a += k3 * qv.d;
            acc[r] = a;
        }
    }
    for (int r = 0; r < RX; r++) {
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 2);
        acc[r] += __shfl_down_sync(0xffffffffu, acc[r], 1);
    }
}

// S[g, t, r] = q[g, r] . K[g, t] for every slot t below pos0 + R, masked: g = stream * H + head.
// A warp streams through 8 consecutive keys (4 lanes each) and shares the head's queries.
extern "C" __global__ void self_scores(const float* qR, const ct* Kc, const i64* gi, const float* pad, float* S, int layer) {
    int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    i64 pos0 = gi[0], lim = pos0 + R;
    if ((t & ~7) >= lim) return;                       // the whole warp is past the end
    int g = blockIdx.y, b = g / H, h = g % H;
    int tc = t < TC ? t : TC - 1;
    float acc[R];
    key_dot<R>(Kc + ((((size_t) b * NL + layer) * H + h) * TC + tc) * D, qR + (size_t) g * R * D, acc);
    if ((threadIdx.x & 3) || t >= lim) return;
    float* out = S + ((size_t) g * TC + t) * QR;
    if (t < pos0) {
        float m = pad[(size_t) b * TC + t];
        for (int r = 0; r < R; r++) out[r] = acc[r] + m;
    } else {
        int c = (int) (t - pos0);
        for (int r = 0; r < R; r++) out[r] = ((gi[O_ANC + r] >> c) & 1) ? acc[r] : -INF;
    }
    for (int r = R; r < QR; r++) out[r] = -INF;
}

extern "C" __global__ void cross_scores(const float* qR, const ct* cK, float* S, int layer) {
    int s = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;       // SE is a multiple of 8
    int h = blockIdx.y;
    float acc[NROWS];
    key_dot<NROWS>(cK + (((size_t) layer * H + h) * SE + s) * D, qR + (size_t) h * NROWS * D, acc);
    if (threadIdx.x & 3) return;
    float* out = S + ((size_t) h * SE + s) * QN;
    for (int r = 0; r < NROWS; r++) out[r] = acc[r];
    for (int r = NROWS; r < QN; r++) out[r] = -INF;
}

// Softmax and weighted values of one segment of SEG slots, for the QX rows of a group at once.
// A block is SEG threads. First each thread takes a slot: the segment's maximum per row, the
// weights exp(score - maximum) into shared memory, their sum. Then each thread takes a value
// feature d and walks the slots: its warp streams through consecutive values and shares the
// weights. Out: part[g, seg, r, d] = sum_t w[t, r] V[t, d], stat[g, seg] = (maximum[r], sum[r]).
template <int QX, int SLOTS>
__device__ __forceinline__ void attend_impl(const float* S, const ct* Vg, float* part, float* stat, int len) {
    int seg = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
    if (seg * SEG >= len) return;
    __shared__ F4 w4[SEG * QX / 4];
    __shared__ float redm[2][QX], redz[2][QX];
    float* w = (float*) w4;
    int t = seg * SEG + tid;
    const float* sp = S + ((size_t) g * SLOTS + t) * QX;
    float s[QX], m[QX];
    for (int k = 0; k < QX / 4; k++) {
        F4 v = {-INF, -INF, -INF, -INF};
        if (t < len) v = *(const F4*) (sp + 4 * k);
        s[4 * k] = v.a; s[4 * k + 1] = v.b; s[4 * k + 2] = v.c; s[4 * k + 3] = v.d;
    }
    for (int r = 0; r < QX; r++) {
        m[r] = s[r];
        for (int k = 16; k > 0; k >>= 1) m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], k));
    }
    if ((tid & 31) == 0) for (int r = 0; r < QX; r++) redm[tid >> 5][r] = m[r];
    __syncthreads();
    for (int r = 0; r < QX; r++) {
        m[r] = fmaxf(redm[0][r], redm[1][r]);
        float e = m[r] == -INF ? 0.f : expf(s[r] - m[r]);      // a row may see nothing in a segment
        w[tid * QX + r] = e;
        for (int k = 16; k > 0; k >>= 1) e += __shfl_xor_sync(0xffffffffu, e, k);
        s[r] = e;
    }
    if ((tid & 31) == 0) for (int r = 0; r < QX; r++) redz[tid >> 5][r] = s[r];
    __syncthreads();
    size_t at = (size_t) g * (SLOTS / SEG) + seg;
    if (tid == 0) {
        float* st = stat + at * 2 * QX;
        for (int r = 0; r < QX; r++) { st[r] = m[r]; st[QX + r] = redz[0][r] + redz[1][r]; }
    }
    const ct* v = Vg + (size_t) seg * SEG * D + tid;
    float acc[QX];
    for (int r = 0; r < QX; r++) acc[r] = 0.f;
    for (int i = 0; i < SEG; i++) {
        float vv = LDC(v[(size_t) i * D]);
        for (int k = 0; k < QX / 4; k++) {
            F4 wv = w4[i * (QX / 4) + k];
            acc[4 * k] += vv * wv.a; acc[4 * k + 1] += vv * wv.b; acc[4 * k + 2] += vv * wv.c; acc[4 * k + 3] += vv * wv.d;
        }
    }
    float* o = part + at * QX * D + tid;
    for (int r = 0; r < QX; r++) o[r * D] = acc[r];
}
extern "C" __global__ void self_attend(const float* S, const ct* Vc, const i64* gi, float* part, float* stat, int layer) {
    int g = blockIdx.y;
    attend_impl<QR, TC>(S, Vc + (((size_t) (g / H) * NL + layer) * H + g % H) * TC * D, part, stat, (int) (gi[0] + R));
}
extern "C" __global__ void cross_attend(const float* S, const ct* cV, const i64* gi, float* part, float* stat, int layer) {
    attend_impl<QN, SE>(S, cV + ((size_t) layer * H + blockIdx.y) * SE * D, part, stat, SE);
}

// Combine the segments (each scaled to its own maximum) into the attention output, as the next
// projection's input: o[stream * RX + r, head * D + d]. One block of D threads per (group, row).
template <int RX, int QX, int SLOTS>
__device__ __forceinline__ void attend_sum_impl(const float* part, const float* stat, wt* o, int len) {
    int d = threadIdx.x, g = blockIdx.y / RX, r = blockIdx.y % RX;
    int nseg = (len + SEG - 1) / SEG;
    const float* st = stat + (size_t) g * (SLOTS / SEG) * 2 * QX + r;
    const float* p = part + ((size_t) g * (SLOTS / SEG) * QX + r) * D + d;
    float top = -INF;
    for (int seg = 0; seg < nseg; seg++) top = fmaxf(top, st[seg * 2 * QX]);
    float tot = 0.f, z = 0.f;
    for (int seg = 0; seg < nseg; seg++) {
        float ms = st[seg * 2 * QX];
        float sc = ms == -INF ? 0.f : expf(ms - top);
        tot += sc * p[(size_t) seg * QX * D];
        z += sc * st[seg * 2 * QX + QX];
    }
    o[((size_t) (g / H) * RX + r) * HD + (g % H) * D + d] = ST(tot / z);
}
extern "C" __global__ void self_attend_sum(const float* part, const float* stat, const i64* gi, wt* o) {
    attend_sum_impl<R, QR, TC>(part, stat, o, (int) (gi[0] + R));
}
extern "C" __global__ void cross_attend_sum(const float* part, const float* stat, const i64* gi, wt* o) {
    attend_sum_impl<NROWS, QN, SE>(part, stat, o, SE);
}

// The logits processors of server.build_logits_processors for one row per block, from the logits
// (NROWS, VP) into scores (R, V): guidance mix, monotonic time mask, time-shift bias, temperature,
// lookback bias. Each thread holds its share of the row in registers across the two reductions the
// lookback bias needs (the log-sum-exp of all time tokens and of the allowed ones).
#define PT 16                           /* tokens per thread: 256 threads cover up to 4096 */
extern "C" __global__ void process_rows(const float* logits, float* scores, const i64* gi, const float* gf, const float* bias,
                                        int V, int VP, int ts_lo, float temperature,
                                        int lb_start, int lb_end, int ts_end, int eos) {
    int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
    i64 last = gi[O_TS + r];
    bool active = gi[O_ACT + r] != 0;
    const float* lc = logits + (size_t) r * VP;
    __shared__ float red[8], red2[8], fin[3];
    float v[PT];
    float m = -INF;
    for (int j = 0; j < PT; j++) {
        int id = tid + 256 * j;
        float x = -INF;
        if (id < V) {
            x = lc[id];
#if NB > 1
            float xn = lc[(size_t) R * VP + id];
            x = xn + (x - xn) * gf[O_SCALE];
#endif
            if (id >= ts_lo && id < last && active) x = -INF;
            if (bias) x += bias[id];
            x = x / temperature;
            if (id >= lb_start && id < ts_end) m = fmaxf(m, x);
        }
        v[j] = x;
    }
    if (lb_end > lb_start) {
        // time_mass = logsumexp over [lb_start, ts_end), allowed_mass = the same over [lb_end, ts_end)
        for (int k = 16; k > 0; k >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, k));
        if ((tid & 31) == 0) red[warp] = m;
        __syncthreads();
        if (tid == 0) { float a = red[0]; for (int w = 1; w < 8; w++) a = fmaxf(a, red[w]); fin[0] = a; }
        __syncthreads();
        m = fin[0];
        float st = 0.f, sa = 0.f;
        for (int j = 0; j < PT; j++) {
            int id = tid + 256 * j;
            if (id >= lb_start && id < ts_end && v[j] > -INF) {
                float e = expf(v[j] - m);
                st += e;
                if (id >= lb_end) sa += e;
            }
        }
        for (int k = 16; k > 0; k >>= 1) { st += __shfl_xor_sync(0xffffffffu, st, k); sa += __shfl_xor_sync(0xffffffffu, sa, k); }
        if ((tid & 31) == 0) { red[warp] = st; red2[warp] = sa; }
        __syncthreads();
        if (tid == 0) {
            float a = 0.f, b = 0.f;
            for (int w = 0; w < 8; w++) { a += red[w]; b += red2[w]; }
            fin[1] = a; fin[2] = b;
        }
        __syncthreads();
        st = fin[1]; sa = fin[2];
        bool has = sa > 0.f;                                   // some time token is still allowed
        float time_mass = st > 0.f ? m + logf(st) : -INF;
        float shift = has ? (m + logf(st)) - (m + logf(sa)) : 0.f;
        for (int j = 0; j < PT; j++) {
            int id = tid + 256 * j;
            if (id >= lb_start && id < lb_end) v[j] = -INF;
            else if (id >= lb_end && id < ts_end) v[j] += shift;
            else if (id == eos && !has) {
                // logaddexp(score, time_mass)
                float a = fmaxf(v[j], time_mass), b = fminf(v[j], time_mass);
                v[j] = a == -INF ? -INF : a + log1pf(expf(b - a));
            }
        }
    }
    float* out = scores + (size_t) r * V;
    for (int j = 0; j < PT; j++) {
        int id = tid + 256 * j;
        if (id < V) out[id] = v[j];
    }
}


// ---- projections without cuBLAS -----------------------------------------------------------------
// y[r][o] = sum_k a[r][k] W[o][k] for a handful of rows, by plain FMAs: for GPUs without tensor
// cores, and for fp32 weights anywhere. What decides the speed is how often the small operand has
// to be fetched. So a block copies a stretch of SKB inputs (all rows) into shared memory and
// serves SNG groups of 4 outputs from it, a warp per group. A lane keeps a tile of 4 outputs x 4
// rows of sums in registers and takes every SPARTS-th pair of inputs of the stretch: per pair one
// load of weights (2 inputs x 4 outputs, stored in that order: see _tiled4) and two of inputs.
// The lanes of a tile meet through shuffles. The stretches meet in whatever reads the result:
// P[stretch][row][output], added in stretch order (psum). Inputs come transposed: (input, row).
#define SRP (NROWS <= 4 ? 4 : NROWS <= 8 ? 8 : NROWS <= 16 ? 16 : 32)     /* rows of an input tile */
#define SQN (SRP / 4)
#define SPARTS (32 / SQN)
#define SKB (SRP <= 16 ? 384 : 192)
#define SNG 16
struct __align__(16) S16 { unsigned x, y, z, w; };
__device__ __forceinline__ float sh2f(unsigned h) { float v; asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"((unsigned short) h)); return v; }
template <int N_IN>
__device__ __forceinline__ void gemm_s(const float* __restrict__ At, const void* __restrict__ Wt, float* __restrict__ P, int n_out) {
    constexpr int STEPS = SKB / 2 / SPARTS;
    static_assert(N_IN % SKB == 0, "the inputs must split into whole stretches");
    __shared__ F4 As[SKB * SQN];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane % SQN, part = lane / SQN;
    int og = blockIdx.x * SNG + warp, kb = blockIdx.y;
    const F4* src = (const F4*) At + (size_t) kb * SKB * SQN;
    for (int i = threadIdx.x; i < SKB * SQN; i += SNG * 32) As[i] = src[i];
    __syncthreads();
    float acc[4][4];
    #pragma unroll
    for (int o = 0; o < 4; o++) { acc[o][0] = 0.f; acc[o][1] = 0.f; acc[o][2] = 0.f; acc[o][3] = 0.f; }
    size_t wbase = (size_t) og * (N_IN / 2) + (size_t) kb * (SKB / 2);
    #pragma unroll 2
    for (int i = 0; i < STEPS; i++) {
        int kp = part + SPARTS * i;
        float w[8];
#if defined(W16) || defined(SW16)
        S16 wv = ((const S16*) Wt)[wbase + kp];
        w[0] = sh2f(wv.x & 0xffff); w[1] = sh2f(wv.x >> 16); w[2] = sh2f(wv.y & 0xffff); w[3] = sh2f(wv.y >> 16);
        w[4] = sh2f(wv.z & 0xffff); w[5] = sh2f(wv.z >> 16); w[6] = sh2f(wv.w & 0xffff); w[7] = sh2f(wv.w >> 16);
#else
        const F4* wp = (const F4*) Wt + (wbase + kp) * 2;
        F4 w0 = wp[0], w1 = wp[1];
        w[0] = w0.a; w[1] = w0.b; w[2] = w0.c; w[3] = w0.d; w[4] = w1.a; w[5] = w1.b; w[6] = w1.c; w[7] = w1.d;
#endif
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            F4 a = As[(2 * kp + kk) * SQN + q];
            #pragma unroll
            for (int o = 0; o < 4; o++) {
                float wo = w[kk * 4 + o];
                acc[o][0] = __fmaf_rn(a.a, wo, acc[o][0]);
                acc[o][1] = __fmaf_rn(a.b, wo, acc[o][1]);
                acc[o][2] = __fmaf_rn(a.c, wo, acc[o][2]);
                acc[o][3] = __fmaf_rn(a.d, wo, acc[o][3]);
            }
        }
    }
    #pragma unroll
    for (int o = 0; o < 4; o++)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float v = acc[o][j];
            #pragma unroll
            for (int sh = SQN; sh < 32; sh <<= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
            acc[o][j] = v;
        }
    if (part == 0) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int r = 4 * q + j;
            if (r < NROWS) {
                F4 v = {acc[0][j], acc[1][j], acc[2][j], acc[3][j]};
                *(F4*) (P + ((size_t) kb * NROWS + r) * n_out + og * 4) = v;
            }
        }
    }
}
extern "C" __global__ void __launch_bounds__(SNG * 32) gemm_sa(const float* At, const void* Wt, float* P, int n_out) { gemm_s<DM>(At, Wt, P, n_out); }
extern "C" __global__ void __launch_bounds__(SNG * 32) gemm_sb(const float* At, const void* Wt, float* P, int n_out) { gemm_s<FC>(At, Wt, P, n_out); }

// A projection's result from its stretches: P[stretch][row][output], `width` outputs per row.
__device__ __forceinline__ float psum(const float* __restrict__ P, int nkb, int n, int width, int o) {
    float v = P[(size_t) n * width + o];
    for (int kb = 1; kb < nkb; kb++) v += P[((size_t) kb * NROWS + n) * width + o];
    return v;
}
extern "C" __global__ void sum_parts(const float* P, int nkb, float* y, int width) {
    int o = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (o < width) y[(size_t) n * width + o] = psum(P, nkb, n, width, o);
}
// The glue kernels above, reading such results and writing the next projection's input transposed.
extern "C" __global__ void scale_rows_t(const float* x, float* ht, float eps) {
    int n = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const float* xr = x + (size_t) n * DM;
    __shared__ float part[32];
    __shared__ float scale;
    float a = 0.f;
    for (int i = tid; i < DM; i += bd) { float v = xr[i]; a += v * v; }
    for (int k = 16; k > 0; k >>= 1) a += __shfl_down_sync(0xffffffffu, a, k);
    if ((tid & 31) == 0) part[tid >> 5] = a;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        for (int w = 0; w < (bd >> 5); w++) t += part[w];
        scale = rsqrtf(t / DM + eps);
    }
    __syncthreads();
    float s = scale;
    for (int i = tid; i < DM; i += bd) ht[(size_t) i * SRP + n] = xr[i] * s;
}
// The residual update after a projection and the norm of the result in one go, a block per row:
// x[n] += P + bias, then ht[., n] = x[n] * rsqrt(mean(x[n]^2) + eps) for the next projection.
extern "C" __global__ void add_scale_t(const float* P, int nkb, const wt* bias, float* x, float* ht, float eps) {
    int n = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    float* xr = x + (size_t) n * DM;
    __shared__ float part[32];
    __shared__ float scale;
    float a = 0.f;
    for (int i = tid; i < DM; i += bd) {
        float v = xr[i] + (psum(P, nkb, n, DM, i) + LD(bias[i]));
        xr[i] = v;
        a += v * v;
    }
    for (int k = 16; k > 0; k >>= 1) a += __shfl_down_sync(0xffffffffu, a, k);
    if ((tid & 31) == 0) part[tid >> 5] = a;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        for (int w = 0; w < (bd >> 5); w++) t += part[w];
        scale = rsqrtf(t / DM + eps);
    }
    __syncthreads();
    float s = scale;
    for (int i = tid; i < DM; i += bd) ht[(size_t) i * SRP + n] = xr[i] * s;
}
extern "C" __global__ void gelu_bias_t(const float* P, int nkb, const wt* bias, float* fat) {
    int o = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (o >= FC) return;
    float v = psum(P, nkb, n, FC, o) + LD(bias[o]);
    fat[(size_t) o * SRP + n] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
}
extern "C" __global__ void tcast_bias_p(const float* P, int nkb, const wt* bias, float* qR) {
    int e = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (e < HD) qR[((size_t) (e / D) * NROWS + n) * D + e % D] = psum(P, nkb, n, HD, e) + LD(bias[e]);
}
extern "C" __global__ void rope_store_p(const float* P, int nkb, const wt* bias, const float* cosT, const float* sinT,
                                        const i64* gi, float* qR, ct* Kc, ct* Vc, int layer) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= HD) return;
    int n = blockIdx.y, b = n / R, r = n % R, h = e / D, d = e % D;
    i64 pos0 = gi[0];
    i64 p = pos0 + gi[O_DEP + r];
    float c = cosT[p * D + d], sn = sinT[p * D + d];
    int ep = d < D / 2 ? e + D / 2 : e - D / 2;
    float q0 = psum(P, nkb, n, 3 * HD, e) + LD(bias[e]), q1 = psum(P, nkb, n, 3 * HD, ep) + LD(bias[ep]);
    float k0 = psum(P, nkb, n, 3 * HD, HD + e) + LD(bias[HD + e]), k1 = psum(P, nkb, n, 3 * HD, HD + ep) + LD(bias[HD + ep]);
    qR[((size_t) (b * H + h) * R + r) * D + d] = q0 * c + q1 * sn;
    size_t slot = ((((size_t) b * NL + layer) * H + h) * TC + pos0 + r) * D + d;
    Kc[slot] = STC(k0 * c + k1 * sn);
    Vc[slot] = STC(psum(P, nkb, n, 3 * HD, 2 * HD + e) + LD(bias[2 * HD + e]));
}
// attend_sum_impl with the output transposed and in fp32: ot[head * D + d][stream * RX + r].
template <int RX, int QX, int SLOTS>
__device__ __forceinline__ void attend_sum_t(const float* part, const float* stat, float* ot, int len) {
    int d = threadIdx.x, g = blockIdx.y / RX, r = blockIdx.y % RX;
    int nseg = (len + SEG - 1) / SEG;
    const float* st = stat + (size_t) g * (SLOTS / SEG) * 2 * QX + r;
    const float* p = part + ((size_t) g * (SLOTS / SEG) * QX + r) * D + d;
    float top = -INF;
    for (int seg = 0; seg < nseg; seg++) top = fmaxf(top, st[seg * 2 * QX]);
    float tot = 0.f, z = 0.f;
    for (int seg = 0; seg < nseg; seg++) {
        float ms = st[seg * 2 * QX];
        float sc = ms == -INF ? 0.f : expf(ms - top);
        tot += sc * p[(size_t) seg * QX * D];
        z += sc * st[seg * 2 * QX + QX];
    }
    ot[(size_t) ((g % H) * D + d) * SRP + (g / H) * RX + r] = tot / z;
}
extern "C" __global__ void self_attend_sum_t(const float* part, const float* stat, const i64* gi, float* ot) {
    attend_sum_t<R, QR, TC>(part, stat, ot, (int) (gi[0] + R));
}
extern "C" __global__ void cross_attend_sum_t(const float* part, const float* stat, const i64* gi, float* ot) {
    attend_sum_t<NROWS, QN, SE>(part, stat, ot, SE);
}

// ---- optimized plain-FMA attention kernels (_round_soft, R <= 8 / N <= 8) -----------------------
#if defined(W16) || defined(C16)
#define SOFT_EXP(x) __expf(x)
#else
#define SOFT_EXP(x) expf(x)
#endif
#ifndef AT_WARPS
#define AT_WARPS 1
#endif

// 1-warp-per-segment attend kernel: zero __syncthreads(), C4 V loads (128B coalesced), 4 dims x QX rows outer product.
template <int QX, int SLOTS>
__device__ __forceinline__ void attend_v5_impl(const float* __restrict__ S, const ct* __restrict__ Vg,
                                               float* __restrict__ part, float* __restrict__ stat, int len) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int seg = blockIdx.x * AT_WARPS + warp;
    int g = blockIdx.y;
    if (seg * SEG >= len) return;

    __shared__ F4 w4_all[AT_WARPS][SEG * (QX / 4)];
    F4* w4 = w4_all[warp];

    int t0 = seg * SEG + lane;
    int t1 = seg * SEG + 32 + lane;
    const float* sp0 = S + ((size_t) g * SLOTS + t0) * QX;
    const float* sp1 = S + ((size_t) g * SLOTS + t1) * QX;

    float s0[QX], s1[QX], m[QX];
    #pragma unroll
    for (int k = 0; k < QX / 4; k++) {
        F4 v0 = {-INF, -INF, -INF, -INF}, v1 = {-INF, -INF, -INF, -INF};
        if (t0 < len) v0 = *(const F4*) (sp0 + 4 * k);
        if (t1 < len) v1 = *(const F4*) (sp1 + 4 * k);
        s0[4 * k] = v0.a; s0[4 * k + 1] = v0.b; s0[4 * k + 2] = v0.c; s0[4 * k + 3] = v0.d;
        s1[4 * k] = v1.a; s1[4 * k + 1] = v1.b; s1[4 * k + 2] = v1.c; s1[4 * k + 3] = v1.d;
    }
    #pragma unroll
    for (int r = 0; r < QX; r++) {
        float mr = fmaxf(s0[r], s1[r]);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) mr = fmaxf(mr, __shfl_xor_sync(0xffffffffu, mr, sh));
        m[r] = mr;
    }
    float z[QX];
    #pragma unroll
    for (int k = 0; k < QX / 4; k++) {
        float e0a = m[4*k+0] == -INF ? 0.f : SOFT_EXP(s0[4*k+0] - m[4*k+0]);
        float e0b = m[4*k+1] == -INF ? 0.f : SOFT_EXP(s0[4*k+1] - m[4*k+1]);
        float e0c = m[4*k+2] == -INF ? 0.f : SOFT_EXP(s0[4*k+2] - m[4*k+2]);
        float e0d = m[4*k+3] == -INF ? 0.f : SOFT_EXP(s0[4*k+3] - m[4*k+3]);
        float e1a = m[4*k+0] == -INF ? 0.f : SOFT_EXP(s1[4*k+0] - m[4*k+0]);
        float e1b = m[4*k+1] == -INF ? 0.f : SOFT_EXP(s1[4*k+1] - m[4*k+1]);
        float e1c = m[4*k+2] == -INF ? 0.f : SOFT_EXP(s1[4*k+2] - m[4*k+2]);
        float e1d = m[4*k+3] == -INF ? 0.f : SOFT_EXP(s1[4*k+3] - m[4*k+3]);
        w4[lane * (QX / 4) + k] = F4{e0a, e0b, e0c, e0d};
        w4[(lane + 32) * (QX / 4) + k] = F4{e1a, e1b, e1c, e1d};
        z[4*k+0] = e0a + e1a;
        z[4*k+1] = e0b + e1b;
        z[4*k+2] = e0c + e1c;
        z[4*k+3] = e0d + e1d;
    }
    #pragma unroll
    for (int r = 0; r < QX; r++) {
        float zr = z[r];
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) zr += __shfl_xor_sync(0xffffffffu, zr, sh);
        z[r] = zr;
    }
    size_t at = (size_t) g * (SLOTS / SEG) + seg;
    if (lane == 0) {
        float* st = stat + at * 2 * QX;
        #pragma unroll
        for (int r = 0; r < QX; r++) { st[r] = m[r]; st[QX + r] = z[r]; }
    }
    __syncwarp();

    int part_d = lane & 15;
    int half = lane >> 4;
    float acc[QX][4];
    #pragma unroll
    for (int r = 0; r < QX; r++) { acc[r][0] = 0.f; acc[r][1] = 0.f; acc[r][2] = 0.f; acc[r][3] = 0.f; }

    int i_start = half * 32;
    int i_end = len - seg * SEG;
    if (i_end > i_start + 32) i_end = i_start + 32;
    const ct* vbase = Vg + (size_t) seg * SEG * D + 4 * part_d;
    for (int i = i_start; i < i_end; i++) {
        C4 vv = *(const C4*) (vbase + (size_t) i * D);
        float v0 = LDC(vv.a), v1 = LDC(vv.b), v2 = LDC(vv.c), v3 = LDC(vv.d);
        #pragma unroll
        for (int k = 0; k < QX / 4; k++) {
            F4 wv = w4[i * (QX / 4) + k];
            acc[4*k+0][0] = __fmaf_rn(wv.a, v0, acc[4*k+0][0]);
            acc[4*k+0][1] = __fmaf_rn(wv.a, v1, acc[4*k+0][1]);
            acc[4*k+0][2] = __fmaf_rn(wv.a, v2, acc[4*k+0][2]);
            acc[4*k+0][3] = __fmaf_rn(wv.a, v3, acc[4*k+0][3]);

            acc[4*k+1][0] = __fmaf_rn(wv.b, v0, acc[4*k+1][0]);
            acc[4*k+1][1] = __fmaf_rn(wv.b, v1, acc[4*k+1][1]);
            acc[4*k+1][2] = __fmaf_rn(wv.b, v2, acc[4*k+1][2]);
            acc[4*k+1][3] = __fmaf_rn(wv.b, v3, acc[4*k+1][3]);

            acc[4*k+2][0] = __fmaf_rn(wv.c, v0, acc[4*k+2][0]);
            acc[4*k+2][1] = __fmaf_rn(wv.c, v1, acc[4*k+2][1]);
            acc[4*k+2][2] = __fmaf_rn(wv.c, v2, acc[4*k+2][2]);
            acc[4*k+2][3] = __fmaf_rn(wv.c, v3, acc[4*k+2][3]);

            acc[4*k+3][0] = __fmaf_rn(wv.d, v0, acc[4*k+3][0]);
            acc[4*k+3][1] = __fmaf_rn(wv.d, v1, acc[4*k+3][1]);
            acc[4*k+3][2] = __fmaf_rn(wv.d, v2, acc[4*k+3][2]);
            acc[4*k+3][3] = __fmaf_rn(wv.d, v3, acc[4*k+3][3]);
        }
    }
    float* o = part + at * QX * D + 4 * part_d;
    #pragma unroll
    for (int r = 0; r < QX; r++) {
        float a0 = acc[r][0] + __shfl_xor_sync(0xffffffffu, acc[r][0], 16);
        float a1 = acc[r][1] + __shfl_xor_sync(0xffffffffu, acc[r][1], 16);
        float a2 = acc[r][2] + __shfl_xor_sync(0xffffffffu, acc[r][2], 16);
        float a3 = acc[r][3] + __shfl_xor_sync(0xffffffffu, acc[r][3], 16);
        if (half == 0) *(F4*) (o + r * D) = F4{a0, a1, a2, a3};
    }
}
extern "C" __global__ void self_attend_v5(const float* S, const ct* Vc, const i64* gi, float* part, float* stat, int layer) {
    int g = blockIdx.y;
    attend_v5_impl<QR, TC>(S, Vc + (((size_t) (g / H) * NL + layer) * H + g % H) * TC * D, part, stat, (int) (gi[0] + R));
}
extern "C" __global__ void cross_attend_v5(const float* S, const ct* cV, const i64* gi, float* part, float* stat, int layer) {
    attend_v5_impl<QN, SE>(S, cV + ((size_t) layer * H + blockIdx.y) * SE * D, part, stat, SE);
}

// Coalesced-read + coalesced-write attend_sum_t via shared memory transpose.
template <bool SELF, int RX, int QX, int SLOTS>
__device__ __forceinline__ void attend_sum_t_v5_impl(const float* __restrict__ part, const float* __restrict__ stat,
                                                     float* __restrict__ ot, int len) {
    int h = blockIdx.x;
    int d_base = blockIdx.y * 32;
    int d_loc = threadIdx.x & 31;
    int rg = threadIdx.x >> 5;
    int d = d_base + d_loc;

    __shared__ float sm[32][SRP + 1];

    if (rg < NROWS) {
        int g = SELF ? ((rg / R) * H + h) : h;
        int r = SELF ? (rg % R) : rg;
        int nseg = (len + SEG - 1) / SEG;
        const float* st = stat + (size_t) g * (SLOTS / SEG) * 2 * QX + r;
        const float* p = part + ((size_t) g * (SLOTS / SEG) * QX + r) * D + d;
        float top = -INF;
        for (int seg = 0; seg < nseg; seg++) top = fmaxf(top, st[seg * 2 * QX]);
        float tot = 0.f, z = 0.f;
        for (int seg = 0; seg < nseg; seg++) {
            float ms = st[seg * 2 * QX];
            float sc = ms == -INF ? 0.f : SOFT_EXP(ms - top);
            tot = __fmaf_rn(sc, p[(size_t) seg * QX * D], tot);
            z = __fmaf_rn(sc, st[seg * 2 * QX + QX], z);
        }
        sm[d_loc][rg] = tot / z;
    }
    __syncthreads();

    int total = 32 * SRP;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        int dd = i / SRP;
        int rr = i % SRP;
        ot[(size_t) (h * D + d_base + dd) * SRP + rr] = (rr < NROWS) ? sm[dd][rr] : 0.f;
    }
}
extern "C" __global__ void self_attend_sum_t_v5(const float* part, const float* stat, const i64* gi, float* ot) {
    attend_sum_t_v5_impl<true, R, QR, TC>(part, stat, ot, (int) (gi[0] + R));
}
extern "C" __global__ void cross_attend_sum_t_v5(const float* part, const float* stat, const i64* gi, float* ot) {
    attend_sum_t_v5_impl<false, NROWS, QN, SE>(part, stat, ot, SE);
}

// The whole sampling step of a row, one block (256 threads) per row: the logits processors (as
// process_rows), softmax, the top-p cut and the inverse-CDF draw with the row's uniform, as
// compiled_decode._sample does it. Only tokens with a probability of at least CAND_P can be in the
// nucleus when the rest is lighter than 1 - top_p, so just those are sorted; when that does not
// hold, or there are more than CAND of them, the token is -1 and the host draws exactly.
#define SPT ((VOC + 255) / 256)
#define CAND 1024
#define CAND_P 1e-5f
__device__ __forceinline__ float block_max(float v, float* red) {
    for (int k = 16; k > 0; k >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, k));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = red[0];
    for (int w = 1; w < 8; w++) v = fmaxf(v, red[w]);
    return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int k = 16; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.f;
    for (int w = 0; w < 8; w++) v += red[w];
    return v;
}
extern "C" __global__ void __launch_bounds__(256)
sample_rows(const float* logits, float* scores, i64* out, const i64* gi, const float* gf, const float* bias,
            int ts_lo, float temperature, int lb_start, int lb_end, int ts_end, int eos, float top_p, int do_sample) {
    int r = blockIdx.x, tid = threadIdx.x;
    __shared__ float red[8];
    __shared__ float ck[CAND];
    __shared__ int ci[CAND];
    __shared__ int ncand, pick;
    i64 last = gi[O_TS + r];
    bool active = gi[O_ACT + r] != 0;
    const float* lc = logits + (size_t) r * VPAD;
    float v[SPT];
    float m = -INF;
    for (int j = 0; j < SPT; j++) {
        int id = tid + 256 * j;
        float x = -INF;
        if (id < VOC) {
            x = lc[id];
#if NB > 1
            float xn = lc[(size_t) R * VPAD + id];
            x = xn + (x - xn) * gf[O_SCALE];
#endif
            if (id >= ts_lo && id < last && active) x = -INF;
            if (bias) x += bias[id];
            x = x / temperature;
            if (id >= lb_start && id < ts_end) m = fmaxf(m, x);
        }
        v[j] = x;
    }
    if (lb_end > lb_start) {     // LookbackBiasLogitsWarper: needs the log-sum-exp of the time tokens
        m = block_max(m, red);
        float st = 0.f, sa = 0.f;
        for (int j = 0; j < SPT; j++) {
            int id = tid + 256 * j;
            if (id >= lb_start && id < ts_end && v[j] > -INF) {
                float e = expf(v[j] - m);
                st += e;
                if (id >= lb_end) sa += e;
            }
        }
        st = block_sum(st, red);
        sa = block_sum(sa, red);
        bool has = sa > 0.f;
        float time_mass = st > 0.f ? m + logf(st) : -INF;
        float shift = has ? logf(st) - logf(sa) : 0.f;
        for (int j = 0; j < SPT; j++) {
            int id = tid + 256 * j;
            if (id >= lb_start && id < lb_end) v[j] = -INF;
            else if (id >= lb_end && id < ts_end) v[j] += shift;
            else if (id == eos && !has) {
                float a = fmaxf(v[j], time_mass), b = fminf(v[j], time_mass);
                v[j] = a == -INF ? -INF : a + log1pf(expf(b - a));
            }
        }
    }
    float* so = scores + (size_t) r * VOC;
    float mx = -INF;
    int amax = 0x7fffffff;
    for (int j = 0; j < SPT; j++) {
        int id = tid + 256 * j;
        if (id < VOC) {
            so[id] = v[j];
            if (v[j] > mx) { mx = v[j]; amax = id; }
        }
    }
    float M = block_max(mx, red);
    if (!do_sample) {      // greedy: the first index of the maximum
        int cand = mx == M ? amax : 0x7fffffff;
        for (int k = 16; k > 0; k >>= 1) cand = min(cand, __shfl_xor_sync(0xffffffffu, cand, k));
        __syncthreads();
        if ((tid & 31) == 0) red[tid >> 5] = __int_as_float(cand);
        __syncthreads();
        if (tid == 0) {
            int best = __float_as_int(red[0]);
            for (int w = 1; w < 8; w++) best = min(best, __float_as_int(red[w]));
            out[r] = best;
        }
        return;
    }
    float z = 0.f;
    for (int j = 0; j < SPT; j++) {
        v[j] = expf(v[j] - M);          // -inf -> 0
        z += v[j];
    }
    z = block_sum(z, red);
    float inv = 1.f / z;
    if (tid == 0) ncand = 0;
    __syncthreads();
    float cmass = 0.f;
    for (int j = 0; j < SPT; j++) {
        int id = tid + 256 * j;
        float p = v[j] * inv;
        if (id < VOC && p >= CAND_P) {
            int at = atomicAdd(&ncand, 1);
            if (at < CAND) { ck[at] = p; ci[at] = id; }
            cmass += p;
        }
    }
    cmass = block_sum(cmass, red);
    int n = ncand;
    if (n > CAND || cmass <= top_p) {
        if (tid == 0) out[r] = -1;
        return;
    }
    int n2 = 1;
    while (n2 < n) n2 <<= 1;
    for (int i = n + tid; i < n2; i += 256) { ck[i] = -1.f; ci[i] = 0x7fffffff; }
    __syncthreads();
    // bitonic sort: probability descending, token id ascending among equals
    for (int size = 2; size <= n2; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < n2 / 2; i += 256) {
                int lo = 2 * i - (i & (stride - 1)), hi = lo + stride;
                bool desc = (lo & size) == 0;
                float a = ck[lo], b = ck[hi];
                int ia = ci[lo], ib = ci[hi];
                bool a_first = a > b || (a == b && ia < ib);
                if (a_first != desc) { ck[lo] = b; ck[hi] = a; ci[lo] = ib; ci[hi] = ia; }
            }
            __syncthreads();
        }
    // inclusive prefix sums of the sorted probabilities, in place (4 per thread, then across threads)
    float loc[4];
    float run = 0.f;
    for (int k = 0; k < 4; k++) {
        int i = tid * 4 + k;
        float p = i < n ? ck[i] : 0.f;
        run += p;
        loc[k] = run;
    }
    float incl = run;
    for (int k = 1; k < 32; k <<= 1) {
        float y = __shfl_up_sync(0xffffffffu, incl, k);
        if ((tid & 31) >= k) incl += y;
    }
    __syncthreads();
    if ((tid & 31) == 31) red[tid >> 5] = incl;
    __syncthreads();
    float before_warp = 0.f;
    for (int w = 0; w < (tid >> 5); w++) before_warp += red[w];
    float base = before_warp + incl - run;
    __syncthreads();
    for (int k = 0; k < 4; k++) {
        int i = tid * 4 + k;
        if (i < CAND) ck[i] = i < n ? base + loc[k] : 1e30f;    // ck now holds the running sums
    }
    if (tid == 0) pick = 0x7fffffff;
    __syncthreads();
    // keep i while the mass before it is at most top_p; draw the first kept i whose sum exceeds u * kept mass
    int kept = 0;
    for (int i = tid; i < n; i += 256) {
        float before = i == 0 ? 0.f : ck[i - 1];
        if (before <= top_p) kept = max(kept, i + 1);
    }
    for (int k = 16; k > 0; k >>= 1) kept = max(kept, __shfl_xor_sync(0xffffffffu, kept, k));
    if ((tid & 31) == 0) red[tid >> 5] = __int_as_float(kept);
    __syncthreads();
    int K = 0;
    for (int w = 0; w < 8; w++) K = max(K, __float_as_int(red[w]));
    float target = gf[r] * ck[K - 1];
    for (int i = tid; i < K; i += 256)
        if (ck[i] > target) atomicMin(&pick, i);
    __syncthreads();
    if (tid == 0) out[r] = ci[pick == 0x7fffffff ? K - 1 : pick];
}
'''


# Tensor-core version of a round for fp16 storage (sm_75 and newer), compiled together with
# _KERNELS. Two kinds of kernels do nearly all the work:
#
#   * gemm_*: a projection of the round's rows (at most 32) by a weight matrix, on the tensor
#     cores (mma.sync m16n8k8, fp16 operands, fp32 sums). A block owns a few groups of 8 output
#     features and its warps split the input range; the partial sums meet in shared memory and
#     the epilogue does what used to take separate kernels: bias, residual add, GELU, the
#     rotary embedding and the stores into the key/value caches. Reading the weights once is
#     the whole cost, so a thread loads 8 consecutive weights per access and the input order
#     inside a 32-wide chunk is permuted to match (a sum does not care about the order).
#   * attn_*: scores, softmax and weighted values of one head in one kernel (flash-decoding):
#     the block's warps each take a share of the slots, keep a running maximum and sum per row,
#     and meet in shared memory at the end. Queries and attention weights are fp32 values
#     split into two fp16 parts (hi + lo) so that the products keep fp32 precision; only the
#     cached keys and values are fp16, as before.
_TC_KERNELS = r'''
#define MT ((NROWS + 15) / 16)          /* 16-row tiles of the round's rows */
#define MR ((R + 15) / 16)              /* 16-row tiles of one stream's rows (self-attention) */
#define QR (MR * 16)
struct __align__(16) U4 { unsigned x, y, z, w; };

__device__ __forceinline__ void mma8(float* c, unsigned a01, unsigned a23, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a01), "r"(a23), "r"(b));
}
__device__ __forceinline__ unsigned short f2h(float f) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ float h2f(unsigned short h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
// Two fp32 values as an f16x2 (the first in the low half) plus the rounding remainders as another.
__device__ __forceinline__ void split2(float a, float b, unsigned& hi, unsigned& lo) {
    unsigned short ha = f2h(a), hb = f2h(b);
    hi = (unsigned) ha | ((unsigned) hb << 16);
    unsigned short la = f2h(a - h2f(ha)), lb = f2h(b - h2f(hb));
    lo = (unsigned) la | ((unsigned) lb << 16);
}
__device__ __forceinline__ unsigned word(const U4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

#define EP_RESID 0      /* f32[r][o] += v + bias[o]          (residual stream) */
#define EP_GELU 1       /* f16[r][o] = gelu(v + bias[o])     (fc1) */
#define EP_Q2 2         /* q[(o / D) * 32 + r][o % D] = v + bias[o]   (cross-attention queries) */
#define EP_LOGITS 3     /* f32[r][o] = v */
#define EP_QKV 4        /* rotary embedding; q to qb, k and v into the caches at the rows' slots */

__device__ __forceinline__ unsigned pack2(float a, float b) { return (unsigned) f2h(a) | ((unsigned) f2h(b) << 16); }

// The residual stream x is kept in fp32, together with an fp16 copy xh (the projections' operand)
// and, per row, the sum of x^2 as a fixed-point integer (NQ fractional bits). Whatever writes x -
// the embedding and the residual projections - adds its share of the sums with integer atomics,
// which do not depend on the order the blocks finish in, so the result is reproducible to the bit.
// XNORM: the projection's input is RMSNorm(x) (its weight is folded into W), so the block takes xh
// as the operand and scales the sums by rsqrt(mean(x^2) + eps) at the end:
// norm(x) . W = rsqrt(...) * (x . W). Two accumulators take turns: a writer fills one and clears
// the other, whose readers have all finished by then.
#define NQ 28
__device__ __forceinline__ unsigned long long to_fixed(float v) {
    float m = 1.6e10f;                   // keeps the 64-bit sum far from overflowing
    return (unsigned long long) __float2ll_rn(fminf(v, m) * (float) (1 << NQ));
}
__device__ __forceinline__ float row_scale(const unsigned long long* nacc, int r, float eps) {
    double ssum = (double) nacc[r] * (1.0 / (double) (1ull << NQ));
    return rsqrtf((float) (ssum / DM) + eps);
}

template <int N_IN, int OB, int KS, int EP, bool XNORM>
__device__ __forceinline__ void gemm_tc(const wt* __restrict__ A, const wt* __restrict__ W, const wt* __restrict__ bias,
                                        int n_out, float* __restrict__ f32, wt* __restrict__ f16, const i64* __restrict__ gi,
                                        const float* __restrict__ cosT, const float* __restrict__ sinT,
                                        float* __restrict__ qb, wt* __restrict__ Kc, wt* __restrict__ Vc, int layer,
                                        const unsigned long long* __restrict__ nacc_r, unsigned long long* __restrict__ nacc_w,
                                        unsigned long long* __restrict__ nacc_z, float eps) {
    constexpr int KCH = N_IN / 32 / KS;        // 32-input chunks per warp
    static_assert(KCH * 32 * KS == N_IN, "the warps must split the inputs into whole 32-input chunks");
    static_assert(EP != EP_QKV || OB % 2 == 0, "the rotary epilogue pairs two output groups per block");
    constexpr int ROWS = MT * 16, COLS = OB * 8;
    __shared__ float red[KS][ROWS][COLS + 1];
    __shared__ float rs[ROWS];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (XNORM && threadIdx.x < ROWS) rs[threadIdx.x] = row_scale(nacc_r, threadIdx.x, eps);
    if (EP == EP_RESID && blockIdx.x == 0 && threadIdx.x < 32) nacc_z[threadIdx.x] = 0ull;
    // EP_RESID: a thread per (row, group of 8 outputs, pair of them); what it adds to goes out now
    static_assert(EP != EP_RESID || NROWS * OB * 4 <= KS * 32, "too few threads for the residual epilogue");
    int er = threadIdx.x / (OB * 4), ejg = (threadIdx.x / 4) % OB, eq = threadIdx.x % 4;
    float ex0 = 0.f, ex1 = 0.f, eb0 = 0.f, eb1 = 0.f;
    int eo = 0;
    int ob[OB];
    // q and k: OB/2 groups of 8 dimensions of a head and the groups that lie D/2 further (the
    // pairs the rotary embedding mixes) in one block; v: OB consecutive groups of 8 outputs.
    constexpr int GPH = D / (8 * OB);          // blocks per head and part
    constexpr int QK_BLOCKS = 2 * H * GPH;
    if (EP == EP_QKV) {
        int blk = blockIdx.x;
        if (blk < QK_BLOCKS) {
            int part = blk / (H * GPH), rem = blk % (H * GPH);
            int base = part * HD + (rem / GPH) * D + (rem % GPH) * (OB / 2) * 8;
            #pragma unroll
            for (int j = 0; j < OB / 2; j++) { ob[j] = base + j * 8; ob[j + OB / 2] = base + j * 8 + D / 2; }
        } else {
            #pragma unroll
            for (int j = 0; j < OB; j++) ob[j] = 2 * HD + (blk - QK_BLOCKS) * COLS + j * 8;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < OB; j++) ob[j] = blockIdx.x * COLS + j * 8;
    }
    if (EP == EP_RESID && er < NROWS) {
        eo = ob[ejg] + 2 * eq;
        ex0 = f32[(size_t) er * n_out + eo]; ex1 = f32[(size_t) er * n_out + eo + 1];
        eb0 = LD(bias[eo]); eb1 = LD(bias[eo + 1]);
    }
    float acc[OB][MT][4];
    #pragma unroll
    for (int m = 0; m < MT; m++)
        #pragma unroll
        for (int j = 0; j < OB; j++) { acc[j][m][0] = 0.f; acc[j][m][1] = 0.f; acc[j][m][2] = 0.f; acc[j][m][3] = 0.f; }
    int k0 = warp * KCH * 32 + t * 8;
    const wt* ap = A + k0;
    // W is stored tiled (see _Weights.tiled): group of 8 outputs, 32-input chunk, lane, 8 inputs -
    // one contiguous 512-byte block per warp and chunk.
    const wt* wp[OB];
    #pragma unroll
    for (int j = 0; j < OB; j++) wp[j] = W + (((size_t) (ob[j] / 8) * (N_IN / 32) + warp * KCH) * 32 + lane) * 8;
    // A warp's loads are issued in order and each waits for nothing, but arithmetic waits for its
    // operands: with load, multiply, load, multiply the memory latencies add up. So the loads of a
    // group of chunks all go out first (GW chunks of weights and inputs), then their products.
    constexpr int GW = KCH < GEMM_AHEAD ? KCH : GEMM_AHEAD;
    #pragma unroll
    for (int c0 = 0; c0 < KCH; c0 += GW) {
        U4 wv[GW][OB], a0[GW][MT], a8[GW][MT];
        #pragma unroll
        for (int c = 0; c < GW; c++) {
            if (c0 + c >= KCH) break;
            #pragma unroll
            for (int j = 0; j < OB; j++) wv[c][j] = *(const U4*) (wp[j] + (c0 + c) * 256);
        }
        #pragma unroll
        for (int c = 0; c < GW; c++) {
            if (c0 + c >= KCH) break;
            #pragma unroll
            for (int m = 0; m < MT; m++) {
                a0[c][m] = *(const U4*) (ap + (m * 16 + g) * N_IN + (c0 + c) * 32);
                a8[c][m] = *(const U4*) (ap + (m * 16 + g + 8) * N_IN + (c0 + c) * 32);
            }
        }
        #pragma unroll
        for (int c = 0; c < GW; c++) {
            if (c0 + c >= KCH) break;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++)
                #pragma unroll
                for (int j = 0; j < OB; j++)
                    #pragma unroll
                    for (int m = 0; m < MT; m++)
                        mma8(acc[j][m], word(a0[c][m], kc), word(a8[c][m], kc), word(wv[c][j], kc));
        }
    }
    #pragma unroll
    for (int j = 0; j < OB; j++)
        #pragma unroll
        for (int m = 0; m < MT; m++) {
            red[warp][m * 16 + g][j * 8 + 2 * t] = acc[j][m][0];
            red[warp][m * 16 + g][j * 8 + 2 * t + 1] = acc[j][m][1];
            red[warp][m * 16 + g + 8][j * 8 + 2 * t] = acc[j][m][2];
            red[warp][m * 16 + g + 8][j * 8 + 2 * t + 1] = acc[j][m][3];
        }
    __syncthreads();
    if (EP == EP_QKV && blockIdx.x < QK_BLOCKS) {
        i64 pos0 = gi[0];
        constexpr int HALF = COLS / 2;
        for (int u = threadIdx.x; u < NROWS * HALF; u += KS * 32) {
            int r = u / HALF, c = u % HALF;
            int b = r / R, rr = r % R;
            i64 p = pos0 + gi[O_DEP + rr];
            int o0 = ob[c / 8] + c % 8, o1 = o0 + D / 2;
            int part = o0 / HD, e = o0 % HD, head = e / D, j = e % D;
            float bia0 = LD(bias[o0]), bia1 = LD(bias[o1]);
            float c0 = cosT[p * D + j], s0_ = sinT[p * D + j], c1 = cosT[p * D + j + D / 2], s1_ = sinT[p * D + j + D / 2];
            float v0 = 0.f, v1 = 0.f;
            #pragma unroll
            for (int k = 0; k < KS; k++) { v0 += red[k][r][c]; v1 += red[k][r][HALF + c]; }
            if (XNORM) { v0 *= rs[r]; v1 *= rs[r]; }
            v0 += bia0;
            v1 += bia1;
            float y0 = v0 * c0 + v1 * s0_;
            float y1 = v1 * c1 + v0 * s1_;
            if (part == 0) {
                float* q = qb + ((size_t) (b * H + head) * QR + rr) * D;
                q[j] = y0;
                q[j + D / 2] = y1;
            } else {
                wt* kp = Kc + ((((size_t) b * NL + layer) * H + head) * TC + pos0 + rr) * D;
                kp[j] = ST(y0);
                kp[j + D / 2] = ST(y1);
            }
        }
        return;
    }
    if (EP == EP_RESID) {
        // x += v + bias, its fp16 copy, and the group's share of sum(x^2): pairs added in a fixed
        // order across the four threads of a group (lanes 4k .. 4k+3 of one warp)
        float ss = 0.f;
        if (er < NROWS) {
            float v0 = 0.f, v1 = 0.f;
            #pragma unroll
            for (int k = 0; k < KS; k++) { v0 += red[k][er][ejg * 8 + 2 * eq]; v1 += red[k][er][ejg * 8 + 2 * eq + 1]; }
            float x0 = ex0 + (v0 + eb0), x1 = ex1 + (v1 + eb1);
            f32[(size_t) er * n_out + eo] = x0;
            f32[(size_t) er * n_out + eo + 1] = x1;
            f16[(size_t) er * n_out + eo] = ST(x0);
            f16[(size_t) er * n_out + eo + 1] = ST(x1);
            ss = x0 * x0 + x1 * x1;
        }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (er < NROWS && eq == 0) atomicAdd(nacc_w + er, to_fixed(ss));
        return;
    }
    for (int u = threadIdx.x; u < NROWS * COLS; u += KS * 32) {
        int r = u / COLS, cc = u % COLS;
        int o = ob[cc / 8] + cc % 8;
        float bo = EP == EP_LOGITS ? 0.f : LD(bias[o]);
        float v = 0.f;
        #pragma unroll
        for (int k = 0; k < KS; k++) v += red[k][r][cc];
        if (XNORM) v *= rs[r];
        if (EP == EP_LOGITS) {
            f32[(size_t) r * n_out + o] = v;
            continue;
        }
        v += bo;
        if (EP == EP_GELU) f16[(size_t) r * n_out + o] = ST(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));
        else if (EP == EP_Q2) qb[((size_t) (o / D) * 32 + r) * D + o % D] = v;
        else {     // EP_QKV, the v third
            int e = o - 2 * HD, b = r / R, rr = r % R;
            Vc[((((size_t) b * NL + layer) * H + e / D) * TC + gi[0] + rr) * D + e % D] = ST(v);
        }
    }
}

typedef unsigned long long u64;
extern "C" __global__ void __launch_bounds__(KS_QKV * 32)
gemm_qkv(const wt* xh, const wt* W, const wt* bias, const i64* gi, const float* cosT, const float* sinT,
         float* qb, wt* Kc, wt* Vc, int layer, const u64* nacc, float eps) {
    gemm_tc<DM, OB_QKV, KS_QKV, EP_QKV, true>(xh, W, bias, 3 * HD, nullptr, nullptr, gi, cosT, sinT, qb, Kc, Vc, layer,
                                              nacc, nullptr, nullptr, eps);
}
extern "C" __global__ void __launch_bounds__(KS_OUT * 32)
gemm_out(const wt* A, const wt* W, const wt* bias, float* x, wt* xh, u64* nacc_w, u64* nacc_z) {
    gemm_tc<HD, OB_OUT, KS_OUT, EP_RESID, false>(A, W, bias, DM, x, xh, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                                 nullptr, nacc_w, nacc_z, 0.f);
}
extern "C" __global__ void __launch_bounds__(KS_OUT * 32)
gemm_q2(const wt* xh, const wt* W, const wt* bias, float* q2, const u64* nacc, float eps) {
    gemm_tc<DM, OB_OUT, KS_OUT, EP_Q2, true>(xh, W, bias, HD, nullptr, nullptr, nullptr, nullptr, nullptr, q2, nullptr, nullptr, 0,
                                             nacc, nullptr, nullptr, eps);
}
extern "C" __global__ void __launch_bounds__(KS_FC1 * 32)
gemm_fc1(const wt* xh, const wt* W, const wt* bias, wt* f, const u64* nacc, float eps) {
    gemm_tc<DM, OB_FC1, KS_FC1, EP_GELU, true>(xh, W, bias, FC, nullptr, f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                               nacc, nullptr, nullptr, eps);
}
extern "C" __global__ void __launch_bounds__(KS_FC2 * 32)
gemm_fc2(const wt* A, const wt* W, const wt* bias, float* x, wt* xh, u64* nacc_w, u64* nacc_z) {
    gemm_tc<FC, OB_FC2, KS_FC2, EP_RESID, false>(A, W, bias, DM, x, xh, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                                                 nullptr, nacc_w, nacc_z, 0.f);
}
extern "C" __global__ void __launch_bounds__(KS_HEAD * 32)
gemm_head(const wt* xh, const wt* W, float* logits, const u64* nacc, float eps) {
    gemm_tc<DM, OB_HEAD, KS_HEAD, EP_LOGITS, true>(xh, W, nullptr, VPAD, logits, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                   nullptr, 0, nacc, nullptr, nullptr, eps);
}
// The round's input rows: x = embedding of each row's token, its fp16 copy and its sum of squares
// (assigned, a block per row); the other accumulator is cleared.
extern "C" __global__ void embed_tc(const wt* emb, const i64* gi, float* x, wt* xh, u64* nacc_w, u64* nacc_z) {
    int n = blockIdx.x, tid = threadIdx.x;
    const wt* er = emb + (size_t) gi[O_TOK + n % R] * DM;
    __shared__ float red[8];
    float ss = 0.f;
    for (int i = tid; i < DM; i += 256) {
        float v = LD(er[i]);
        x[(size_t) n * DM + i] = v;
        xh[(size_t) n * DM + i] = er[i];
        ss += v * v;
    }
    for (int k = 16; k > 0; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float a = 0.f;
        for (int w = 0; w < 8; w++) a += red[w];
        nacc_w[n] = to_fixed(a);
    }
    if (n == 0 && tid < 32) nacc_z[tid] = 0ull;
}

// Attention of up to 16 rows over `len` slots of one head (keys/values slot-major, (slots, D)), in
// two kernels. attn_*: the slots are shared out over NPW = ASPLIT * ANW warps per head; a warp
// keeps a running maximum and sum per row and its weighted values in registers, and leaves them
// in pm/pl/pO (nothing waits on anything). attn_*_sum: per (head, row), the warps' shares are
// rescaled to the common maximum and added up, in warp order, into o[r * HD + d] - the next
// projection's input. SELF: the slots past pos0 are the round's own rows, seen through the
// ancestor bit masks; the committed ones carry the padding mask.
#define NTW (ASPLIT * ANW)
#define NPW ASPLIT
template <bool SELF>
__device__ __forceinline__ void attn_part(const float* __restrict__ q, const wt* __restrict__ Kg, const wt* __restrict__ Vg,
                                          const i64* __restrict__ gi, const float* __restrict__ pad, int len, int unit,
                                          int row0, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pO) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int wi = blockIdx.y * ANW + warp;
    // Queries of rows g and g + 8, dimensions t*16 .. t*16+15, as hi + lo fp16 pairs; the k-th pair
    // goes with the k-th 32-bit word of a key's 32-byte share (one dimension order on both sides).
    // Rows past the valid ones hold finite leftovers: their results are never used.
    unsigned qh0[8], ql0[8], qh8[8], ql8[8];
    {
        const F4* q0 = (const F4*) (q + g * D + t * 16);
        const F4* q8 = (const F4*) (q + (g + 8) * D + t * 16);
        F4 a[4], b[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) { a[i] = q0[i]; b[i] = q8[i]; }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            split2(a[i].a, a[i].b, qh0[2 * i], ql0[2 * i]);
            split2(a[i].c, a[i].d, qh0[2 * i + 1], ql0[2 * i + 1]);
            split2(b[i].a, b[i].b, qh8[2 * i], ql8[2 * i]);
            split2(b[i].c, b[i].d, qh8[2 * i + 1], ql8[2 * i + 1]);
        }
    }
    i64 pos0 = 0, anc0 = 0, anc8 = 0;
    if (SELF) {
        pos0 = gi[0];
        if (row0 + g < R) anc0 = gi[O_ANC + row0 + g];
        if (row0 + g + 8 < R) anc8 = gi[O_ANC + row0 + g + 8];
    }
    float m0 = -INF, m8 = -INF, l0 = 0.f, l8 = 0.f;
    float O[8][4];
    #pragma unroll
    for (int j = 0; j < 8; j++) { O[j][0] = 0.f; O[j][1] = 0.f; O[j][2] = 0.f; O[j][3] = 0.f; }
    int ntiles = (len + 7) / 8;
    int t0 = wi * ntiles / NTW, t1 = (wi + 1) * ntiles / NTW;
    // Tile = 8 slots. Keys: this thread reads slot base+g, dims t*16..+15 (B of scores = K^T).
    // Values: slots base+2t and base+2t+1, dims g*8..g*8+7 (B of the output = V); output
    // column n of value tile j is dimension n*8 + j.
    U4 k0, k1, v0, v1;
    float pd0 = 0.f, pd1 = 0.f;
    if (t0 < t1) {
        const wt* kp = Kg + (size_t) (t0 * 8 + g) * D + t * 16;
        k0 = *(const U4*) kp; k1 = *(const U4*) (kp + 8);
        v0 = *(const U4*) (Vg + (size_t) (t0 * 8 + 2 * t) * D + g * 8);
        v1 = *(const U4*) (Vg + (size_t) (t0 * 8 + 2 * t + 1) * D + g * 8);
        if (SELF) { pd0 = pad[t0 * 8 + 2 * t]; pd1 = pad[t0 * 8 + 2 * t + 1]; }
    }
    for (int tile = t0; tile < t1; tile++) {
        U4 ck0 = k0, ck1 = k1, cv0 = v0, cv1 = v1;
        float cp0 = pd0, cp1 = pd1;
        if (tile + 1 < t1) {           // the next tile's loads go out before this tile's arithmetic
            int nb = (tile + 1) * 8;
            const wt* kp = Kg + (size_t) (nb + g) * D + t * 16;
            k0 = *(const U4*) kp; k1 = *(const U4*) (kp + 8);
            v0 = *(const U4*) (Vg + (size_t) (nb + 2 * t) * D + g * 8);
            v1 = *(const U4*) (Vg + (size_t) (nb + 2 * t + 1) * D + g * 8);
            if (SELF) { pd0 = pad[nb + 2 * t]; pd1 = pad[nb + 2 * t + 1]; }
        }
        // four independent sums (hi/lo x first/second half of the dimensions), added at the end
        float sa[4] = {0.f, 0.f, 0.f, 0.f}, sb[4] = {0.f, 0.f, 0.f, 0.f};
        float sc[4] = {0.f, 0.f, 0.f, 0.f}, sd[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kc = 0; kc < 4; kc++) {
            mma8(sa, qh0[kc], qh8[kc], word(ck0, kc));
            mma8(sb, ql0[kc], ql8[kc], word(ck0, kc));
            mma8(sc, qh0[kc + 4], qh8[kc + 4], word(ck1, kc));
            mma8(sd, ql0[kc + 4], ql8[kc + 4], word(ck1, kc));
        }
        float s[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) s[i] = (sa[i] + sc[i]) + (sb[i] + sd[i]);
        int sl = tile * 8 + 2 * t;       // s[i] and s[2+i] belong to slot sl + i (rows g, g+8)
        if (SELF) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int slot = sl + i;
                if (slot >= len) { s[i] = -INF; s[2 + i] = -INF; }
                else if (slot < pos0) { float pmask = i ? cp1 : cp0; s[i] += pmask; s[2 + i] += pmask; }
                else {
                    int c = (int) (slot - pos0);
                    if (!((anc0 >> c) & 1)) s[i] = -INF;
                    if (!((anc8 >> c) & 1)) s[2 + i] = -INF;
                }
            }
        }
        float mx0 = fmaxf(s[0], s[1]), mx8 = fmaxf(s[2], s[3]);
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 2));
        float n0 = fmaxf(m0, mx0), n8 = fmaxf(m8, mx8);
        float u0 = n0 == -INF ? 0.f : n0, u8 = n8 == -INF ? 0.f : n8;
        float al0 = __expf(m0 - u0), al8 = __expf(m8 - u8);
        m0 = n0; m8 = n8;
        float p0 = __expf(s[0] - u0), p1 = __expf(s[1] - u0), p2 = __expf(s[2] - u8), p3 = __expf(s[3] - u8);
        l0 = l0 * al0 + (p0 + p1);
        l8 = l8 * al8 + (p2 + p3);
        unsigned ph0, pl0, ph8, pl8;
        split2(p0, p1, ph0, pl0);
        split2(p2, p3, ph8, pl8);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            O[j][0] *= al0; O[j][1] *= al0; O[j][2] *= al8; O[j][3] *= al8;
            unsigned w0 = word(cv0, j >> 1), w1 = word(cv1, j >> 1);
            unsigned bv = __byte_perm(w0, w1, (j & 1) ? 0x7632 : 0x5410);
            mma8(O[j], ph0, ph8, bv);
            mma8(O[j], pl0, pl8, bv);
        }
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l8 += __shfl_xor_sync(0xffffffffu, l8, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l8 += __shfl_xor_sync(0xffffffffu, l8, 2);
    __shared__ float sm[ANW][16];
    __shared__ float sl[ANW][16];
    __shared__ float sf[ANW][16];
    __shared__ float sO[ANW][16][D];
    if (t == 0) {
        sm[warp][g] = m0; sl[warp][g] = l0;
        sm[warp][g + 8] = m8; sl[warp][g + 8] = l8;
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        int d = (2 * t + i) * 8;
        F4 a = {O[0][i], O[1][i], O[2][i], O[3][i]}, b = {O[4][i], O[5][i], O[6][i], O[7][i]};
        F4 c = {O[0][2 + i], O[1][2 + i], O[2][2 + i], O[3][2 + i]}, e = {O[4][2 + i], O[5][2 + i], O[6][2 + i], O[7][2 + i]};
        *(F4*) (&sO[warp][g][d]) = a; *(F4*) (&sO[warp][g][d + 4]) = b;
        *(F4*) (&sO[warp][g + 8][d]) = c; *(F4*) (&sO[warp][g + 8][d + 4]) = e;
    }
    __syncthreads();
    size_t share = (size_t) unit * ASPLIT + blockIdx.y;
    if (threadIdx.x < 16) {
        int r = threadIdx.x;
        float M = -INF;
        #pragma unroll
        for (int w = 0; w < ANW; w++) M = fmaxf(M, sm[w][r]);
        float L = 0.f;
        #pragma unroll
        for (int w = 0; w < ANW; w++) {
            float f = sm[w][r] == -INF ? 0.f : __expf(sm[w][r] - M);
            sf[w][r] = f;
            L += f * sl[w][r];
        }
        pm[share * 16 + r] = M;
        pl[share * 16 + r] = L;
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 16 * (D / 4); idx += ANW * 32) {
        int r = idx / (D / 4);
        int d4 = (idx % (D / 4)) * 4;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        #pragma unroll
        for (int w = 0; w < ANW; w++) {
            float f = sf[w][r];
            F4 v = *(const F4*) (&sO[w][r][d4]);
            a0 += f * v.a; a1 += f * v.b; a2 += f * v.c; a3 += f * v.d;
        }
        *(F4*) (pO + (share * 16 + r) * D + d4) = F4{a0, a1, a2, a3};
    }
}

// One block of D threads per (unit, row): add up the NPW shares of that row.
__device__ __forceinline__ void attn_sum_d(const float* __restrict__ pm, const float* __restrict__ pl,
                                           const float* __restrict__ pO, wt* __restrict__ o, int unit, int r, int d) {
    size_t first = (size_t) unit * NPW;
    float ms[NPW];
    float M = -INF;
    #pragma unroll
    for (int p = 0; p < NPW; p++) { ms[p] = pm[(first + p) * 16 + r]; M = fmaxf(M, ms[p]); }
    float acc = 0.f, L = 0.f;
    #pragma unroll
    for (int p = 0; p < NPW; p++) {
        float f = ms[p] == -INF ? 0.f : __expf(ms[p] - M);
        acc += f * pO[((first + p) * 16 + r) * D + d];
        L += f * pl[(first + p) * 16 + r];
    }
    o[d] = ST(acc / L);
}
__device__ __forceinline__ void attn_sum(const float* __restrict__ pm, const float* __restrict__ pl,
                                         const float* __restrict__ pO, wt* __restrict__ o, int unit, int r) {
    attn_sum_d(pm, pl, pO, o, unit, r, threadIdx.x);
}

extern "C" __global__ void __launch_bounds__(ANW * 32)
attn_self(const float* qb, const wt* Kc, const wt* Vc, const i64* gi, const float* pad, int layer,
          float* pm, float* pl, float* pO) {
    int g = blockIdx.x / MR, mt = blockIdx.x % MR, b = g / H, h = g % H;
    size_t head = ((size_t) b * NL + layer) * H + h;
    attn_part<true>(qb + ((size_t) g * QR + mt * 16) * D, Kc + head * TC * D, Vc + head * TC * D, gi, pad + (size_t) b * TC,
                    (int) (gi[0] + R), blockIdx.x, mt * 16, pm, pl, pO);
}
extern "C" __global__ void attn_self_sum(const float* pm, const float* pl, const float* pO, wt* o) {
    int g = blockIdx.x, r = blockIdx.y, b = g / H, h = g % H;
    attn_sum(pm, pl, pO, o + ((size_t) b * R + r) * HD + h * D, g * MR + r / 16, r % 16);
}
extern "C" __global__ void __launch_bounds__(ANW * 32)
attn_cross(const float* q2, const wt* cK, const wt* cV, const i64* gi, int layer, float* pm, float* pl, float* pO) {
    int h = blockIdx.x % H, mt = blockIdx.x / H;
    size_t head = (size_t) layer * H + h;
    attn_part<false>(q2 + ((size_t) h * 32 + mt * 16) * D, cK + head * SE * D, cV + head * SE * D, gi, nullptr,
                     SE, NB * H * MR + blockIdx.x, 0, pm, pl, pO);
}
extern "C" __global__ void attn_cross_sum(const float* pm, const float* pl, const float* pO, wt* o) {
    int h = blockIdx.x % H, mt = blockIdx.x / H, r = blockIdx.y;
    if (mt * 16 + r >= NROWS) return;
    attn_sum(pm, pl, pO, o + ((size_t) mt * 16 + r) * HD + h * D, NB * H * MR + blockIdx.x, r);
}

// ---- the prompt pass (fp16 storage): many rows, so the projections are cuBLAS calls; these
// kernels do the rest, with the residual stream in fp32.
// x += bias (when given), then xh = fp16(RMSNorm(x)) (the weight is folded into the next projection).
extern "C" __global__ void pf_norm(float* x, const wt* bias, wt* xh, int rows, float eps) {
    int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    F4* xr = (F4*) (x + (size_t) r * DM);
    F4 v[DM / 128];
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) v[i] = xr[lane + 32 * i];
    if (bias) {
        #pragma unroll
        for (int i = 0; i < DM / 128; i++) {
            int at = 4 * (lane + 32 * i);
            v[i].a += LD(bias[at]); v[i].b += LD(bias[at + 1]); v[i].c += LD(bias[at + 2]); v[i].d += LD(bias[at + 3]);
            xr[lane + 32 * i] = v[i];
        }
    }
    float a = 0.f;
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) a += v[i].a * v[i].a + v[i].b * v[i].b + v[i].c * v[i].c + v[i].d * v[i].d;
    for (int k = 16; k > 0; k >>= 1) a += __shfl_xor_sync(0xffffffffu, a, k);
    float sc = rsqrtf(a / DM + eps);
    unsigned* hr = (unsigned*) (xh + (size_t) r * DM);
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) {
        int at = 2 * (lane + 32 * i);
        hr[at] = (unsigned) ST(v[i].a * sc) | ((unsigned) ST(v[i].b * sc) << 16);
        hr[at + 1] = (unsigned) ST(v[i].c * sc) | ((unsigned) ST(v[i].d * sc) << 16);
    }
}
// qkv (rows = B*P, 3 HD) fp32 + bias: rotary embedding at each row's position; q to (B, H, P, D),
// k and v into the caches at slots 0 .. P-1. A thread per (row, head, j < D/2): the pair j, j + D/2.
extern "C" __global__ void pf_rope(const float* qkv, const wt* bias, const float* cosT, const float* sinT, wt* q,
                                   wt* Kc, wt* Vc, int layer, int P) {
    int n = blockIdx.y, b = n / P, p = n % P;
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= H * (D / 2)) return;
    int h = u / (D / 2), j = u % (D / 2);
    const float* row = qkv + (size_t) n * 3 * HD;
    int e0 = h * D + j, e1 = e0 + D / 2;
    float c0 = cosT[p * D + j], s0 = sinT[p * D + j], c1 = cosT[p * D + j + D / 2], s1 = sinT[p * D + j + D / 2];
    float q0 = row[e0] + LD(bias[e0]), q1 = row[e1] + LD(bias[e1]);
    float k0 = row[HD + e0] + LD(bias[HD + e0]), k1 = row[HD + e1] + LD(bias[HD + e1]);
    float v0 = row[2 * HD + e0] + LD(bias[2 * HD + e0]), v1 = row[2 * HD + e1] + LD(bias[2 * HD + e1]);
    size_t qo = (((size_t) b * H + h) * P + p) * D;
    q[qo + j] = ST(q0 * c0 + q1 * s0);
    q[qo + j + D / 2] = ST(q1 * c1 + q0 * s1);
    size_t ko = ((((size_t) b * NL + layer) * H + h) * TC + p) * D;
    Kc[ko + j] = ST(k0 * c0 + k1 * s0);
    Kc[ko + j + D / 2] = ST(k1 * c1 + k0 * s1);
    Vc[ko + j] = ST(v0);
    Vc[ko + j + D / 2] = ST(v1);
}
// y (B*P, HD) fp32 + bias -> (B, H, P, D) storage type (the cross-attention queries).
extern "C" __global__ void pf_heads(const float* y, const wt* bias, wt* q, int P) {
    int n = blockIdx.y, b = n / P, p = n % P;
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= HD) return;
    q[(((size_t) b * H + e / D) * P + p) * D + e % D] = ST(y[(size_t) n * HD + e] + LD(bias[e]));
}
// out = gelu(f + bias) over (rows, FC), as the next projection's input.
extern "C" __global__ void pf_gelu(const float* f, const wt* bias, wt* out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = f[i] + LD(bias[i % FC]);
    out[i] = ST(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));
}

// Norm scales of all rows in one block, a warp per row: h = x * rsqrt(mean(x^2) + eps).
extern "C" __global__ void scale_rows_w(const float* x, wt* h, float eps) {
    int r = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const F4* xr = (const F4*) (x + (size_t) r * DM);
    F4 v[DM / 128];
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) v[i] = xr[lane + 32 * i];
    float a = 0.f;
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) a += v[i].a * v[i].a + v[i].b * v[i].b + v[i].c * v[i].c + v[i].d * v[i].d;
    for (int k = 16; k > 0; k >>= 1) a += __shfl_xor_sync(0xffffffffu, a, k);
    float sc = rsqrtf(a / DM + eps);
    wt* hr = h + (size_t) r * DM;
    #pragma unroll
    for (int i = 0; i < DM / 128; i++) {
        int at = 4 * (lane + 32 * i);
        hr[at] = ST(v[i].a * sc); hr[at + 1] = ST(v[i].b * sc); hr[at + 2] = ST(v[i].c * sc); hr[at + 3] = ST(v[i].d * sc);
    }
}

'''


class _Eager:
    """Stand-in for a captured graph where CUDA graphs do not exist (tests on other devices)."""

    def __init__(self, fn):
        self.fn = fn

    def replay(self):
        self.fn()


class TreeDecoder:
    """Cache, static buffers and captured rounds for a fixed number of streams (1, or 2 with guidance)."""

    def __init__(self, model, streams: int, precision: str = "fp32"):
        dev = _target_device(model)
        # "fp16" on a GPU without tensor cores: half precision only for what a round streams
        # through, the projections' weights and the attention caches (see gemm_s). The arithmetic,
        # the prompt pass and every other operand stay in fp32.
        self.mixed = (precision == "fp16" and dev.type == "cuda" and not _tc_capable(dev) and _USE_KERNELS
                      and _env("TREE_SOFT", "1") != "0")
        self.w = w = _weights(model, "fp32" if self.mixed else precision)
        self.mix_w = self.mixed and "w" in _env("TREE_MIXED_PARTS", "wc")     # (for measurements: one without the other)
        self.mix_c = self.mixed and "c" in _env("TREE_MIXED_PARTS", "wc")
        self.cdtype = torch.float16 if self.mix_c else w.dtype     # storage type of the attention caches
        self.B = B = streams
        self.use_graphs = dev.type == "cuda"
        self.use_kernels = self.use_graphs and _USE_KERNELS
        self.cap = w.max_positions
        # Self-attention keys (rotated) and values: (streams, layers, heads, slots, head_dim).
        self.K = torch.zeros((B, w.n, w.H, self.cap, w.D), dtype=self.cdtype, device=dev)
        self.V = torch.zeros_like(self.K)
        self.cK = self.cV = None                 # (layers, heads, S, head_dim), set per window
        self.pad_mask = torch.zeros((B, self.cap), dtype=torch.float32, device=dev)
        self.pos = 0

        # Host -> device per round: gi = [pos0, commit count, commit base, tokens, depths, last time
        # tokens, mask-active flags, ancestor bit masks, commit source slots]; gf = [uniforms, guidance scale].
        R, C = _MAX_ROWS, _MAX_CHAIN
        self.o_tok, self.o_dep, self.o_ts, self.o_act, self.o_anc = 3, 3 + R, 3 + 2 * R, 3 + 3 * R, 3 + 4 * R
        self.o_src = 3 + 5 * R
        self.o_last = self.o_src + C             # prompt pass: index of the prompt's last token
        self.o_scale = R
        pin = dev.type == "cuda"
        self.hi = torch.zeros(self.o_last + 1, dtype=torch.int64, pin_memory=pin)
        # Prompt pass inputs: token ids and validity, right-padded to the captured length.
        self.h_ids = torch.zeros((B, self.cap), dtype=torch.int64, pin_memory=pin)
        self.h_valid = torch.ones((B, self.cap), dtype=torch.bool, pin_memory=pin)
        self.g_ids, self.g_valid = self.h_ids.to(dev), self.h_valid.to(dev)
        self.g_enc = None                        # (S, d) encoder states of the window
        self._prefills: dict = {}
        self.hf = torch.zeros(R + 1, dtype=torch.float32, pin_memory=pin)
        self.hout = torch.zeros(R, dtype=torch.int64, pin_memory=pin)
        self.hi_np, self.hf_np, self.hout_np = self.hi.numpy(), self.hf.numpy(), self.hout.numpy()
        self.gi = self.hi.to(dev)
        self.gf = self.hf.to(dev)
        self.out = torch.zeros(R, dtype=torch.int64, device=dev)          # sampled token, or -1: redraw on the host
        self.out_s = torch.zeros((R, w.vocab), dtype=torch.float32, device=dev)   # processed scores of every row
        self.ar = torch.arange(self.cap, device=dev)
        self.vocab_ids = torch.arange(w.vocab, device=dev)
        self.neg_inf = torch.tensor(-float("inf"), dtype=torch.float32, device=dev)
        self.zero = torch.tensor(0.0, dtype=torch.float32, device=dev)
        if self.use_kernels:
            try:
                from . import cukern
                self.gemm = cukern.Gemm()
                cukern.Module('extern "C" __global__ void probe(float* x) { x[0] = 0.f; }')
            except Exception as e:      # no runtime compiler, an unusual driver, ...
                print(f"Tree decoder: custom kernels are unavailable ({e}); using PyTorch operations for the rounds.")
                self.use_kernels = False
        if self.use_kernels:
            N, HD, QR, QN = B * R, w.H * w.D, R, B * R           # R is a multiple of 4 here
            nseg = self.cap // 64
            f32 = dict(dtype=torch.float32, device=dev)
            wt = dict(dtype=w.dtype, device=dev)
            self.x = torch.zeros((N, w.d), **f32)                # residual stream
            self.h = torch.zeros((N, w.d), **wt)                 # normalised rows, a projection's input
            self.o = torch.zeros((N, HD), **wt)                  # attention output, a projection's input
            self.fa = torch.zeros((N, w.fc_dim), **wt)           # gelu output, a projection's input
            self.qkv = torch.zeros((N, 3 * HD), **f32)           # projection outputs
            self.y = torch.zeros((N, w.d), **f32)
            self.f = torch.zeros((N, w.fc_dim), **f32)
            self.logits = torch.zeros((N, w.vocab_pad), **f32)
            self.qT = torch.zeros(B * HD * QR, **f32)
            self.q2T = torch.zeros(HD * QN, **f32)
            self.Ss = torch.zeros(B * w.H * self.cap * QR, **f32)
            self.part_s = torch.zeros(B * w.H * nseg * QR * w.D, **f32)
            self.stat_s = torch.zeros(B * w.H * nseg * 2 * QR, **f32)
            self.Sc = self.part_c = self.stat_c = None           # allocated with the cross cache
            self.cos32, self.sin32 = w.cos.float().contiguous(), w.sin.float().contiguous()
        cap = torch.cuda.get_device_capability(dev) if dev.type == "cuda" else (0, 0)
        self.use_tc = self.use_kernels and w.half and w.D == 64 and _tc_capable(dev)
        if self.use_tc:
            self.xh = torch.zeros((B * R, w.d), dtype=w.dtype, device=dev)             # fp16 copy of the residual stream
            self.nacc = torch.zeros((2, 32), dtype=torch.int64, device=dev)            # its row sums of squares (fixed point)
            self.qtc = torch.zeros((B * w.H, 32, w.D), dtype=torch.float32, device=dev)   # self-attention queries
            self.q2tc = torch.zeros((w.H, 32, w.D), dtype=torch.float32, device=dev)      # cross-attention queries
            units = 2 * B * w.H + 2 * w.H        # self-attention (group, row tile), then cross-attention (head, row tile)
            self.sh = _tc_shape(dev)
            npw = self.sh["ASPLIT"]
            self.att_m = torch.zeros(units * npw * 16, dtype=torch.float32, device=dev)
            self.att_l = torch.zeros_like(self.att_m)
            self.att_o = torch.zeros(units * npw * 16 * w.D, dtype=torch.float32, device=dev)
        self.row_sizes, self.max_rows, self.floor, self.branch = (
            _TREE_TC if self.use_tc else _TREE_MIXED if self.mixed else _TREE_PLAIN)
        # The projections of the other rounds: kernels of our own (gemm_s) where the model's sizes
        # suit them, else cuBLAS.
        HD_ = w.H * w.D
        self.use_soft = (self.use_kernels and not self.use_tc and _env("TREE_SOFT", "1") != "0" and w.D == 64
                         and w.d % 384 == 0 and w.fc_dim % 384 == 0 and HD_ == w.d and w.vocab_pad % 64 == 0
                         and B * self.max_rows <= 32)
        if self.mixed and not self.use_soft:     # no kernels for it after all: plain fp32
            self.mixed, self.mix_w, self.mix_c, self.cdtype = False, False, False, w.dtype
            self.row_sizes, self.max_rows, self.floor, self.branch = _TREE_PLAIN
            self.K, self.V = self.K.to(w.dtype), self.V.to(w.dtype)
        self.use_soft_pf = (self.use_soft and not w.half and not _tc_capable(dev) and w.d % 128 == 0
                            and w.fc_dim % 128 == 0 and HD_ == w.d and w.D == 64 and _env("TREE_SOFT_PF", "1") != "0")
        self._pf_mod = None
        if self.use_soft:
            self.tiles = _soft_tiles(w, self.mix_w)
            f32 = dict(dtype=torch.float32, device=dev)
            self.ht = torch.zeros(w.d * 32, **f32)               # a projection's input, (inputs, rows)
            self.ot = torch.zeros(HD_ * 32, **f32)
            self.fat = torch.zeros(w.fc_dim * 32, **f32)
            self.pq = torch.zeros(4 * 32 * 3 * HD_, **f32)       # a projection's result per stretch of inputs
            self.py = torch.zeros(16 * 32 * w.d, **f32)
            self.pf = torch.zeros(4 * 32 * w.fc_dim, **f32)
            self.pl = torch.zeros(4 * 32 * w.vocab_pad, **f32)
        if (self.use_tc and self.B == 1 and cap >= (8, 0) and _env("TREE_WIDE", "0") == "1"
                and "TREE_ROW_SIZES" not in os.environ and "TREE_MAX_ROWS" not in os.environ):
            self.row_sizes, self.max_rows, self.floor, self.branch = _TREE_TC_WIDE
        self._was_masked = False
        self._modules: dict = {}
        self._graphs: dict = {}
        self._pool = None
        self._warm = False
        self._bias: dict = {}
        self._guessers: dict = {}

    # ---- pieces of the network -------------------------------------------
    def _rms(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.w.eps)).to(self.w.dtype)

    def _attend(self, q, k, v, mask=None, causal=False):
        """softmax(q @ k^T) @ v; q carries the scale. mask: bool, True = may attend."""
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, scale=1.0)

    # ---- prompt pass -------------------------------------------------------
    def _set_window(self, S: int):
        """(Re)allocate what depends on the encoder length."""
        w = self.w
        if self.cK is not None and self.cK.shape[2] == S:
            return
        if S % 64:
            raise RuntimeError("the tree decoder needs an encoder length that is a multiple of 64")
        self.cK = torch.empty((w.n, w.H, S, w.D), dtype=self.cdtype, device=w.device)
        self.cV = torch.empty_like(self.cK)
        self.g_enc = torch.zeros((S, w.d), dtype=w.dtype, device=w.device)
        if self.use_kernels:
            QN = self.B * _MAX_ROWS
            self.Sc = torch.zeros(w.H * S * QN, dtype=torch.float32, device=w.device)
            self.part_c = torch.zeros(w.H * (S // 64) * QN * w.D, dtype=torch.float32, device=w.device)
            self.stat_c = torch.zeros(w.H * (S // 64) * 2 * QN, dtype=torch.float32, device=w.device)
        self._graphs.clear()                     # captured graphs reference the old buffers
        self._prefills.clear()
        self._modules.clear()

    def _prefill_math(self, ids, valid, enc, last=None):
        """The prompt pass. ids: (B, P) prompts; valid: (B, P) bool or None (nothing hidden);
        enc: (S, d) encoder states in the storage type; last: index tensor of the position whose
        logits are wanted (default: the final one). Fills the caches for all P positions and
        returns (B, vocab) fp32 logits."""
        w = self.w
        B, P = ids.shape
        n, H, D = w.n, w.H, w.D
        S = enc.shape[0]
        ckv = torch.addmm(w.ckv_b, enc, w.ckv_w).view(S, n, 2, H, D)
        self.cK.copy_(ckv[:, :, 0].permute(1, 2, 0, 3))
        self.cV.copy_(ckv[:, :, 1].permute(1, 2, 0, 3))
        ck, cv = self.cK, self.cV
        if self.cdtype != w.dtype:            # the prompt's own rows attend in the weights' type
            ck, cv = ck.to(w.dtype), cv.to(w.dtype)

        x = w.embed[ids]                                                   # (B, P, d)
        cos, sin = w.cos[:P], w.sin[:P]
        mask = None
        if valid is not None:
            # Hidden keys are hidden; a hidden query keeps itself so that its row stays finite.
            causal = torch.ones((P, P), dtype=torch.bool, device=w.device).tril_()
            eye = torch.eye(P, dtype=torch.bool, device=w.device)
            mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]   # (B, 1, P, P)
        for i, L in enumerate(w.layers):
            qkv = F.linear(self._rms(x), L.qkv_w, L.qkv_b).view(B, P, 3, H, D).permute(2, 0, 3, 1, 4)
            qk = qkv[:2]
            qk = qk * cos + qk[..., w.perm] * sin
            q, k, v = qk[0], qk[1], qkv[2]                                 # (B, H, P, D)
            o = self._attend(q, k, v, mask, causal=mask is None)
            self.K[:, i, :, :P] = k
            self.V[:, i, :, :P] = v
            x = x + F.linear(o.transpose(1, 2).reshape(B, P, H * D), L.sa_o_w, L.sa_o_b)

            q = F.linear(self._rms(x), L.ca_q_w, L.ca_q_b).view(B, P, H, D).transpose(1, 2)
            o = self._attend(q, ck[i].expand(B, -1, -1, -1), cv[i].expand(B, -1, -1, -1))
            x = x + F.linear(o.transpose(1, 2).reshape(B, P, H * D), L.ca_o_w, L.ca_o_b)

            x = x + F.linear(F.gelu(F.linear(self._rms(x), L.fc1_w, L.fc1_b)), L.fc2_w, L.fc2_b)
        h = self._rms(x[:, -1] if last is None else x.index_select(1, last).squeeze(1))
        if self.use_kernels:          # fp32 logits from the storage-type operands
            logits = torch.empty((B, w.vocab_pad), dtype=torch.float32, device=w.device)
            self.gemm(w.proj_wp, h.contiguous(), logits)
            return logits[:, :w.vocab]
        return F.linear(h, w.proj_w).float()

    def _prefill_math_tc(self, ids, valid, enc, last=None):
        """The prompt pass with the round kernels' numerics: the residual stream in fp32, every
        projection summed in fp32 (cuBLAS, fp16 operands), norms/rotary/GELU in fused kernels."""
        w, gemm = self.w, self.gemm
        B, P = ids.shape
        n, H, D, d, FC = w.n, w.H, w.D, w.d, w.fc_dim
        HD, rows, S = H * D, B * P, enc.shape[0]
        k = self._module(self.row_sizes[0]).kernel
        ckv = torch.addmm(w.ckv_b, enc, w.ckv_w).view(S, n, 2, H, D)
        self.cK.copy_(ckv[:, :, 0].permute(1, 2, 0, 3))
        self.cV.copy_(ckv[:, :, 1].permute(1, 2, 0, 3))
        dev, f32 = w.device, torch.float32
        x = w.embed[ids].reshape(rows, d).float()
        xh = torch.empty((rows, d), dtype=w.dtype, device=dev)
        qkv = torch.empty((rows, 3 * HD), dtype=f32, device=dev)
        q = torch.empty((B, H, P, D), dtype=w.dtype, device=dev)
        y = torch.empty((rows, HD), dtype=f32, device=dev)
        f = torch.empty((rows, FC), dtype=f32, device=dev)
        fh = torch.empty((rows, FC), dtype=w.dtype, device=dev)
        mask = None
        if valid is not None:
            # Hidden keys are hidden; a hidden query keeps itself so that its row stays finite.
            causal = torch.ones((P, P), dtype=torch.bool, device=dev).tril_()
            eye = torch.eye(P, dtype=torch.bool, device=dev)
            mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]   # (B, 1, P, P)
        nblk = -(-rows // 8)
        pending = None                     # the last residual projection's bias, added by the next norm
        for i, L in enumerate(w.layers):
            k("pf_norm")((nblk,), (256,), x, pending, xh, rows, w.eps)
            gemm(L.qkv_w, xh, qkv)
            k("pf_rope")((-(-(H * D // 2) // 128), rows), (128,), qkv, L.qkv_b, self.cos32, self.sin32, q,
                         self.K, self.V, i, P)
            o = self._attend(q, self.K[:, i, :, :P], self.V[:, i, :, :P], mask, causal=mask is None)
            gemm(L.sa_o_w, o.transpose(1, 2).reshape(rows, HD).contiguous(), x, accumulate=True)
            k("pf_norm")((nblk,), (256,), x, L.sa_o_b, xh, rows, w.eps)
            gemm(L.ca_q_w, xh, y)
            k("pf_heads")((-(-HD // 256), rows), (256,), y, L.ca_q_b, q, P)
            o = self._attend(q, self.cK[i].expand(B, -1, -1, -1), self.cV[i].expand(B, -1, -1, -1))
            gemm(L.ca_o_w, o.transpose(1, 2).reshape(rows, HD).contiguous(), x, accumulate=True)
            k("pf_norm")((nblk,), (256,), x, L.ca_o_b, xh, rows, w.eps)
            gemm(L.fc1_w, xh, f)
            k("pf_gelu")((-(-(rows * FC) // 256),), (256,), f, L.fc1_b, fh, rows * FC)
            gemm(L.fc2_w, fh, x, accumulate=True)
            pending = L.fc2_b
        # the rows whose logits are wanted: the final norm, then the vocabulary projection
        idx = torch.arange(B, device=dev) * P + ((P - 1) if last is None else last)
        xl = x.index_select(0, idx).contiguous()
        hl = torch.empty((B, d), dtype=w.dtype, device=dev)
        k("pf_norm")((1,), (256,), xl, pending, hl, B, w.eps)
        logits = torch.empty((B, w.vocab_pad), dtype=f32, device=dev)
        gemm(w.proj_wp, hl, logits)
        return logits[:, :w.vocab]

    def _pf_module(self):
        if self._pf_mod is None:
            from . import cukern
            w = self.w
            defines = dict(H=w.H, D=w.D, NL=w.n, TC=self.cap, DM=w.d)
            if self.mix_c:
                defines["C16"] = 1
            self._pf_mod = cukern.Module(_PF_SOFT_KERNELS + _SGEMM_128_SRC, defines)
        return self._pf_mod

    def _prefill_math_soft(self, ids, valid, enc, last=None):
        """Exact-fp32 prompt pass for non-TC CUDA GPUs: torch.addmm for the wide ckv projection,
        sgemm_128x128 with fused bias / residual / GELU for the layer projections, and fused
        norm / RoPE / head-transpose kernels."""
        w = self.w
        B, P = ids.shape
        n, H, D, d, FC = w.n, w.H, w.D, w.d, w.fc_dim
        HD, rows, S = H * D, B * P, enc.shape[0]
        dev, f32 = w.device, torch.float32
        k = self._pf_module().kernel
        ckv = torch.addmm(w.ckv_b, enc, w.ckv_w)
        ck32 = torch.empty((n, H, S, D), dtype=f32, device=dev) if self.mix_c else None
        cv32 = torch.empty((n, H, S, D), dtype=f32, device=dev) if self.mix_c else None
        k("pf_ckv_split")((S, n * H), (D,), ckv, self.cK, self.cV, ck32, cv32, S)
        ck, cv = (ck32, cv32) if self.mix_c else (self.cK, self.cV)

        x = w.embed[ids].reshape(rows, d).contiguous()
        xh = torch.empty((rows, d), dtype=f32, device=dev)
        qkv = torch.empty((rows, 3 * HD), dtype=f32, device=dev)
        q = torch.empty((B, H, P, D), dtype=f32, device=dev)
        kf = torch.empty((B, H, P, D), dtype=f32, device=dev) if self.mix_c else None
        vf = torch.empty((B, H, P, D), dtype=f32, device=dev) if self.mix_c else None
        y = torch.empty((rows, HD), dtype=f32, device=dev)
        f = torch.empty((rows, FC), dtype=f32, device=dev)
        mask = None
        if valid is not None:
            causal = torch.ones((P, P), dtype=torch.bool, device=dev).tril_()
            eye = torch.eye(P, dtype=torch.bool, device=dev)
            mask = (causal[None] & (valid[:, None, :] | eye[None]))[:, None]
        nblk = -(-rows // 8)
        gm = -(-rows // 128)
        for i, L in enumerate(w.layers):
            k("pf_norm_f32")((nblk,), (256,), x, xh, rows, w.eps)
            k("sgemm_128x128")((gm, 3 * HD // 128), (256,), xh, L.qkv_w, L.qkv_b, qkv, rows, 3 * HD, d, 0)
            k("pf_rope_soft")((-(-(H * D // 2) // 128), rows), (128,), qkv, self.cos32, self.sin32, q, kf, vf,
                              self.K, self.V, i, P)
            o = self._attend(q, kf if self.mix_c else self.K[:, i, :, :P],
                             vf if self.mix_c else self.V[:, i, :, :P], mask, causal=mask is None)
            oa = o.transpose(1, 2).reshape(rows, HD).contiguous()
            k("sgemm_128x128")((gm, d // 128), (256,), oa, L.sa_o_w, L.sa_o_b, x, rows, d, HD, 1)

            k("pf_norm_f32")((nblk,), (256,), x, xh, rows, w.eps)
            k("sgemm_128x128")((gm, HD // 128), (256,), xh, L.ca_q_w, L.ca_q_b, y, rows, HD, d, 0)
            k("pf_heads_f32")((-(-HD // 256), rows), (256,), y, q, P)
            o = self._attend(q, ck[i].expand(B, -1, -1, -1), cv[i].expand(B, -1, -1, -1))
            oa = o.transpose(1, 2).reshape(rows, HD).contiguous()
            k("sgemm_128x128")((gm, d // 128), (256,), oa, L.ca_o_w, L.ca_o_b, x, rows, d, HD, 1)

            k("pf_norm_f32")((nblk,), (256,), x, xh, rows, w.eps)
            k("sgemm_128x128")((gm, FC // 128), (256,), xh, L.fc1_w, L.fc1_b, f, rows, FC, d, 2)
            k("sgemm_128x128")((gm, d // 128), (256,), f, L.fc2_w, L.fc2_b, x, rows, d, FC, 1)
        idx = torch.arange(B, device=dev) * P + ((P - 1) if last is None else last)
        xl = x.index_select(0, idx).contiguous()
        hl = torch.empty((B, d), dtype=f32, device=dev)
        k("pf_norm_f32")((1,), (256,), xl, hl, B, w.eps)
        logits = torch.empty((B, w.vocab_pad), dtype=f32, device=dev)
        self.gemm(w.proj_wp, hl, logits)
        return logits[:, :w.vocab]

    def _start_window(self, P: int):
        self.pos = P
        # Nothing to commit before the first round.
        self.hi_np[1], self.hi_np[2] = 0, P
        self.hi_np[self.o_src:self.o_src + _MAX_CHAIN] = [min(P + j, self.cap - 1) for j in range(_MAX_CHAIN)]

    def prefill(self, ids: torch.Tensor, valid: torch.Tensor | None, enc: torch.Tensor):
        """Eager prompt pass (tools and tests). ids: (B, P) prompts, left-padded to a common
        length; valid: (B, P) bool or None (no padding); enc: (S, d). Fills the caches and returns
        the (B, vocab) fp32 logits of the next position."""
        self._set_window(enc.shape[0])
        if valid is not None and bool(valid.all()):
            valid = None
        math = self._prefill_math_tc if self.use_tc else self._prefill_math_soft if self.use_soft_pf else self._prefill_math
        logits = math(ids, valid, enc.to(self.w.dtype))
        self.pad_mask.zero_()
        if valid is not None:
            self.pad_mask[:, :ids.shape[1]].masked_fill_(~valid, -float("inf"))
        self._start_window(ids.shape[1])
        return logits

    def _prefill_round(self, spec, P: int, masked: bool):
        """Captured prompt pass: reads g_ids / g_valid / g_enc and the first row's sampling inputs
        from gi / gf, fills the caches and draws the first token into out / out_s."""
        if self.use_kernels:       # host -> device inputs inside the graph (see pull_args)
            kern = self._module(self.row_sizes[0]).kernel
            n_ids = self.h_ids.numel()
            kern("pull_prompt")((-(-n_ids // 256),), (256,), self.h_ids, self.g_ids, self.h_valid, self.g_valid, n_ids)
            kern("pull_args")((1,), (256,), self.hi, self.gi, self.hi.numel(), self.hf, self.gf, self.hf.numel())
        valid = self.g_valid[:, :P] if masked else None
        math = self._prefill_math_tc if self.use_tc else self._prefill_math_soft if self.use_soft_pf else self._prefill_math
        logits = math(self.g_ids[:, :P], valid, self.g_enc, self.gi[self.o_last:self.o_last + 1])
        self.pad_mask.copy_(torch.where(self.g_valid, self.zero, self.neg_inf))
        if self.B > 1:
            logits = logits[1:] + (logits[:1] - logits[1:]) * self.gf[self.o_scale:self.o_scale + 1]
        tok, s = self._draw(spec, logits, self.gi[self.o_ts:self.o_ts + 1], self.gi[self.o_act:self.o_act + 1] != 0,
                            self.gf[0:1])
        self.out[:1].copy_(tok)
        self.out_s[:1].copy_(s)
        if self.use_kernels:
            self._module(self.row_sizes[0]).kernel("push_out")((1,), (32,), self.out, self.hout, 1)

    def first_token(self, spec, ids: torch.Tensor, valid: torch.Tensor, enc: torch.Tensor, mono, u: float, scale: float):
        """Prompt pass and the draw of the first token, as one replay. ids, valid: (B, P) on the
        host; enc: (S, d) on the device. -> (token or -1, its processed scores row)."""
        P = ids.shape[1]
        self._set_window(enc.shape[0])
        masked = not bool(valid.all())
        # The pass is captured for a few prompt lengths: the prompt is padded on the right, which
        # causal attention keeps from touching the real positions.
        Pp = min(-(-P // _PROMPT_STEP) * _PROMPT_STEP, self.cap)
        self.h_ids[:, :P] = ids
        self.h_ids[:, P:Pp] = 0
        self.h_valid[:, :P] = valid
        self.h_valid[:, P:] = True
        hi, hf = self.hi_np, self.hf_np
        hi[self.o_last] = P - 1
        hi[self.o_ts], hi[self.o_act] = mono.last, mono.active
        hf[0], hf[self.o_scale] = u, scale
        self._start_window(P)
        key = (spec, Pp, masked)
        g = self._prefills.get(key)
        if g is None:
            t0 = time.perf_counter()
            fn = lambda: self._prefill_round(spec, Pp, masked)
            if not self.use_graphs:
                g = _Eager(fn)
            else:
                if spec.timeshift_bias != 0:
                    self._bias_vector(spec)
                if self.use_kernels:
                    self._module(self.row_sizes[0])
                if self.use_soft_pf:
                    self._pf_module()
                self.gi.copy_(self.hi)
                self.g_ids.copy_(self.h_ids)
                self.g_valid.copy_(self.h_valid)
                self.g_enc.copy_(enc)
                fn()                             # warm-up: runs for real, and harmlessly so
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._pool):
                    fn()
                if self._pool is None:
                    self._pool = g.pool()
            self._prefills[key] = g
            stats["captures"] += 1
            stats["capture_s"] += time.perf_counter() - t0
        self.g_enc.copy_(enc)
        if self.use_kernels:          # the graph pulls ids, flags and arguments and pushes the token itself
            g.replay()
            self.stream_sync()
            return int(self.hout_np[0])
        self.g_ids[:, :Pp].copy_(self.h_ids[:, :Pp], non_blocking=True)
        if masked or self._was_masked:
            self.g_valid.copy_(self.h_valid, non_blocking=True)
        self._was_masked = masked
        self.gi.copy_(self.hi, non_blocking=True)
        self.gf.copy_(self.hf, non_blocking=True)
        g.replay()
        self.hout.copy_(self.out)
        return int(self.hout_np[0])

    # ---- sampling ------------------------------------------------------------
    def _process(self, spec, logits, last_ts, active):
        """The logits processors of server.build_logits_processors for R rows at once."""
        ids = self.vocab_ids
        # MonotonicTimeShiftLogitsProcessor: time cannot go backwards.
        s = torch.where((ids >= spec.ts_lo) & (ids < last_ts[:, None]) & active[:, None], self.neg_inf, logits)
        if spec.timeshift_bias != 0:                     # TimeshiftBias
            s = s + self._bias_vector(spec)
        s = s / spec.temperature                         # TemperatureLogitsWarper
        if spec.lookback is not None:                    # LookbackBiasLogitsWarper (time-first)
            lb_start, lb_end, ts_end, eos = spec.lookback
            time_mass = torch.logsumexp(s[:, lb_start:ts_end], dim=-1, keepdim=True)
            allowed = s[:, lb_end:ts_end]
            allowed_mass = torch.logsumexp(allowed, dim=-1, keepdim=True)
            has = torch.isfinite(allowed_mass)
            shift = torch.where(has, time_mass - allowed_mass, self.zero)
            eos_new = torch.where(has, s[:, eos:eos + 1], torch.logaddexp(s[:, eos:eos + 1], time_mass))
            s = torch.cat([s[:, :lb_start], self.neg_inf.expand(s.shape[0], lb_end - lb_start),
                           allowed + shift, s[:, ts_end:]], dim=1)
            s = torch.where(ids == eos, eos_new, s)
        return s

    def _bias_vector(self, spec):
        key = (spec.timeshift_bias, spec.bias_lo, spec.bias_hi)
        if key not in self._bias:                        # created outside any capture (see round_graph)
            b = torch.zeros(self.w.vocab, dtype=torch.float32, device=self.w.device)
            b[spec.bias_lo:spec.bias_hi] = spec.timeshift_bias
            self._bias[key] = b
        return self._bias[key]

    def _draw(self, spec, logits, last_ts, active, u):
        """-> (token per row, or -1 where the host must redraw; processed scores).
        Inverse CDF over the nucleus with the row's uniform, as compiled_decode._sample
        followed by a draw would give."""
        s = self._process(spec, logits, last_ts, active)
        return self._pick(spec, s, u), s

    def _pick(self, spec, s, u):
        """Nucleus draw from processed scores (R, vocab) with uniforms u (R,)."""
        if not spec.do_sample:
            return s.argmax(dim=-1)
        fits = None
        if spec.top_k <= 0 and s.shape[-1] <= 4096 and _TOPK >= s.shape[-1]:
            # Up to 4096 entries PyTorch sorts in one kernel, faster than it selects a top-k:
            # the whole vocabulary, exactly as compiled_decode._sample has it.
            vals, idx = torch.sort(s, descending=True, dim=-1)
            p = torch.softmax(vals, dim=-1)
            if 0 < spec.top_p < 1.0:
                cum = p.cumsum(dim=-1)
                before = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], dim=1)
                p = torch.where(before <= spec.top_p, p, self.zero)
            c = p.cumsum(dim=-1)
            hit = c > u[:, None] * c[:, -1:]
            return idx.gather(1, hit.to(torch.int8).argmax(dim=-1, keepdim=True)).squeeze(1)
        k = min(_TOPK, s.shape[-1]) if spec.top_k <= 0 else min(spec.top_k, s.shape[-1])
        vals, idx = torch.topk(s, k, dim=-1, sorted=True)
        if spec.top_k > 0:
            p = torch.softmax(vals, dim=-1)              # top-k renormalises over the kept tokens
        else:
            p = torch.exp(vals - torch.logsumexp(s, dim=-1, keepdim=True))
        if 0 < spec.top_p < 1.0:
            cum = p.cumsum(dim=-1)
            before = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], dim=1)
            p = torch.where(before <= spec.top_p, p, self.zero)
            if spec.top_k <= 0 and k < s.shape[-1]:
                fits = cum[:, -1] > spec.top_p           # the nucleus ends inside the top-k
        elif spec.top_k <= 0 and k < s.shape[-1]:
            fits = torch.zeros_like(u, dtype=torch.bool)  # no truncation at all: the host draws
        c = p.cumsum(dim=-1)
        hit = c > u[:, None] * c[:, -1:]
        tok = idx.gather(1, hit.to(torch.int8).argmax(dim=-1, keepdim=True)).squeeze(1)
        if fits is not None:
            tok = torch.where(fits, tok, torch.full_like(tok, -1))
        return tok

    @staticmethod
    def exact_draw(spec, s_row: torch.Tensor, u: float) -> int:
        """Host version of _pick for one row of processed scores, over the whole vocabulary."""
        s = s_row.to("cpu", torch.float32)
        if not spec.do_sample:
            return int(s.argmax())
        if spec.top_k > 0:
            kth = torch.topk(s, min(spec.top_k, s.numel())).values[-1]
            s = torch.where(s < kth, torch.full_like(s, -float("inf")), s)
        sl, order = torch.sort(s, descending=True)
        p = torch.softmax(sl, dim=-1)
        if 0 < spec.top_p < 1.0:
            cum = p.cumsum(-1)
            before = torch.cat([torch.zeros(1), cum[:-1]])
            p = torch.where(before <= spec.top_p, p, torch.zeros(()))
        c = p.cumsum(-1)
        return int(order[int(torch.argmax((c > u * c[-1]).to(torch.int8)))])

    # ---- a round ---------------------------------------------------------------
    def _sample_rows(self, spec, logits, R):
        """Guidance mix, logits processors and draw for the rows of a round; fills out / out_s."""
        gi, gf = self.gi, self.gf
        if self.B > 1:      # ClassifierFreeGuidanceLogitsProcessor: conditional rows first
            logits = logits[R:] + (logits[:R] - logits[R:]) * gf[self.o_scale:self.o_scale + 1]
        tok, s = self._draw(spec, logits, gi[self.o_ts:self.o_ts + R], gi[self.o_act:self.o_act + R] != 0, gf[0:R])
        self.out[:R].copy_(tok)
        self.out_s[:R].copy_(s)

    def _round_torch(self, spec, R: int, T: int):
        """A round in PyTorch ops (reference implementation, and the path without kernels):
        commit the previous round's confirmed rows, run R tree rows per stream, sample after
        every row. Reads gi/gf, writes out/out_s; shapes are static per (R, T)."""
        w, B = self.w, self.B
        if self.cdtype != w.dtype:
            raise RuntimeError("the PyTorch-op round does not take caches in another type than the weights")
        n, H, D = w.n, w.H, w.D
        HD, N, C = H * D, B * R, _MAX_CHAIN
        gi = self.gi
        pos0 = gi[0:1]
        toks = gi[self.o_tok:self.o_tok + R]
        depth = gi[self.o_dep:self.o_dep + R]
        anc = gi[self.o_anc:self.o_anc + R]

        # Entries past the commit count are slots copied onto themselves (see the host loop).
        src = gi[self.o_src:self.o_src + C]
        dst = (gi[2:3] + self.ar[:C]).clamp(max=self.cap - 1)
        self.K.index_copy_(3, dst, self.K.index_select(3, src))
        self.V.index_copy_(3, dst, self.V.index_select(3, src))

        slots = pos0 + self.ar[:R]
        rot = w.rot.index_select(0, pos0 + depth)                        # (R, D, D)
        x = w.embed.index_select(0, toks)                                # (R, d)
        if B > 1:
            rot, x = rot.repeat(B, 1, 1), x.repeat(B, 1)
        # What a row may attend to: committed, unpadded slots, and its ancestors' slots.
        tree = torch.where(((anc[:, None] >> self.ar[None, :R]) & 1) != 0, self.zero, self.neg_inf)   # (R, R)
        base = torch.where(self.ar[:T] < pos0, self.pad_mask[:, :T], self.neg_inf)     # (B, T)
        M = base[:, None, :].repeat(1, R, 1)
        M.index_copy_(2, slots, tree.expand(B, R, R))
        M = M[:, None]                                                   # (B, 1, R, T)
        for i, L in enumerate(w.layers):
            qkv = F.linear(self._rms(x), L.qkv_w, L.qkv_b)               # (N, 3HD)
            qk = torch.bmm(qkv[:, :2 * HD].reshape(N, 2 * H, D), rot).view(B, R, 2, H, D)
            q = qk[:, :, 0].transpose(1, 2)                              # (B, H, R, D)
            Ki, Vi = self.K[:, i], self.V[:, i]                          # (B, H, slots, D)
            Ki.index_copy_(2, slots, qk[:, :, 1].transpose(1, 2))
            Vi.index_copy_(2, slots, qkv[:, 2 * HD:].view(B, R, H, D).transpose(1, 2))
            s = torch.matmul(q, Ki[:, :, :T].transpose(-1, -2)).float() + M
            o = torch.matmul(torch.softmax(s, dim=-1).to(w.dtype), Vi[:, :, :T])    # (B, H, R, D)
            x = x + F.linear(o.transpose(1, 2).reshape(N, HD), L.sa_o_w, L.sa_o_b)

            q = F.linear(self._rms(x), L.ca_q_w, L.ca_q_b).view(N, H, D).transpose(0, 1)   # (H, N, D)
            s = torch.matmul(q, self.cK[i].transpose(-1, -2)).float()
            o = torch.matmul(torch.softmax(s, dim=-1).to(w.dtype), self.cV[i])      # (H, N, D)
            x = x + F.linear(o.transpose(0, 1).reshape(N, HD), L.ca_o_w, L.ca_o_b)

            x = x + F.linear(F.gelu(F.linear(self._rms(x), L.fc1_w, L.fc1_b)), L.fc2_w, L.fc2_b)
        self._sample_rows(spec, F.linear(self._rms(x), w.proj_w).float(), R)

    def _module(self, R: int):
        m = self._modules.get(R)
        if m is None:
            from . import cukern
            w = self.w
            if w.D != 64:
                raise RuntimeError("the round kernels are written for a head size of 64")
            defines = dict(R=R, NB=self.B, H=w.H, D=w.D, NL=w.n, TC=self.cap, SE=self.cK.shape[2], DM=w.d, FC=w.fc_dim,
                           O_TOK=self.o_tok, O_DEP=self.o_dep, O_ANC=self.o_anc, O_SRC=self.o_src,
                           O_TS=self.o_ts, O_ACT=self.o_act, O_SCALE=self.o_scale, VPAD=w.vocab_pad, VOC=w.vocab)
            if w.half:
                defines["W16"] = 1
            if self.mix_c:
                defines["C16"] = 1
            if self.mix_w:
                defines["SW16"] = 1
            src = _KERNELS
            if self.use_tc:
                defines.update(self.sh)
                src = _KERNELS + _TC_KERNELS
            m = self._modules[R] = cukern.Module(src, defines)
        return m

    def _round_kernels(self, spec, R: int, T: int = 0):
        """The same round as _round_torch: cuBLAS for the projections, hand-written kernels for
        the rest (see _KERNELS)."""
        w, B, gi, gemm = self.w, self.B, self.gi, self.gemm
        n, H, D, d, FC = w.n, w.H, w.D, w.d, w.fc_dim
        HD, N, G, S = H * D, B * R, B * H, self.cK.shape[2]
        k = self._module(R).kernel
        x, h, o, fa, qkv, y, f = self.x, self.h[:N], self.o[:N], self.fa[:N], self.qkv[:N], self.y[:N], self.f[:N]
        ceil = lambda a, b: -(-a // b)
        per_row = lambda width: (ceil(width, 256), N)

        k("commit")((ceil(B * n * HD, 256),), (256,), self.K, self.V, gi)
        k("embed_rows")(per_row(d), (256,), w.embed, gi, x)
        for i, L in enumerate(w.layers):
            k("scale_rows")((N,), (256,), x, h, w.eps)
            gemm(L.qkv_w, h, qkv)
            k("rope_store")(per_row(HD), (256,), qkv, L.qkv_b, self.cos32, self.sin32, gi, self.qT, self.K, self.V, i)
            k("self_scores")((ceil(self.cap, 32), G), (128,), self.qT, self.K, gi, self.pad_mask, self.Ss, i)
            k("self_attend")((self.cap // 64, G), (64,), self.Ss, self.V, gi, self.part_s, self.stat_s, i)
            k("self_attend_sum")((1, G * R), (D,), self.part_s, self.stat_s, gi, o)
            gemm(L.sa_o_w, o, y)
            k("add_bias")(per_row(d), (256,), y, L.sa_o_b, x)

            k("scale_rows")((N,), (256,), x, h, w.eps)
            gemm(L.ca_q_w, h, y)
            k("tcast_bias")(per_row(HD), (256,), y, L.ca_q_b, self.q2T)
            k("cross_scores")((S // 32, H), (128,), self.q2T, self.cK, self.Sc, i)
            k("cross_attend")((S // 64, H), (64,), self.Sc, self.cV, gi, self.part_c, self.stat_c, i)
            k("cross_attend_sum")((1, H * N), (D,), self.part_c, self.stat_c, gi, o)
            gemm(L.ca_o_w, o, y)
            k("add_bias")(per_row(d), (256,), y, L.ca_o_b, x)

            k("scale_rows")((N,), (256,), x, h, w.eps)
            gemm(L.fc1_w, h, f)
            k("gelu_bias")(per_row(FC), (256,), f, L.fc1_b, fa)
            gemm(L.fc2_w, fa, y)
            k("add_bias")(per_row(d), (256,), y, L.fc2_b, x)
        k("scale_rows")((N,), (256,), x, h, w.eps)
        gemm(w.proj_wp, h, self.logits[:N])
        return self._draw_rows(spec, k, N, R)

    def _draw_rows(self, spec, k, N: int, R: int):
        """The logits processors and the draw for the rows whose logits a round of our own kernels
        has just written. With half-precision storage that is one kernel (sample_rows, as on the
        tensor-core rounds); the exact rounds keep the draw of _pick."""
        w, gi = self.w, self.gi
        lb = spec.lookback or (0, 0, 0, 0)
        bias = self._bias_vector(spec) if spec.timeshift_bias != 0 else None
        if self.mixed or w.half:
            if spec.top_k > 0 or (spec.do_sample and not 0 < spec.top_p < 1.0):     # what sample_rows does not cover
                return self._sample_rows(spec, self.logits[:N, :w.vocab], R)
            k("sample_rows")((R,), (256,), self.logits, self.out_s, self.out, gi, self.gf, bias,
                             spec.ts_lo, float(spec.temperature), lb[0], lb[1], lb[2], lb[3],
                             float(spec.top_p if 0 < spec.top_p < 1.0 else 1.0), int(spec.do_sample))
            return None
        if w.vocab > 4096:          # the processing kernel covers 16 tokens per thread
            return self._sample_rows(spec, self.logits[:N, :w.vocab], R)
        k("process_rows")((R,), (256,), self.logits, self.out_s, gi, self.gf, bias,
                          w.vocab, w.vocab_pad, spec.ts_lo, float(spec.temperature), lb[0], lb[1], lb[2], lb[3])
        self.out[:R].copy_(self._pick(spec, self.out_s[:R], self.gf[0:R]))
        return None

    def _round_soft(self, spec, R: int, T: int = 0):
        """The round of _round_kernels with the projections as kernels of our own (gemm_s) instead
        of cuBLAS; their results arrive as partial sums that the glue kernels add up."""
        w, B, gi = self.w, self.B, self.gi
        n, H, D, d, FC = w.n, w.H, w.D, w.d, w.fc_dim
        HD, N, G, S = H * D, B * R, B * H, self.cK.shape[2]
        if N > 32:                               # more rows than a tile of gemm_s holds
            return self._round_kernels(spec, R, T)
        k = self._module(R).kernel
        x, ht, ot, fat, py = self.x, self.ht, self.ot, self.fat, self.py
        ceil = lambda a, b: -(-a // b)
        per_row = lambda width: (ceil(width, 256), N)
        stretch = 384 if N <= 16 else 192        # SKB of the kernels
        ka, kb = d // stretch, FC // stretch     # partial sums of a projection of d / FC inputs

        T = lambda holder, name: getattr(holder, name + self.tiles)

        def proj(name, At, W, P, n_out, n_in):
            k(name)((n_out // 64, n_in // stretch), (512,), At, W, P, n_out)

        k("commit")((ceil(B * n * HD, 256),), (256,), self.K, self.V, gi)
        k("embed_rows")(per_row(d), (256,), w.embed, gi, x)
        k("scale_rows_t")((N,), (256,), x, ht, w.eps)
        for i, L in enumerate(w.layers):
            proj("gemm_sa", ht, T(L, "qkv"), self.pq, 3 * HD, d)
            k("rope_store_p")(per_row(HD), (256,), self.pq, ka, L.qkv_b, self.cos32, self.sin32, gi, self.qT, self.K, self.V, i)
            k("self_scores")((ceil(self.cap, 32), G), (128,), self.qT, self.K, gi, self.pad_mask, self.Ss, i)
            if R <= 8:
                k("self_attend_v5")((self.cap // 64, G), (32,), self.Ss, self.V, gi, self.part_s, self.stat_s, i)
                k("self_attend_sum_t_v5")((H, 2), (32 * N,), self.part_s, self.stat_s, gi, ot)
            else:
                k("self_attend")((self.cap // 64, G), (64,), self.Ss, self.V, gi, self.part_s, self.stat_s, i)
                k("self_attend_sum_t")((1, G * R), (D,), self.part_s, self.stat_s, gi, ot)
            proj("gemm_sa", ot, T(L, "sa_o"), py, d, HD)
            k("add_scale_t")((N,), (256,), py, ka, L.sa_o_b, x, ht, w.eps)

            proj("gemm_sa", ht, T(L, "ca_q"), py, HD, d)
            k("tcast_bias_p")(per_row(HD), (256,), py, ka, L.ca_q_b, self.q2T)
            k("cross_scores")((S // 32, H), (128,), self.q2T, self.cK, self.Sc, i)
            if N <= 8:
                k("cross_attend_v5")((S // 64, H), (32,), self.Sc, self.cV, gi, self.part_c, self.stat_c, i)
                k("cross_attend_sum_t_v5")((H, 2), (32 * N,), self.part_c, self.stat_c, gi, ot)
            else:
                k("cross_attend")((S // 64, H), (64,), self.Sc, self.cV, gi, self.part_c, self.stat_c, i)
                k("cross_attend_sum_t")((1, H * N), (D,), self.part_c, self.stat_c, gi, ot)
            proj("gemm_sa", ot, T(L, "ca_o"), py, d, HD)
            k("add_scale_t")((N,), (256,), py, ka, L.ca_o_b, x, ht, w.eps)

            proj("gemm_sa", ht, T(L, "fc1"), self.pf, FC, d)
            k("gelu_bias_t")(per_row(FC), (256,), self.pf, ka, L.fc1_b, fat)
            proj("gemm_sb", fat, T(L, "fc2"), py, d, FC)
            k("add_scale_t")((N,), (256,), py, kb, L.fc2_b, x, ht, w.eps)      # the norm of the next layer, or the final one
        proj("gemm_sa", ht, T(w, "proj"), self.pl, w.vocab_pad, d)
        k("sum_parts")(per_row(w.vocab_pad), (256,), self.pl, ka, self.logits, w.vocab_pad)
        return self._draw_rows(spec, k, N, R)

    def _round_tc(self, spec, R: int, T: int = 0):
        """The same round on the tensor cores (fp16 storage; see _TC_KERNELS)."""
        w, B, gi = self.w, self.B, self.gi
        n, H, D, d, FC = w.n, w.H, w.D, w.d, w.fc_dim
        HD, N, G = H * D, B * R, B * H
        MT = -(-N // 16)
        S = self.cK.shape[2]
        k = self._module(R).kernel
        x, h, o, fa = self.x, self.h, self.o, self.fa
        sh = self.sh
        ceil = lambda a, b: -(-a // b)
        out_blocks = d // (8 * sh["OB_OUT"])

        att = (self.att_m, self.att_l, self.att_o)
        nsp, anw = sh["ASPLIT"], sh["ANW"]

        eps, xh = w.eps, self.xh
        na, nb = self.nacc[0], self.nacc[1]      # the two row-norm accumulators, taking turns
        k("commit")((ceil(B * n * HD, 256),), (256,), self.K, self.V, gi)
        k("embed_tc")((N,), (256,), w.embed, gi, x, xh, na, nb)
        for i, L in enumerate(w.layers):
            k("gemm_qkv")((3 * HD // (8 * sh["OB_QKV"]),), (32 * sh["KS_QKV"],), xh, L.qkv_t, L.qkv_b, gi, self.cos32, self.sin32,
                          self.qtc, self.K, self.V, i, na, eps)
            k("attn_self")((G * ceil(R, 16), nsp), (32 * anw,), self.qtc, self.K, self.V, gi, self.pad_mask, i, *att)
            k("attn_self_sum")((G, R), (D,), *att, o)
            k("gemm_out")((out_blocks,), (32 * sh["KS_OUT"],), o, L.sa_o_t, L.sa_o_b, x, xh, nb, na)

            k("gemm_q2")((out_blocks,), (32 * sh["KS_OUT"],), xh, L.ca_q_t, L.ca_q_b, self.q2tc, nb, eps)
            k("attn_cross")((H * MT, nsp), (32 * anw,), self.q2tc, self.cK, self.cV, gi, i, *att)
            k("attn_cross_sum")((H * MT, 16), (D,), *att, o)
            k("gemm_out")((out_blocks,), (32 * sh["KS_OUT"],), o, L.ca_o_t, L.ca_o_b, x, xh, na, nb)

            k("gemm_fc1")((FC // (8 * sh["OB_FC1"]),), (32 * sh["KS_FC1"],), xh, L.fc1_t, L.fc1_b, fa, na, eps)
            k("gemm_fc2")((d // (8 * sh["OB_FC2"]),), (32 * sh["KS_FC2"],), fa, L.fc2_t, L.fc2_b, x, xh, nb, na)
            na, nb = nb, na                      # the next layer reads what fc2 wrote
        k("gemm_head")((w.vocab_pad // (8 * sh["OB_HEAD"]),), (32 * sh["KS_HEAD"],), xh, w.proj_t, self.logits, na, eps)
        if spec.top_k > 0 or (spec.do_sample and not 0 < spec.top_p < 1.0):     # what sample_rows does not cover
            return self._sample_rows(spec, self.logits[:N, :w.vocab], R)
        lb = spec.lookback or (0, 0, 0, 0)
        k("sample_rows")((R,), (256,), self.logits, self.out_s, self.out, gi, self.gf,
                         self._bias_vector(spec) if spec.timeshift_bias != 0 else None,
                         spec.ts_lo, float(spec.temperature), lb[0], lb[1], lb[2], lb[3],
                         float(spec.top_p if 0 < spec.top_p < 1.0 else 1.0), int(spec.do_sample))

    def stream_sync(self):
        torch.cuda.current_stream().synchronize()

    def _round_fn(self):
        if self.use_tc:
            return self._round_tc
        if self.use_soft:
            return self._round_soft
        return self._round_kernels if self.use_kernels else self._round_torch

    def round_graph(self, spec, R: int, T: int):
        """The captured round for R rows (and, for PyTorch-op rounds, a cache prefix of T slots)."""
        if self.use_kernels:
            T = 0
        key = (spec, R, T)
        g = self._graphs.get(key)
        if g is None:
            t0 = time.perf_counter()
            round_fn = self._round_fn()

            def fn(spec, R, T):
                if self.use_kernels:     # inputs from / tokens to pinned host memory, inside the graph
                    kern = self._module(R).kernel
                    kern("pull_args")((1,), (256,), self.hi, self.gi, self.hi.numel(), self.hf, self.gf, self.hf.numel())
                    round_fn(spec, R, T)
                    kern("push_out")((1,), (32,), self.out, self.hout, R)
                else:
                    round_fn(spec, R, T)
            if not self.use_graphs:
                g = _Eager(lambda: fn(spec, R, T))
            else:
                if spec.timeshift_bias != 0:
                    self._bias_vector(spec)
                if self.use_kernels:
                    self._module(R)              # compile outside the capture
                if not self._warm:
                    # Library handles and workspaces must exist before a capture. The warm-up
                    # really runs; its rows go to the last slots it may use, which hold nothing
                    # yet (a round is only asked for when its rows fit below them).
                    saved, saved_out = self.hi_np.copy(), self.hout_np.copy()
                    self.hi_np[:] = 0
                    self.hi_np[0] = (T or self.cap) - R
                    self.hi_np[self.o_anc:self.o_anc + R] = [1 << r for r in range(R)]
                    self.hi_np[self.o_src:self.o_last] = self.cap - 1
                    self.hi_np[2] = self.cap - 1
                    self.gi.copy_(self.hi)
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        for _ in range(2):
                            fn(spec, R, T)
                    torch.cuda.current_stream().wait_stream(side)
                    torch.cuda.synchronize()
                    self.hi_np[:] = saved
                    self.hout_np[:] = saved_out
                    self._warm = True
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._pool):
                    fn(spec, R, T)
                if self._pool is None:
                    self._pool = g.pool()
            self._graphs[key] = g
            stats["captures"] += 1
            stats["capture_s"] += time.perf_counter() - t0
        return g

    def guesser(self, context_type, tokenizer) -> _Speculator:
        """The guess model of one generation pass; its statistics persist across windows."""
        g = self._guessers.get(context_type)
        if g is None:
            from ..event import EventType
            g = self._guessers[context_type] = make_speculator(
                _token_kinds(tokenizer), tokenizer.event_start[EventType.TIME_SHIFT],
                tokenizer.event_end[EventType.TIME_SHIFT], floor=self.floor, branch=self.branch,
                row_sizes=self.row_sizes, extra_ranges=_spec_ranges(tokenizer))
        return g


def start_pass(model):
    """Call at the start of a generation pass: forget what the guessers learned from earlier
    passes. Guesses never change what is sampled, but in fp16 the shape of a round nudges the
    last bits of the logits, so a seed only reproduces a map if the guessing starts the same."""
    for dec in (model.__dict__.get("_tree_decoders") or {}).values():
        dec._guessers.clear()


def get_tree_decoder(model, streams: int, precision: str = "fp32") -> TreeDecoder:
    cache = model.__dict__.setdefault("_tree_decoders", {})
    if (streams, precision) not in cache:
        cache[streams, precision] = TreeDecoder(model, streams, precision)
    return cache[streams, precision]


_tree_bits: dict = {}
_trace = None      # set to a list to record every round (debugging)


def _ancestors(parent):
    """Per row of a guess tree, the bit mask of the rows it sees: itself and its ancestors."""
    key = tuple(parent)
    bits = _tree_bits.get(key)
    if bits is None:
        bits = []
        for r, p in enumerate(parent):
            bits.append((1 << r) | (bits[p] if p >= 0 else 0))
        _tree_bits[key] = bits
    return bits


def tree_can_generate(model, tokenizer, model_kwargs, generate_kwargs) -> str | None:
    """None if this request can use the tree decoder, else why not."""
    reason = tree_supported(model)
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
    neg = model_kwargs.get("negative_prompt")
    if (generate_kwargs.get("cfg_scale", 1.0) > 1) != (neg is not None):
        return "guidance scale and negative prompt do not go together"
    if neg is not None and tuple(neg.shape) != tuple(ids.shape):
        return "negative prompt of a different shape"
    for m in (model_kwargs.get("decoder_attention_mask"), model_kwargs.get("negative_prompt_attention_mask")):
        if m is not None and _left_pad(m[0]) is None:
            return "prompt padded elsewhere than on the left"
    return None


class _Request:
    """What a generate call asks for, in the form the tree decoder uses."""

    def __init__(self, model, tokenizer, model_kwargs, generate_kwargs):
        g = dict(generate_kwargs)
        self.speculate = g.pop("tree_speculate", True)
        self.precision = g.pop("tree_precision", "fp32")
        self.generate_kwargs = g
        self.reason = tree_can_generate(model, tokenizer, model_kwargs, g)
        self.spec = None
        self.lookback_time = g.get("lookback_time", 0.0)
        if self.reason is None:
            temperature = g.get("temperature", 1.0)
            processors = build_logits_processors(
                tokenizer, 1.0, g.get("timeshift_bias", 0), g.get("types_first", False), temperature,
                g.get("timing_temperature", temperature), g.get("mania_column_temperature", temperature),
                g.get("taiko_hit_temperature", temperature), self.lookback_time, "cpu")
            self.spec = sampler_spec(tokenizer, processors, g.get("do_sample", True), g.get("top_p", 0.95), g.get("top_k", 0))
            if self.spec is None:
                self.reason = "logits processors without an in-graph equivalent"
        if self.reason is not None:
            return
        self.cfg_scale = float(g.get("cfg_scale", 1.0))
        context_type = g.get("context_type")
        self.context_type = ContextType(context_type) if context_type is not None else None
        self.decoder_input_ids = model_kwargs["decoder_input_ids"].to("cpu", torch.long)
        neg_prompt = model_kwargs.get("negative_prompt")
        self.streams = 1 if neg_prompt is None else 2
        self.dec = dec = get_tree_decoder(model, self.streams, self.precision)
        self.prompt_len = int(self.decoder_input_ids.shape[1])
        self.pad_token_id = getattr(tokenizer, "pad_id", None)
        self.hard_cap = min(g.get("max_length", 2560), dec.w.max_positions)
        self.eos_ids = set(get_eos_token_id(tokenizer, lookback_time=self.lookback_time,
                                            lookahead_time=g.get("lookahead_time", 0.0), context_type=self.context_type))
        # Prompts as the stock loop lays them out: left-padded to a common length. Rotary
        # positions only matter through their differences, so the padding is harmless once
        # the padded slots are hidden - for both prompts (the stock loop forgets the negative one).
        ids, valid = self.decoder_input_ids, model_kwargs.get("decoder_attention_mask")
        valid = torch.ones_like(ids, dtype=torch.bool) if valid is None else valid.to("cpu", torch.bool)
        if self.streams == 2:
            neg_valid = model_kwargs.get("negative_prompt_attention_mask")
            neg_valid = (torch.ones_like(ids, dtype=torch.bool) if neg_valid is None
                         else neg_valid.to("cpu", torch.bool))
            ids = torch.cat([ids, neg_prompt.to("cpu", torch.long)], dim=0)
            valid = torch.cat([valid, neg_valid], dim=0)
        self.ids, self.valid = ids, valid
        first = int(valid[0].to(torch.int8).argmax())
        self.prompt = self.decoder_input_ids[0, first:].tolist()
        self.mono = _MonotonicState(tokenizer).init_from_prompt(self.prompt)
        enc = model_kwargs["encoder_outputs"]
        self.enc = enc.to(dec.w.device, dec.w.dtype).reshape(enc.shape[-2], enc.shape[-1])

    def prefill(self):
        """Run the prompt(s) eagerly; -> (1, vocab) fp32 logits of the first generated position."""
        dec, dev = self.dec, self.dec.w.device
        logits = dec.prefill(self.ids.to(dev), None if bool(self.valid.all()) else self.valid.to(dev), self.enc)
        if self.streams == 2:
            logits = logits[1:] + (logits[:1] - logits[1:]) * self.cfg_scale
        dec.hf_np[dec.o_scale] = self.cfg_scale
        return logits

    def first_token(self, u: float):
        """Run the prompt(s) and draw the first token with the uniform u (one captured replay)."""
        dec = self.dec
        tok = dec.first_token(self.spec, self.ids, self.valid, self.enc, self.mono, u, self.cfg_scale)
        if tok < 0:
            tok = dec.exact_draw(self.spec, dec.out_s[0], u)
            stats["redraws"] += 1
        return tok


def _fill_round(dec, mono, toks, parent, depth, uniforms):
    """Write a round's rows into the host buffers."""
    R, hi = len(toks), dec.hi_np
    states = [(mono.last, mono.active)]
    for r in range(1, R):
        states.append(mono.after(states[parent[r]], toks[r]))
    hi[0] = dec.pos
    hi[dec.o_tok:dec.o_tok + R] = toks
    hi[dec.o_dep:dec.o_dep + R] = depth
    hi[dec.o_ts:dec.o_ts + R] = [st[0] for st in states]
    hi[dec.o_act:dec.o_act + R] = [st[1] for st in states]
    hi[dec.o_anc:dec.o_anc + R] = _ancestors(parent)
    dec.hf_np[:R] = uniforms


def _run_round(dec, spec, R):
    """Replay the round for the rows in the host buffers; -> sampled token per row (-1: redraw)."""
    pos0 = dec.pos
    T = next((b for b in _SLOT_BUCKETS if pos0 + R <= b <= dec.cap), dec.cap)
    graph = dec.round_graph(spec, R, T)
    if dec.use_kernels:          # the graph reads hi/hf and writes hout itself
        graph.replay()
        dec.stream_sync()
    else:
        dec.gi.copy_(dec.hi, non_blocking=True)
        dec.gf.copy_(dec.hf, non_blocking=True)
        graph.replay()
        dec.hout.copy_(dec.out)
    return dec.hout_np[:R].tolist()


def _confirm(dec, path):
    """Record which rows of the round just run were confirmed: they sit at slots pos0 + row, and
    the next round first moves them to pos0, pos0 + 1, ... (entries past the count copy a slot
    onto itself)."""
    hi, pos0, m = dec.hi_np, dec.pos, len(path)
    hi[1], hi[2] = m, pos0
    hi[dec.o_src:dec.o_src + m] = [pos0 + r for r in path]
    hi[dec.o_src + m:dec.o_last] = [min(pos0 + j, dec.cap - 1) for j in range(m, _MAX_CHAIN)]
    dec.pos = pos0 + m


def _pad_rows(toks, parent, depth, room, pad_token_id, sizes):
    """Round the row count up to a captured size with inert rows (a pad-token child of the
    known token: if the model really samples it, its row is as valid as any guess)."""
    size = next((sz for sz in sizes if sz >= len(toks)), len(toks))
    if size > room:
        size = max((sz for sz in sizes if sz <= room), default=1)
        del toks[size:], parent[size:], depth[size:]
    for _ in range(size - len(toks)):
        toks.append(pad_token_id or 0)
        parent.append(0)
        depth.append(1)


_broken = None      # why the tree decoder stopped being used in this process, if it did



def _stock_generate(model, tokenizer, model_kwargs, generate_kwargs):
    from .mlx_decode import ensure_torch_device
    ensure_torch_device(model)
    generate_kwargs = {k: v for k, v in generate_kwargs.items() if k not in ("tree_speculate", "tree_precision")}
    enc = model_kwargs.get("encoder_outputs")
    if isinstance(enc, torch.Tensor) and (enc.dtype != torch.float32 or enc.device != model.device):
        model_kwargs = dict(model_kwargs, encoder_outputs=enc.to(model.device, torch.float32))
    return model_generate(model, tokenizer, model_kwargs, generate_kwargs)


@torch.no_grad()
def model_generate_tree(model, tokenizer, model_kwargs, generate_kwargs):
    """Drop-in replacement for server.model_generate / compiled_decode.model_generate_compiled.
    Requests it cannot serve go to the stock loop; so does everything after an unexpected failure."""
    global _broken
    if _broken is not None:
        return _stock_generate(model, tokenizer, model_kwargs, generate_kwargs)
    try:
        return _generate_tree(model, tokenizer, model_kwargs, generate_kwargs)
    except Exception as e:
        _broken = f"{type(e).__name__}: {e}"
        print(f"The tree decoder failed ({_broken}); using the stock generate loop from here on.")
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        return _stock_generate(model, tokenizer, model_kwargs, generate_kwargs)


def _native_rounds(req, guesser, rand, first):
    """The round loop of _generate_tree with everything between two replays done in native code
    (native_plan.Session): same rounds, same tokens."""
    dec, spec = req.dec, req.spec
    max_rows = dec.max_rows if req.speculate else 1
    ses = native_plan.Session(guesser, dec, req.mono, rand, req.hard_cap - req.prompt_len, req.eos_ids,
                              req.pad_token_id, max_rows, _MAX_CHAIN)
    after, info = ses.after_round, ses.info
    perf = time.perf_counter
    t0 = perf()
    R = ses.begin(first)
    t_plan, t_round, rounds, rows = perf() - t0, 0.0, 0, 0
    use_kernels, cap, sync = dec.use_kernels, dec.cap, dec.stream_sync
    key, replay = None, None
    while R > 0:
        t0 = perf()
        pos0 = dec.pos
        T = next((b for b in _SLOT_BUCKETS if pos0 + R <= b <= cap), cap)
        if (R, T) != key:
            key, replay = (R, T), dec.round_graph(spec, R, T).replay
        if use_kernels:                    # the graph reads hi/hf and writes hout itself
            replay()
            sync()
        else:
            dec.gi.copy_(dec.hi, non_blocking=True)
            dec.gf.copy_(dec.hf, non_blocking=True)
            replay()
            dec.hout.copy_(dec.out)
        t1 = perf()
        rounds += 1
        rows += R
        R = after()
        while R < 0:                       # a row whose nucleus did not fit the fast sampler
            node = int(info[0])
            dec.hout_np[node] = dec.exact_draw(spec, dec.out_s[node], rand[int(info[1])])
            stats["redraws"] += 1
            R = after()
        dec.pos = int(info[2])
        t_round += t1 - t0
        t_plan += perf() - t1
    req.mono.last, req.mono.active = ses.mono_state()
    stats["rounds"] += rounds
    stats["rows"] += rows
    stats["round_s"] += t_round
    stats["plan_s"] += t_plan
    stats["native"] += rounds
    return ses.tokens()


def _generate_tree(model, tokenizer, model_kwargs, generate_kwargs):
    req = _Request(model, tokenizer, model_kwargs, generate_kwargs)
    if req.reason is not None:
        return _stock_generate(model, tokenizer, model_kwargs, generate_kwargs)
    dec, spec, mono, eos_ids = req.dec, req.spec, req.mono, req.eos_ids
    dev = dec.w.device
    prompt_len, hard_cap = req.prompt_len, req.hard_cap

    start_time = time.perf_counter()
    tokens: list[int] = []
    if prompt_len < hard_cap:
        rand = torch.rand(hard_cap - prompt_len).clamp_(max=1.0 - 1e-7).tolist()
        cur = req.first_token(rand[0])
        stats["prefill_s"] += time.perf_counter() - start_time
        guesser = dec.guesser(req.context_type, tokenizer)
        guesser.start_window(req.prompt)
        if isinstance(guesser, native_plan.NativeSpeculator) and _trace is None:
            tokens = _native_rounds(req, guesser, rand, cur)
            stats["tokens"] += len(tokens)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time
            result = torch.cat([req.decoder_input_ids, torch.tensor([tokens], dtype=torch.long)], dim=1)
            gen_stats = _build_generation_stats(result, {"decoder_input_ids": req.decoder_input_ids}, req.pad_token_id, elapsed)
            return result, gen_stats
        max_rows = dec.max_rows if req.speculate else 1
        done = False
        samples = path = None
        while not done:
            tokens.append(cur)
            mono.update(cur)
            guesser.observe(cur)
            budget = hard_cap - prompt_len - len(tokens)          # tokens that may still be emitted
            if cur in eos_ids or budget <= 0:
                break
            t0 = time.perf_counter()
            room = min(max_rows, dec.cap - dec.pos)
            toks, parent, depth = guesser.plan(room, min(budget - 1, _MAX_CHAIN - 1), samples, path)
            toks[0] = cur
            _pad_rows(toks, parent, depth, room, req.pad_token_id, dec.row_sizes)
            R, base = len(toks), len(tokens)
            _fill_round(dec, mono, toks, parent, depth, [rand[base + d] for d in depth])
            stats["plan_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            samples = _run_round(dec, spec, R)
            stats["round_s"] += time.perf_counter() - t0
            stats["rounds"] += 1
            stats["rows"] += R
            # Walk the tree: the sample after a row stands; if it is one of the row's
            # guessed children, that child's row was computed for the right token.
            children = {(parent[r], toks[r]): r for r in range(1, R)}
            node, path = 0, [0]
            while True:
                sample = samples[node]
                if sample < 0:
                    sample = samples[node] = dec.exact_draw(spec, dec.out_s[node], rand[base + depth[node]])
                    stats["redraws"] += 1
                child = children.get((node, sample))
                if child is None:
                    break
                tokens.append(sample)
                mono.update(sample)
                guesser.observe(sample)
                if sample in eos_ids or hard_cap - prompt_len - len(tokens) <= 0:
                    done = True
                    break
                node = child
                path.append(child)
            if _trace is not None:
                _trace.append(dict(base=base, pos0=dec.pos, R=R, toks=list(toks), parent=list(parent), depth=list(depth),
                                   samples=list(samples), path=list(path), scores=dec.out_s[:R].cpu(),
                                   uniforms=[rand[base + d] for d in depth]))
            if done:
                break
            _confirm(dec, path)
            cur = sample
    stats["tokens"] += len(tokens)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time

    result = torch.cat([req.decoder_input_ids, torch.tensor([tokens], dtype=torch.long)], dim=1)
    gen_stats = _build_generation_stats(result, {"decoder_input_ids": req.decoder_input_ids}, req.pad_token_id, elapsed)
    return result, gen_stats


@torch.no_grad()
def teacher_forced_scores(model, tokenizer, model_kwargs, generate_kwargs, tokens, chain: int = 16) -> torch.Tensor:
    """Processed next-token scores, (len(tokens), vocab), at every generated position of a window
    whose output `tokens` is known: row i is what token i was drawn from. Runs the same prompt
    pass and rounds as generation (the known tokens as a chain of rows), so it measures the
    decoder as it is used. For verification and fidelity measurements."""
    req = _Request(model, tokenizer, model_kwargs, generate_kwargs)
    if req.reason is not None:
        raise RuntimeError(req.reason)
    dec, spec, mono = req.dec, req.spec, req.mono
    dev = dec.w.device
    logits = req.prefill()
    out = [dec._process(spec, logits, torch.tensor([mono.last], device=dev), torch.tensor([mono.active], device=dev))]
    i = 0
    while i < len(tokens) - 1:
        m = min(chain, len(tokens) - 1 - i, dec.cap - dec.pos)
        toks = list(tokens[i:i + m])
        parent, depth = list(range(-1, m - 1)), list(range(m))
        mono.update(toks[0])
        _pad_rows(toks, parent, depth, _MAX_ROWS, req.pad_token_id, tuple(sorted(set(dec.row_sizes) | {_MAX_ROWS})))
        _fill_round(dec, mono, toks, parent, depth, [0.5] * len(toks))
        _run_round(dec, spec, len(toks))
        out.append(dec.out_s[:m].clone())
        for t in toks[1:m]:
            mono.update(t)
        _confirm(dec, list(range(m)))
        i += m
    return torch.cat(out, dim=0)[:len(tokens)]

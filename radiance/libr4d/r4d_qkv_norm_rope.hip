/* r4d_qkv_norm_rope.hip -- backend-only tail for qkv_norm_rope_kv_store over rotated int4/int6
 * paged caches (kv-cache-dtype i4r / i6r; abi/rad_kv_i4r.h).
 *
 * Neutral qkv_norm_rope and its bf16/i8/fp8 KV stores live in libgeneric/gen_qkv_norm_rope.hip.
 * This unit runs the exact same per-head norms, NeoX rotary (with optional YaRN), and q/k/v
 * write-back, then rotates and quantises K and V into the paged cache via r4d_i4r::store_head,
 * byte-identical to qkv_norm_rope + kv_store_i4r / kv_store_i6r. */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "r4d_kv_i4r.h"
#include "rad_kv_i4r.h"
#include "rad_yarn.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kWave = 32;

template <uint32_t HD>
__device__ __forceinline__ float head_ss(const uint16_t* __restrict__ x, uint32_t P, float* lds) {
    float ss = 0.0f;
    if (threadIdx.x < P)
        for (uint32_t i = threadIdx.x; i < HD; i += P) {
            const float v = bf16_to_f32(x[i]);
            ss += v * v;
        }
    ss = r4d_wave_sum(ss);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = ss;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < HD / kWave; ++w) s += lds[w];
    return s;
}

template <uint32_t HD>
__device__ __forceinline__ void rotate(const uint16_t* __restrict__ nb, uint16_t* __restrict__ out,
                                       float p0, uint32_t rot, uint32_t nfreq, int den, float theta,
                                       RadYarn yarn, uint16_t* __restrict__ st) {
    const uint32_t half = rot / 2, t = threadIdx.x;
    if (t < half) {
        float inv = 1.0f / powf(theta, (float)(2 * t) / (float)den);
        if (t >= nfreq) inv = 0.0f;
        else inv = yarn.frequency(inv, (int)t);
        const float ang = p0 * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        const float x0 = bf16_to_f32(nb[t]), x1 = bf16_to_f32(nb[t + half]);
        const uint16_t y0 = f32_to_bf16(x0 * c - x1 * s), y1 = f32_to_bf16(x0 * s + x1 * c);
        out[t]        = y0;
        out[t + half] = y1;
        if (st) { st[t] = y0; st[t + half] = y1; }
    }
    for (uint32_t i = rot + t; i < HD; i += HD) {
        out[i] = nb[i];
        if (st) st[i] = nb[i];
    }
}

template <uint32_t HD, bool WF32, bool VK, int BITS>
__device__ __forceinline__ void qkv_norm_rope_i4r_body(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,
    uint32_t nq, uint32_t nkv, uint32_t pq, uint32_t pk, uint32_t pv,
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, float eps, float wadd, float q_mult,
    uint32_t rot, uint32_t nfreq, int den, float theta, float rscale, RadYarn yarn, uint32_t n_pos,
    uint32_t m_rows, const int32_t* __restrict__ slot, uint8_t* __restrict__ kvc, uint32_t n_slot,
    uint32_t block_size, uint32_t n_blocks, float nrm, int i4r_rot, uint32_t vnorm) {
    __shared__ float l1[HD / kWave], l2[HD / kWave];
    __shared__ uint16_t nb[HD];
    __shared__ uint16_t sb[HD];
    __shared__ uint16_t vb[VK ? HD : 1];
    /* 1-D grid over (m, hh): avoids blockIdx.y on gfx12 where CWSR restores TTMP7 upper bits. */
    const uint32_t heads = nq + nkv + (VK ? 0u : nkv);
    const uint32_t m = blockIdx.x / heads, hh = blockIdx.x % heads, t = threadIdx.x;
    if (m >= m_rows) return;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (rot > 0u && pos && m < n_pos) ? (float)pos[m] / div : 0.0f;
    constexpr size_t ROW = (size_t)HD * BITS / 4 + 4;
    size_t base = 0;
    bool put = false;
    if (m < n_slot) {
        const int32_t sl = slot[m];
        if (sl >= 0 && (uint32_t)sl / block_size < n_blocks) {
            put = true;
            base = ((size_t)((uint32_t)sl / block_size) * nkv * block_size +
                    (size_t)((uint32_t)sl % block_size)) * ROW;
        }
    }
    const size_t head_step = (size_t)block_size * ROW;
    constexpr int VPL = (int)(HD / 32);

    if (!VK && hh >= nq + nkv) {
        const uint32_t h = hh - nq - nkv;
        uint16_t* __restrict__ x = v + (size_t)m * v_ld + (size_t)h * HD;
        if (vnorm) {
            const float s = rsqrtf(head_ss<HD>(x, pv, l1) / (float)HD + eps);
            __syncthreads();
            for (uint32_t i = t; i < HD; i += HD) {
                const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * s);
                x[i] = y;
                sb[i] = y;
            }
        } else {
            for (uint32_t i = t; i < HD; i += HD) sb[i] = x[i];
        }
        if (put) {
            __syncthreads();
            if (t < 32u) {
                float xf[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j) xf[j] = bf16_to_f32(sb[t * VPL + (uint32_t)j]);
                r4d_i4r::store_head<(int)HD, BITS>(
                    xf, (int)t, 1, nrm, (i4r_rot >> 1) & 1,
                    kvc + base + (size_t)h * head_step, nullptr);
            }
        }
        return;
    }

    const bool isq = hh < nq;
    const uint32_t h = isq ? hh : hh - nq;
    uint16_t* __restrict__ x = isq ? q + (size_t)m * q_ld + (size_t)h * HD
                                   : k + (size_t)m * k_ld + (size_t)h * HD;
    const void* __restrict__ w = isq ? qw : kw;

    if constexpr (VK) {
        if (!isq) {
            uint16_t* __restrict__ vo = v + (size_t)m * v_ld + (size_t)h * HD;
            const float sv = rsqrtf(head_ss<HD>(x, pv, l2) / (float)HD + eps);
            for (uint32_t i = t; i < HD; i += HD) {
                const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * sv);
                vo[i] = y;
                vb[i] = y;
            }
        }
    }
    const float s = rsqrtf(head_ss<HD>(x, isq ? pq : pk, l1) / (float)HD + eps);
    const float mult = isq ? q_mult : 1.0f;
    for (uint32_t i = t; i < HD; i += HD) {
        const float g = w ? ((WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i])) + wadd)
                          : 1.0f;
        nb[i] = f32_to_bf16(bf16_to_f32(x[i]) * s * g * mult);
    }
    __syncthreads();
    uint16_t* const st = !isq ? sb : nullptr;
    if (rot > 0u && pos && m < n_pos) rotate<HD>(nb, x, p0, rot, nfreq, den, theta, yarn, st);
    else for (uint32_t i = t; i < HD; i += HD) { x[i] = nb[i]; if (st) st[i] = nb[i]; }
    if (!isq && put) {
        __syncthreads();
        const uint32_t wv = t >> 5, lane = t & 31u;
        uint8_t* const rowp = kvc + base + (size_t)h * head_step;
        if (wv == 0u) {
            float xf[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xf[j] = bf16_to_f32(sb[lane * VPL + (uint32_t)j]);
            r4d_i4r::store_head<(int)HD, BITS>(xf, (int)lane, 0, nrm, i4r_rot & 1, rowp, nullptr);
        } else if constexpr (VK) {
            if (wv == 1u) {
                float xf[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j) xf[j] = bf16_to_f32(vb[lane * VPL + (uint32_t)j]);
                r4d_i4r::store_head<(int)HD, BITS>(xf, (int)lane, 1, nrm, (i4r_rot >> 1) & 1, rowp,
                                                   nullptr);
            }
        }
    }
}

#define R4D_QNR_PARAMS uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v, \
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,        \
    uint32_t nq, uint32_t nkv, uint32_t pq, uint32_t pk, uint32_t pv,                                \
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, float eps, float wadd, float q_mult,                \
    uint32_t rot, uint32_t nfreq, int den, float theta, float rscale, RadYarn yarn, uint32_t n_pos,  \
    uint32_t m_rows, const int32_t* __restrict__ slot, uint8_t* __restrict__ kvc, uint32_t n_slot,   \
    uint32_t block_size, uint32_t n_blocks, float nrm, int i4r_rot, uint32_t vnorm
#define R4D_QNR_ARGS q, k, v, pos, qw, kw, nq, nkv, pq, pk, pv, q_ld, k_ld, v_ld, eps, wadd, q_mult, \
    rot, nfreq, den, theta, rscale, yarn, n_pos, m_rows, slot, kvc, n_slot, block_size, n_blocks,    \
    nrm, i4r_rot, vnorm

template <uint32_t HD, bool WF32, bool VK, int BITS>
__global__ __launch_bounds__(HD) void qkv_norm_rope_i4r_kernel(R4D_QNR_PARAMS) {
    qkv_norm_rope_i4r_body<HD, WF32, VK, BITS>(R4D_QNR_ARGS);
}
template <uint32_t HD, bool WF32, bool VK, int BITS>
__global__ __launch_bounds__(HD) void r4dchain_qkv_norm_rope_i4r(R4D_QNR_PARAMS) {
    r4d_chain_wait();
    qkv_norm_rope_i4r_body<HD, WF32, VK, BITS>(R4D_QNR_ARGS);
    r4d_chain_done();
}
#undef R4D_QNR_ARGS
#undef R4D_QNR_PARAMS

}  // namespace

enum { QN_Q = 0, QN_K, QN_V, QN_POS, QN_QW, QN_KW, QN_SLOT, QN_CACHE };

extern "C" int r4d_rad_qkv_norm_rope_kv_store_i4r(const RadArgs* a, RadStream stream) {
    const RadTensor* q  = r4d_opt(a, QN_Q);
    const RadTensor* k  = r4d_opt(a, QN_K);
    const RadTensor* v  = r4d_opt(a, QN_V);
    const RadTensor* ps = r4d_opt(a, QN_POS);
    const RadTensor* qw = r4d_opt(a, QN_QW);
    const RadTensor* kw = r4d_opt(a, QN_KW);
    const RadTensor* sm = r4d_opt(a, QN_SLOT);
    const RadTensor* kv = r4d_opt(a, QN_CACHE);
    if (!q || !k || !v || !sm || !kv) return R4D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    const int bits = rad_kvr_bits(kv->dtype);
    if (!bits) return R4D_NO(RAD_E_DTYPE);
    const long long hd  = r4d_geti_or(a, "head_dim", 0);
    const long long nq  = r4d_geti_or(a, "n_head", 0);
    const long long nkv = r4d_geti_or(a, "n_head_kv", 0);
    const long long rot = r4d_geti_or(a, "rotary_dim", hd);
    const long long vk  = r4d_geti_or(a, "v_from_k", 0);
    const long long vn  = r4d_geti_or(a, "v_norm", 1);
    if (hd != 128 && hd != 256) return R4D_NO(RAD_E_SHAPE);
    if (vk && !vn) return R4D_NO(RAD_E_INVAL);
    if (nq < 0 || nkv <= 0 || rot < 0 || rot > hd || (rot & 1)) return R4D_NO(RAD_E_SHAPE);
    if (rot > 0 && !ps) return R4D_NO(RAD_E_INVAL);
    if (ps && (ps->dtype != RAD_I32 || ps->rank != 1 || !r4d_contig(ps)))
        return R4D_NO(RAD_E_SHAPE);
    if ((qw != nullptr) != (kw != nullptr)) return R4D_NO(RAD_E_INVAL);
    bool wf32 = true;
    if (qw) {
        if (qw->dtype != kw->dtype || (qw->dtype != RAD_BF16 && qw->dtype != RAD_F32))
            return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(qw) != hd || r4d_numel(kw) != hd) return R4D_NO(RAD_E_SHAPE);
        wf32 = qw->dtype == RAD_F32;
    }
    const char* mode = r4d_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox")) return R4D_NO(RAD_E_UNSUPPORTED);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    const float q_mult = (float)r4d_getf(a, "q_mult", 1.0);
    if (!std::isfinite(q_mult)) return R4D_NO(RAD_E_INVAL);
    const char* lad = r4d_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = hd;
        else if (std::strcmp(lad, "rotary")) return R4D_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (rot > 0 && den == hd && rot < hd) ? hd : rot;

    long long M = 0, Mk = 0, Mv = 0;
    const long long q_ld = nq ? r4d_rows_pitch(q, nq * hd, &M) : 0;
    const long long k_ld = r4d_rows_pitch(k, nkv * hd, &Mk);
    const long long v_ld = r4d_rows_pitch(v, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (!nq) M = Mk;
    const long long Mp = ps ? r4d_numel(ps) : 0;
    if (M <= 0 || Mk != M || Mv != M || (ps && (Mp <= 0 || M < Mp))) return R4D_NO(RAD_E_SHAPE);

    if (sm->dtype != RAD_I32 || !r4d_contig(sm) || !r4d_contig(kv)) return R4D_NO(RAD_E_STRIDE);
    const long long bs = r4d_geti_or(a, "block_size", 0);
    if (bs <= 0 || kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
        kv->shape[3] != rad_kvr_row_bytes(hd, bits))
        return R4D_NO(RAD_E_SHAPE);
    const long long nblk  = kv->shape[0];
    const long long nslot = r4d_numel(sm);
    if (nslot <= 0 || nslot > M) return R4D_NO(RAD_E_SHAPE);

    const uint32_t pq = nq ? (uint32_t)std::min<long long>(kR4dSumLanes, hd) : (uint32_t)hd;
    const uint32_t pk = (uint32_t)std::min<long long>(kR4dSumLanes, hd);
    const uint32_t pv = (uint32_t)std::min<long long>(256, hd);
    const float eps    = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd   = (float)r4d_getf(a, "wadd", 0.0);
    const float theta  = (float)r4d_getf(a, "theta", 10000.0);
    const float rsc    = (float)r4d_getf(a, "scale", 1.0);
    const float nrm    = 1.0f / sqrtf((float)hd);
    const int i4r_rot  = rad_kv_i4r_rot_mask();
    const uint32_t heads = (uint32_t)(nq + nkv + (vk ? 0 : nkv));
    const uint32_t grid_rows = r4d_cliff_rows((uint32_t)M, heads, (uint32_t)(hd / kWave));
    const dim3 grid(grid_rows * heads);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;

    int emit_rc = RAD_OK;
#define R4D_QNR_C(HD, WF, VK, B, CH)                                                                 \
    emit_rc = R4D_EMIT(stream,                                                                       \
        (CH ? r4dchain_qkv_norm_rope_i4r<HD, WF, VK, B> : qkv_norm_rope_i4r_kernel<HD, WF, VK, B>), \
        grid, dim3(HD), 0,                                                                           \
        (uint16_t*)r4d_wp(q), (uint16_t*)r4d_wp(k), (uint16_t*)r4d_wp(v),                            \
        (const int32_t*)(ps ? r4d_p(ps) : nullptr), qw ? r4d_p(qw) : nullptr,                        \
        kw ? r4d_p(kw) : nullptr, (uint32_t)nq, (uint32_t)nkv, pq, pk, pv,                           \
        (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, eps, wadd, q_mult, (uint32_t)rot_l,          \
        (uint32_t)nfreq, (int)den, theta, rsc, yarn, (uint32_t)Mp, (uint32_t)M,                      \
        (const int32_t*)r4d_p(sm), (uint8_t*)r4d_wp(kv), (uint32_t)nslot, (uint32_t)bs,              \
        (uint32_t)nblk, nrm, i4r_rot, (uint32_t)(vn ? 1 : 0))
#define R4D_QNR_B(HD, WF, VK, B)                                                                     \
    do { if (chain) R4D_QNR_C(HD, WF, VK, B, true); else R4D_QNR_C(HD, WF, VK, B, false); } while (0)
#define R4D_QNR_BITS(HD, WF, VK)                                                                     \
    do { if (bits == 6) R4D_QNR_B(HD, WF, VK, 6); else R4D_QNR_B(HD, WF, VK, 4); } while (0)
#define R4D_QNR_HD(HD)                                                                               \
    do { if (wf32) { if (vk) R4D_QNR_BITS(HD, true, true);  else R4D_QNR_BITS(HD, true, false); }    \
         else      { if (vk) R4D_QNR_BITS(HD, false, true); else R4D_QNR_BITS(HD, false, false); }   \
    } while (0)
    if (hd == 128) R4D_QNR_HD(128);
    else           R4D_QNR_HD(256);
#undef R4D_QNR_HD
#undef R4D_QNR_BITS
#undef R4D_QNR_B
#undef R4D_QNR_C
    return emit_rc;
}

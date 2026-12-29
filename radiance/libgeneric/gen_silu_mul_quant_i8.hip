/* gen_silu_mul_quant_i8.hip -- fused elementwise gated product + int8 activation quantiser:
 *
 *   silu_mul_quant_i8[g] : y = bf16((g / (1 + expf(-g))) * u) over packed [gate | up], then
 *                          quant_act_i8 (step order, 1 scale/row) or quant_act_i8g (row-major,
 *                          1 scale / 128 cols). Byte-identical to silu_mul + quant_act_i8[g].
 *
 *   gate_mul_quant_i8[g] : y = bf16(a * (1 / (1 + expf(-g)))) over separate a and g buffers (one
 *                          rounding, matching gate_mul), then quant_act_i8 or quant_act_i8g.
 *                          Byte-identical to gate_mul + quant_act_i8[g].
 *
 * The grouped forms (`GRP = true`) have no cross-row reduction and run directly in wave-local
 * registers with zero LDS and zero workgroup barriers. The per-row forms stage bf16 outputs in LDS
 * (up to 60 KiB, n <= 30720) with vectorized uint4 loads and packed 4B fragment-order stores.
 */
#include "gen_common.h"
#include "gen_chain.h"
#include <cstdint>

namespace {

__device__ __forceinline__ uint16_t silu_prod_bf16(uint16_t gb, uint16_t ub) {
    const float g = bf16_to_f32(gb);
    return f32_to_bf16((g / (1.0f + expf(-g))) * bf16_to_f32(ub));
}

__device__ __forceinline__ uint16_t gate_prod_bf16(uint16_t ab, uint16_t gb) {
    return f32_to_bf16(bf16_to_f32(ab) * (1.0f / (1.0f + expf(-bf16_to_f32(gb)))));
}

/* Quantise `ybuf` [n] bf16 into per-row symmetric int8 fragment-order codes (quant_act_i8). */
template <uint32_t THR>
__device__ __forceinline__ void finish_quant_i8_row(
    const uint16_t* ybuf, float m, signed char* __restrict__ qr, float* __restrict__ Sr,
    uint32_t n, float* lm) {
    const uint32_t tid = threadIdx.x;
    m = gen_wave_max32(m);
    if ((tid & 31u) == 0u) lm[tid >> 5] = m;
    __syncthreads();  // also publishes ybuf to every thread
    m = lm[0];
#pragma unroll
    for (uint32_t i = 1; i < THR / 32u; ++i) m = fmaxf(m, lm[i]);
    const float scale = fmaxf(m, 1e-8f) / 127.0f;
    const float inv = 1.0f / scale;
    if (tid == 0u) *Sr = scale;

    if ((((uintptr_t)qr) & 3u) == 0u) {
        uint32_t* q4 = (uint32_t*)qr;
        const uint32_t n4 = n >> 2;
        for (uint32_t u = tid; u < n4; u += THR) {
            const uint32_t st = u >> 2, sub = u & 3u;
            const uint32_t base = (st << 4) + ((((sub & 1u) << 1) | (sub >> 1)) << 2);
            const uint2 yv = *(const uint2*)(ybuf + base);
            const int t0 = __float2int_rn(bf2f((uint16_t)(yv.x & 0xffffu)) * inv);
            const int t1 = __float2int_rn(bf2f((uint16_t)(yv.x >> 16)) * inv);
            const int t2 = __float2int_rn(bf2f((uint16_t)(yv.y & 0xffffu)) * inv);
            const int t3 = __float2int_rn(bf2f((uint16_t)(yv.y >> 16)) * inv);
            const uint32_t c0 = (uint8_t)(signed char)(t0 < -128 ? -128 : (t0 > 127 ? 127 : t0));
            const uint32_t c1 = (uint8_t)(signed char)(t1 < -128 ? -128 : (t1 > 127 ? 127 : t1));
            const uint32_t c2 = (uint8_t)(signed char)(t2 < -128 ? -128 : (t2 > 127 ? 127 : t2));
            const uint32_t c3 = (uint8_t)(signed char)(t3 < -128 ? -128 : (t3 > 127 ? 127 : t3));
            q4[u] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        }
    } else {
        for (uint32_t i = tid; i < n; i += THR) {
            const uint32_t s = i >> 4, j = i & 15u;
            const uint32_t src = (s << 4) + 8u * ((j & 7u) >> 2) + 4u * (j >> 3) + (j & 3u);
            const int t = __float2int_rn(bf2f(ybuf[src]) * inv);
            qr[i] = (signed char)(t < -128 ? -128 : (t > 127 ? 127 : t));
        }
    }
}

/* ---------------------------------------------------------------- silu_mul_quant_i8 / _i8g */

template <uint32_t THR, bool GRP, class CH = GenUnchained>
__global__ __launch_bounds__(THR) void silu_mul_quant_i8_kernel(
    const uint16_t* __restrict__ gu, signed char* __restrict__ q, float* __restrict__ S,
    uint16_t* __restrict__ yo, uint32_t n, uint32_t gu_ld, uint32_t y_ld) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)row * gu_ld;
    const uint16_t* __restrict__ ur = gr + n;
    signed char* __restrict__ qr = q + (size_t)row * n;
    uint16_t* __restrict__ yr = yo ? yo + (size_t)row * y_ld : nullptr;

    if constexpr (GRP) {
        /* Zero-LDS, zero-barrier wave-per-128-group path (matches gen_q8_row_i8g). */
        const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
        float* __restrict__ Sr = S + (size_t)row * (n / 128u);
        const bool vec8 = (((uintptr_t)gr | (uintptr_t)ur) & 7u) == 0u;
        for (uint32_t kb = wave; kb < n / 128u; kb += THR / 32u) {
            const uint32_t c0 = kb * 128u + lane * 4u;
            uint16_t gb[4], ub[4];
            if (vec8) {
                const uint2 gv = *(const uint2*)(gr + c0);
                const uint2 uv = *(const uint2*)(ur + c0);
                gb[0] = (uint16_t)(gv.x & 0xffffu); gb[1] = (uint16_t)(gv.x >> 16);
                gb[2] = (uint16_t)(gv.y & 0xffffu); gb[3] = (uint16_t)(gv.y >> 16);
                ub[0] = (uint16_t)(uv.x & 0xffffu); ub[1] = (uint16_t)(uv.x >> 16);
                ub[2] = (uint16_t)(uv.y & 0xffffu); ub[3] = (uint16_t)(uv.y >> 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) { gb[j] = gr[c0 + j]; ub[j] = ur[c0 + j]; }
            }
            float v[4];
            float m = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t y = silu_prod_bf16(gb[j], ub[j]);
                if (yr) yr[c0 + j] = y;
                v[j] = bf2f(y);
                m = fmaxf(m, fabsf(v[j]));
            }
            m = gen_wave_max32(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0u) Sr[kb] = sc;
            *(uint32_t*)(qr + c0) = gen_q8_pack4_i8(v[0], v[1], v[2], v[3], 1.0f / sc);
        }
        if constexpr (CH::on) gen_chain_done();
        return;
    }

    extern __shared__ uint16_t ybuf[];
    __shared__ float lm[THR / 32u];
    const uint32_t tid = threadIdx.x;
    float m = 0.0f;
    const bool vec16 = (n & 7u) == 0u && (((uintptr_t)gr | (uintptr_t)ur) & 15u) == 0u &&
                       (!yr || (((uintptr_t)yr) & 15u) == 0u);
    if (vec16) {
        const uint4* gv4 = (const uint4*)gr;
        const uint4* uv4 = (const uint4*)ur;
        uint4* yv4 = (uint4*)ybuf;
        uint4* ov4 = (uint4*)yr;
        const uint32_t n8 = n >> 3;
        for (uint32_t i = tid; i < n8; i += THR) {
            const uint4 gw = gv4[i], uw = uv4[i];
            const uint32_t gp[4] = { gw.x, gw.y, gw.z, gw.w };
            const uint32_t up[4] = { uw.x, uw.y, uw.z, uw.w };
            uint32_t op[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t y0 = silu_prod_bf16((uint16_t)(gp[k] & 0xffffu), (uint16_t)(up[k] & 0xffffu));
                const uint16_t y1 = silu_prod_bf16((uint16_t)(gp[k] >> 16), (uint16_t)(up[k] >> 16));
                op[k] = (uint32_t)y0 | ((uint32_t)y1 << 16);
                m = fmaxf(m, fabsf(bf2f(y0)));
                m = fmaxf(m, fabsf(bf2f(y1)));
            }
            const uint4 out4 = make_uint4(op[0], op[1], op[2], op[3]);
            yv4[i] = out4;
            if (ov4) ov4[i] = out4;
        }
    } else {
        for (uint32_t i = tid; i < n; i += THR) {
            const uint16_t y = silu_prod_bf16(gr[i], ur[i]);
            ybuf[i] = y;
            if (yr) yr[i] = y;
            m = fmaxf(m, fabsf(bf2f(y)));
        }
    }
    finish_quant_i8_row<THR>(ybuf, m, qr, S + row, n, lm);
    if constexpr (CH::on) gen_chain_done();
}

/* ---------------------------------------------------------------- gate_mul_quant_i8 / _i8g */

template <uint32_t THR, bool GRP, class CH = GenUnchained>
__global__ __launch_bounds__(THR) void gate_mul_quant_i8_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ g,
    signed char* __restrict__ q, float* __restrict__ S, uint16_t* __restrict__ yo,
    uint32_t n, uint32_t a_ld, uint32_t g_ld, uint32_t y_ld) {
    if constexpr (CH::on) gen_chain_wait_vec();
    const uint32_t row = blockIdx.x;
    const uint16_t* __restrict__ ar = a + (size_t)row * a_ld;
    const uint16_t* __restrict__ gr = g + (size_t)row * g_ld;
    signed char* __restrict__ qr = q + (size_t)row * n;
    uint16_t* __restrict__ yr = yo ? yo + (size_t)row * y_ld : nullptr;

    if constexpr (GRP) {
        const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
        float* __restrict__ Sr = S + (size_t)row * (n / 128u);
        const bool vec8 = (((uintptr_t)ar | (uintptr_t)gr) & 7u) == 0u;
        for (uint32_t kb = wave; kb < n / 128u; kb += THR / 32u) {
            const uint32_t c0 = kb * 128u + lane * 4u;
            uint16_t ab[4], gb[4];
            if (vec8) {
                const uint2 av = *(const uint2*)(ar + c0);
                const uint2 gv = *(const uint2*)(gr + c0);
                ab[0] = (uint16_t)(av.x & 0xffffu); ab[1] = (uint16_t)(av.x >> 16);
                ab[2] = (uint16_t)(av.y & 0xffffu); ab[3] = (uint16_t)(av.y >> 16);
                gb[0] = (uint16_t)(gv.x & 0xffffu); gb[1] = (uint16_t)(gv.x >> 16);
                gb[2] = (uint16_t)(gv.y & 0xffffu); gb[3] = (uint16_t)(gv.y >> 16);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) { ab[j] = ar[c0 + j]; gb[j] = gr[c0 + j]; }
            }
            float v[4];
            float m = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint16_t y = gate_prod_bf16(ab[j], gb[j]);
                if (yr) yr[c0 + j] = y;
                v[j] = bf2f(y);
                m = fmaxf(m, fabsf(v[j]));
            }
            m = gen_wave_max32(m);
            const float sc = m > 0.0f ? m * (1.0f / 127.0f) : 1.0f;
            if (lane == 0u) Sr[kb] = sc;
            *(uint32_t*)(qr + c0) = gen_q8_pack4_i8(v[0], v[1], v[2], v[3], 1.0f / sc);
        }
        if constexpr (CH::on) gen_chain_done();
        return;
    }

    extern __shared__ uint16_t ybuf[];
    __shared__ float lm[THR / 32u];
    const uint32_t tid = threadIdx.x;
    float m = 0.0f;
    const bool vec16 = (n & 7u) == 0u && (((uintptr_t)ar | (uintptr_t)gr) & 15u) == 0u &&
                       (!yr || (((uintptr_t)yr) & 15u) == 0u);
    if (vec16) {
        const uint4* av4 = (const uint4*)ar;
        const uint4* gv4 = (const uint4*)gr;
        uint4* yv4 = (uint4*)ybuf;
        uint4* ov4 = (uint4*)yr;
        const uint32_t n8 = n >> 3;
        for (uint32_t i = tid; i < n8; i += THR) {
            const uint4 aw = av4[i], gw = gv4[i];
            const uint32_t ap[4] = { aw.x, aw.y, aw.z, aw.w };
            const uint32_t gp[4] = { gw.x, gw.y, gw.z, gw.w };
            uint32_t op[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t y0 = gate_prod_bf16((uint16_t)(ap[k] & 0xffffu), (uint16_t)(gp[k] & 0xffffu));
                const uint16_t y1 = gate_prod_bf16((uint16_t)(ap[k] >> 16), (uint16_t)(gp[k] >> 16));
                op[k] = (uint32_t)y0 | ((uint32_t)y1 << 16);
                m = fmaxf(m, fabsf(bf2f(y0)));
                m = fmaxf(m, fabsf(bf2f(y1)));
            }
            const uint4 out4 = make_uint4(op[0], op[1], op[2], op[3]);
            yv4[i] = out4;
            if (ov4) ov4[i] = out4;
        }
    } else {
        for (uint32_t i = tid; i < n; i += THR) {
            const uint16_t y = gate_prod_bf16(ar[i], gr[i]);
            ybuf[i] = y;
            if (yr) yr[i] = y;
            m = fmaxf(m, fabsf(bf2f(y)));
        }
    }
    finish_quant_i8_row<THR>(ybuf, m, qr, S + row, n, lm);
    if constexpr (CH::on) gen_chain_done();
}

enum { SM_GU = 0, SM_Q, SM_S, SM_Y };
enum { GT_A = 0, GT_G, GT_Q, GT_S, GT_Y };

static int rad_silu_mul_quant_i8(const RadArgs* a, RadStream stream, bool grp) {
    int emit_rc = RAD_OK;
    const RadTensor* gu = gen_opt(a, SM_GU);
    const RadTensor* q  = gen_opt(a, SM_Q);
    const RadTensor* s  = gen_opt(a, SM_S);
    const RadTensor* y  = gen_opt(a, SM_Y);
    if (!gu || !q || !s) return GEN_NO(RAD_E_INVAL);
    if (gu->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (y && y->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    long long M = 0, n = 0;
    if (gen_rows_of_n(q, a, &M, &n) != RAD_OK) return GEN_NO(RAD_E_SHAPE);
    if (n % 16 || (grp && n % 128) || !gen_contig(q)) return GEN_NO(RAD_E_SHAPE);
    long long Mg = 0;
    const long long gp = gen_rows_pitch(gu, 2 * n, &Mg);
    if (gp < 0) return GEN_NO(RAD_E_STRIDE);
    if (Mg < M) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(s) != M * (grp ? n / 128 : 1) || !gen_contig(s)) return GEN_NO(RAD_E_SHAPE);
    if (y && gen_numel(y) != M * n) return GEN_NO(RAD_E_SHAPE);
    long long My = M;
    const long long yp = y ? gen_rows_pitch(y, n, &My) : n;
    if (yp < 0) return GEN_NO(RAD_E_STRIDE);
    if (My < M) return GEN_NO(RAD_E_SHAPE);
    const size_t lds = grp ? 0u : (size_t)n * sizeof(uint16_t);
    if (lds > 60 * 1024) return GEN_NO(RAD_E_SHAPE);
    const int thr = gen_act_threads((int)M, (int)n);
    const bool chain = gen_geti_or(a, "chain", 0) != 0 && M <= 64;
#define GEN_SMQ_C(T, G, CH_) GEN_EMIT(stream, (silu_mul_quant_i8_kernel<T, G, CH_>),            \
    dim3((uint32_t)M), dim3(T), lds, (const uint16_t*)gen_p(gu), (signed char*)gen_wp(q),        \
    (float*)gen_wp(s), (uint16_t*)gen_wp(y), (uint32_t)n, (uint32_t)gp, (uint32_t)yp)
#define GEN_SMQ_G(T, G) emit_rc = chain ? GEN_SMQ_C(T, G, r4dchain) : GEN_SMQ_C(T, G, GenUnchained)
#define GEN_SMQ_T(T) do { if (grp) GEN_SMQ_G(T, true); else GEN_SMQ_G(T, false); } while (0)
    if (thr == 1024)     GEN_SMQ_T(1024);
    else if (thr == 512) GEN_SMQ_T(512);
    else if (thr == 256) GEN_SMQ_T(256);
    else return GEN_NO(RAD_E_INVAL);
#undef GEN_SMQ_T
#undef GEN_SMQ_G
#undef GEN_SMQ_C
    return emit_rc;
}

static int rad_gate_mul_quant_i8(const RadArgs* args, RadStream stream, bool grp) {
    int emit_rc = RAD_OK;
    const RadTensor* a = gen_opt(args, GT_A);
    const RadTensor* g = gen_opt(args, GT_G);
    const RadTensor* q = gen_opt(args, GT_Q);
    const RadTensor* s = gen_opt(args, GT_S);
    const RadTensor* y = gen_opt(args, GT_Y);
    if (!a || !g || !q || !s) return GEN_NO(RAD_E_INVAL);
    if (a->dtype != RAD_BF16 || g->dtype != RAD_BF16 || q->dtype != RAD_I8 || s->dtype != RAD_F32)
        return GEN_NO(RAD_E_DTYPE);
    if (y && y->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    long long M = 0, n = 0;
    if (gen_rows_of_n(q, args, &M, &n) != RAD_OK) return GEN_NO(RAD_E_SHAPE);
    if (n % 16 || (grp && n % 128) || !gen_contig(q)) return GEN_NO(RAD_E_SHAPE);
    long long Ma = 0, Mg = 0;
    const long long ap = gen_rows_pitch(a, n, &Ma);
    const long long gp = gen_rows_pitch(g, n, &Mg);
    if (ap < 0 || gp < 0) return GEN_NO(RAD_E_STRIDE);
    if (Ma < M || Mg < M) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(s) != M * (grp ? n / 128 : 1) || !gen_contig(s)) return GEN_NO(RAD_E_SHAPE);
    if (y && gen_numel(y) != M * n) return GEN_NO(RAD_E_SHAPE);
    long long My = M;
    const long long yp = y ? gen_rows_pitch(y, n, &My) : n;
    if (yp < 0) return GEN_NO(RAD_E_STRIDE);
    if (My < M) return GEN_NO(RAD_E_SHAPE);
    const size_t lds = grp ? 0u : (size_t)n * sizeof(uint16_t);
    if (lds > 60 * 1024) return GEN_NO(RAD_E_SHAPE);
    const int thr = gen_act_threads((int)M, (int)n);
    const bool chain = gen_geti_or(args, "chain", 0) != 0 && M <= 64;
#define GEN_GTQ_C(T, G, CH_) GEN_EMIT(stream, (gate_mul_quant_i8_kernel<T, G, CH_>),            \
    dim3((uint32_t)M), dim3(T), lds, (const uint16_t*)gen_p(a), (const uint16_t*)gen_p(g),       \
    (signed char*)gen_wp(q), (float*)gen_wp(s), (uint16_t*)gen_wp(y), (uint32_t)n, (uint32_t)ap, \
    (uint32_t)gp, (uint32_t)yp)
#define GEN_GTQ_G(T, G) emit_rc = chain ? GEN_GTQ_C(T, G, r4dchain) : GEN_GTQ_C(T, G, GenUnchained)
#define GEN_GTQ_T(T) do { if (grp) GEN_GTQ_G(T, true); else GEN_GTQ_G(T, false); } while (0)
    if (thr == 1024)     GEN_GTQ_T(1024);
    else if (thr == 512) GEN_GTQ_T(512);
    else if (thr == 256) GEN_GTQ_T(256);
    else return GEN_NO(RAD_E_INVAL);
#undef GEN_GTQ_T
#undef GEN_GTQ_G
#undef GEN_GTQ_C
    return emit_rc;
}

}  // namespace

extern "C" int gen_rad_silu_mul_quant_i8(const RadArgs* a, RadStream stream) {
    return rad_silu_mul_quant_i8(a, stream, false);
}

extern "C" int gen_rad_silu_mul_quant_i8g(const RadArgs* a, RadStream stream) {
    return rad_silu_mul_quant_i8(a, stream, true);
}

extern "C" int gen_rad_gate_mul_quant_i8(const RadArgs* a, RadStream stream) {
    return rad_gate_mul_quant_i8(a, stream, false);
}

extern "C" int gen_rad_gate_mul_quant_i8g(const RadArgs* a, RadStream stream) {
    return rad_gate_mul_quant_i8(a, stream, true);
}

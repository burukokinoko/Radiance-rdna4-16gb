// R4D attention dispatch for Muse Glimmer's sliding-window layers: head_dim 128, 16 queries per
// KV head (32 query heads over 2 KV heads, window 2048). Instantiations of the h256/gqa6 kernel
// templates with WIN = 1, mirroring r4d_attn_paged_h128_gqa8w.hip and r4d_attn_paged_h256_gqa2.hip.
//
// Both bands: decode (q_len * gqa <= 256, so q_len <= 16: the full DFlash2 16-row verify block,
// plain and tree) and the query-tiled prefill kernel. window >= 1 only.
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_common.h"
#include <cmath>
#include <algorithm>
using std::max;
// The decode kernel uses helpers from the prefill unit, so prefill is included first. Both kernels
// are instantiated here with WIN = 1.
#include "r4d_attn_prefill_h256_gqa6.hip"
#include "r4d_attn_decode_h256_gqa6.hip"
#include "rad_kv_i4r.h"   /* rad_kv_i4r_rot_mask */

#define CHK4() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define B_HEAD_DIM   128
#define B_GQA         16
#define B_BLOCK_SIZE  16
#define B_TILE 16                   // decode: r4d_decode_launch_win (r4d_attn_decode_h256_gqa6.hip)
#define B_MAX_ROWS   256            // up to q_len = 16 (16 waves, full DFlash2 verify block)
// The DFlash2 / windowed head_dim 128 decode option set: K prefetch 2 and O_KRAW (dropped for i8).
#define B_OPT  20207163

extern "C" long r4d_attn_decode_h128_gqa16w_scratch_bytes(const R4DArgs* a) {
    return r4d_decode_scratch(a, r4d_decode_splits_win(a, B_TILE), B_OPT);
}

extern "C" int r4d_attn_decode_h128_gqa16w_i8kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI8, 0, B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_i4rkv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI4R, 0, B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_i6rkv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI6R, 0, B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT, 1, B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_tree_i8kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI8 | O_TREE, 0,
                                 B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_tree_i4rkv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI4R | O_TREE, 0,
                                 B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_tree_i6rkv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, (B_OPT & ~O_KRAW) | O_KVI6R | O_TREE, 0,
                                 B_MAX_ROWS>(a, s);
}
extern "C" int r4d_attn_decode_h128_gqa16w_tree_bf16kv(const R4DArgs* a, hipStream_t s) {
    return r4d_decode_launch_win<B_HEAD_DIM, B_GQA, B_OPT | O_TREE, 1, B_MAX_ROWS>(a, s);
}

// ---- prefill ---------------------------------------------------------------------------------
// The windowless h128 prefill option set with WIN on. At gqa 16 a block covers NWARPS * 16 / 16 = 24
// query positions. window <= 0 would give full attention, but the rows never send one here.
#define P_NWARPS 24
#define P_TILE   48
#define P_OPT    3430923

template <int KVP, int XOPT = 0>
static int prefill_launch_h128_gqa16w(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != B_HEAD_DIM || a->block_size != B_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != B_GQA) return -2;
    constexpr int BQ = (P_NWARPS * 16) / B_GQA;
    dim3 grid((a->q_len + BQ - 1) / BQ, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA,
                                                B_BLOCK_SIZE, KVP, P_OPT | XOPT, 1>),
                       grid, dim3(P_NWARPS * 32), 0, s, *a);
    CHK4();
    return 0;
}

extern "C" int r4d_attn_prefill_h128_gqa16w_i8kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa16w<0, O_KVI8>(a, s);
}
extern "C" int r4d_attn_prefill_h128_gqa16w_i4rkv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa16w<0, O_KVI4R>(a, s);
}
extern "C" int r4d_attn_prefill_h128_gqa16w_i6rkv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa16w<0, O_KVI6R>(a, s);
}
extern "C" int r4d_attn_prefill_h128_gqa16w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa16w<1>(a, s);
}

/* Prefill RadArgs wrappers; the int8 cache's token row is 2 * 128 + 4 bytes, i4r is 128 + 4 and
 * i6r is 192 + 4. The decode wrappers are in r4d_attn_paged_h256_gqa6.hip beside decode_common. */
extern "C" int r4d_rad_attn_prefill_h128_gqa16w_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, B_HEAD_DIM, 2 * B_HEAD_DIM + 4);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa16w_i8kv(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_prefill_h128_gqa16w_i4r(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, B_HEAD_DIM, B_HEAD_DIM + 4);
    if (rc != RAD_OK) return rc;
    r.i4r_rot = rad_kv_i4r_rot_mask();
    return r4d_attn_prefill_h128_gqa16w_i4rkv(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_prefill_h128_gqa16w_i6r(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, B_HEAD_DIM, B_HEAD_DIM * 3 / 2 + 4);
    if (rc != RAD_OK) return rc;
    r.i4r_rot = rad_kv_i4r_rot_mask();
    return r4d_attn_prefill_h128_gqa16w_i6rkv(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_prefill_h128_gqa16w_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, B_HEAD_DIM);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa16w_bf16kv(&r, (hipStream_t)s);
}

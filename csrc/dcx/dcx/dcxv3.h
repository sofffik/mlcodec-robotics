/*
 * dcxv bitstream version 3: the same block modes, vectors, prediction and contexts as version 2, laid out for fast
 * decoding (research/dcxv-decode-speed on branch dcxv-fast-decode-lab: 5-13x faster than version 2 per thread on
 * servers, file size -0.8..+0.9 %). Header-only, used by libdcx and the FFmpeg codec. Version 1 and 2 code is untouched.
 *
 * Packet: [flags: bit 0 keyframe][version 3][format code][slices]
 *   [map flags: bit p = a context map for plane p follows; every plane on keyframes]
 *   per plane with a map: [varint n][n bytes: 16 x u16le cluster frequencies (sum 4096), then u16le rANS words]
 *   per plane:            [varint n][n bytes: the frame's tables, bits LSB first]
 *   per slice:            [u32le n][n bytes: per plane: [varint side bytes (not on keyframes)][varint words]
 *                          [8 x varint raw bytes of lane k][side info][words, u16le][raw bits of lanes 0..7]]
 * Context map: version-2 context -> one of 16 clusters, learned by the encoder; sent on keyframes and on the frame
 *   after (learned on both frames); kept until the next map. Any later frame may carry a new map for any plane (map
 *   flags); since libdcx 1.4.0 the encoder checks every 16 frames whether a map learned on all frames since the
 *   keyframe saves more than its own bytes, and sends it only then.
 * Tables, per plane and cluster: (not on keyframes) 1 bit "same table as the previous frame"; else 5 bits = the symbol
 *   with the largest frequency, then per other symbol 4 bits l and l - 1 bits b (frequency 0 if l = 0, else
 *   2^(l-1) + b); the largest is 4096 minus the others. Frequencies sum to 4096 (12-bit rANS).
 * Samples: side info of a slice-plane (modes and vectors, binary range coder, version-2 contexts, model reset on
 *   keyframes) comes first. Rows are decoded in groups of 8: at step t, row k of the group decodes sample x = t - 2k.
 *   Each row (lane) has a 32-bit rANS state (first 16 words: the states of lanes 0-7, high word first), renormalised
 *   by 16-bit words read from the one word stream of the slice-plane in lane order. Symbol = 0 for a zero residual,
 *   2c - 1 / 2c for +/- magnitude class c (1..15); the bits below the class base come from the lane's raw-bit stream.
 *   Residuals are sign-folded by the context as in version 2.
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 */
#ifndef DCXV3_H
#define DCXV3_H

#include <stdlib.h>
#include <string.h>
#include "dcxv_core.h"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(DCXV3_NO_SIMD) && (defined(__GNUC__) || defined(_MSC_VER))
#define DCXV3_AVX2 1
#define DCXV3_SIMD 1
#include <immintrin.h>
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(DCXV3_NO_SIMD) && (defined(__GNUC__) || defined(_MSC_VER))
#define DCXV3_NEON 1
#define DCXV3_SIMD 1
#include <arm_neon.h>
#endif
#if defined(__GNUC__)
#define DCX_UNALIGNED __attribute__((aligned(1)))
#else
#define DCX_UNALIGNED
#endif
/* The NEON kind chosen when the caller asks for the default. Apple silicon gets the scalar decoder: the NEON
 * decoder has only ever run on Neoverse-N2 and V3, its gain is smaller on the wider of those two, and no Apple core
 * has executed it. An explicit dcxv_decoder_set_simd(d, DCXV3_SIMD_NEON) still works there. */
#ifndef DCXV3_NEON_DEFAULT
#if defined(__APPLE__)
#define DCXV3_NEON_DEFAULT DCXV3_SIMD_C
#else
#define DCXV3_NEON_DEFAULT DCXV3_SIMD_NEON
#endif
#endif

#define DCXV3_KL   8                  /* rows per group = lanes */
#define DCXV3_NS   32                 /* symbols */
#define DCXV3_NCL  16                 /* context clusters */
#define DCXV3_MAXS 16                 /* slices */
#define DCXV3_SIMD_C       0          /* decoder: scalar */
#define DCXV3_SIMD_GATHER  1          /* AVX2, class tables by gathers (Intel) */
#define DCXV3_SIMD_PERMUTE 2          /* AVX2, class tables by permutes (AMD) */
#define DCXV3_SIMD_NEON    3          /* NEON, one slice-plane per step (AArch64) */
#define DCXV3_SIMD_NEON2   4          /* NEON, two slice-planes in lockstep (AArch64) */
#define DCXV3_SIMD_KINDS   5

static const int dcxv3_cls_base[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256 };
static const int dcxv3_cls_nb[16]   = { 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 7, 9 };
/* per symbol: raw bits and magnitude base (symbol 31 is never used) */
static const int32_t dcxv3_snb[32]   = { 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 7, 7, 9, 9, 0 };
static const int32_t dcxv3_sbase[32] = { 0, 1, 1, 2, 2, 3, 3, 4, 4, 6, 6, 8, 8, 12, 12, 16, 16, 24, 24, 32, 32, 48, 48, 64, 64,
                                         96, 96, 128, 128, 256, 256, 0 };
/* NEON lookup: raw bits in bits 0-3, magnitude base in bits 8-17 (the two AVX2 gathers folded into one) */
static const int32_t dcxv3_nbbs[32] = {
    0 | 0 << 8, 0 | 1 << 8, 0 | 1 << 8, 0 | 2 << 8, 0 | 2 << 8, 0 | 3 << 8, 0 | 3 << 8, 1 | 4 << 8,
    1 | 4 << 8, 1 | 6 << 8, 1 | 6 << 8, 2 | 8 << 8, 2 | 8 << 8, 2 | 12 << 8, 2 | 12 << 8, 3 | 16 << 8,
    3 | 16 << 8, 3 | 24 << 8, 3 | 24 << 8, 4 | 32 << 8, 4 | 32 << 8, 4 | 48 << 8, 4 | 48 << 8, 5 | 64 << 8,
    5 | 64 << 8, 5 | 96 << 8, 5 | 96 << 8, 7 | 128 << 8, 7 | 128 << 8, 9 | 256 << 8, 9 | 256 << 8, 0
};
static inline int dcxv3_class(int a) { int c = 15; while (dcxv3_cls_base[c] > a) c--; return c; }

static inline uint32_t dcxv3_rd16(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8; }
static inline uint32_t dcxv3_rd32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static inline void dcxv3_put16(DcxBuf *b, uint32_t v) { dcx_put(b, (uint8_t)v); dcx_put(b, (uint8_t)(v >> 8)); }
static inline void dcxv3_putv(DcxBuf *b, uint32_t v) { while (v >= 128) { dcx_put(b, (uint8_t)(v | 128)); v >>= 7; } dcx_put(b, (uint8_t)v); }
static inline void dcxv3_putb(DcxBuf *b, const void *d, size_t n) { const uint8_t *s = (const uint8_t *)d; size_t i; for (i = 0; i < n; i++) dcx_put(b, s[i]); }
/* varint at *pos (< n); -1 if it runs past n or past 32 bits */
static inline int dcxv3_getv(const uint8_t *b, size_t n, size_t *pos, uint32_t *v)
{
    uint32_t r = 0; int s;
    for (s = 0; s < 35; s += 7) {
        uint8_t c;
        if (*pos >= n) return -1;
        c = b[(*pos)++];
        if (s == 28 && c > 15) return -1;
        r |= (uint32_t)(c & 127) << s;
        if (!(c & 128)) { *v = r; return 0; }
    }
    return -1;
}
static inline int dcxv3_popcnt8(int m)
{
#if defined(__GNUC__)
    return __builtin_popcount((unsigned)m);
#else
    m = (m & 0x55) + (m >> 1 & 0x55); m = (m & 0x33) + (m >> 2 & 0x33); return (m & 0x0f) + (m >> 4);
#endif
}

/* bits, LSB first */
typedef struct Dcxv3BitW { DcxBuf *b; uint64_t acc; int n; } Dcxv3BitW;
static inline void dcxv3_bput(Dcxv3BitW *w, uint32_t v, int k)
{
    w->acc |= (uint64_t)v << w->n; w->n += k;
    while (w->n >= 8) { dcx_put(w->b, (uint8_t)w->acc); w->acc >>= 8; w->n -= 8; }
}
static inline void dcxv3_bflush(Dcxv3BitW *w) { if (w->n > 0) dcx_put(w->b, (uint8_t)w->acc); w->acc = 0; w->n = 0; }
typedef struct Dcxv3BitR { const uint8_t *b; size_t n, pos; int err; } Dcxv3BitR;
static inline uint32_t dcxv3_bget(Dcxv3BitR *r, int k)
{
    uint32_t v = 0; int q;
    if (r->pos + (size_t)k > r->n * 8) { r->err = 1; return 0; }
    for (q = 0; q < k; q++, r->pos++) v |= (uint32_t)(r->b[r->pos >> 3] >> (r->pos & 7) & 1) << q;
    return v;
}

/* floor(log2(x) * 65536) for x >= 1, integer only (the encoder's decisions are the same on every platform) */
static inline uint32_t dcxv3_lq(uint64_t x)
{
    int e = 63, i;
    uint64_t m;
    uint32_t r;
    while (!(x >> e)) e--;
    m = e >= 31 ? x >> (e - 31) : x << (31 - e);
    r = (uint32_t)e << 16;
    for (i = 15; i >= 0; i--) {
        m = (m * m) >> 31;
        if (m >= ((uint64_t)1 << 32)) { m >>= 1; r |= 1u << i; }
    }
    return r;
}

typedef struct Dcxv3Side { DcxvSt ms[9], mv[2]; } Dcxv3Side;
static inline void dcxv3_side_reset(Dcxv3Side *m)
{
    int i;
    for (i = 0; i < 9; i++) dcxv_st_reset(&m->ms[i]);
    for (i = 0; i < 2; i++) dcxv_st_reset(&m->mv[i]);
}

/* slice split, the same as version 2 */
typedef struct Dcxv3Geom { int bits, planes, ns, pw[3], ph[3], y0[DCXV3_MAXS][3], y1[DCXV3_MAXS][3]; } Dcxv3Geom;

/* the streams of one slice-plane inside a packet: raw bits of lane k are bits [8 roff[k], rend[k]) after raw */
typedef struct Dcxv3Plane { const uint8_t *side, *words, *raw; uint32_t nside, nwords, roff[DCXV3_KL], rend[DCXV3_KL]; } Dcxv3Plane;

/* ------------------------------------------------------------------ context map and tables */
/* context -> cluster for one plane: k-means on the symbol counts cc[context][symbol] with the code length as distance */
typedef struct Dcxv3Ord { uint32_t n; int c; } Dcxv3Ord;
static inline int dcxv3_ord_cmp(const void *a, const void *b)
{
    const Dcxv3Ord *x = (const Dcxv3Ord *)a, *y = (const Dcxv3Ord *)b;
    if (x->n != y->n) return x->n > y->n ? -1 : 1;
    return x->c < y->c ? -1 : x->c > y->c;
}
static inline int dcxv3_learn_map(uint8_t *map, const uint32_t *cc)
{
    Dcxv3Ord *o = (Dcxv3Ord *)malloc(sizeof(Dcxv3Ord) * DCXV_NCTX);
    uint64_t cent[DCXV3_NCL * DCXV3_NS];
    uint32_t lg[DCXV3_NCL * DCXV3_NS];
    int nused = 0, N, it, c, m, k;
    if (!o) return -1;
    memset(map, 0, DCXV_NCTX);
    for (c = 0; c < DCXV_NCTX; c++) {
        uint32_t n = 0;
        for (k = 0; k < DCXV3_NS; k++) n += cc[(size_t)c * DCXV3_NS + k];
        if (n) { o[nused].n = n; o[nused].c = c; nused++; }
    }
    qsort(o, (size_t)nused, sizeof(*o), dcxv3_ord_cmp);
    N = nused < DCXV3_NCL ? nused : DCXV3_NCL;
    memset(cent, 0, sizeof(cent));
    for (m = 0; m < N; m++) for (k = 0; k < DCXV3_NS; k++) cent[m * DCXV3_NS + k] = cc[(size_t)o[m].c * DCXV3_NS + k];
    for (it = 0; it < 12 && N > 0; it++) {
        for (m = 0; m < N; m++) {
            uint64_t s = 0;
            for (k = 0; k < DCXV3_NS; k++) s += 20 * cent[m * DCXV3_NS + k] + 1;
            for (k = 0; k < DCXV3_NS; k++) lg[m * DCXV3_NS + k] = dcxv3_lq(s) - dcxv3_lq(20 * cent[m * DCXV3_NS + k] + 1);
        }
        for (c = 0; c < nused; c++) {
            const uint32_t *h = cc + (size_t)o[c].c * DCXV3_NS;
            uint64_t bc = ~(uint64_t)0;
            int best = 0;
            for (m = 0; m < N; m++) {
                uint64_t b = 0;
                for (k = 0; k < DCXV3_NS; k++) b += (uint64_t)h[k] * lg[m * DCXV3_NS + k];
                if (b < bc) { bc = b; best = m; }
            }
            map[o[c].c] = (uint8_t)best;
        }
        memset(cent, 0, sizeof(cent));
        for (c = 0; c < nused; c++)
            for (k = 0; k < DCXV3_NS; k++) cent[map[o[c].c] * DCXV3_NS + k] += cc[(size_t)o[c].c * DCXV3_NS + k];
    }
    free(o);
    return 0;
}
/* frequencies (sum 4096) from counts: every seen symbol gets at least 1, the rest goes to the most frequent */
static inline void dcxv3_quantise(const uint32_t *h, int n, uint16_t *fq)
{
    uint64_t tot = 0;
    int s, big = 0, sum = 0;
    for (s = 0; s < n; s++) tot += h[s];
    for (s = 0; s < n; s++) {
        int f = tot ? (int)((uint64_t)h[s] * 4096 / tot) : (s == 0 ? 4096 : 0);
        if (tot && h[s] && f < 1) f = 1;
        fq[s] = (uint16_t)f; sum += f;
        if (fq[s] > fq[big]) big = s;
    }
    fq[big] = (uint16_t)(fq[big] + 4096 - sum);
}
/* map of one plane as bytes: 16 frequencies, then static 12-bit rANS over the cluster ids of all contexts */
static inline int dcxv3_map_write(DcxBuf *o, const uint8_t *map)
{
    uint32_t h[DCXV3_NCL] = { 0 }, x = 1u << 16, cum[DCXV3_NCL + 1];
    uint16_t fq[DCXV3_NCL], *w = (uint16_t *)malloc(sizeof(uint16_t) * (DCXV_NCTX + 8));
    size_t nw = 0, i;
    int c;
    if (!w) return -1;
    for (c = 0; c < DCXV_NCTX; c++) h[map[c]]++;
    dcxv3_quantise(h, DCXV3_NCL, fq);
    for (cum[0] = 0, c = 0; c < DCXV3_NCL; c++) cum[c + 1] = cum[c] + fq[c];
    for (c = DCXV_NCTX; c-- > 0;) {
        uint32_t f = fq[map[c]];
        if ((uint64_t)x >= ((uint64_t)f << 20)) { w[nw++] = (uint16_t)x; x >>= 16; }
        x = ((x / f) << 12) + (x % f) + cum[map[c]];
    }
    for (c = 0; c < DCXV3_NCL; c++) dcxv3_put16(o, fq[c]);
    dcxv3_put16(o, x >> 16); dcxv3_put16(o, x & 0xffff);
    for (i = nw; i-- > 0;) dcxv3_put16(o, w[i]);
    free(w);
    return 0;
}
static inline int dcxv3_map_read(uint8_t *map, const uint8_t *b, size_t n)
{
    uint32_t fq[DCXV3_NCL], cum[DCXV3_NCL + 1], x;
    size_t nw, rd = 2;
    int c;
    if (n < 2 * DCXV3_NCL + 4 || (n & 1)) return -1;
    for (cum[0] = 0, c = 0; c < DCXV3_NCL; c++) { fq[c] = dcxv3_rd16(b + 2 * c); cum[c + 1] = cum[c] + fq[c]; }
    if (cum[DCXV3_NCL] != 4096) return -1;
    b += 2 * DCXV3_NCL; nw = (n - 2 * DCXV3_NCL) / 2;
    x = dcxv3_rd16(b) << 16 | dcxv3_rd16(b + 2);
    for (c = 0; c < DCXV_NCTX; c++) {
        uint32_t sl = x & 4095; int sy = 0;
        while (cum[sy + 1] <= sl) sy++;
        map[c] = (uint8_t)sy;
        x = fq[sy] * (x >> 12) + sl - cum[sy];
        if (x < (1u << 16)) {
            if (rd >= nw) return -1;
            x = x << 16 | dcxv3_rd16(b + 2 * rd++);
        }
    }
    return 0;
}
static inline int dcxv3_bitlen(uint32_t f) { int l = 0; while (f) { l++; f >>= 1; } return l; }
static inline int dcxv3_table_bits(const uint16_t *fq)
{
    int big = 0, s, b = 5;
    for (s = 1; s < DCXV3_NS; s++) if (fq[s] > fq[big]) big = s;
    for (s = 0; s < DCXV3_NS; s++) if (s != big) { int l = dcxv3_bitlen(fq[s]); b += 4 + (l > 1 ? l - 1 : 0); }
    return b;
}
static inline void dcxv3_table_put(Dcxv3BitW *w, const uint16_t *fq)
{
    int big = 0, s;
    for (s = 1; s < DCXV3_NS; s++) if (fq[s] > fq[big]) big = s;
    dcxv3_bput(w, (uint32_t)big, 5);
    for (s = 0; s < DCXV3_NS; s++)
        if (s != big) {
            int l = dcxv3_bitlen(fq[s]);
            dcxv3_bput(w, (uint32_t)l, 4);
            if (l > 1) dcxv3_bput(w, fq[s] - (1u << (l - 1)), l - 1);
        }
}
static inline int dcxv3_table_get(Dcxv3BitR *r, uint16_t *fq)
{
    int big = (int)dcxv3_bget(r, 5), s, sum = 0;
    for (s = 0; s < DCXV3_NS; s++)
        if (s != big) {
            int l = (int)dcxv3_bget(r, 4);
            uint32_t f = l == 0 ? 0 : l == 1 ? 1 : (1u << (l - 1)) + dcxv3_bget(r, l - 1);
            if (l > 13) return -1;
            fq[s] = (uint16_t)f; sum += (int)f;
        }
    if (r->err || sum > 4096) return -1;
    fq[big] = (uint16_t)(4096 - sum);
    return 0;
}
/* decoder lookup table of one cluster: lut[slot] = symbol | start << 5 | frequency << 17 */
static inline void dcxv3_lut_fill(int32_t *lut, const uint16_t *fq)
{
    int s, st = 0, sl;
    for (s = 0; s < DCXV3_NS; s++) {
        for (sl = st; sl < st + fq[s]; sl++) lut[sl] = s | st << 5 | fq[s] << 17;
        st += fq[s];
    }
}

/* ------------------------------------------------------------------ sample-size templates */
#define PIX    uint8_t
#define PMAX   255
#define PHALF  128
#define Q11    dcxv_q11
#define Q5     dcxv_q5
#define REF    DcxvRef
#define NBRS   dcxv_nbrs
#define MVPRED dcxv_mvpred
#define PATCH  dcxv_patch
#define N(x)   x##_8
#include "dcxv3_template.h"
#undef PIX
#undef PMAX
#undef PHALF
#undef Q11
#undef Q5
#undef REF
#undef NBRS
#undef MVPRED
#undef PATCH
#undef N
#define PIX    uint16_t
#define PMAX   1023
#define PHALF  512
#define Q11    dcxv_q11_10
#define Q5     dcxv_q5_10
#define REF    DcxvRef_10
#define NBRS   dcxv_nbrs_10
#define MVPRED dcxv_mvpred_10
#define PATCH  dcxv_patch_10
#define N(x)   x##_10
#include "dcxv3_template.h"
#undef PIX
#undef PMAX
#undef PHALF
#undef Q11
#undef Q5
#undef REF
#undef NBRS
#undef MVPRED
#undef PATCH
#undef N

/* ------------------------------------------------------------------ AVX2 decoder (compiled for AVX2, picked at run time) */
#ifdef DCXV3_AVX2
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,popcnt"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,popcnt")
#endif
typedef struct Dcxv3St { __m256i O1, O2, R1, R2, R3, X, OFF, P; } Dcxv3St;
#define DCXV3_V(a) _mm256_set1_epi32(a)
static inline __m256i dcxv3x_sh1(__m256i v, int s)
{
    return _mm256_blend_epi32(_mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6)), DCXV3_V(s), 1);
}
static inline __m256i dcxv3x_m11(__m256i c) { return _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(c, 3), _mm256_slli_epi32(c, 1)), c); }
static inline __m256i dcxv3x_m5(__m256i c) { return _mm256_add_epi32(_mm256_slli_epi32(c, 2), c); }
static inline __m256i dcxv3x_med(__m256i a, __m256i b, __m256i c)
{
    __m256i mn = _mm256_min_epi32(a, b), mx = _mm256_max_epi32(a, b);
    return _mm256_max_epi32(mn, _mm256_min_epi32(mx, _mm256_sub_epi32(_mm256_add_epi32(a, b), c)));
}
static inline __m256i dcxv3x_gat8(const uint8_t *base, __m256i idx)
{
    return _mm256_and_si256(_mm256_i32gather_epi32((const int *)(const void *)base, idx, 1), DCXV3_V(255));
}
/* 32-entry table lookup with four in-register permutes (no gather) */
static inline __m256i dcxv3x_lut32(__m256i T0, __m256i T1, __m256i T2, __m256i T3, __m256i i)
{
    __m256 b3 = _mm256_castsi256_ps(_mm256_slli_epi32(i, 28)), b4 = _mm256_castsi256_ps(_mm256_slli_epi32(i, 27));
    __m256 lo = _mm256_blendv_ps(_mm256_castsi256_ps(_mm256_permutevar8x32_epi32(T0, i)), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(T1, i)), b3);
    __m256 hi = _mm256_blendv_ps(_mm256_castsi256_ps(_mm256_permutevar8x32_epi32(T2, i)), _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(T3, i)), b3);
    return _mm256_castps_si256(_mm256_blendv_ps(lo, hi, b4));
}
static inline __m256i dcxv3x_lut32_nb(__m256i i)
{
    return dcxv3x_lut32(_mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, 1), _mm256_setr_epi32(1, 1, 1, 2, 2, 2, 2, 3),
                        _mm256_setr_epi32(3, 3, 3, 4, 4, 4, 4, 5), _mm256_setr_epi32(5, 5, 5, 7, 7, 9, 9, 0), i);
}
static inline __m256i dcxv3x_lut32_base(__m256i i)
{
    return dcxv3x_lut32(_mm256_setr_epi32(0, 1, 1, 2, 2, 3, 3, 4), _mm256_setr_epi32(4, 6, 6, 8, 8, 12, 12, 16),
                        _mm256_setr_epi32(16, 24, 24, 32, 32, 48, 48, 64), _mm256_setr_epi32(64, 96, 96, 128, 128, 256, 256, 0), i);
}
#define PIX    uint8_t
#define PMAX   255
#define PHALF  128
#define T11A 0
#define T11B 1
#define T11C 3
#define T11D 7
#define T11E 15
#define T5A 0
#define T5B 4
#define REF    DcxvRef
#define N(x)   x##_8
#include "dcxv3_avx2.h"
#undef PIX
#undef PMAX
#undef PHALF
#undef T11A
#undef T11B
#undef T11C
#undef T11D
#undef T11E
#undef T5A
#undef T5B
#undef REF
#undef N
#define PIX    uint16_t
#define PMAX   1023
#define PHALF  512
#define T11A 0
#define T11B 4
#define T11C 12
#define T11D 28
#define T11E 60
#define T5A 0
#define T5B 16
#define REF    DcxvRef_10
#define N(x)   x##_10
#include "dcxv3_avx2.h"
#undef PIX
#undef PMAX
#undef PHALF
#undef T11A
#undef T11B
#undef T11C
#undef T11D
#undef T11E
#undef T5A
#undef T5B
#undef REF
#undef N
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
static inline void dcxv3_cpuid(int leaf, unsigned r[4]) { int t[4]; __cpuidex(t, leaf, 0); memcpy(r, t, sizeof(t)); }
static inline unsigned long long dcxv3_xcr0(void) { return _xgetbv(0); }
#else
#include <cpuid.h>
static inline void dcxv3_cpuid(int leaf, unsigned r[4]) { __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]); }
static inline unsigned long long dcxv3_xcr0(void)
{
    unsigned a, d;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(a), "=d"(d) : "c"(0));   /* xgetbv */
    return (unsigned long long)d << 32 | a;
}
#endif
/* the decoder this CPU runs fastest: AVX2 with permutes on AMD, with gathers elsewhere, else scalar */
static inline int dcxv3_cpu_simd(void)
{
    unsigned r[4];
    char v[13];
    dcxv3_cpuid(0, r);
    memcpy(v, &r[1], 4); memcpy(v + 4, &r[3], 4); memcpy(v + 8, &r[2], 4); v[12] = 0;
    if (r[0] < 7) return DCXV3_SIMD_C;
    dcxv3_cpuid(1, r);
    if (!(r[2] >> 27 & 1) || !(r[2] >> 28 & 1) || (dcxv3_xcr0() & 6) != 6) return DCXV3_SIMD_C;
    dcxv3_cpuid(7, r);
    if (!(r[1] >> 5 & 1)) return DCXV3_SIMD_C;
    return !strcmp(v, "AuthenticAMD") || !strcmp(v, "HygonGenuine") ? DCXV3_SIMD_PERMUTE : DCXV3_SIMD_GATHER;
}
static inline int dcxv3_default_simd(void) { return dcxv3_cpu_simd(); }
#endif
/* ------------------------------------------------------------------ NEON decoder (AArch64; Advanced SIMD is baseline) */
#ifdef DCXV3_NEON
/* 8 lanes in two 128-bit registers. Every operation below is the NEON twin of the AVX2 one in dcxv3_avx2.h. */
typedef struct Dcxv3V { int32x4_t a, b; } Dcxv3V;   /* 8 lanes, 32-bit: the rANS state, bit positions, indices */
typedef int16x8_t Dcxv3W;                          /* 8 lanes, 16-bit: everything from neighbours to samples */
typedef struct Dcxv3St { Dcxv3W O1, O2, R1, R2, R3; Dcxv3V X, P; uint32_t off; } Dcxv3St;
typedef uint32_t dcxv3n_u32u DCX_UNALIGNED;        /* the raw-bit and patch streams are read at any byte offset */

static inline Dcxv3V dcxv3n_mk(int32x4_t a, int32x4_t b) { Dcxv3V r; r.a = a; r.b = b; return r; }
static inline Dcxv3V dcxv3n_dup(int32_t x) { return dcxv3n_mk(vdupq_n_s32(x), vdupq_n_s32(x)); }
static inline Dcxv3V dcxv3n_add(Dcxv3V x, Dcxv3V y) { return dcxv3n_mk(vaddq_s32(x.a, y.a), vaddq_s32(x.b, y.b)); }
static inline Dcxv3V dcxv3n_sub(Dcxv3V x, Dcxv3V y) { return dcxv3n_mk(vsubq_s32(x.a, y.a), vsubq_s32(x.b, y.b)); }
static inline Dcxv3V dcxv3n_mul(Dcxv3V x, Dcxv3V y) { return dcxv3n_mk(vmulq_s32(x.a, y.a), vmulq_s32(x.b, y.b)); }
static inline Dcxv3V dcxv3n_and(Dcxv3V x, Dcxv3V y) { return dcxv3n_mk(vandq_s32(x.a, y.a), vandq_s32(x.b, y.b)); }
static inline Dcxv3V dcxv3n_or(Dcxv3V x, Dcxv3V y) { return dcxv3n_mk(vorrq_s32(x.a, y.a), vorrq_s32(x.b, y.b)); }
static inline Dcxv3V dcxv3n_eor(Dcxv3V x, Dcxv3V y) { return dcxv3n_mk(veorq_s32(x.a, y.a), veorq_s32(x.b, y.b)); }
static inline Dcxv3V dcxv3n_min(Dcxv3V x, Dcxv3V y) { return dcxv3n_mk(vminq_s32(x.a, y.a), vminq_s32(x.b, y.b)); }
static inline Dcxv3V dcxv3n_max(Dcxv3V x, Dcxv3V y) { return dcxv3n_mk(vmaxq_s32(x.a, y.a), vmaxq_s32(x.b, y.b)); }
static inline Dcxv3V dcxv3n_abs(Dcxv3V x) { return dcxv3n_mk(vabsq_s32(x.a), vabsq_s32(x.b)); }
static inline Dcxv3V dcxv3n_clz(Dcxv3V x) { return dcxv3n_mk(vclzq_s32(x.a), vclzq_s32(x.b)); }
/* The NEON quantisers replace the threshold ladders with a count of leading zeros, which is only the same thing
 * while every threshold is (2^k - 1) << SH. The 10-bit ladders are overridable (DCXV_T10, DCXV_T10B in
 * dcxv_core.h), and the scalar and AVX2 decoders would simply follow new constants while this one diverged in
 * silence, so the shape is asserted here instead. */
#define DCXV3N_L11_(sh, a, b, c, d, e) ((a) == (0 << (sh)) && (b) == (1 << (sh)) && (c) == (3 << (sh)) && \
                                        (d) == (7 << (sh)) && (e) == (15 << (sh)))
#define DCXV3N_L5_(sh, a, b)           ((a) == (0 << (sh)) && (b) == (1 << (sh)))
#define DCXV3N_L11(sh, ...) DCXV3N_L11_(sh, __VA_ARGS__)
#define DCXV3N_L5(sh, ...)  DCXV3N_L5_(sh, __VA_ARGS__)
typedef char dcxv3n_ladder_check[(DCXV3N_L11(0, 0, 1, 3, 7, 15) && DCXV3N_L5(2, 0, 4) &&
                                  DCXV3N_L11(2, DCXV_T10) && DCXV3N_L5(4, DCXV_T10B)) ? 1 : -1];
static inline Dcxv3V dcxv3n_gt(Dcxv3V x, Dcxv3V y)
{
    return dcxv3n_mk(vreinterpretq_s32_u32(vcgtq_s32(x.a, y.a)), vreinterpretq_s32_u32(vcgtq_s32(x.b, y.b)));
}
static inline Dcxv3V dcxv3n_eq(Dcxv3V x, Dcxv3V y)
{
    return dcxv3n_mk(vreinterpretq_s32_u32(vceqq_s32(x.a, y.a)), vreinterpretq_s32_u32(vceqq_s32(x.b, y.b)));
}
/* lane = mask ? t : f (the mask is all ones or all zeros, as the comparisons give) */
static inline Dcxv3V dcxv3n_bsl(Dcxv3V mask, Dcxv3V t, Dcxv3V f)
{
    return dcxv3n_mk(vbslq_s32(vreinterpretq_u32_s32(mask.a), t.a, f.a), vbslq_s32(vreinterpretq_u32_s32(mask.b), t.b, f.b));
}
/* shifts by a constant (macros: the count must reach the intrinsic as a literal) */
#define dcxv3n_shl(v, n) dcxv3n_mk(vshlq_n_s32((v).a, (n)), vshlq_n_s32((v).b, (n)))
#define dcxv3n_srl(v, n) dcxv3n_mk(vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32((v).a), (n))), \
                                   vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32((v).b), (n))))
#define dcxv3n_sra(v, n) dcxv3n_mk(vshrq_n_s32((v).a, (n)), vshrq_n_s32((v).b, (n)))
/* per-lane shift counts */
static inline Dcxv3V dcxv3n_shlv(Dcxv3V x, Dcxv3V n) { return dcxv3n_mk(vshlq_s32(x.a, n.a), vshlq_s32(x.b, n.b)); }
static inline Dcxv3V dcxv3n_srlv(Dcxv3V x, Dcxv3V n)
{
    return dcxv3n_mk(vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(x.a), vnegq_s32(n.a))),
                     vreinterpretq_s32_u32(vshlq_u32(vreinterpretq_u32_s32(x.b), vnegq_s32(n.b))));
}
static inline Dcxv3V dcxv3n_m11(Dcxv3V c)
{
    return dcxv3n_add(dcxv3n_add(dcxv3n_shl(c, 3), dcxv3n_shl(c, 1)), c);
}
static inline Dcxv3V dcxv3n_m5(Dcxv3V c) { return dcxv3n_add(dcxv3n_shl(c, 2), c); }
static inline Dcxv3V dcxv3n_med(Dcxv3V a, Dcxv3V b, Dcxv3V c)
{
    Dcxv3V mn = dcxv3n_min(a, b), mx = dcxv3n_max(a, b);
    return dcxv3n_max(mn, dcxv3n_min(mx, dcxv3n_sub(dcxv3n_add(a, b), c)));
}
/* lanes moved up by one, scalar s into lane 0 */
static inline Dcxv3V dcxv3n_sh1(Dcxv3V v, int32_t s)
{
    return dcxv3n_mk(vextq_s32(vdupq_n_s32(s), v.a, 3), vextq_s32(v.a, v.b, 3));
}
static inline Dcxv3V dcxv3n_k1(void)
{
    static const int32_t a[4] = { 0, 1, 2, 3 }, b[4] = { 4, 5, 6, 7 };
    return dcxv3n_mk(vld1q_s32(a), vld1q_s32(b));
}
static inline Dcxv3V dcxv3n_k2(void)
{
    static const int32_t a[4] = { 0, 2, 4, 6 }, b[4] = { 8, 10, 12, 14 };
    return dcxv3n_mk(vld1q_s32(a), vld1q_s32(b));
}
static inline Dcxv3V dcxv3n_lane0(void)
{
    static const int32_t a[4] = { -1, 0, 0, 0 };
    return dcxv3n_mk(vld1q_s32(a), vdupq_n_s32(0));
}
static inline Dcxv3V dcxv3n_lane01(void)
{
    static const int32_t a[4] = { -1, -1, 0, 0 };
    return dcxv3n_mk(vld1q_s32(a), vdupq_n_s32(0));
}
/* bit k = lane k is all ones (AVX2 movemask) */
static inline int dcxv3n_mask(Dcxv3V v)
{
    static const uint32_t wa[4] = { 1, 2, 4, 8 }, wb[4] = { 16, 32, 64, 128 };
    uint32x4_t x = vandq_u32(vreinterpretq_u32_s32(v.a), vld1q_u32(wa));
    uint32x4_t y = vandq_u32(vreinterpretq_u32_s32(v.b), vld1q_u32(wb));
    return (int)vaddvq_u32(vaddq_u32(x, y));
}
static inline Dcxv3V dcxv3n_load(const int32_t *p) { return dcxv3n_mk(vld1q_s32(p), vld1q_s32(p + 4)); }
static inline void dcxv3n_store(int32_t *p, Dcxv3V v) { vst1q_s32(p, v.a); vst1q_s32(p + 4, v.b); }
/* the three lookups NEON has no gather for: an index per lane, the value loaded straight into that lane */
#define DCXV3N_IDX(i, k) ((uint32_t)vgetq_lane_s32(i, k))
static inline Dcxv3V dcxv3n_g8(const uint8_t *b, Dcxv3V i)
{
    int32x4_t x = vdupq_n_s32((int32_t)b[DCXV3N_IDX(i.a, 0)]), y = vdupq_n_s32((int32_t)b[DCXV3N_IDX(i.b, 0)]);
    x = vsetq_lane_s32((int32_t)b[DCXV3N_IDX(i.a, 1)], x, 1);
    x = vsetq_lane_s32((int32_t)b[DCXV3N_IDX(i.a, 2)], x, 2);
    x = vsetq_lane_s32((int32_t)b[DCXV3N_IDX(i.a, 3)], x, 3);
    y = vsetq_lane_s32((int32_t)b[DCXV3N_IDX(i.b, 1)], y, 1);
    y = vsetq_lane_s32((int32_t)b[DCXV3N_IDX(i.b, 2)], y, 2);
    y = vsetq_lane_s32((int32_t)b[DCXV3N_IDX(i.b, 3)], y, 3);
    return dcxv3n_mk(x, y);
}
static inline Dcxv3V dcxv3n_g32(const int32_t *b, Dcxv3V i)
{
    int32x4_t x = vdupq_n_s32(0), y = vdupq_n_s32(0);
    x = vld1q_lane_s32(b + DCXV3N_IDX(i.a, 0), x, 0); y = vld1q_lane_s32(b + DCXV3N_IDX(i.b, 0), y, 0);
    x = vld1q_lane_s32(b + DCXV3N_IDX(i.a, 1), x, 1); y = vld1q_lane_s32(b + DCXV3N_IDX(i.b, 1), y, 1);
    x = vld1q_lane_s32(b + DCXV3N_IDX(i.a, 2), x, 2); y = vld1q_lane_s32(b + DCXV3N_IDX(i.b, 2), y, 2);
    x = vld1q_lane_s32(b + DCXV3N_IDX(i.a, 3), x, 3); y = vld1q_lane_s32(b + DCXV3N_IDX(i.b, 3), y, 3);
    return dcxv3n_mk(x, y);
}
/* 32 bits at byte offset (index << sh) of a byte stream, per lane (AVX2: a gather with scale 1 or 2) */
DCX_INLINE Dcxv3V dcxv3n_gw(const uint8_t *b, Dcxv3V i, const int sh)
{
    uint32x4_t x = vdupq_n_u32(0), y = vdupq_n_u32(0);
    x = vld1q_lane_u32((const dcxv3n_u32u *)(const void *)(b + (DCXV3N_IDX(i.a, 0) << sh)), x, 0);
    y = vld1q_lane_u32((const dcxv3n_u32u *)(const void *)(b + (DCXV3N_IDX(i.b, 0) << sh)), y, 0);
    x = vld1q_lane_u32((const dcxv3n_u32u *)(const void *)(b + (DCXV3N_IDX(i.a, 1) << sh)), x, 1);
    y = vld1q_lane_u32((const dcxv3n_u32u *)(const void *)(b + (DCXV3N_IDX(i.b, 1) << sh)), y, 1);
    x = vld1q_lane_u32((const dcxv3n_u32u *)(const void *)(b + (DCXV3N_IDX(i.a, 2) << sh)), x, 2);
    y = vld1q_lane_u32((const dcxv3n_u32u *)(const void *)(b + (DCXV3N_IDX(i.b, 2) << sh)), y, 2);
    x = vld1q_lane_u32((const dcxv3n_u32u *)(const void *)(b + (DCXV3N_IDX(i.a, 3) << sh)), x, 3);
    y = vld1q_lane_u32((const dcxv3n_u32u *)(const void *)(b + (DCXV3N_IDX(i.b, 3) << sh)), y, 3);
    return dcxv3n_mk(vreinterpretq_s32_u32(x), vreinterpretq_s32_u32(y));
}
/* renormalisation words: lane k takes the word at ix[4k..4k+1] of the 8 loaded here, zero elsewhere (TBL gives 0 for
 * an index of 16 or more). Branch-free, the twin of the AVX2 permute by pfx[mask]. */
static inline Dcxv3V dcxv3n_words(const uint8_t *w, const uint8_t *ix)
{
    uint8x16_t src = vld1q_u8(w);
    return dcxv3n_mk(vreinterpretq_s32_u8(vqtbl1q_u8(src, vld1q_u8(ix))),
                     vreinterpretq_s32_u8(vqtbl1q_u8(src, vld1q_u8(ix + 16))));
}
/* ---- the pixel part of the step: all eight rows in ONE register ----
 * Samples, predictions, the quantised gradients and the context all fit in 16 bits: the widest spatial context is
 * (5*11+5)*11+5 = 665, then (665*5+2)*5+2 = 16637, and the widest temporal one is 665 + DCXV_NSP + 666 = 17994,
 * against int16's 32767. Sample differences are at most +/-1023 and predictions at most 1023 + 767. So everything
 * from the neighbours to the reconstructed sample is one Dcxv3W instead of a Dcxv3V pair, which halves that work;
 * only the rANS state, the bit positions and the table indices stay 32 bits. Checked byte-for-byte against the
 * scalar decoder, so the narrowing is not an approximation anywhere. */
static inline Dcxv3W dcxv3w_dup(int16_t x) { return vdupq_n_s16(x); }
static inline Dcxv3W dcxv3w_add(Dcxv3W a, Dcxv3W b) { return vaddq_s16(a, b); }
static inline Dcxv3W dcxv3w_sub(Dcxv3W a, Dcxv3W b) { return vsubq_s16(a, b); }
static inline Dcxv3W dcxv3w_and(Dcxv3W a, Dcxv3W b) { return vandq_s16(a, b); }
static inline Dcxv3W dcxv3w_eor(Dcxv3W a, Dcxv3W b) { return veorq_s16(a, b); }
static inline Dcxv3W dcxv3w_min(Dcxv3W a, Dcxv3W b) { return vminq_s16(a, b); }
static inline Dcxv3W dcxv3w_max(Dcxv3W a, Dcxv3W b) { return vmaxq_s16(a, b); }
static inline Dcxv3W dcxv3w_abs(Dcxv3W a) { return vabsq_s16(a); }
static inline Dcxv3W dcxv3w_clz(Dcxv3W a) { return vclzq_s16(a); }
static inline Dcxv3W dcxv3w_mul(Dcxv3W a, int16_t b) { return vmulq_n_s16(a, b); }
static inline Dcxv3W dcxv3w_gt(Dcxv3W a, Dcxv3W b) { return vreinterpretq_s16_u16(vcgtq_s16(a, b)); }
static inline Dcxv3W dcxv3w_eq(Dcxv3W a, Dcxv3W b) { return vreinterpretq_s16_u16(vceqq_s16(a, b)); }
static inline Dcxv3W dcxv3w_bsl(Dcxv3W m, Dcxv3W t, Dcxv3W f) { return vbslq_s16(vreinterpretq_u16_s16(m), t, f); }
#define dcxv3w_shl(v, n) vshlq_n_s16((v), (n))
#define dcxv3w_sra(v, n) vshrq_n_s16((v), (n))
/* lanes moved up by one, scalar s into lane 0 */
static inline Dcxv3W dcxv3w_sh1(Dcxv3W v, int16_t s) { return vextq_s16(vdupq_n_s16(s), v, 7); }
static inline Dcxv3W dcxv3w_med(Dcxv3W a, Dcxv3W b, Dcxv3W c)
{
    Dcxv3W mn = vminq_s16(a, b), mx = vmaxq_s16(a, b);
    return vmaxq_s16(mn, vminq_s16(mx, vsubq_s16(vaddq_s16(a, b), c)));
}
static inline Dcxv3W dcxv3w_k1(void)
{
    static const int16_t a[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    return vld1q_s16(a);
}
static inline Dcxv3W dcxv3w_k2(void)
{
    static const int16_t a[8] = { 0, 2, 4, 6, 8, 10, 12, 14 };
    return vld1q_s16(a);
}
static inline Dcxv3W dcxv3w_lane0(void)
{
    static const int16_t a[8] = { -1, 0, 0, 0, 0, 0, 0, 0 };
    return vld1q_s16(a);
}
static inline Dcxv3W dcxv3w_lane01(void)
{
    static const int16_t a[8] = { -1, -1, 0, 0, 0, 0, 0, 0 };
    return vld1q_s16(a);
}
static inline int dcxv3w_mask(Dcxv3W v)
{
    static const uint16_t w[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    return (int)vaddvq_u16(vandq_u16(vreinterpretq_u16_s16(v), vld1q_u16(w)));
}
/* the bridges between the two domains */
static inline Dcxv3V dcxv3w_wide(Dcxv3W v) { return dcxv3n_mk(vmovl_s16(vget_low_s16(v)), vmovl_s16(vget_high_s16(v))); }
static inline Dcxv3W dcxv3n_narrow(Dcxv3V v) { return vcombine_s16(vmovn_s32(v.a), vmovn_s32(v.b)); }
/* bits 16-31 of each 32-bit lane, as 16-bit lanes (the upper sample of a packed pair) */
static inline Dcxv3W dcxv3n_narrow_hi(Dcxv3V v)
{
    return vcombine_s16(vmovn_s32(vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(v.a), 16))),
                        vmovn_s32(vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(v.b), 16))));
}
static inline void dcxv3w_store(int16_t *p, Dcxv3W v) { vst1q_s16(p, v); }
/* the context-map lookup, straight from a 16-bit context into a 16-bit cluster */
static inline Dcxv3W dcxv3w_g8(const uint8_t *b, Dcxv3W i)
{
    Dcxv3W r = vdupq_n_s16((int16_t)b[(uint16_t)vgetq_lane_s16(i, 0)]);
    r = vsetq_lane_s16((int16_t)b[(uint16_t)vgetq_lane_s16(i, 1)], r, 1);
    r = vsetq_lane_s16((int16_t)b[(uint16_t)vgetq_lane_s16(i, 2)], r, 2);
    r = vsetq_lane_s16((int16_t)b[(uint16_t)vgetq_lane_s16(i, 3)], r, 3);
    r = vsetq_lane_s16((int16_t)b[(uint16_t)vgetq_lane_s16(i, 4)], r, 4);
    r = vsetq_lane_s16((int16_t)b[(uint16_t)vgetq_lane_s16(i, 5)], r, 5);
    r = vsetq_lane_s16((int16_t)b[(uint16_t)vgetq_lane_s16(i, 6)], r, 6);
    r = vsetq_lane_s16((int16_t)b[(uint16_t)vgetq_lane_s16(i, 7)], r, 7);
    return r;
}
#define PIX    uint8_t
#define PMAX   255
#define PHALF  128
#define QSH11  0                 /* the 11-level thresholds are (2^k - 1) << QSH11 */
#define QSH5   2                 /* the 5-level thresholds are (2^k - 1) << QSH5 */
#define REF    DcxvRef
#define N(x)   x##_8
#include "dcxv3_neon.h"
#undef PIX
#undef PMAX
#undef PHALF
#undef QSH11
#undef QSH5
#undef REF
#undef N
#define PIX    uint16_t
#define PMAX   1023
#define PHALF  512
#define QSH11  2                 /* the 11-level thresholds are (2^k - 1) << QSH11 */
#define QSH5   4                 /* the 5-level thresholds are (2^k - 1) << QSH5 */
#define REF    DcxvRef_10
#define N(x)   x##_10
#include "dcxv3_neon.h"
#undef PIX
#undef PMAX
#undef PHALF
#undef QSH11
#undef QSH5
#undef REF
#undef N
/* Advanced SIMD is mandatory in AArch64, so there is nothing to test for; the kind is the faster of the two */
static inline int dcxv3_cpu_simd(void) { return DCXV3_SIMD_NEON; }         /* Advanced SIMD is mandatory here */
static inline int dcxv3_default_simd(void) { return DCXV3_NEON_DEFAULT; }
#endif

#ifndef DCXV3_SIMD
static inline int dcxv3_cpu_simd(void) { return DCXV3_SIMD_C; }
static inline int dcxv3_default_simd(void) { return DCXV3_SIMD_C; }
#endif
/* The 16-bit lanes of the NEON step hold the sample index x = t - 2k, which reaches w + 13, so a plane wider than
 * this many samples must use the scalar decoder. No real picture comes close (8K luma is 7680), but a caller can
 * ask for any width, and silently wrapping would be a wrong decode rather than a slow one. */
#define DCXV3_NEON_MAXW 32000

/* a kind this build can actually run (a request for another one falls back to scalar) */
static inline int dcxv3_simd_ok(int k)
{
#if defined(DCXV3_AVX2)
    return k == DCXV3_SIMD_C || k == DCXV3_SIMD_GATHER || k == DCXV3_SIMD_PERMUTE;
#elif defined(DCXV3_NEON)
    return k == DCXV3_SIMD_C || k == DCXV3_SIMD_NEON || k == DCXV3_SIMD_NEON2;
#else
    return k == DCXV3_SIMD_C;
#endif
}

/* ------------------------------------------------------------------ decoder */
typedef struct Dcxv3Dec {
    Dcxv3Geom g;
    int simd, key, have_map[3], have_tab[3];
    uint8_t *map[3];
    int32_t *lut[3];
    uint16_t fq[3][DCXV3_NCL * DCXV3_NS];
    Dcxv3Side side[DCXV3_MAXS][3];
    uint8_t *modes[DCXV3_MAXS][3];
    int8_t *mvx[DCXV3_MAXS][3], *mvy[DCXV3_MAXS][3];
    void *pt[DCXV3_MAXS], *zrow;
    uint8_t *buf;
    size_t cap, pad;
    Dcxv3Plane sp[DCXV3_MAXS][3];
    int32_t pfx[256][8];                  /* AVX2 word fetch: lane k of mask m takes word popcount(m & ((1 << k) - 1)) */
#ifdef DCXV3_NEON
    uint8_t nbx[256][32];                 /* the same fetch as TBL byte indices: lane k takes bytes 2w, 2w + 1 */
#endif
} Dcxv3Dec;

#define PIX uint8_t
#define REF DcxvRef
#define N(x) x##_8
#include "dcxv3_drv.h"
#undef PIX
#undef REF
#undef N
#define PIX uint16_t
#define REF DcxvRef_10
#define N(x) x##_10
#include "dcxv3_drv.h"
#undef PIX
#undef REF
#undef N

static inline void dcxv3_dec_free(Dcxv3Dec *d)
{
    int i, p;
    for (p = 0; p < 3; p++) { free(d->map[p]); free(d->lut[p]); d->map[p] = NULL; d->lut[p] = NULL; }
    for (i = 0; i < DCXV3_MAXS; i++) {
        for (p = 0; p < 3; p++) {
            free(d->modes[i][p]); free(d->mvx[i][p]); free(d->mvy[i][p]);
            d->modes[i][p] = NULL; d->mvx[i][p] = d->mvy[i][p] = NULL;
        }
        free(d->pt[i]); d->pt[i] = NULL;
    }
    free(d->zrow); free(d->buf);
    d->zrow = NULL; d->buf = NULL; d->cap = 0;
}
/* The one place a decoder kind is chosen: the caller's request, what this build and CPU can run, and the width
 * limit of the 16-bit lanes, all together. Every caller must go through this -- the width limit was once applied in
 * dcxv3_dec_init alone while dcxv_decoder_set_simd overwrote it, which put a wrong decode behind a public API. */
static inline int dcxv3_pick_simd(const Dcxv3Geom *g, int simd)
{
    int k = simd < 0 ? dcxv3_default_simd()
                     : dcxv3_cpu_simd() && dcxv3_simd_ok(simd) ? simd : DCXV3_SIMD_C;
#ifdef DCXV3_NEON
    if (g->pw[0] > DCXV3_NEON_MAXW) k = DCXV3_SIMD_C;               /* see DCXV3_NEON_MAXW */
#else
    (void)g;
#endif
    return k;
}

/* simd: -1 = the CPU's best, else DCXV3_SIMD_* (AVX2 falls back to scalar when the CPU has none) */
static inline int dcxv3_dec_init(Dcxv3Dec *d, const Dcxv3Geom *g, int simd)
{
    int i, p, k, m, bps = g->bits == 10 ? 2 : 1;
    memset(d, 0, sizeof(*d));
    d->g = *g;
    d->simd = dcxv3_pick_simd(g, simd);
    d->pad = (size_t)(g->pw[0] + 32) * 16 + 256;
    for (m = 0; m < 256; m++) {
        int cnt = 0;
        for (k = 0; k < 8; k++) { d->pfx[m][k] = cnt; cnt += m >> k & 1; }
#ifdef DCXV3_NEON
        for (k = 0; k < 8; k++) {
            uint8_t *x = d->nbx[m] + 4 * k;
            x[0] = (uint8_t)(2 * d->pfx[m][k]); x[1] = (uint8_t)(2 * d->pfx[m][k] + 1); x[2] = 255; x[3] = 255;
        }
#endif
    }
    for (p = 0; p < g->planes; p++) {
        if (!(d->map[p] = (uint8_t *)calloc(DCXV_NCTX + 8, 1))) return -1;
        if (!(d->lut[p] = (int32_t *)calloc((size_t)DCXV3_NCL * 4096 + 8, sizeof(int32_t)))) return -1;
    }
    if (!(d->zrow = calloc((size_t)g->pw[0] + 64, (size_t)bps))) return -1;
    for (i = 0; i < g->ns; i++) {
        if (!(d->pt[i] = malloc((size_t)((g->pw[0] + DCXV_BS - 1) / DCXV_BS) * DCXV_PSZ * bps + 128))) return -1;
        for (p = 0; p < g->planes; p++) {
            size_t nb = (size_t)((g->pw[p] + DCXV_BS - 1) / DCXV_BS) * ((g->y1[i][p] - g->y0[i][p] + DCXV_BS - 1) / DCXV_BS + 1) + 8;
            d->modes[i][p] = (uint8_t *)calloc(nb, 1); d->mvx[i][p] = (int8_t *)calloc(nb, 1); d->mvy[i][p] = (int8_t *)calloc(nb, 1);
            if (!d->modes[i][p] || !d->mvx[i][p] || !d->mvy[i][p]) return -1;
        }
    }
    return 0;
}
/* parses a version-3 packet (copied into a padded buffer). Returns 0, -1 corrupt, -2 out of memory, -4 no keyframe yet */
static inline int dcxv3_dec_packet(Dcxv3Dec *d, const uint8_t *pkt, size_t n)
{
    const Dcxv3Geom *g = &d->g;
    size_t pos = 5;
    uint8_t *b;
    int p, i, c, mflags;
    if (n < 5 || pkt[1] != 3 || pkt[3] != g->ns) return -1;
    d->key = pkt[0] & 1;
    if (d->cap < n + d->pad) {
        free(d->buf);
        d->cap = n + d->pad;
        if (!(d->buf = (uint8_t *)malloc(d->cap))) { d->cap = 0; return -2; }
    }
    b = d->buf;
    memcpy(b, pkt, n);
    memset(b + n, 0, d->pad);
    mflags = b[4];
    if (d->key) {
        if ((mflags & ((1 << g->planes) - 1)) != (1 << g->planes) - 1) return -1;
        for (p = 0; p < 3; p++) d->have_tab[p] = 0;
    }
    for (p = 0; p < g->planes; p++) {
        uint32_t len;
        if (!(mflags >> p & 1)) { if (!d->have_map[p]) return -4; continue; }
        if (dcxv3_getv(b, n, &pos, &len) < 0 || len > n - pos) return -1;
        d->have_map[p] = 0;
        if (dcxv3_map_read(d->map[p], b + pos, len) < 0) return -1;
        d->have_map[p] = 1;
        pos += len;
    }
    for (p = 0; p < g->planes; p++) {
        uint32_t len;
        Dcxv3BitR r;
        if (dcxv3_getv(b, n, &pos, &len) < 0 || len > n - pos) return -1;
        r.b = b + pos; r.n = len; r.pos = 0; r.err = 0;
        for (c = 0; c < DCXV3_NCL; c++) {
            uint16_t *fq = d->fq[p] + c * DCXV3_NS;
            if (!d->key && dcxv3_bget(&r, 1)) {
                if (!d->have_tab[p]) return -1;
                continue;
            }
            if (dcxv3_table_get(&r, fq) < 0) { d->have_tab[p] = 0; return -1; }
            dcxv3_lut_fill(d->lut[p] + c * 4096, fq);
        }
        if (r.err) return -1;
        d->have_tab[p] = 1;
        pos += len;
    }
    if (d->key)
        for (i = 0; i < g->ns; i++) for (p = 0; p < g->planes; p++) dcxv3_side_reset(&d->side[i][p]);
    for (i = 0; i < g->ns; i++) {
        size_t end, len;
        if (n - pos < 4) return -1;
        len = dcxv3_rd32(b + pos);
        pos += 4;
        if (len > n - pos) return -1;
        end = pos + len;
        for (p = 0; p < g->planes; p++) {
            Dcxv3Plane *sp = &d->sp[i][p];
            uint32_t nraw[DCXV3_KL], tot = 0;
            int k;
            sp->nside = 0;
            if (!d->key && dcxv3_getv(b, end, &pos, &sp->nside) < 0) return -1;
            if (dcxv3_getv(b, end, &pos, &sp->nwords) < 0 || sp->nwords < 2 * DCXV3_KL) return -1;
            for (k = 0; k < DCXV3_KL; k++) {
                if (dcxv3_getv(b, end, &pos, &nraw[k]) < 0 || nraw[k] > end - pos) return -1;
                sp->roff[k] = tot; tot += nraw[k]; sp->rend[k] = tot * 8;
            }
            if (sp->nside > end - pos) return -1;
            sp->side = b + pos; pos += sp->nside;
            if (sp->nwords > (end - pos) / 2) return -1;
            sp->words = b + pos; pos += 2 * (size_t)sp->nwords;
            if (tot > end - pos) return -1;
            sp->raw = b + pos; pos += tot;
        }
        if (pos != end) return -1;
    }
    return 0;
}
/* decodes slices i0 .. i0 + cnt - 1 (cnt 1, or 2 = in lockstep) of the parsed packet. cur/ref: planes, strides in samples
 * (ref unused on keyframes). Every row of a plane must be readable 16 samples past its width (rows of the same plane
 * count): the frame buffers need a little padding. Returns 0 or -1 (corrupt data) */
static inline int dcxv3_dec_slices(Dcxv3Dec *d, int i0, int cnt, void *const cur[3], const ptrdiff_t cs[3],
                            const void *const ref[3], const ptrdiff_t rs[3])
{
    return d->g.bits == 10 ? dcxv3_dec_slices_10(d, i0, cnt, cur, cs, ref, rs) : dcxv3_dec_slices_8(d, i0, cnt, cur, cs, ref, rs);
}
/* 1 if slices should be decoded in lockstep pairs on this many threads (a pair costs ~1.75 single slices) */
static inline int dcxv3_use_pairs(int ns, int threads)
{
    int np = (ns + 1) / 2;
    if (threads < 1) threads = 1;
    return ns > 1 && 7 * ((np + threads - 1) / threads) < 4 * ((ns + threads - 1) / threads);
}

/* ------------------------------------------------------------------ encoder */
typedef struct Dcxv3Enc {
    Dcxv3Geom g;
    int since_key;
    int map_period;                                      /* > 1: every map_period frames, a new map if it pays (encoder only) */
    int map_decay;                                       /* map statistics shifted right by this after each new map */
    uint32_t histn[3];                                   /* samples counted in hist (halved before it can overflow) */
    int gop;                                             /* frames per group, 0 = unknown (set by the caller) */
    Dcxv3Side side[DCXV3_MAXS][3];
    DcxBuf sideb[DCXV3_MAXS][3];
    uint16_t *ctx[DCXV3_MAXS][3], *raw[DCXV3_MAXS][3];
    uint8_t *sym[DCXV3_MAXS][3];
    void *pt[DCXV3_MAXS];
    uint8_t *map[3];
    uint32_t *hist[3];                                   /* context x symbol counts since the keyframe (map learning) */
    uint16_t fq[3][DCXV3_NCL * DCXV3_NS], st[3][DCXV3_NCL * DCXV3_NS];
    uint32_t lqt[4097];
} Dcxv3Enc;

static inline void dcxv3_enc_free(Dcxv3Enc *e)
{
    int i, p;
    for (p = 0; p < 3; p++) { free(e->map[p]); free(e->hist[p]); e->map[p] = NULL; e->hist[p] = NULL; }
    for (i = 0; i < DCXV3_MAXS; i++) {
        for (p = 0; p < 3; p++) {
            free(e->ctx[i][p]); free(e->raw[i][p]); free(e->sym[i][p]); free(e->sideb[i][p].d);
            e->ctx[i][p] = e->raw[i][p] = NULL; e->sym[i][p] = NULL; e->sideb[i][p].d = NULL;
        }
        free(e->pt[i]); e->pt[i] = NULL;
    }
}
static inline int dcxv3_enc_init(Dcxv3Enc *e, const Dcxv3Geom *g)
{
    int i, p, f, bps = g->bits == 10 ? 2 : 1;
    memset(e, 0, sizeof(*e));
    e->g = *g;
    e->map_period = 16;
    for (f = 1; f <= 4096; f++) e->lqt[f] = dcxv3_lq((uint64_t)f);
    for (p = 0; p < g->planes; p++) {
        if (!(e->map[p] = (uint8_t *)calloc(DCXV_NCTX + 8, 1))) return -1;
        if (!(e->hist[p] = (uint32_t *)calloc((size_t)DCXV_NCTX * DCXV3_NS, sizeof(uint32_t)))) return -1;
    }
    for (i = 0; i < g->ns; i++) {
        if (!(e->pt[i] = malloc((size_t)((g->pw[0] + DCXV_BS - 1) / DCXV_BS) * DCXV_PSZ * bps + 128))) return -1;
        for (p = 0; p < g->planes; p++) {
            size_t n = (size_t)g->pw[p] * (g->y1[i][p] - g->y0[i][p]) + 1;
            e->ctx[i][p] = (uint16_t *)malloc(n * 2); e->raw[i][p] = (uint16_t *)malloc(n * 2); e->sym[i][p] = (uint8_t *)malloc(n);
            if (!e->ctx[i][p] || !e->raw[i][p] || !e->sym[i][p]) return -1;
        }
    }
    return 0;
}
/* step 1, per slice (slices may run in parallel): side info and the samples' contexts and symbols. cur/ref planes with
 * strides in samples; modes and vectors from the motion search (dcxv2_decide), ignored on keyframes */
static inline void dcxv3_enc_analyse(Dcxv3Enc *e, int i, int key, const void *const cur[3], const ptrdiff_t cs[3],
                              const void *const ref[3], const ptrdiff_t rs[3], uint8_t *const modes[3],
                              int8_t *const mvx[3], int8_t *const mvy[3])
{
    const Dcxv3Geom *g = &e->g;
    int p;
    for (p = 0; p < g->planes; p++) {
        int w = g->pw[p], y0 = g->y0[i][p], y1 = g->y1[i][p], bw = (w + DCXV_BS - 1) / DCXV_BS;
        DcxBuf *sb = &e->sideb[i][p];
        free(sb->d);
        memset(sb, 0, sizeof(*sb));
        if (key) dcxv3_side_reset(&e->side[i][p]);
        if (g->bits == 10) {
            DcxvRef_10 r;
            if (!key) { r.Q = (const uint16_t *)ref[p]; r.qs = rs[p]; r.w = w; r.h = g->ph[p]; r.mvx = mvx[p]; r.mvy = mvy[p]; r.bw = bw; r.y0 = y0; }
            dcxv3_analyse_10(&e->side[i][p], sb, (const uint16_t *)cur[p], cs[p], w, y0, y1, key ? NULL : &r, modes[p],
                             (uint16_t *)e->pt[i], e->ctx[i][p], e->sym[i][p], e->raw[i][p]);
        } else {
            DcxvRef r;
            if (!key) { r.Q = (const uint8_t *)ref[p]; r.qs = rs[p]; r.w = w; r.h = g->ph[p]; r.mvx = mvx[p]; r.mvy = mvy[p]; r.bw = bw; r.y0 = y0; }
            dcxv3_analyse_8(&e->side[i][p], sb, (const uint8_t *)cur[p], cs[p], w, y0, y1, key ? NULL : &r, modes[p],
                            (uint8_t *)e->pt[i], e->ctx[i][p], e->sym[i][p], e->raw[i][p]);
        }
    }
}
/* step 2, once per frame after every slice's step 1: maps and tables; appends the frame header (after the 4 packet
 * bytes) to hdr. Returns 0 or -1 (out of memory) */
/* bits x 65536 of plane p of the current frame under map mp, with the frame's own quantised tables (integer only) */
static inline uint64_t dcxv3_frame_cost(const Dcxv3Enc *e, int p, const uint8_t *mp)
{
    const Dcxv3Geom *g = &e->g;
    uint32_t h[DCXV3_NCL * DCXV3_NS];
    uint64_t b = 0;
    int i, c, s;
    memset(h, 0, sizeof(h));
    for (i = 0; i < g->ns; i++) {
        size_t n = (size_t)g->pw[p] * (g->y1[i][p] - g->y0[i][p]), q;
        const uint16_t *cx = e->ctx[i][p]; const uint8_t *sy = e->sym[i][p];
        for (q = 0; q < n; q++) h[mp[cx[q]] * DCXV3_NS + sy[q]]++;
    }
    for (c = 0; c < DCXV3_NCL; c++) {
        uint16_t fq[DCXV3_NS];
        dcxv3_quantise(h + c * DCXV3_NS, DCXV3_NS, fq);
        for (s = 0; s < DCXV3_NS; s++)
            if (h[c * DCXV3_NS + s]) b += (uint64_t)h[c * DCXV3_NS + s] * (e->lqt[4096] - e->lqt[fq[s]]);
    }
    return b;
}
static inline int dcxv3_enc_frame(Dcxv3Enc *e, int key, DcxBuf *hdr)
{
    const Dcxv3Geom *g = &e->g;
    int p, i, c, s, mflags = 0;
    DcxBuf tb[3], mbuf[3];
    e->since_key = key ? 0 : e->since_key + 1;
    if (key || e->since_key == 1) mflags = (1 << g->planes) - 1;
    memset(tb, 0, sizeof(tb));
    memset(mbuf, 0, sizeof(mbuf));
    for (p = 0; p < g->planes; p++) {                    /* maps: learned on the frames since the keyframe */
        size_t q, nh = (size_t)DCXV_NCTX * DCXV3_NS;
        if (key) { memset(e->hist[p], 0, sizeof(uint32_t) * nh); e->histn[p] = 0; }
        if (mflags || e->map_period > 0) {               /* statistics for the next map */
            for (i = 0; i < g->ns; i++) {
                size_t n = (size_t)g->pw[p] * (g->y1[i][p] - g->y0[i][p]);
                const uint16_t *cx = e->ctx[i][p]; const uint8_t *sy = e->sym[i][p];
                for (q = 0; q < n; q++) e->hist[p][(size_t)cx[q] * DCXV3_NS + sy[q]]++;
                e->histn[p] += n;
            }
            if (e->histn[p] > (1u << 30)) { for (q = 0; q < nh; q++) e->hist[p][q] >>= 1; e->histn[p] >>= 1; }
        }
        if (mflags >> p & 1) {
            if (dcxv3_learn_map(e->map[p], e->hist[p]) < 0) return -1;
            if (dcxv3_map_write(&mbuf[p], e->map[p]) < 0 || mbuf[p].err) return -1;
        } else if (e->map_period > 1 && e->since_key > 1 && e->since_key % e->map_period == 1) {
            /* a new map only when it pays: this frame's gain, counted for the frames it will serve (map_period, or
               fewer before the next keyframe), must exceed the map's own bytes */
            uint8_t *cand = (uint8_t *)calloc(DCXV_NCTX + 8, 1);
            uint64_t old, nw;
            DcxBuf mb;
            if (!cand || dcxv3_learn_map(cand, e->hist[p]) < 0) { free(cand); return -1; }
            old = dcxv3_frame_cost(e, p, e->map[p]);
            nw = dcxv3_frame_cost(e, p, cand);
            memset(&mb, 0, sizeof(mb));
            if (dcxv3_map_write(&mb, cand) < 0 || mb.err) { free(cand); free(mb.d); return -1; }
            int left = e->gop > 0 && e->gop - e->since_key < e->map_period ? e->gop - e->since_key : e->map_period;
            if (old > nw && (old - nw) * (uint64_t)left > ((uint64_t)mb.n * 8) << 16) {
                memcpy(e->map[p], cand, DCXV_NCTX);
                mbuf[p] = mb;
                mflags |= 1 << p;
            } else free(mb.d);
            free(cand);
        }
        if (!key && (mflags >> p & 1) && e->map_decay > 0) {
            for (q = 0; q < nh; q++) e->hist[p][q] >>= e->map_decay;
            e->histn[p] >>= e->map_decay;
        }
    }
    dcx_put(hdr, (uint8_t)mflags);
    for (p = 0; p < g->planes; p++)
        if (mflags >> p & 1) { dcxv3_putv(hdr, (uint32_t)mbuf[p].n); dcxv3_putb(hdr, mbuf[p].d, mbuf[p].n); free(mbuf[p].d); }
    for (p = 0; p < g->planes; p++) {
        uint32_t h[DCXV3_NCL * DCXV3_NS];
        Dcxv3BitW bw;
        memset(h, 0, sizeof(h));
        for (i = 0; i < g->ns; i++) {
            size_t n = (size_t)g->pw[p] * (g->y1[i][p] - g->y0[i][p]), q;
            const uint16_t *cx = e->ctx[i][p]; const uint8_t *sy = e->sym[i][p]; const uint8_t *mp = e->map[p];
            for (q = 0; q < n; q++) h[mp[cx[q]] * DCXV3_NS + sy[q]]++;
        }
        bw.b = &tb[p]; bw.acc = 0; bw.n = 0;
        for (c = 0; c < DCXV3_NCL; c++) {
            uint16_t fq[DCXV3_NS], *old = e->fq[p] + c * DCXV3_NS;
            const uint32_t *hc = h + c * DCXV3_NS;
            int reuse = 0;
            dcxv3_quantise(hc, DCXV3_NS, fq);
            if (!key) {                                  /* keep the previous table when that costs fewer bits */
                uint64_t cn = 0, co = 0;
                reuse = 1;
                for (s = 0; s < DCXV3_NS; s++)
                    if (hc[s]) {
                        if (!old[s]) { reuse = 0; break; }
                        cn += (uint64_t)hc[s] * (e->lqt[4096] - e->lqt[fq[s]]);
                        co += (uint64_t)hc[s] * (e->lqt[4096] - e->lqt[old[s]]);
                    }
                if (reuse) reuse = co <= cn + ((uint64_t)dcxv3_table_bits(fq) << 16);
                dcxv3_bput(&bw, (uint32_t)reuse, 1);
            }
            if (!reuse) { memcpy(old, fq, sizeof(fq)); dcxv3_table_put(&bw, fq); }
        }
        dcxv3_bflush(&bw);
        for (c = 0; c < DCXV3_NCL; c++) {
            uint16_t st = 0;
            for (s = 0; s < DCXV3_NS; s++) { e->st[p][c * DCXV3_NS + s] = st; st = (uint16_t)(st + e->fq[p][c * DCXV3_NS + s]); }
        }
    }
    for (p = 0; p < g->planes; p++) {
        dcxv3_putv(hdr, (uint32_t)tb[p].n);
        dcxv3_putb(hdr, tb[p].d, tb[p].n);
        if (tb[p].err) hdr->err = 1;
        free(tb[p].d);
    }
    return hdr->err ? -1 : 0;
}
/* step 3, per slice (slices may run in parallel): the slice payload (without its u32 size). Returns 0 or -1 */
static inline int dcxv3_enc_slice(Dcxv3Enc *e, int i, int key, DcxBuf *out)
{
    const Dcxv3Geom *g = &e->g;
    int p, k;
    for (p = 0; p < g->planes; p++) {
        int w = g->pw[p], y0 = g->y0[i][p], y1 = g->y1[i][p], gr, t;
        size_t n = (size_t)w * (y1 - y0), m = 0, nw = 0, q;
        uint32_t *rec = (uint32_t *)malloc(sizeof(uint32_t) * (n + 1));   /* start | frequency << 12 (13 bits) | lane << 25 */
        uint16_t *wd = (uint16_t *)malloc(sizeof(uint16_t) * (n + 16));
        const uint16_t *cx = e->ctx[i][p], *rw = e->raw[i][p];
        const uint8_t *sy = e->sym[i][p], *mp = e->map[p];
        DcxBuf rb[DCXV3_KL];
        Dcxv3BitW bw[DCXV3_KL];
        uint32_t x[DCXV3_KL];
        if (!rec || !wd) { free(rec); free(wd); return -1; }
        memset(rb, 0, sizeof(rb));
        for (k = 0; k < DCXV3_KL; k++) { bw[k].b = &rb[k]; bw[k].acc = 0; bw[k].n = 0; x[k] = 1u << 16; }
        for (gr = y0; gr < y1; gr += DCXV3_KL) {         /* symbols in decoding order */
            int nk = y1 - gr < DCXV3_KL ? y1 - gr : DCXV3_KL, steps = w + 2 * (nk - 1);
            for (t = 0; t < steps; t++)
                for (k = 0; k < nk; k++) {
                    int xx = t - 2 * k, s, c;
                    size_t z;
                    if (xx < 0 || xx >= w) continue;
                    z = (size_t)(gr + k - y0) * w + xx;
                    s = sy[z]; c = mp[cx[z]];
                    rec[m++] = (uint32_t)e->st[p][c * DCXV3_NS + s] | (uint32_t)e->fq[p][c * DCXV3_NS + s] << 12 | (uint32_t)k << 25;
                    if (dcxv3_snb[s]) dcxv3_bput(&bw[k], rw[z], dcxv3_snb[s]);
                }
        }
        for (q = m; q-- > 0;) {                          /* rANS backwards; words come out in reverse decoding order */
            uint32_t r = rec[q], f = r >> 12 & 8191, *xs = &x[r >> 25];
            if ((uint64_t)*xs >= ((uint64_t)f << 20)) { wd[nw++] = (uint16_t)*xs; *xs >>= 16; }
            *xs = ((*xs / f) << 12) + (*xs % f) + (r & 4095);
        }
        for (k = 0; k < DCXV3_KL; k++) dcxv3_bflush(&bw[k]);
        if (!key) dcxv3_putv(out, (uint32_t)e->sideb[i][p].n);
        dcxv3_putv(out, (uint32_t)(nw + 2 * DCXV3_KL));
        for (k = 0; k < DCXV3_KL; k++) dcxv3_putv(out, (uint32_t)rb[k].n);
        if (!key) dcxv3_putb(out, e->sideb[i][p].d, e->sideb[i][p].n);
        for (k = 0; k < DCXV3_KL; k++) { dcxv3_put16(out, x[k] >> 16); dcxv3_put16(out, x[k] & 0xffff); }
        for (q = nw; q-- > 0;) dcxv3_put16(out, wd[q]);
        for (k = 0; k < DCXV3_KL; k++) { dcxv3_putb(out, rb[k].d, rb[k].n); if (rb[k].err) out->err = 1; free(rb[k].d); }
        if (!key && e->sideb[i][p].err) out->err = 1;
        free(rec); free(wd);
    }
    return out->err ? -1 : 0;
}

#endif /* DCXV3_H */

/*
 * dcxv: lossless planar video coder (colour, 8-bit and 10-bit samples), part of dcx.
 * Per frame and per slice: MED prediction or previous-frame prediction chosen per 16x16 block, FFV1-style
 * 5-gradient contexts with sign folding, FFV1-style symbols, count-based adaptive binary range coding.
 * Learned state and the previous frame carry over inside a group of frames (keyframe every g frames).
 * Header-only, no dependencies beyond libc and dcx_core.h (range coder).
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 */
#ifndef DCXV_CORE_H
#define DCXV_CORE_H

#include <stddef.h>
#include "dcx_core.h"

#define DCXV_BS   16
#define DCXV_NSP  (666 * 25 + 13)
#define DCXV_NCTX (DCXV_NSP + 2 * 666 + 1)
#define DCXV_CAP  120

typedef struct DcxvSt { uint16_t p[32], n[32]; } DcxvSt;
typedef struct DcxvModel { DcxvSt *st; DcxvSt ms[9]; DcxvSt mv[2]; } DcxvModel;

static inline void dcxv_st_reset(DcxvSt *s)
{
    int j;
    for (j = 0; j < 32; j++) { s->p[j] = 1024; s->n[j] = 0; }
}
static inline int dcxv_model_alloc(DcxvModel *m)
{
    m->st = (DcxvSt *)malloc(sizeof(DcxvSt) * DCXV_NCTX);
    return m->st ? 0 : -1;
}
static inline void dcxv_model_reset(DcxvModel *m)
{
    int i;
    for (i = 0; i < DCXV_NCTX; i++) dcxv_st_reset(&m->st[i]);
    for (i = 0; i < 9; i++) dcxv_st_reset(&m->ms[i]);
    for (i = 0; i < 2; i++) dcxv_st_reset(&m->mv[i]);
}
static inline void dcxv_model_free(DcxvModel *m) { free(m->st); m->st = NULL; }

/* dcxv_rcp[n] = floor(2^32 / (n + 2)) + 1: (|d| * dcxv_rcp[n]) >> 32 equals |d| / (n + 2) exactly for |d| <= 2048
 * (checked for every d and n), so the adaptation below needs no division */
static const uint32_t dcxv_rcp[DCXV_CAP + 1] = {
    2147483649u, 1431655766u, 1073741825u, 858993460u, 715827883u, 613566757u, 536870913u, 477218589u, 429496730u,
    390451573u, 357913942u, 330382100u, 306783379u, 286331154u, 268435457u, 252645136u, 238609295u, 226050911u,
    214748365u, 204522253u, 195225787u, 186737709u, 178956971u, 171798692u, 165191050u, 159072863u, 153391690u,
    148102321u, 143165577u, 138547333u, 134217729u, 130150525u, 126322568u, 122713352u, 119304648u, 116080198u,
    113025456u, 110127367u, 107374183u, 104755300u, 102261127u, 99882961u, 97612894u, 95443718u, 93368855u,
    91382283u, 89478486u, 87652394u, 85899346u, 84215046u, 82595525u, 81037119u, 79536432u, 78090315u, 76695845u,
    75350304u, 74051161u, 72796056u, 71582789u, 70409300u, 69273667u, 68174085u, 67108865u, 66076420u, 65075263u,
    64103990u, 63161284u, 62245903u, 61356676u, 60492498u, 59652324u, 58835169u, 58040099u, 57266231u, 56512728u,
    55778797u, 55063684u, 54366675u, 53687092u, 53024288u, 52377650u, 51746594u, 51130564u, 50529028u, 49941481u,
    49367441u, 48806447u, 48258060u, 47721859u, 47197443u, 46684428u, 46182445u, 45691142u, 45210183u, 44739243u,
    44278014u, 43826197u, 43383509u, 42949673u, 42524429u, 42107523u, 41698712u, 41297763u, 40904451u, 40518560u,
    40139882u, 39768216u, 39403370u, 39045158u, 38693400u, 38347923u, 38008561u, 37675152u, 37347542u, 37025581u,
    36709123u, 36398028u, 36092163u, 35791395u, 35495598u, 35204650u
};

/* adaptive bit: probability of 0 in 11 bits, rate 1/(n+2) with n capped */
DCX_INLINE int dcxv_bit(DcxCoder *c, DcxvSt *s, int i, int bit, const int enc)
{
    uint32_t bound = (c->range >> 11) * s->p[i];
    int b, n, d, p, q;
    if (enc) {
        b = bit;
        if (!b) c->range = bound; else { c->low += bound; c->range -= bound; }
        while (c->range < (1u << 24)) { c->range <<= 8; dcx_shift_low(c); }
    } else {
        /* branch-free (same result): m is all ones when the decoded bit is 1. The bit is hard to predict,
         * so a branch here is mispredicted often; this makes decoding 6-17 % faster (research/speed). */
        uint32_t m = 0u - (uint32_t)(c->code >= bound);
        b = (int)(m & 1u);
        c->code -= bound & m;
        c->range = (bound & ~m) | ((c->range - bound) & m);
        while (c->range < (1u << 24)) { c->range <<= 8; c->code = (c->code << 8) | dcx_next(c); }
    }
    n = s->n[i];
    p = s->p[i];
    d = (b ? 0 : 2048) - p;
    {
        int sm = d >> 31;                                 /* -1 when d < 0: |d| and the sign without a branch */
        q = (int)(((uint64_t)(uint32_t)((d ^ sm) - sm) * dcxv_rcp[n]) >> 32);
        p += (q ^ sm) - sm;
    }
    if (p < 31) p = 31;
    if (p > 2017) p = 2017;
    s->p[i] = (uint16_t)p;
    if (n < DCXV_CAP) s->n[i] = (uint16_t)(n + 1);
    return b;
}
/* FFV1-style symbol: zero flag, exponent in unary, mantissa bits, sign */
DCX_INLINE int dcxv_sym(DcxCoder *c, DcxvSt *s, int v, const int enc)
{
    int a, e, i, r, neg;
    if (dcxv_bit(c, s, 0, enc ? (v == 0) : 0, enc)) return 0;
    a = enc ? (v < 0 ? -v : v) : 0;
    e = 0;
    if (enc) while ((a >> (e + 1)) != 0) e++;
    for (i = 0; ; i++)
        if (!dcxv_bit(c, s, 1 + (i < 9 ? i : 9), enc ? (i < e) : 0, enc)) break;
    e = i;
    r = 1;
    for (i = e - 1; i >= 0; i--) r = (r << 1) | dcxv_bit(c, s, 22 + (i < 9 ? i : 9), enc ? ((a >> i) & 1) : 0, enc);
    neg = dcxv_bit(c, s, 11 + (e < 10 ? e : 10), enc ? (v < 0) : 0, enc);
    return neg ? -r : r;
}

static inline int dcxv_q11(int d) { int a = d < 0 ? -d : d, l = (a > 0) + (a > 1) + (a > 3) + (a > 7) + (a > 15); return d < 0 ? -l : l; }
static inline int dcxv_q5(int d)  { int a = d < 0 ? -d : d, l = (a > 0) + (a > 4); return d < 0 ? -l : l; }
static inline int dcxv_med(int a, int b, int c) { int mx = a > b ? a : b, mn = a < b ? a : b; return c >= mx ? mn : c <= mn ? mx : a + b - c; }

/* ======================= version 2: motion vectors in half pixels ======================= */
#define DCXV_R      8     /* search range in whole pixels */
#define DCXV_LAMBDA 4     /* weight of vector bits in the encoder's decision (encoder only; 16 until 2026-11-19, see research/floor/RESULTS.md section 7) */
#define DCXV_PS  (DCXV_BS + 2)
#define DCXV_PSZ ((DCXV_BS + 1) * DCXV_PS)
static inline int dcxv_med3(int a, int b, int c) { return a > b ? (b > c ? b : (a > c ? c : a)) : (a > c ? a : (b > c ? c : b)); }

/* context quantisers for 10-bit samples: the 8-bit thresholds times 4 with exact zero kept as its own level,
 * because the two extra bits are mostly noise. Part of the 10-bit bitstream (format codes 5-8): never change
 * them for those codes. Chosen on tuning clips, checked on held-out clips: research/tenbit/RESULTS.md */
#ifndef DCXV_T10
#define DCXV_T10 0, 4, 12, 28, 60
#endif
#ifndef DCXV_T10B
#define DCXV_T10B 0, 16
#endif
static inline int dcxv_q11_10(int d)
{
    static const int t[5] = { DCXV_T10 };
    int a = d < 0 ? -d : d, l = (a > t[0]) + (a > t[1]) + (a > t[2]) + (a > t[3]) + (a > t[4]);
    return d < 0 ? -l : l;
}
static inline int dcxv_q5_10(int d)
{
    static const int t[2] = { DCXV_T10B };
    int a = d < 0 ? -d : d, l = (a > t[0]) + (a > t[1]);
    return d < 0 ? -l : l;
}
#ifndef DCXV_LAMBDA_10
#define DCXV_LAMBDA_10 (2 * DCXV_LAMBDA)   /* vector penalty for 10-bit samples (encoder only) */
#endif

/* 8-bit samples: the original coder, names unchanged */
#define DCXV_PIXEL    uint8_t
#define DCXV_PMAX     255
#define DCXV_PHALF    128
#define DCXV_Q11(d)   dcxv_q11(d)
#define DCXV_Q5(d)    dcxv_q5(d)
#define DCXV_LAMBDA_T DCXV_LAMBDA
#include "dcxv_template.h"
#undef DCXV_PIXEL
#undef DCXV_PMAX
#undef DCXV_PHALF
#undef DCXV_Q11
#undef DCXV_Q5
#undef DCXV_LAMBDA_T

/* 10-bit samples in 16-bit words: the same coder again, every name ends in _10 (DcxvRef becomes DcxvRef_10) */
#define DCXV_PIXEL    uint16_t
#define DCXV_PMAX     1023
#define DCXV_PHALF    512
#define DCXV_Q11(d)   dcxv_q11_10(d)
#define DCXV_Q5(d)    dcxv_q5_10(d)
#define DCXV_LAMBDA_T DCXV_LAMBDA_10
#define dcxv_nbrs        dcxv_nbrs_10
#define dcxv_tpred       dcxv_tpred_10
#define dcxv_decide      dcxv_decide_10
#define dcxv_code_plane  dcxv_code_plane_10
#define DcxvRef          DcxvRef_10
#define dcxv_px          dcxv_px_10
#define dcxv_hs          dcxv_hs_10
#define dcxv_blk         dcxv_blk_10
#define dcxv_R           dcxv_R_10
#define dcxv_mc          dcxv_mc_10
#define dcxv_patch       dcxv_patch_10
#define dcxv2_tpred      dcxv2_tpred_10
#define dcxv_mvpred      dcxv_mvpred_10
#define dcxv_sad         dcxv_sad_10
#define dcxv_mode_costs  dcxv_mode_costs_10
#define dcxv2_decide     dcxv2_decide_10
#define dcxv2_code_plane dcxv2_code_plane_10
#include "dcxv_template.h"
#undef dcxv_nbrs
#undef dcxv_tpred
#undef dcxv_decide
#undef dcxv_code_plane
#undef DcxvRef
#undef dcxv_px
#undef dcxv_hs
#undef dcxv_blk
#undef dcxv_R
#undef dcxv_mc
#undef dcxv_patch
#undef dcxv2_tpred
#undef dcxv_mvpred
#undef dcxv_sad
#undef dcxv_mode_costs
#undef dcxv2_decide
#undef dcxv2_code_plane
#undef DCXV_PIXEL
#undef DCXV_PMAX
#undef DCXV_PHALF
#undef DCXV_Q11
#undef DCXV_Q5
#undef DCXV_LAMBDA_T

#endif /* DCXV_CORE_H */

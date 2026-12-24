/*
 * dcxv bitstream version 3, NEON (AArch64 Advanced SIMD) decoder of one sample size. Included by dcxv3.h once per
 * sample size with PIX, PMAX, PHALF, the quantiser threshold shifts QSH11 and QSH5, REF, PATCH and N(name).
 * No include guard.
 *
 * Same layout and same decisions as the AVX2 decoder (dcxv3_avx2.h): the 8 rows of a group sit in the 8 lanes of one
 * vector, row k runs 2 samples behind row k-1, and the neighbours of row k come from row k-1's earlier outputs
 * shifted by one lane. A NEON register holds 4 lanes, so every vector here is a pair (Dcxv3V) of two 128-bit
 * registers. NEON has no gather: each table lookup is 8 scalar address computations whose values are loaded straight
 * into the vector lanes (LD1 (single structure)), which costs about as much as one AVX2 vpgatherdd.
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 */

/* Quantised gradient with the sign of d. The thresholds of both quantisers are (2^k - 1) << SH for k = 0, 1, 2...
 * (8-bit: 0, 1, 3, 7, 15 with SH = 0 and 0, 4 with SH = 2; 10-bit: 0, 4, 12, 28, 60 with SH = 2 and 0, 16 with
 * SH = 4), so the level is a count of leading zeros, not a run of comparisons:
 *     level = min(LMAX, K - clz(|d| + (1 << SH) - 1)) = K - max(clz(...), K - LMAX),  K = 16 - SH (lane width)
 * which is 4 instructions instead of 11 per 8 lanes. Checked against the threshold form over every |d| in
 * research/dcxv-neon/qtest.c. d == 0 still gives 0 (threshold A is 0 in both quantisers). */
#define DCXV3_QK11 (16 - QSH11)
#define DCXV3_QK5  (16 - QSH5)
static inline Dcxv3W N(dcxv3x_q11)(Dcxv3W d)
{
    Dcxv3W a = dcxv3w_abs(d), l, m;
    l = dcxv3w_sub(dcxv3w_dup(DCXV3_QK11),
                   dcxv3w_max(dcxv3w_clz(dcxv3w_add(a, dcxv3w_dup((1 << QSH11) - 1))), dcxv3w_dup(DCXV3_QK11 - 5)));
    m = dcxv3w_sra(d, 15);
    return dcxv3w_sub(dcxv3w_eor(l, m), m);
}
static inline Dcxv3W N(dcxv3x_q5)(Dcxv3W d)
{
    Dcxv3W a = dcxv3w_abs(d), l, m;
    l = dcxv3w_sub(dcxv3w_dup(DCXV3_QK5),
                   dcxv3w_max(dcxv3w_clz(dcxv3w_add(a, dcxv3w_dup((1 << QSH5) - 1))), dcxv3w_dup(DCXV3_QK5 - 2)));
    m = dcxv3w_sra(d, 15);
    return dcxv3w_sub(dcxv3w_eor(l, m), m);
}

/* the five patch samples of each lane (q0, qL, qT, qTL, qTR); qL q0 and qTL qT qTR are adjacent in memory, so one
 * unaligned 32-bit load serves two or three of them (8-bit samples: 2 loads per lane, 10-bit: 3) */
#if PMAX == 255
#define DCXV3_PATCH5(pt, idx, q0, qL, qT, qTL, qTR) do {                                                            \
        Dcxv3V g0_ = dcxv3n_gw((const uint8_t *)(const void *)(pt), dcxv3n_sub(idx, dcxv3n_dup(1)), 0);             \
        Dcxv3V g1_ = dcxv3n_gw((const uint8_t *)(const void *)(pt), dcxv3n_sub(idx, dcxv3n_dup(DCXV_PS + 1)), 0);   \
        Dcxv3W w0_ = dcxv3n_narrow(g0_), w1_ = dcxv3n_narrow(g1_), w2_ = dcxv3n_narrow_hi(g1_);                     \
        qL = dcxv3w_and(w0_, dcxv3w_dup(255)); q0 = dcxv3w_and(dcxv3w_sra(w0_, 8), dcxv3w_dup(255));                \
        qTL = dcxv3w_and(w1_, dcxv3w_dup(255)); qT = dcxv3w_and(dcxv3w_sra(w1_, 8), dcxv3w_dup(255));               \
        qTR = dcxv3w_and(w2_, dcxv3w_dup(255));                                                                     \
    } while (0)
#else
#define DCXV3_PATCH5(pt, idx, q0, qL, qT, qTL, qTR) do {                                                            \
        Dcxv3V g0_ = dcxv3n_gw((const uint8_t *)(const void *)(pt), dcxv3n_sub(idx, dcxv3n_dup(1)), 1);             \
        Dcxv3V g1_ = dcxv3n_gw((const uint8_t *)(const void *)(pt), dcxv3n_sub(idx, dcxv3n_dup(DCXV_PS + 1)), 1);   \
        Dcxv3V g2_ = dcxv3n_gw((const uint8_t *)(const void *)(pt), dcxv3n_sub(idx, dcxv3n_dup(DCXV_PS - 1)), 1);   \
        qL = dcxv3n_narrow(g0_); q0 = dcxv3n_narrow_hi(g0_);                                                        \
        qTL = dcxv3n_narrow(g1_); qT = dcxv3n_narrow_hi(g1_);                                                       \
        qTR = dcxv3n_narrow(g2_);                                                                                   \
    } while (0)
#endif

typedef struct N(Dcxv3Job) {
    PIX *P; ptrdiff_t ls; int w, y0, y1, ngroups;
    const REF *r; const uint8_t *modes; PIX *pt; const PIX *zrow;
    const uint8_t *cmap; const int32_t *lut; const uint8_t *words, *raw; const uint8_t (*nbx)[32];
    const Dcxv3Plane *sp;
    const PIX *up, *up2; const uint8_t *mrow; PIX *rows[DCXV3_KL]; Dcxv3V RP; Dcxv3St s; int first, nk;
} N(Dcxv3Job);

/* one wavefront step; EDGE = 1 applies the picture-edge / slice-top rules and masks the lanes outside the plane */
DCX_INLINE void N(dcxv3x_step)(const int EDGE, Dcxv3St *s, int t, int w, int first, int nk,
                               const PIX *up, const PIX *up2, PIX *const *rows, const uint8_t *mrow, const PIX *pt,
                               Dcxv3V RP, const uint8_t *cmap, const int32_t *lut, const uint8_t *w3, const uint8_t *r3,
                               const uint8_t (*nbx)[32])
{
    Dcxv3W X = dcxv3w_sub(dcxv3w_dup((int16_t)t), dcxv3w_k2());
    Dcxv3W TRr = dcxv3w_sh1(s->O1, (int16_t)up[t + 1]);
    Dcxv3W L = s->O1, LL = s->O2, T = s->R1, TL = s->R2, TR = TRr, TT = dcxv3w_sh1(s->R3, (int16_t)up2[t]);
    Dcxv3W pred, c, m, O, on;
    Dcxv3V v;
    int act = 0xff, k;
    on = dcxv3w_dup(-1);
    if (EDGE) {
        Dcxv3W x0 = dcxv3w_eq(X, dcxv3w_dup(0)), x01 = dcxv3w_gt(dcxv3w_dup(2), X), xr = dcxv3w_eq(X, dcxv3w_dup((int16_t)(w - 1)));
        on = dcxv3w_and(dcxv3w_gt(X, dcxv3w_dup(-1)), dcxv3w_gt(dcxv3w_dup((int16_t)w), X));
        on = dcxv3w_and(on, dcxv3w_gt(dcxv3w_dup((int16_t)nk), dcxv3w_k1()));
        act = dcxv3w_mask(on);
        L = dcxv3w_bsl(x0, T, L); TL = dcxv3w_bsl(x0, T, TL); TR = dcxv3w_bsl(xr, T, TR);
        if (first) {
            Dcxv3W M0 = dcxv3w_lane0(), M01 = dcxv3w_lane01();
            Dcxv3W Lf = dcxv3w_bsl(x0, dcxv3w_dup(PHALF), s->O1);
            L = dcxv3w_bsl(M0, Lf, L);
            T = dcxv3w_bsl(M0, Lf, T); TL = dcxv3w_bsl(M0, Lf, TL); TR = dcxv3w_bsl(M0, Lf, TR);
            LL = dcxv3w_bsl(x01, L, LL);
            TT = dcxv3w_bsl(M01, T, TT);
        } else
            LL = dcxv3w_bsl(x01, L, LL);
    }
    /* Which lanes sit in a temporal block is known before any prediction, so when every lane is temporal (the common
     * case in a moving picture: a group spans at most two 16-wide blocks) the spatial predictor and its five
     * quantised gradients are not computed at all. They used to be computed and then blended away, which measured
     * 18 % of a temporal step on Neoverse-N2 (research/dcxv-neon/RESULTS.md). The values are unchanged. */
    Dcxv3W Mv = dcxv3w_dup(0), isT = dcxv3w_dup(0), Xc = dcxv3w_dup(0);
    int tm = 0;
    if (mrow) {
        Xc = dcxv3w_max(dcxv3w_min(X, dcxv3w_dup((int16_t)(w - 1))), dcxv3w_dup(0));
        if (EDGE) { Mv = dcxv3w_g8(mrow, dcxv3w_sra(Xc, 4)); isT = dcxv3w_gt(Mv, dcxv3w_dup(0)); tm = dcxv3w_mask(isT); }
        else {        /* inside the plane the lanes span 15 samples: block t / 16 for x & 15 >= 2k, else the block before */
            int b = t >> 4, ma = mrow[b], mb = mrow[b - 1];
            if (ma == mb) {       /* both blocks the same mode: no vector compare and no mask reduction */
                Mv = dcxv3w_dup((int16_t)ma); tm = ma ? 0xff : 0; isT = dcxv3w_dup(ma ? -1 : 0);
            } else {
                Mv = dcxv3w_bsl(dcxv3w_gt(dcxv3w_dup((int16_t)((t & 15) + 1)), dcxv3w_k2()), dcxv3w_dup((int16_t)ma), dcxv3w_dup((int16_t)mb));
                isT = dcxv3w_gt(Mv, dcxv3w_dup(0));
                tm = dcxv3w_mask(isT);
            }
        }
    }
    if (tm != 0xff) {
        pred = dcxv3w_med(L, T, TL);
        c = dcxv3w_add(dcxv3w_mul(dcxv3w_add(dcxv3w_mul(N(dcxv3x_q11)(dcxv3w_sub(L, TL)), 11), N(dcxv3x_q11)(dcxv3w_sub(TL, T))), 11),
                       N(dcxv3x_q11)(dcxv3w_sub(T, TR)));
        c = dcxv3w_add(dcxv3w_mul(dcxv3w_add(dcxv3w_mul(c, 5), N(dcxv3x_q5)(dcxv3w_sub(LL, L))), 5), N(dcxv3x_q5)(dcxv3w_sub(TT, T)));
    } else { pred = dcxv3w_dup(0); c = dcxv3w_dup(0); }
    if (tm) {
        Dcxv3V Xc32 = dcxv3w_wide(Xc);
        Dcxv3V idx = dcxv3n_add(dcxv3n_add(dcxv3n_mul(dcxv3n_srl(Xc32, 4), dcxv3n_dup(DCXV_PSZ)), RP),
                                dcxv3n_add(dcxv3n_and(Xc32, dcxv3n_dup(15)), dcxv3n_dup(1)));
        Dcxv3W q0, qL, qT, qTL, qTR, p2, ct, off;
        DCXV3_PATCH5(pt, idx, q0, qL, qT, qTL, qTR);
        p2 = dcxv3w_add(q0, dcxv3w_med(dcxv3w_sub(L, qL), dcxv3w_sub(T, qT), dcxv3w_sub(TL, qTL)));
        ct = dcxv3w_add(dcxv3w_mul(dcxv3w_add(dcxv3w_mul(N(dcxv3x_q11)(dcxv3w_sub(L, qL)), 11), N(dcxv3x_q11)(dcxv3w_sub(T, qT))), 11),
                        N(dcxv3x_q11)(dcxv3w_sub(TR, qTR)));
        p2 = dcxv3w_min(dcxv3w_max(p2, dcxv3w_dup(0)), dcxv3w_dup(PMAX));
        p2 = dcxv3w_bsl(dcxv3w_eq(Mv, dcxv3w_dup(1)), q0, p2);
        off = dcxv3w_add(dcxv3w_dup(DCXV_NSP - 666), dcxv3w_mul(Mv, 666));
        if (tm == 0xff) {
            m = dcxv3w_sra(ct, 15);
            pred = p2; c = dcxv3w_add(dcxv3w_abs(ct), off);
        } else {
            pred = dcxv3w_bsl(isT, p2, pred); c = dcxv3w_bsl(isT, ct, c);
            m = dcxv3w_sra(c, 15); c = dcxv3w_add(dcxv3w_abs(c), dcxv3w_and(isT, off));
        }
    } else { m = dcxv3w_sra(c, 15); c = dcxv3w_abs(c); }
    {
        Dcxv3V cl = dcxv3w_wide(dcxv3w_g8(cmap, c)), slot = dcxv3n_and(s->X, dcxv3n_dup(4095));
        Dcxv3V e = dcxv3n_g32(lut, dcxv3n_add(dcxv3n_shl(cl, 12), slot));
        Dcxv3V sy = dcxv3n_and(e, dcxv3n_dup(31)), st = dcxv3n_and(dcxv3n_srl(e, 5), dcxv3n_dup(4095)), fr = dcxv3n_srl(e, 17);
        Dcxv3V Xn = dcxv3n_add(dcxv3n_mul(fr, dcxv3n_srl(s->X, 12)), dcxv3n_sub(slot, st));
        Dcxv3V rn = dcxv3n_eq(dcxv3n_srl(Xn, 16), dcxv3n_dup(0));
        Dcxv3V nbbs = dcxv3n_g32(dcxv3_nbbs, sy), nb = dcxv3n_and(nbbs, dcxv3n_dup(15)), bs = dcxv3n_srl(nbbs, 8);
        Dcxv3V wv, rp, word, bits, sm, on32;
        int rm;
        if (EDGE) { on32 = dcxv3w_wide(on); rn = dcxv3n_and(rn, on32); nb = dcxv3n_and(nb, on32); }
        rm = dcxv3n_mask(rn);
        wv = dcxv3n_words(w3 + 2 * (size_t)s->off, nbx[rm]);
        rp = s->P;
        word = dcxv3n_gw(r3, dcxv3n_srl(rp, 3), 0);
        bits = dcxv3n_and(dcxv3n_srlv(word, dcxv3n_and(rp, dcxv3n_dup(7))),
                          dcxv3n_sub(dcxv3n_shlv(dcxv3n_dup(1), nb), dcxv3n_dup(1)));
        sm = dcxv3n_sub(dcxv3n_and(sy, dcxv3n_dup(1)), dcxv3n_dup(1));
        Xn = dcxv3n_bsl(rn, dcxv3n_or(dcxv3n_shl(Xn, 16), wv), Xn);
        v = dcxv3n_add(bs, bits); v = dcxv3n_sub(dcxv3n_eor(v, sm), sm);
        s->off += (uint32_t)dcxv3_popcnt8(rm); s->P = dcxv3n_add(s->P, nb);
        if (EDGE) { s->X = dcxv3n_bsl(on32, Xn, s->X); v = dcxv3n_and(v, on32); } else s->X = Xn;
    }
    {
        Dcxv3W v16 = dcxv3n_narrow(v);
        v16 = dcxv3w_sub(dcxv3w_eor(v16, m), m);
        O = dcxv3w_and(dcxv3w_add(pred, v16), dcxv3w_dup(PMAX));
    }
    {
        int16_t o[DCXV3_KL];
        dcxv3w_store(o, O);
        if (act == 0xff) for (k = 0; k < DCXV3_KL; k++) rows[k][t - 2 * k] = (PIX)o[k];
        else for (k = 0; k < DCXV3_KL; k++) if (act >> k & 1) rows[k][t - 2 * k] = (PIX)o[k];
    }
    s->O2 = s->O1; s->O1 = O; s->R3 = s->R2; s->R2 = s->R1; s->R1 = TRr;
}

/* start of group gi: row pointers, patches of a new block row, neighbour registers */
static inline void N(dcxv3x_group)(N(Dcxv3Job) *J, int gi)
{
    int w = J->w, y0 = J->y0, y1 = J->y1, bw = (w + DCXV_BS - 1) / DCXV_BS, g = y0 + gi * DCXV3_KL, k;
    int32_t rp[DCXV3_KL];
    J->nk = y1 - g < DCXV3_KL ? y1 - g : DCXV3_KL;
    J->first = gi == 0;
    J->up = g == y0 ? J->zrow : J->P + (ptrdiff_t)(g - 1) * J->ls;
    J->up2 = g - 2 < y0 ? J->zrow : J->P + (ptrdiff_t)(g - 2) * J->ls;
    J->mrow = J->r ? J->modes + (size_t)((g - y0) / DCXV_BS) * bw : NULL;
    for (k = 0; k < DCXV3_KL; k++) {
        J->rows[k] = J->P + (ptrdiff_t)(g + (k < J->nk ? k : 0)) * J->ls;
        rp[k] = (((g - y0 + k) & 15) + 1) * DCXV_PS;
    }
    J->RP = dcxv3n_load(rp);
    if (J->r && (g - y0) % DCXV_BS == 0) N(dcxv3_patches)(J->r, J->modes, w, y0, y1, g, J->pt);
    J->s.O1 = J->s.O2 = J->s.R2 = J->s.R3 = dcxv3w_dup(0);
    J->s.R1 = dcxv3w_and(dcxv3w_dup((int16_t)J->up[0]), dcxv3w_lane0());
}
static inline void N(dcxv3x_init)(N(Dcxv3Job) *J)
{
    int32_t a[DCXV3_KL], c[DCXV3_KL]; int k;
    for (k = 0; k < DCXV3_KL; k++) {
        a[k] = (int32_t)(dcxv3_rd16(J->words + 4 * k) << 16 | dcxv3_rd16(J->words + 4 * k + 2));
        c[k] = (int32_t)(J->sp->roff[k] * 8);
    }
    J->s.X = dcxv3n_load(a);
    J->s.off = 2 * DCXV3_KL;
    J->s.P = dcxv3n_load(c);
}
/* after a group: the streams must not have been read past their ends (corrupt data) */
static inline int N(dcxv3x_check)(const N(Dcxv3Job) *J)
{
    int32_t p[DCXV3_KL]; int k;
    if (J->s.off > J->sp->nwords) return -1;
    dcxv3n_store(p, J->s.P);
    for (k = 0; k < DCXV3_KL; k++) if ((uint32_t)p[k] > J->sp->rend[k]) return -1;
    return 0;
}
#define DCXV3_JSTEP(E, J, t) N(dcxv3x_step)(E, &(J)->s, t, (J)->w, (J)->first, (J)->nk, (J)->up, (J)->up2, (J)->rows, \
                                            (J)->mrow, (J)->pt, (J)->RP, (J)->cmap, (J)->lut, (J)->words, (J)->raw, (J)->nbx)
/* one slice-plane (B == NULL) or two of the same plane in lockstep. Returns 0, or -1 on corrupt data */
DCX_INLINE int N(dcxv3x_run)(N(Dcxv3Job) *A, N(Dcxv3Job) *B)
{
    int w = A->w, steps = w + 2 * (DCXV3_KL - 1), gi, t;
    N(dcxv3x_init)(A);
    if (B) N(dcxv3x_init)(B);
    for (gi = 0; ; gi++) {
        int ha = gi < A->ngroups, hb = B && gi < B->ngroups;
        if (!ha && !hb) break;
        if (ha) N(dcxv3x_group)(A, gi);
        if (hb) N(dcxv3x_group)(B, gi);
        if (ha && hb) {
            int ef = A->first || B->first || A->nk < DCXV3_KL || B->nk < DCXV3_KL;
            for (t = 0; t < steps; t++) {
                if (ef || t < 16 || t > w - 2) { DCXV3_JSTEP(1, A, t); DCXV3_JSTEP(1, B, t); }
                else { DCXV3_JSTEP(0, A, t); DCXV3_JSTEP(0, B, t); }
            }
        } else {
            N(Dcxv3Job) *J = ha ? A : B;
            int ef = J->first || J->nk < DCXV3_KL;
            for (t = 0; t < steps; t++) {
                if (ef || t < 16 || t > w - 2) DCXV3_JSTEP(1, J, t);
                else DCXV3_JSTEP(0, J, t);
            }
        }
        if (ha && N(dcxv3x_check)(A) < 0) return -1;
        if (hb && N(dcxv3x_check)(B) < 0) return -1;
    }
    return 0;
}
#undef DCXV3_JSTEP
#undef DCXV3_PATCH5
#undef DCXV3_QK11
#undef DCXV3_QK5
static inline int N(dcxv3x_run1)(N(Dcxv3Job) *A) { return N(dcxv3x_run)(A, NULL); }
static inline int N(dcxv3x_run2)(N(Dcxv3Job) *A, N(Dcxv3Job) *B) { return N(dcxv3x_run)(A, B); }

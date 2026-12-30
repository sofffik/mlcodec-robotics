/*
 * dcxv bitstream version 3, AVX2 decoder of one sample size. Included by dcxv3.h once per sample size (inside the
 * region compiled for AVX2) with PIX, PMAX, PHALF, the quantiser thresholds T11A..T11E, T5A, T5B, REF, PATCH and N(name).
 * No include guard.
 *
 * The 8 rows of a group sit in the 8 lanes of one vector; row k runs 2 samples behind row k-1, so the neighbours of
 * row k come from row k-1's earlier outputs shifted by one lane. Two slice-planes are decoded in lockstep so that their
 * table lookups overlap. PERM = 1 looks the class tables up with in-register permutes instead of gathers (faster on
 * AMD, slower on Intel: research/dcxv-decode-speed, step 7).
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 */

static inline __m256i N(dcxv3x_q11)(__m256i d)
{
    __m256i a = _mm256_abs_epi32(d);
    __m256i l = _mm256_add_epi32(_mm256_add_epi32(_mm256_cmpgt_epi32(a, DCXV3_V(T11A)), _mm256_cmpgt_epi32(a, DCXV3_V(T11B))),
                _mm256_add_epi32(_mm256_add_epi32(_mm256_cmpgt_epi32(a, DCXV3_V(T11C)), _mm256_cmpgt_epi32(a, DCXV3_V(T11D))),
                                 _mm256_cmpgt_epi32(a, DCXV3_V(T11E))));
    return _mm256_sign_epi32(_mm256_sub_epi32(_mm256_setzero_si256(), l), d);
}
static inline __m256i N(dcxv3x_q5)(__m256i d)
{
    __m256i a = _mm256_abs_epi32(d), l = _mm256_add_epi32(_mm256_cmpgt_epi32(a, DCXV3_V(T5A)), _mm256_cmpgt_epi32(a, DCXV3_V(T5B)));
    return _mm256_sign_epi32(_mm256_sub_epi32(_mm256_setzero_si256(), l), d);
}
/* the five patch samples of each lane (q0, qL, qT, qTL, qTR): qL q0 and qTL qT qTR are adjacent in memory, so 8-bit
 * samples need 2 gathers and 10-bit samples 3 (gathers are slow on AMD: research/dcxv-decode-speed, step 6) */
#if PMAX == 255
#define DCXV3_PATCH5(pt, idx, q0, qL, qT, qTL, qTR) do {                                                                  \
        __m256i g0_ = _mm256_i32gather_epi32((const int *)(const void *)(pt), _mm256_sub_epi32(idx, DCXV3_V(1)), 1);           \
        __m256i g1_ = _mm256_i32gather_epi32((const int *)(const void *)(pt), _mm256_sub_epi32(idx, DCXV3_V(DCXV_PS + 1)), 1); \
        qL = _mm256_and_si256(g0_, DCXV3_V(255)); q0 = _mm256_and_si256(_mm256_srli_epi32(g0_, 8), DCXV3_V(255));         \
        qTL = _mm256_and_si256(g1_, DCXV3_V(255)); qT = _mm256_and_si256(_mm256_srli_epi32(g1_, 8), DCXV3_V(255));         \
        qTR = _mm256_and_si256(_mm256_srli_epi32(g1_, 16), DCXV3_V(255));                                                  \
    } while (0)
#else
#define DCXV3_PATCH5(pt, idx, q0, qL, qT, qTL, qTR) do {                                                                  \
        __m256i g0_ = _mm256_i32gather_epi32((const int *)(const void *)(pt), _mm256_sub_epi32(idx, DCXV3_V(1)), 2);           \
        __m256i g1_ = _mm256_i32gather_epi32((const int *)(const void *)(pt), _mm256_sub_epi32(idx, DCXV3_V(DCXV_PS + 1)), 2); \
        __m256i g2_ = _mm256_i32gather_epi32((const int *)(const void *)(pt), _mm256_sub_epi32(idx, DCXV3_V(DCXV_PS - 1)), 2); \
        qL = _mm256_and_si256(g0_, DCXV3_V(0xffff)); q0 = _mm256_srli_epi32(g0_, 16);                                     \
        qTL = _mm256_and_si256(g1_, DCXV3_V(0xffff)); qT = _mm256_srli_epi32(g1_, 16);                                    \
        qTR = _mm256_and_si256(g2_, DCXV3_V(0xffff));                                                                      \
    } while (0)
#endif

typedef struct N(Dcxv3Job) {
    PIX *P; ptrdiff_t ls; int w, y0, y1, ngroups;
    const REF *r; const uint8_t *modes; PIX *pt; const PIX *zrow;
    const uint8_t *cmap; const int32_t *lut; const uint8_t *words, *raw; const int32_t (*pfx)[8];
    const Dcxv3Plane *sp;
    const PIX *up, *up2; const uint8_t *mrow; PIX *rows[DCXV3_KL]; __m256i RP; Dcxv3St s; int first, nk;
} N(Dcxv3Job);

/* one wavefront step; EDGE = 1 applies the picture-edge / slice-top rules and masks the lanes outside the plane */
DCX_INLINE void N(dcxv3x_step)(const int EDGE, const int PERM, Dcxv3St *s, int t, int w, int first, int nk,
                               const PIX *up, const PIX *up2, PIX *const *rows, const uint8_t *mrow, const PIX *pt,
                               __m256i RP, const uint8_t *cmap, const int32_t *lut, const uint8_t *w3, const uint8_t *r3,
                               const int32_t (*pfx)[8])
{
    const __m256i K2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    __m256i X = _mm256_sub_epi32(DCXV3_V(t), K2);
    __m256i TRr = dcxv3x_sh1(s->O1, up[t + 1]);
    __m256i L = s->O1, LL = s->O2, T = s->R1, TL = s->R2, TR = TRr, TT = dcxv3x_sh1(s->R3, up2[t]);
    __m256i pred, c, m, v, O;
    int act = 0xff, k;
    __m256i on = DCXV3_V(-1);
    if (EDGE) {
        __m256i x0 = _mm256_cmpeq_epi32(X, DCXV3_V(0)), x01 = _mm256_cmpgt_epi32(DCXV3_V(2), X), xr = _mm256_cmpeq_epi32(X, DCXV3_V(w - 1));
        on = _mm256_and_si256(_mm256_cmpgt_epi32(X, DCXV3_V(-1)), _mm256_cmpgt_epi32(DCXV3_V(w), X));
        on = _mm256_and_si256(on, _mm256_cmpgt_epi32(DCXV3_V(nk), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
        act = _mm256_movemask_ps(_mm256_castsi256_ps(on));
        L = _mm256_blendv_epi8(L, T, x0); TL = _mm256_blendv_epi8(TL, T, x0); TR = _mm256_blendv_epi8(TR, T, xr);
        if (first) {
            const __m256i M0 = _mm256_setr_epi32(-1, 0, 0, 0, 0, 0, 0, 0), M01 = _mm256_setr_epi32(-1, -1, 0, 0, 0, 0, 0, 0);
            __m256i Lf = _mm256_blendv_epi8(s->O1, DCXV3_V(PHALF), x0);
            L = _mm256_blendv_epi8(L, Lf, M0);
            T = _mm256_blendv_epi8(T, Lf, M0); TL = _mm256_blendv_epi8(TL, Lf, M0); TR = _mm256_blendv_epi8(TR, Lf, M0);
            LL = _mm256_blendv_epi8(LL, L, x01);
            TT = _mm256_blendv_epi8(TT, T, M01);
        } else
            LL = _mm256_blendv_epi8(LL, L, x01);
    }
    pred = dcxv3x_med(L, T, TL);
    c = _mm256_add_epi32(dcxv3x_m11(_mm256_add_epi32(dcxv3x_m11(N(dcxv3x_q11)(_mm256_sub_epi32(L, TL))), N(dcxv3x_q11)(_mm256_sub_epi32(TL, T)))),
                         N(dcxv3x_q11)(_mm256_sub_epi32(T, TR)));
    c = _mm256_add_epi32(dcxv3x_m5(_mm256_add_epi32(dcxv3x_m5(c), N(dcxv3x_q5)(_mm256_sub_epi32(LL, L)))), N(dcxv3x_q5)(_mm256_sub_epi32(TT, T)));
    if (mrow) {
        __m256i Xc = _mm256_max_epi32(_mm256_min_epi32(X, DCXV3_V(w - 1)), DCXV3_V(0));
        __m256i Mv, isT;
        if (EDGE) Mv = dcxv3x_gat8(mrow, _mm256_srli_epi32(Xc, 4));
        else {        /* inside the plane the lanes span 15 samples: block t / 16 for x & 15 >= 2k, else the block before */
            int b = t >> 4;
            Mv = _mm256_blendv_epi8(DCXV3_V(mrow[b - 1]), DCXV3_V(mrow[b]), _mm256_cmpgt_epi32(DCXV3_V((t & 15) + 1), K2));
        }
        isT = _mm256_cmpgt_epi32(Mv, DCXV3_V(0));
        if (_mm256_movemask_ps(_mm256_castsi256_ps(isT))) {
            __m256i idx = _mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(Xc, 4), DCXV3_V(DCXV_PSZ)), RP),
                                           _mm256_add_epi32(_mm256_and_si256(Xc, DCXV3_V(15)), DCXV3_V(1)));
            __m256i q0, qL, qT, qTL, qTR, p2, ct;
            DCXV3_PATCH5(pt, idx, q0, qL, qT, qTL, qTR);
            p2 = _mm256_add_epi32(q0, dcxv3x_med(_mm256_sub_epi32(L, qL), _mm256_sub_epi32(T, qT), _mm256_sub_epi32(TL, qTL)));
            ct = _mm256_add_epi32(dcxv3x_m11(_mm256_add_epi32(dcxv3x_m11(N(dcxv3x_q11)(_mm256_sub_epi32(L, qL))), N(dcxv3x_q11)(_mm256_sub_epi32(T, qT)))),
                                          N(dcxv3x_q11)(_mm256_sub_epi32(TR, qTR)));
            p2 = _mm256_min_epi32(_mm256_max_epi32(p2, DCXV3_V(0)), DCXV3_V(PMAX));
            p2 = _mm256_blendv_epi8(p2, q0, _mm256_cmpeq_epi32(Mv, DCXV3_V(1)));
            pred = _mm256_blendv_epi8(pred, p2, isT);
            c = _mm256_blendv_epi8(c, ct, isT);
            m = _mm256_srai_epi32(c, 31); c = _mm256_abs_epi32(c);
            c = _mm256_add_epi32(c, _mm256_and_si256(isT, _mm256_add_epi32(DCXV3_V(DCXV_NSP - 666), _mm256_mullo_epi32(Mv, DCXV3_V(666)))));
        } else { m = _mm256_srai_epi32(c, 31); c = _mm256_abs_epi32(c); }
    } else { m = _mm256_srai_epi32(c, 31); c = _mm256_abs_epi32(c); }
    {
        __m256i cl = dcxv3x_gat8(cmap, c), slot = _mm256_and_si256(s->X, DCXV3_V(4095));
        __m256i e = _mm256_i32gather_epi32((const int *)lut, _mm256_add_epi32(_mm256_slli_epi32(cl, 12), slot), 4);
        __m256i sy = _mm256_and_si256(e, DCXV3_V(31)), st = _mm256_and_si256(_mm256_srli_epi32(e, 5), DCXV3_V(4095)), fr = _mm256_srli_epi32(e, 17);
        __m256i Xn = _mm256_add_epi32(_mm256_mullo_epi32(fr, _mm256_srli_epi32(s->X, 12)), _mm256_sub_epi32(slot, st));
        __m256i rn = _mm256_cmpeq_epi32(_mm256_srli_epi32(Xn, 16), _mm256_setzero_si256());
        __m256i nb, bs, wv, rp, word, bits, sm;
        int rm;
        if (PERM) { nb = dcxv3x_lut32_nb(sy); bs = dcxv3x_lut32_base(sy); }
        else { nb = _mm256_i32gather_epi32((const int *)dcxv3_snb, sy, 4); bs = _mm256_i32gather_epi32((const int *)dcxv3_sbase, sy, 4); }
        if (EDGE) { rn = _mm256_and_si256(rn, on); nb = _mm256_and_si256(nb, on); }
        rm = _mm256_movemask_ps(_mm256_castsi256_ps(rn));
        wv = _mm256_permutevar8x32_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(const void *)(w3 + 2 * (size_t)(uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(s->OFF))))),
                                         _mm256_loadu_si256((const __m256i *)(const void *)pfx[rm]));
        rp = s->P;
        word = _mm256_i32gather_epi32((const int *)(const void *)r3, _mm256_srli_epi32(rp, 3), 1);
        bits = _mm256_and_si256(_mm256_srlv_epi32(word, _mm256_and_si256(rp, DCXV3_V(7))), _mm256_sub_epi32(_mm256_sllv_epi32(DCXV3_V(1), nb), DCXV3_V(1)));
        sm = _mm256_sub_epi32(_mm256_and_si256(sy, DCXV3_V(1)), DCXV3_V(1));
        Xn = _mm256_blendv_epi8(Xn, _mm256_or_si256(_mm256_slli_epi32(Xn, 16), wv), rn);
        v = _mm256_add_epi32(bs, bits); v = _mm256_sub_epi32(_mm256_xor_si256(v, sm), sm);
        s->OFF = _mm256_add_epi32(s->OFF, DCXV3_V(dcxv3_popcnt8(rm))); s->P = _mm256_add_epi32(s->P, nb);
        if (EDGE) { s->X = _mm256_blendv_epi8(s->X, Xn, on); v = _mm256_and_si256(v, on); } else s->X = Xn;
    }
    v = _mm256_sub_epi32(_mm256_xor_si256(v, m), m);
    O = _mm256_and_si256(_mm256_add_epi32(pred, v), DCXV3_V(PMAX));
    {
        int32_t o[DCXV3_KL];
        _mm256_storeu_si256((__m256i *)(void *)o, O);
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
    J->RP = _mm256_loadu_si256((const __m256i *)(const void *)rp);
    if (J->r && (g - y0) % DCXV_BS == 0) N(dcxv3_patches)(J->r, J->modes, w, y0, y1, g, J->pt);
    J->s.O1 = J->s.O2 = J->s.R2 = J->s.R3 = _mm256_setzero_si256();
    J->s.R1 = _mm256_blend_epi32(_mm256_setzero_si256(), DCXV3_V(J->up[0]), 1);
}
static inline void N(dcxv3x_init)(N(Dcxv3Job) *J)
{
    int32_t a[DCXV3_KL], c[DCXV3_KL]; int k;
    for (k = 0; k < DCXV3_KL; k++) {
        a[k] = (int32_t)(dcxv3_rd16(J->words + 4 * k) << 16 | dcxv3_rd16(J->words + 4 * k + 2));
        c[k] = (int32_t)(J->sp->roff[k] * 8);
    }
    J->s.X = _mm256_loadu_si256((const __m256i *)(const void *)a);
    J->s.OFF = DCXV3_V(2 * DCXV3_KL);
    J->s.P = _mm256_loadu_si256((const __m256i *)(const void *)c);
}
/* after a group: the streams must not have been read past their ends (corrupt data) */
static inline int N(dcxv3x_check)(const N(Dcxv3Job) *J)
{
    uint32_t p[DCXV3_KL]; int k;
    if ((uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(J->s.OFF)) > J->sp->nwords) return -1;
    _mm256_storeu_si256((__m256i *)(void *)p, J->s.P);
    for (k = 0; k < DCXV3_KL; k++) if (p[k] > J->sp->rend[k]) return -1;
    return 0;
}
#define DCXV3_JSTEP(E, PERM, J, t) N(dcxv3x_step)(E, PERM, &(J)->s, t, (J)->w, (J)->first, (J)->nk, (J)->up, (J)->up2, (J)->rows, \
                                                 (J)->mrow, (J)->pt, (J)->RP, (J)->cmap, (J)->lut, (J)->words, (J)->raw, (J)->pfx)
/* one slice-plane (B == NULL) or two of the same plane in lockstep. Returns 0, or -1 on corrupt data */
DCX_INLINE int N(dcxv3x_run)(N(Dcxv3Job) *A, N(Dcxv3Job) *B, const int PERM)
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
                if (ef || t < 16 || t > w - 2) { DCXV3_JSTEP(1, PERM, A, t); DCXV3_JSTEP(1, PERM, B, t); }
                else { DCXV3_JSTEP(0, PERM, A, t); DCXV3_JSTEP(0, PERM, B, t); }
            }
        } else {
            N(Dcxv3Job) *J = ha ? A : B;
            int ef = J->first || J->nk < DCXV3_KL;
            for (t = 0; t < steps; t++) {
                if (ef || t < 16 || t > w - 2) DCXV3_JSTEP(1, PERM, J, t);
                else DCXV3_JSTEP(0, PERM, J, t);
            }
        }
        if (ha && N(dcxv3x_check)(A) < 0) return -1;
        if (hb && N(dcxv3x_check)(B) < 0) return -1;
    }
    return 0;
}
#undef DCXV3_JSTEP
#undef DCXV3_PATCH5
static inline int N(dcxv3x_run_g)(N(Dcxv3Job) *A, N(Dcxv3Job) *B) { return N(dcxv3x_run)(A, B, 0); }
static inline int N(dcxv3x_run_p)(N(Dcxv3Job) *A, N(Dcxv3Job) *B) { return N(dcxv3x_run)(A, B, 1); }

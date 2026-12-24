/*
 * dcxv bitstream version 3, the part that depends on the sample size (scalar code). Included by dcxv3.h once per
 * sample size with PIX (sample type), PMAX, PHALF, Q11, Q5, REF, NBRS, MVPRED, PATCH and N(name). No include guard.
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 */

/* side info of one block (mode, and the vector of a temporal block): the version-2 contexts and symbols */
static inline void N(dcxv3_side_blk)(DcxCoder *c, Dcxv3Side *m, REF *r, uint8_t *modes, int bx, int by, const int enc)
{
    int b = by * r->bw + bx, mL = bx > 0 ? modes[b - 1] : 0, mU = by > 0 ? modes[b - r->bw] : 0;
    int k = mL * 3 + mU, md = enc ? modes[b] : 0;
    if (dcxv_bit(c, &m->ms[k], 0, enc ? (md != 0) : 0, enc))
        md = 1 + dcxv_bit(c, &m->ms[k], 1, enc ? (md == 2) : 0, enc);
    else
        md = 0;
    modes[b] = (uint8_t)md;
    if (md) {
        int px, py;
        MVPRED(r, modes, bx, by, &px, &py);
        r->mvx[b] = (int8_t)(px + dcxv_sym(c, &m->mv[0], enc ? r->mvx[b] - px : 0, enc));
        r->mvy[b] = (int8_t)(py + dcxv_sym(c, &m->mv[1], enc ? r->mvy[b] - py : 0, enc));
    } else {
        r->mvx[b] = 0; r->mvy[b] = 0;
    }
}

/* every side info block of a slice-plane, in raster order */
static inline void N(dcxv3_side)(DcxCoder *c, Dcxv3Side *m, REF *r, uint8_t *modes, int w, int y0, int y1, const int enc)
{
    int bh = (y1 - y0 + DCXV_BS - 1) / DCXV_BS, bx, by;
    (void)w;
    for (by = 0; by < bh; by++)
        for (bx = 0; bx < r->bw; bx++)
            N(dcxv3_side_blk)(c, m, r, modes, bx, by, enc);
}

/* displaced-reference patches of the temporal blocks of the block row that starts at row g */
static inline void N(dcxv3_patches)(const REF *r, const uint8_t *modes, int w, int y0, int y1, int g, PIX *pt)
{
    int bx, by = (g - y0) / DCXV_BS;
    for (bx = 0; bx < r->bw; bx++) {
        int b = by * r->bw + bx, x0 = bx * DCXV_BS;
        if (modes[b])
            PATCH(r, x0, g, w - x0 < DCXV_BS ? w - x0 : DCXV_BS, y1 - g < DCXV_BS ? y1 - g : DCXV_BS,
                  r->mvx[b], r->mvy[b], pt + (size_t)bx * DCXV_PSZ);
    }
}

/* prediction and sign-folded context of sample (x, y): the same values as dcxv2_code_plane. mode = the block's mode,
 * pt = the patches of the current block row */
DCX_INLINE void N(dcxv3_pc)(const PIX *P, ptrdiff_t ls, int w, int x, int y, int y0, int mode, const PIX *pt,
                            int *pred, int *ctx, int *sgn)
{
    int L, T, TL, TR, LL, TT, c, s = 1;
    NBRS(P, ls, w, x, y, y0, &L, &T, &TL, &TR, &LL, &TT);
    if (mode) {
        const PIX *q = pt + (size_t)(x / DCXV_BS) * DCXV_PSZ + ((y - y0) % DCXV_BS + 1) * DCXV_PS + x % DCXV_BS + 1;
        int qL = q[-1], qT = q[-DCXV_PS], p;
        if (mode == 1) p = q[0];
        else {
            p = q[0] + dcxv_med(L - qL, T - qT, TL - q[-DCXV_PS - 1]);
            p = p < 0 ? 0 : p > PMAX ? PMAX : p;
        }
        *pred = p;
        c = (Q11(L - qL) * 11 + Q11(T - qT)) * 11 + Q11(TR - q[-DCXV_PS + 1]);
        if (c < 0) { c = -c; s = -1; }
        c += DCXV_NSP + (mode - 1) * 666;
    } else {
        *pred = dcxv_med(L, T, TL);
        c = (Q11(L - TL) * 11 + Q11(TL - T)) * 11 + Q11(T - TR);
        c = (c * 5 + Q5(LL - L)) * 5 + Q5(TT - T);
        if (c < 0) { c = -c; s = -1; }
    }
    *ctx = c; *sgn = s;
}

/* encoder: side info into sb (not on keyframes, r == NULL), then context, symbol and raw low bits of every sample
 * (raster order inside the slice-plane) */
static inline void N(dcxv3_analyse)(Dcxv3Side *sm, DcxBuf *sb, const PIX *P, ptrdiff_t ls, int w, int y0, int y1, REF *r,
                             uint8_t *modes, PIX *pt, uint16_t *octx, uint8_t *osym, uint16_t *oraw)
{
    int x, y, bw = (w + DCXV_BS - 1) / DCXV_BS;
    size_t n = 0;
    if (r) {
        DcxCoder c;
        dcx_enc_init(&c, sb);
        N(dcxv3_side)(&c, sm, r, modes, w, y0, y1, 1);
        dcx_enc_flush(&c);
    }
    for (y = y0; y < y1; y++) {
        const uint8_t *mrow = r ? modes + (size_t)((y - y0) / DCXV_BS) * bw : NULL;
        if (r && (y - y0) % DCXV_BS == 0) N(dcxv3_patches)(r, modes, w, y0, y1, y, pt);
        for (x = 0; x < w; x++, n++) {
            int pred, ctx, sgn, e, a, cl;
            N(dcxv3_pc)(P, ls, w, x, y, y0, mrow ? mrow[x / DCXV_BS] : 0, pt, &pred, &ctx, &sgn);
            e = (P[(ptrdiff_t)y * ls + x] - pred) & PMAX;
            if (e >= PHALF) e -= PMAX + 1;
            e *= sgn;
            a = e < 0 ? -e : e;
            cl = a ? dcxv3_class(a) : 0;
            octx[n] = (uint16_t)ctx;
            osym[n] = (uint8_t)(a ? 2 * cl - 1 + (e < 0) : 0);
            oraw[n] = (uint16_t)(a ? a - dcxv3_cls_base[cl] : 0);
        }
    }
}

/* scalar decoder of one slice-plane (any CPU): the same order and result as the AVX2 decoder. Returns 0, or -1 when
 * the streams are shorter than the samples need (corrupt data) */
static inline int N(dcxv3_dec_plane_c)(PIX *P, ptrdiff_t ls, int w, int y0, int y1, const REF *r, const uint8_t *modes, PIX *pt,
                                const uint8_t *cmap, const int32_t *lut, const Dcxv3Plane *sp)
{
    uint32_t xs[DCXV3_KL], pos[DCXV3_KL], off = 2 * DCXV3_KL;
    const uint8_t *wd = sp->words, *raw = sp->raw;
    int g, t, k, bw = (w + DCXV_BS - 1) / DCXV_BS;
    for (k = 0; k < DCXV3_KL; k++) {
        xs[k] = dcxv3_rd16(wd + 4 * k) << 16 | dcxv3_rd16(wd + 4 * k + 2);
        pos[k] = sp->roff[k] * 8;
    }
    for (g = y0; g < y1; g += DCXV3_KL) {
        int nk = y1 - g < DCXV3_KL ? y1 - g : DCXV3_KL, steps = w + 2 * (nk - 1);
        const uint8_t *mrow = r ? modes + (size_t)((g - y0) / DCXV_BS) * bw : NULL;
        if (r && (g - y0) % DCXV_BS == 0) N(dcxv3_patches)(r, modes, w, y0, y1, g, pt);
        for (t = 0; t < steps; t++)
            for (k = 0; k < nk; k++) {
                int x = t - 2 * k, y = g + k, pred, ctx, sgn, sy, nb, v;
                uint32_t e, slot, xn;
                if (x < 0 || x >= w) continue;
                N(dcxv3_pc)(P, ls, w, x, y, y0, mrow ? mrow[x / DCXV_BS] : 0, pt, &pred, &ctx, &sgn);
                slot = xs[k] & 4095;
                e = (uint32_t)lut[(uint32_t)cmap[ctx] << 12 | slot];
                sy = (int)(e & 31);
                xn = (e >> 17) * (xs[k] >> 12) + slot - ((e >> 5) & 4095);
                if (xn < (1u << 16)) { xn = xn << 16 | dcxv3_rd16(wd + 2 * (size_t)off); off++; }
                xs[k] = xn;
                nb = dcxv3_snb[sy];
                v = dcxv3_sbase[sy] + (int)((dcxv3_rd32(raw + (pos[k] >> 3)) >> (pos[k] & 7)) & ((1u << nb) - 1));
                pos[k] += (uint32_t)nb;
                if (!(sy & 1)) v = -v;
                P[(ptrdiff_t)y * ls + x] = (PIX)((pred + v * sgn) & PMAX);
            }
        if (off > sp->nwords) return -1;
        for (k = 0; k < DCXV3_KL; k++) if (pos[k] > sp->rend[k]) return -1;
    }
    return 0;
}

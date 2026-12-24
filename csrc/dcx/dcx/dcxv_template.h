/*
 * dcxv coder, the part that depends on the sample size. Included by dcxv_core.h once per sample size:
 *   DCXV_PIXEL   sample type            DCXV_PMAX / DCXV_PHALF   largest sample value / half the range
 *   DCXV_Q11, DCXV_Q5   context quantisers          DCXV_LAMBDA_T   vector penalty of the encoder
 * For 8-bit samples this is exactly the original coder. No include guard on purpose.
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 */
/* neighbours of (x, y) inside a slice whose first row is y0 (rows above y0 are not used) */
static inline void dcxv_nbrs(const DCXV_PIXEL *P, ptrdiff_t ls, int w, int x, int y, int y0,
                             int *L, int *T, int *TL, int *TR, int *LL, int *TT)
{
    const DCXV_PIXEL *row = P + (ptrdiff_t)y * ls, *up = row - ls, *up2 = row - 2 * ls;
    if (y == y0) { *L = x > 0 ? row[x - 1] : DCXV_PHALF; *T = *TL = *TR = *L; }
    else { *T = up[x]; *L = x > 0 ? row[x - 1] : *T; *TL = x > 0 ? up[x - 1] : *T; *TR = x < w - 1 ? up[x + 1] : *T; }
    *LL = x > 1 ? row[x - 2] : *L;
    *TT = y > y0 + 1 ? up2[x] : *T;
}
static inline int dcxv_tpred(const DCXV_PIXEL *Q, ptrdiff_t qs, int w, int x, int y, int y0, int mode, int L, int T, int TL)
{
    int qL, qT, qTL, qTR, qLL, qTT, p, q = Q[(ptrdiff_t)y * qs + x];
    if (mode == 1) return q;
    dcxv_nbrs(Q, qs, w, x, y, y0, &qL, &qT, &qTL, &qTR, &qLL, &qTT);
    p = q + dcxv_med(L - qL, T - qT, TL - qTL);
    return p < 0 ? 0 : p > DCXV_PMAX ? DCXV_PMAX : p;
}
/* encoder: pick a mode per block by sum of absolute errors */
static inline void dcxv_decide(const DCXV_PIXEL *P, ptrdiff_t ls, const DCXV_PIXEL *Q, ptrdiff_t qs, int w, int y0, int y1, uint8_t *modes)
{
    int bw = (w + DCXV_BS - 1) / DCXV_BS, bh = (y1 - y0 + DCXV_BS - 1) / DCXV_BS, bx, by, x, y, m;
    for (by = 0; by < bh; by++)
        for (bx = 0; bx < bw; bx++) {
            long cost[3] = { 0, 0, 0 };
            for (y = y0 + by * DCXV_BS; y < y1 && y < y0 + (by + 1) * DCXV_BS; y++)
                for (x = bx * DCXV_BS; x < w && x < (bx + 1) * DCXV_BS; x++) {
                    int L, T, TL, TR, LL, TT, v = P[(ptrdiff_t)y * ls + x];
                    dcxv_nbrs(P, ls, w, x, y, y0, &L, &T, &TL, &TR, &LL, &TT);
                    cost[0] += abs(v - dcxv_med(L, T, TL));
                    cost[1] += abs(v - dcxv_tpred(Q, qs, w, x, y, y0, 1, L, T, TL));
                    cost[2] += abs(v - dcxv_tpred(Q, qs, w, x, y, y0, 2, L, T, TL));
                }
            m = 0;
            if (cost[1] < cost[m]) m = 1;
            if (cost[2] < cost[m]) m = 2;
            modes[by * bw + bx] = (uint8_t)m;
        }
}

/* code rows y0..y1-1 of one plane. Q = previous frame's plane (NULL on keyframes). modes: one per block. */
DCX_INLINE void dcxv_code_plane(DcxCoder *c, DcxvModel *m, DCXV_PIXEL *P, ptrdiff_t ls, int w, int y0, int y1,
                                const DCXV_PIXEL *Q, ptrdiff_t qs, uint8_t *modes, const int enc)
{
    int x, y, bw = (w + DCXV_BS - 1) / DCXV_BS;
    for (y = y0; y < y1; y++)
        for (x = 0; x < w; x++) {
            DCXV_PIXEL *row = P + (ptrdiff_t)y * ls;
            int L, T, TL, TR, LL, TT, pred, ctx, sgn = 1, e, mode = 0;
            dcxv_nbrs(P, ls, w, x, y, y0, &L, &T, &TL, &TR, &LL, &TT);
            if (Q) {
                int bx = x / DCXV_BS, by = (y - y0) / DCXV_BS;
                if (x % DCXV_BS == 0 && (y - y0) % DCXV_BS == 0) {
                    int mL = bx > 0 ? modes[by * bw + bx - 1] : 0, mU = by > 0 ? modes[(by - 1) * bw + bx] : 0;
                    int k = mL * 3 + mU, md = enc ? modes[by * bw + bx] : 0;
                    if (dcxv_bit(c, &m->ms[k], 0, enc ? (md != 0) : 0, enc))
                        md = 1 + dcxv_bit(c, &m->ms[k], 1, enc ? (md == 2) : 0, enc);
                    else
                        md = 0;
                    modes[by * bw + bx] = (uint8_t)md;
                }
                mode = modes[by * bw + bx];
            }
            if (mode) {
                int qL, qT, qTL, qTR, qLL, qTT;
                pred = dcxv_tpred(Q, qs, w, x, y, y0, mode, L, T, TL);
                dcxv_nbrs(Q, qs, w, x, y, y0, &qL, &qT, &qTL, &qTR, &qLL, &qTT);
                ctx = (DCXV_Q11(L - qL) * 11 + DCXV_Q11(T - qT)) * 11 + DCXV_Q11(TR - qTR);
                if (ctx < 0) { ctx = -ctx; sgn = -1; }
                ctx += DCXV_NSP + (mode - 1) * 666;
            } else {
                pred = dcxv_med(L, T, TL);
                ctx = (DCXV_Q11(L - TL) * 11 + DCXV_Q11(TL - T)) * 11 + DCXV_Q11(T - TR);
                ctx = (ctx * 5 + DCXV_Q5(LL - L)) * 5 + DCXV_Q5(TT - T);
                if (ctx < 0) { ctx = -ctx; sgn = -1; }
            }
            if (enc) { e = (row[x] - pred) & DCXV_PMAX; if (e >= DCXV_PHALF) e -= DCXV_PMAX + 1; e *= sgn; }
            else e = 0;
            e = dcxv_sym(c, &m->st[ctx], e, enc);
            if (!enc) row[x] = (DCXV_PIXEL)((pred + e * sgn) & DCXV_PMAX);
        }
}


typedef struct DcxvRef {           /* previous frame plane + this slice's block vectors */
    const DCXV_PIXEL *Q; ptrdiff_t qs; int w, h;   /* whole reference plane */
    int8_t *mvx, *mvy; int bw, y0;
} DcxvRef;

static inline int dcxv_px(const DcxvRef *r, int x, int y)
{
    x = x < 0 ? 0 : x >= r->w ? r->w - 1 : x;
    y = y < 0 ? 0 : y >= r->h ? r->h - 1 : y;
    return r->Q[(ptrdiff_t)y * r->qs + x];
}
static inline int dcxv_hs(const DcxvRef *r, int x2, int y2)   /* sample at half-pixel coordinates */
{
    int x = x2 >> 1, y = y2 >> 1, fx = x2 & 1, fy = y2 & 1;
    if (!fx && !fy) return dcxv_px(r, x, y);
    if (fx && !fy) return (dcxv_px(r, x, y) + dcxv_px(r, x + 1, y) + 1) >> 1;
    if (!fx && fy) return (dcxv_px(r, x, y) + dcxv_px(r, x, y + 1) + 1) >> 1;
    return (dcxv_px(r, x, y) + dcxv_px(r, x + 1, y) + dcxv_px(r, x, y + 1) + dcxv_px(r, x + 1, y + 1) + 2) >> 2;
}
static inline int dcxv_blk(const DcxvRef *r, int x, int y) { return ((y - r->y0) / DCXV_BS) * r->bw + x / DCXV_BS; }
/* displaced reference sample at offset (ox, oy) from pixel (x, y), using the pixel's block vector */
static inline int dcxv_R(const DcxvRef *r, int x, int y, int ox, int oy)
{
    int b = dcxv_blk(r, x, y);
    return dcxv_hs(r, 2 * (x + ox) + r->mvx[b], 2 * (y + oy) + r->mvy[b]);
}
/* out[j * os + i] = reference sample at pixel (x0 + i, y0 + j) displaced by (vx, vy) half pixels, i < nw, j < nh.
 * Same values as dcxv_hs; when every sample lies inside the plane it reads rows directly (the compiler vectorizes). */
static inline void dcxv_mc(const DcxvRef *r, int x0, int y0, int nw, int nh, int vx, int vy, DCXV_PIXEL *out, int os)
{
    int kx = vx >> 1, ky = vy >> 1, fx = vx & 1, fy = vy & 1, i, j;
    if (x0 + kx >= 0 && x0 + kx + nw - 1 + fx < r->w && y0 + ky >= 0 && y0 + ky + nh - 1 + fy < r->h) {
        for (j = 0; j < nh; j++) {
            const DCXV_PIXEL *a = r->Q + (ptrdiff_t)(y0 + ky + j) * r->qs + x0 + kx, *b = a + (fy ? r->qs : 0);
            DCXV_PIXEL *d = out + (ptrdiff_t)j * os;
            if (!fx && !fy)  for (i = 0; i < nw; i++) d[i] = a[i];
            else if (!fy)    for (i = 0; i < nw; i++) d[i] = (DCXV_PIXEL)((a[i] + a[i + 1] + 1) >> 1);
            else if (!fx)    for (i = 0; i < nw; i++) d[i] = (DCXV_PIXEL)((a[i] + b[i] + 1) >> 1);
            else             for (i = 0; i < nw; i++) d[i] = (DCXV_PIXEL)((a[i] + a[i + 1] + b[i] + b[i + 1] + 2) >> 2);
        }
    } else
        for (j = 0; j < nh; j++)
            for (i = 0; i < nw; i++)
                out[(ptrdiff_t)j * os + i] = (DCXV_PIXEL)dcxv_hs(r, 2 * (x0 + i) + vx, 2 * (y0 + j) + vy);
}
/* a block's displaced reference with one extra column left and right and one extra row above:
 * the sample for pixel (x, y) at offset (ox, oy) is pt[(y - by0 + 1 + oy) * DCXV_PS + (x - bx0 + 1 + ox)] */
static inline void dcxv_patch(const DcxvRef *r, int bx0, int by0, int bw, int bh, int vx, int vy, DCXV_PIXEL *pt)
{
    dcxv_mc(r, bx0 - 1, by0 - 1, bw + 2, bh + 1, vx, vy, pt, DCXV_PS);
}
static inline int dcxv2_tpred(const DcxvRef *r, int mode, int x, int y, int L, int T, int TL)
{
    int q = dcxv_R(r, x, y, 0, 0), p;
    if (mode == 1) return q;
    p = q + dcxv_med(L - dcxv_R(r, x, y, -1, 0), T - dcxv_R(r, x, y, 0, -1), TL - dcxv_R(r, x, y, -1, -1));
    return p < 0 ? 0 : p > DCXV_PMAX ? DCXV_PMAX : p;
}
/* vector prediction from the left, upper and upper-right (or upper-left) blocks of the same slice */
static inline void dcxv_mvpred(const DcxvRef *r, const uint8_t *modes, int bx, int by, int *px, int *py)
{
    int v[3][2] = { { 0, 0 }, { 0, 0 }, { 0, 0 } }, nb[3], k, bw = r->bw;
    nb[0] = bx > 0 ? by * bw + bx - 1 : -1;
    nb[1] = by > 0 ? (by - 1) * bw + bx : -1;
    nb[2] = by > 0 ? (bx + 1 < bw ? (by - 1) * bw + bx + 1 : (bx > 0 ? (by - 1) * bw + bx - 1 : -1)) : -1;
    for (k = 0; k < 3; k++)
        if (nb[k] >= 0 && modes[nb[k]]) { v[k][0] = r->mvx[nb[k]]; v[k][1] = r->mvy[nb[k]]; }
    *px = dcxv_med3(v[0][0], v[1][0], v[2][0]);
    *py = dcxv_med3(v[0][1], v[1][1], v[2][1]);
}

/* encoder: copy cost of one block for a vector (half-pixel units), with early exit above `limit` */
static inline long dcxv_sad(const DCXV_PIXEL *P, ptrdiff_t ls, const DcxvRef *r, int x0, int y0, int x1, int y1, int vx, int vy, long limit)
{
    long s = 0; int x, y;
    int kx = vx >> 1, ky = vy >> 1, fx = vx & 1, fy = vy & 1, n = x1 - x0;
    if (x0 + kx >= 0 && x1 - 1 + kx + fx < r->w && y0 + ky >= 0 && y1 - 1 + ky + fy < r->h) {
        for (y = y0; y < y1 && s < limit; y++) {           /* whole block inside the reference: direct rows */
            const DCXV_PIXEL *p = P + (ptrdiff_t)y * ls + x0, *a = r->Q + (ptrdiff_t)(y + ky) * r->qs + x0 + kx;
            const DCXV_PIXEL *b = a + (fy ? r->qs : 0);
            int rs = 0;
            if (!fx && !fy)  for (x = 0; x < n; x++) rs += abs(p[x] - a[x]);
            else if (!fy)    for (x = 0; x < n; x++) rs += abs(p[x] - ((a[x] + a[x + 1] + 1) >> 1));
            else if (!fx)    for (x = 0; x < n; x++) rs += abs(p[x] - ((a[x] + b[x] + 1) >> 1));
            else             for (x = 0; x < n; x++) rs += abs(p[x] - ((a[x] + a[x + 1] + b[x] + b[x + 1] + 2) >> 2));
            s += rs;
        }
        return s;
    }
    for (y = y0; y < y1 && s < limit; y++)
        for (x = x0; x < x1; x++)
            s += abs(P[(ptrdiff_t)y * ls + x] - dcxv_hs(r, 2 * x + vx, 2 * y + vy));
    return s;
}
/* encoder: absolute prediction error of one block for mode 0 (spatial), 1 (displaced copy) and 2 (copy + spatial change) */
static inline void dcxv_mode_costs(const DCXV_PIXEL *P, ptrdiff_t ls, int w, const DcxvRef *r, int vx, int vy,
                                   int x0, int y0, int x1, int y1, long cost[3])
{
    DCXV_PIXEL pt[DCXV_PSZ];
    long c0 = 0, c1 = 0, c2 = 0; int x, y;
    dcxv_patch(r, x0, y0, x1 - x0, y1 - y0, vx, vy, pt);
    for (y = y0; y < y1; y++)
        for (x = x0; x < x1; x++) {
            int L, T, TL, TR, LL, TT, v = P[(ptrdiff_t)y * ls + x], p;
            const DCXV_PIXEL *q = pt + (y - y0 + 1) * DCXV_PS + (x - x0 + 1);
            dcxv_nbrs(P, ls, w, x, y, r->y0, &L, &T, &TL, &TR, &LL, &TT);
            c0 += abs(v - dcxv_med(L, T, TL));
            c1 += abs(v - q[0]);
            p = q[0] + dcxv_med(L - q[-1], T - q[-DCXV_PS], TL - q[-DCXV_PS - 1]);
            p = p < 0 ? 0 : p > DCXV_PMAX ? DCXV_PMAX : p;
            c2 += abs(v - p);
        }
    cost[0] = c0; cost[1] = c1; cost[2] = c2;
}
/* encoder: modes and vectors for every block of the slice rows y0..y1-1. full = exhaustive search, else fast search */
static inline void dcxv2_decide(const DCXV_PIXEL *P, ptrdiff_t ls, int w, int y1, DcxvRef *r, uint8_t *modes, int full)
{
    int y0 = r->y0, bh = (y1 - y0 + DCXV_BS - 1) / DCXV_BS, bx, by;
    for (by = 0; by < bh; by++)
        for (bx = 0; bx < r->bw; bx++) {
            int b = by * r->bw + bx, x0 = bx * DCXV_BS, yy0 = y0 + by * DCXV_BS;
            int x1 = x0 + DCXV_BS < w ? x0 + DCXV_BS : w, yy1 = yy0 + DCXV_BS < y1 ? yy0 + DCXV_BS : y1;
            int px, py, bvx = 0, bvy = 0, i, m, bestm = 0;
            long best, c, cost[3], vb;
            dcxv_mvpred(r, modes, bx, by, &px, &py);
#define TRY(VX, VY) do { int vx_ = (VX), vy_ = (VY);                                                   \
                         if (vx_ < -2 * DCXV_R || vx_ > 2 * DCXV_R || vy_ < -2 * DCXV_R || vy_ > 2 * DCXV_R) break; \
                         c = (long)DCXV_LAMBDA_T * (abs(vx_ - px) + abs(vy_ - py));                       \
                         c += dcxv_sad(P, ls, r, x0, yy0, x1, yy1, vx_, vy_, best - c);                 \
                         if (c < best) { best = c; bvx = vx_; bvy = vy_; } } while (0)
            best = 0x7FFFFFFF;
            if (full) {
                int dx, dy;
                for (dy = -DCXV_R; dy <= DCXV_R; dy++)
                    for (dx = -DCXV_R; dx <= DCXV_R; dx++)
                        TRY(2 * dx, 2 * dy);
            } else {                                     /* candidates, then a small diamond walk in whole pixels */
                int cx, cy, moved, step;
                TRY(0, 0);
                TRY(px & ~1, py & ~1);
                if (bx > 0 && modes[b - 1]) TRY(r->mvx[b - 1] & ~1, r->mvy[b - 1] & ~1);
                if (by > 0 && modes[b - r->bw]) TRY(r->mvx[b - r->bw] & ~1, r->mvy[b - r->bw] & ~1);
                for (step = 0; step < 16; step++) {
                    cx = bvx; cy = bvy; moved = 0;
                    TRY(cx + 2, cy); TRY(cx - 2, cy); TRY(cx, cy + 2); TRY(cx, cy - 2);
                    if (bvx != cx || bvy != cy) moved = 1;
                    if (!moved) break;
                }
            }
            {                                            /* half-pixel refinement around the best whole-pixel vector */
                int cx = bvx, cy = bvy, ex, ey;
                for (ey = -1; ey <= 1; ey++)
                    for (ex = -1; ex <= 1; ex++)
                        if (ex || ey) TRY(cx + ex, cy + ey);
            }
#undef TRY
            r->mvx[b] = (int8_t)bvx; r->mvy[b] = (int8_t)bvy;
            vb = (long)DCXV_LAMBDA_T * (abs(bvx - px) + abs(bvy - py));
            dcxv_mode_costs(P, ls, w, r, bvx, bvy, x0, yy0, x1, yy1, cost);
            cost[1] += vb;
            cost[2] += vb;
            for (m = 1; m < 3; m++) if (cost[m] < cost[bestm]) bestm = m;
            modes[b] = (uint8_t)bestm;
            if (!bestm) { r->mvx[b] = 0; r->mvy[b] = 0; }
            (void)i;
        }
}

/* version 2 plane coding: like version 1, plus a vector per temporal block, references sampled at half pixels */
DCX_INLINE void dcxv2_code_plane(DcxCoder *c, DcxvModel *m, DCXV_PIXEL *P, ptrdiff_t ls, int w, int y0, int y1,
                                 DcxvRef *r, uint8_t *modes, const int enc)
{
    int x, y;
    /* one displaced-reference patch per block of the current block row, built when the block's vector is known
     * (pt == NULL if out of memory: then every sample is computed directly, same values) */
    DCXV_PIXEL *pt = r ? (DCXV_PIXEL *)malloc((size_t)r->bw * DCXV_PSZ * sizeof(DCXV_PIXEL)) : NULL;
    for (y = y0; y < y1; y++)
        for (x = 0; x < w; x++) {
            DCXV_PIXEL *row = P + (ptrdiff_t)y * ls;
            int L, T, TL, TR, LL, TT, pred, ctx, sgn = 1, e, mode = 0;
            dcxv_nbrs(P, ls, w, x, y, y0, &L, &T, &TL, &TR, &LL, &TT);
            if (r) {
                int bx = x / DCXV_BS, by = (y - y0) / DCXV_BS, b = by * r->bw + bx;
                if (x % DCXV_BS == 0 && (y - y0) % DCXV_BS == 0) {
                    int mL = bx > 0 ? modes[b - 1] : 0, mU = by > 0 ? modes[b - r->bw] : 0;
                    int k = mL * 3 + mU, md = enc ? modes[b] : 0;
                    if (dcxv_bit(c, &m->ms[k], 0, enc ? (md != 0) : 0, enc))
                        md = 1 + dcxv_bit(c, &m->ms[k], 1, enc ? (md == 2) : 0, enc);
                    else
                        md = 0;
                    modes[b] = (uint8_t)md;
                    if (md) {
                        int px, py;
                        dcxv_mvpred(r, modes, bx, by, &px, &py);
                        r->mvx[b] = (int8_t)(px + dcxv_sym(c, &m->mv[0], enc ? r->mvx[b] - px : 0, enc));
                        r->mvy[b] = (int8_t)(py + dcxv_sym(c, &m->mv[1], enc ? r->mvy[b] - py : 0, enc));
                        if (pt)
                            dcxv_patch(r, x, y, w - x < DCXV_BS ? w - x : DCXV_BS, y1 - y < DCXV_BS ? y1 - y : DCXV_BS,
                                       r->mvx[b], r->mvy[b], pt + (size_t)bx * DCXV_PSZ);
                    } else {
                        r->mvx[b] = 0; r->mvy[b] = 0;
                    }
                }
                mode = modes[b];
            }
            if (mode && pt) {
                const DCXV_PIXEL *q = pt + (size_t)(x / DCXV_BS) * DCXV_PSZ + ((y - y0) % DCXV_BS + 1) * DCXV_PS + x % DCXV_BS + 1;
                int qL = q[-1], qT = q[-DCXV_PS];
                if (mode == 1) pred = q[0];
                else {
                    pred = q[0] + dcxv_med(L - qL, T - qT, TL - q[-DCXV_PS - 1]);
                    pred = pred < 0 ? 0 : pred > DCXV_PMAX ? DCXV_PMAX : pred;
                }
                ctx = (DCXV_Q11(L - qL) * 11 + DCXV_Q11(T - qT)) * 11 + DCXV_Q11(TR - q[-DCXV_PS + 1]);
                if (ctx < 0) { ctx = -ctx; sgn = -1; }
                ctx += DCXV_NSP + (mode - 1) * 666;
            } else if (mode) {
                pred = dcxv2_tpred(r, mode, x, y, L, T, TL);
                ctx = (DCXV_Q11(L - dcxv_R(r, x, y, -1, 0)) * 11 + DCXV_Q11(T - dcxv_R(r, x, y, 0, -1))) * 11
                    + DCXV_Q11(TR - dcxv_R(r, x, y, 1, -1));
                if (ctx < 0) { ctx = -ctx; sgn = -1; }
                ctx += DCXV_NSP + (mode - 1) * 666;
            } else {
                pred = dcxv_med(L, T, TL);
                ctx = (DCXV_Q11(L - TL) * 11 + DCXV_Q11(TL - T)) * 11 + DCXV_Q11(T - TR);
                ctx = (ctx * 5 + DCXV_Q5(LL - L)) * 5 + DCXV_Q5(TT - T);
                if (ctx < 0) { ctx = -ctx; sgn = -1; }
            }
            if (enc) { e = (row[x] - pred) & DCXV_PMAX; if (e >= DCXV_PHALF) e -= DCXV_PMAX + 1; e *= sgn; }
            else e = 0;
            e = dcxv_sym(c, &m->st[ctx], e, enc);
            if (!enc) row[x] = (DCXV_PIXEL)((pred + e * sgn) & DCXV_PMAX);
        }
    free(pt);
}

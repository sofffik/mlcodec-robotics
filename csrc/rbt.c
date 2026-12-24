/* rbt - lossless coder for robot channels: one shared model for a dataset, blocks that decode on their own.
 *
 * A block is T rows of C channels (an episode, or a part of a long one), coded channel after channel.
 *   prediction   pred = bias + sum w * value(channel, row - lag): earlier channels at lags 0..MAXLAG-1, own channel at lags
 *                1..3. IEEE double, fixed order, no contraction (compile with -ffp-contract=off): same result everywhere.
 *   whole number TABLE  index in the sorted table of the channel's distinct values, minus the index nearest to pred
 *                GRID   n of the value ref + n * step (or 0 + n * step, rounded once), minus the n nearest to pred
 *                BITS   the float's bits as an ordered integer (or the integer itself), minus that of pred
 *                CONST  nothing is stored
 *   carry        (BITS, shift 0) where the rounded prediction is the value, later rows predict from the unrounded one: a process
 *                computed in double and stored in single repeats exactly from its inputs and its first rows
 *   token        zigzag z < 16: itself; else 16 + 4 (bit length - 5) + two bits after the leading one; rest raw.
 *                255 = escape: the ordered integer follows raw (float32: 32 bits, else 64) (values the model has never seen)
 *   context      mean bit length of the channel's last two z (0..15) x 16 + bit length of the previous channel's z in this
 *                row (0..15), mapped to at most 255 tables of 12-bit frequencies
 *   move         other context: the expected movement (pred - last value) in units of the channel, 8 sizes x sign of the last
 *                whole number x own history; whole numbers are counted in the direction of that movement
 *   order        up to 4 channels are coded side by side, each a few rows behind the one before (see Plan), so that a
 *                processor can work on them at once; what a channel needs from earlier channels is always there already
 *   stream       u32 rANS state per lane, 16-bit words forward, shared by the lanes; raw bits backward from the end
 * Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
#if defined(__FAST_MATH__) || (defined(__FLT_EVAL_METHOD__) && __FLT_EVAL_METHOD__ != 0) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)
#error "needs strict IEEE double arithmetic (no -ffast-math, no x87) and a little-endian processor"
#endif
#define INNER static __attribute__((noinline))      /* called through a wrapper that sets the processor's arithmetic mode */
#define MAXLAG 32
#define PB 12
#define PT 4096u
#define ESC 255
enum { CONST = 0, TABLE = 1, BITS = 2, GRID = 3 };
enum { F32 = 0, F64 = 1, I64 = 2 };

typedef struct {
    int mode, dtype, shift, ncross, ntab, uc, uo, carry, mv, omin, form;   /* uc/uo: context uses the previous channel / the own history */
    int64_t cval; double bias, base, w[3], ref, step, istep, iunit;
    int32_t *cch, *clag; double *cw;
    int64_t nt; int64_t *ord; double *val, *mid; int32_t *lut; double lo, sc; int32_t nlut; int uniform; double ulo, usc;
    int32_t tab4[256]; double *mid2; int64_t *bits;     /* for rbt_many.h: where the table of a context starts, mid between two NaN, the values' own bits */
    uint16_t tab[256];                              /* context -> number of its table in the model's pool */
} Chan;
typedef struct { uint16_t freq[256], cum[256]; } Table;
/* equal tables of all channels are kept once. For decoding: sym[table * 4096 + place] is the token, fc[table * 256 + token] its frequency | start << 16:
 * 5 KB per table instead of 16 for one array of everything, and the many tables in use at once stay in the cache */
typedef struct { int C, ntab, cap; Chan *c; Table *t; uint8_t *sym; uint32_t *fc; } Model;

static inline int64_t ordf(int dt, const uint8_t *p) {
    if (dt == F32) { int32_t v; memcpy(&v, p, 4); return v < 0 ? -(int64_t)(v & 0x7fffffff) - 1 : v; }
    int64_t v; memcpy(&v, p, 8); if (dt == I64) return v;
    return v < 0 ? -(int64_t)(v & INT64_MAX) - 1 : v;
}
static inline void unord(int dt, int64_t o, uint8_t *p) {
    if (dt == F32) { uint32_t v = o < 0 ? (uint32_t)(-(o + 1)) | 0x80000000u : (uint32_t)o; memcpy(p, &v, 4); return; }
    if (dt == F64 && o < 0) { uint64_t v = (uint64_t)(-(o + 1)) | 0x8000000000000000u; memcpy(p, &v, 8); return; }
    memcpy(p, &o, 8);
}
static inline double clean(int dt, int64_t o) {       /* the value as a predictor input: finite, whatever the data holds */
    double d; if (dt == I64) return (double)o;
    if (dt == F32) { float f; unord(F32, o, (uint8_t *)&f); d = f; } else unord(F64, o, (uint8_t *)&d);
    return isfinite(d) ? d : 0.0;
}
static inline int64_t ordp(int dt, double p) {        /* ordered integer of a prediction */
    if (!isfinite(p)) return 0;
    if (dt == F32) { float f; if (p > 3.4e38) p = 3.4e38; if (p < -3.4e38) p = -3.4e38; f = (float)p; return ordf(F32, (uint8_t *)&f); }
    if (dt == F64) return ordf(F64, (uint8_t *)&p);
    if (p > 9e18) p = 9e18; if (p < -9e18) p = -9e18;
    return (int64_t)nearbyint(p);
}
static inline int blen(uint64_t z) { return z ? 64 - __builtin_clzll(z) : 0; }
static inline int64_t nearest(const Chan *h, double p) {   /* evenly spaced table: by formula; else the number of midpoints <= p */
    if (h->uniform) { double u = (p - h->ulo) * h->usc + 0.5; return !(u > 0) ? 0 : u >= (double)h->nt ? h->nt - 1 : (int64_t)u; }
    int64_t q; double g = (p - h->lo) * h->sc;
    if (!(g > 0)) q = 0; else q = h->lut[g >= h->nlut ? h->nlut - 1 : (int32_t)g];
    for (int k = 0; k < 6; k++) { if (q > 0 && h->mid[q - 1] > p) q--; else if (q < h->nt - 1 && h->mid[q] <= p) q++; else return q; }
    int64_t a = 0, b = h->nt - 1; while (a < b) { q = (a + b) >> 1; if (h->mid[q] <= p) a = q + 1; else b = q; }   /* far strays make the grid coarse */
    return a;
}

static inline int64_t gidx(const Chan *h, double d) {      /* n nearest to d */
    double u = (d - h->ref) * h->istep; if (!(fabs(u) < 4503599627370496.0)) return 0;
    return (int64_t)(u + (u < 0 ? -0.5 : 0.5));
}
static inline double gval(const Chan *h, int64_t n) { double v = h->form ? (double)n * h->step : h->ref + (double)n * h->step; return h->dtype == F32 ? (double)(float)v : v; }
static inline int64_t gord(const Chan *h, double v) { if (h->dtype == F32) { float f = (float)v; return ordf(F32, (uint8_t *)&f); } return ordf(F64, (uint8_t *)&v); }
/* context of the movement kind; *neg: count against the direction */
static inline int moved(const Chan *h, double p, double last, int own2, int pr, int *neg) {
    double m = (p - last) * h->iunit, a = fabs(m); int d = m < 0, k = own2 - h->omin; *neg = d; if (k < 0) k = 0; if (k > 7) k = 7;
    int g = (a >= .25) + (a >= .5) + (a >= .75) + (a >= 1.5) + (a >= 3) + (a >= 8) + (a >= 32);
    return k * 24 + ((d ? -pr : pr) + 1) * 8 + g;
}

API Model *rb_new(int C) { Model *m = calloc(1, sizeof *m); if (m) { m->C = C; m->c = calloc(C, sizeof(Chan)); if (!m->c) { free(m); m = 0; } } return m; }
API void rb_free(Model *m) {
    if (!m) return;
    for (int i = 0; i < m->C; i++) { Chan *h = &m->c[i]; free(h->cch); free(h->clag); free(h->cw); free(h->ord); free(h->val); free(h->mid); free(h->lut); free(h->mid2); free(h->bits); }
    free(m->c); free(m->t); free(m->sym); free(m->fc); free(m);
}
/* returns 0, or a negative number for a model that cannot be valid */
INNER int channel_(Model *m, int c, int mode, int dtype, int shift, int64_t cval, double bias, double base, const double *w3, int ncross,
                   const int32_t *cch, const int32_t *clag, const double *cw, int64_t nt, const int64_t *table, int uo, int uc, int carry,
                   int mv, int omin, double unit, double ref, double step) {
    if (c < 0 || c >= m->C || mode < 0 || mode > 3 || dtype < 0 || dtype > 2 || shift < 0 || shift > 62 || ncross < 0 || ncross > 4096 || omin < 0 || omin > 15) return -1;
    const double iunit = 1 / unit; if (!(unit > 0) || !isfinite(unit) || !isfinite(iunit)) return -1;
    if (mode == TABLE && (nt < 1 || nt > (1 << 28))) return -1;
    if (mode == GRID && (dtype == I64 || !(step > 0) || !isfinite(step) || !isfinite(1 / step) || !isfinite(ref))) return -1;
    for (int i = 0; i < ncross; i++) if (cch[i] < 0 || cch[i] >= c || clag[i] < 0 || clag[i] >= MAXLAG) return -2;
    Chan *h = &m->c[c]; if (h->cch || h->ord) return -5;
    h->mode = mode; h->dtype = dtype; h->shift = shift; h->cval = cval; h->bias = bias; h->base = base; h->ncross = ncross; h->uo = uo; h->uc = uc; h->carry = carry && mode == BITS && !shift && dtype != I64;
    h->mv = mv; h->omin = omin; h->iunit = iunit; h->form = mode == GRID && cval; h->ref = h->form ? 0 : ref; h->step = step; h->istep = mode == GRID ? 1 / step : 0;
    memcpy(h->w, w3, 24); size_t k = ncross ? ncross : 1;
    h->cch = malloc(k * 4); h->clag = malloc(k * 4); h->cw = malloc(k * 8); if (!h->cch || !h->clag || !h->cw) return -3;
    memcpy(h->cch, cch, ncross * 4); memcpy(h->clag, clag, ncross * 4); memcpy(h->cw, cw, ncross * 8);
    if (mode != TABLE) return 0;
    h->nt = nt; h->ord = malloc(nt * 8); h->val = malloc(nt * 8); h->mid = malloc(nt * 8); h->nlut = (int32_t)(nt < 1 << 20 ? 8 * nt + 1024 : 2 * nt + 2); h->lut = malloc((size_t)h->nlut * 4);
    if (!h->ord || !h->val || !h->mid || !h->lut) return -3;
    memcpy(h->ord, table, nt * 8);
    for (int64_t i = 0; i < nt; i++) { if (i && table[i] <= table[i - 1]) return -4; h->val[i] = clean(dtype, table[i]); }
    int64_t a = 0, b = nt - 1;                         /* nan and infinity sit at the two ends of the order */
    if (dtype != I64) {
        double t; float f;
        for (;; a++) { if (a >= nt) break; if (dtype == F32) { unord(F32, table[a], (uint8_t *)&f); t = f; } else unord(F64, table[a], (uint8_t *)&t); if (isfinite(t)) break; }
        for (;; b--) { if (b < 0) break; if (dtype == F32) { unord(F32, table[b], (uint8_t *)&f); t = f; } else unord(F64, table[b], (uint8_t *)&t); if (isfinite(t)) break; }
    }
    for (int64_t i = 0; i + 1 < nt; i++) h->mid[i] = i < a ? -INFINITY : i >= b ? INFINITY : h->val[i] * 0.5 + h->val[i + 1] * 0.5;
    h->lo = a <= b ? h->val[a] : 0; double hi = a <= b ? h->val[b] : 0; h->sc = hi > h->lo ? (h->nlut - 1) / (hi - h->lo) : 0; if (!isfinite(h->sc)) h->sc = 0;
    if (nt > 2 && a == 0 && b == nt - 1 && hi > h->lo) {
        h->ulo = h->lo; h->usc = (double)(nt - 1) / (hi - h->lo); h->uniform = isfinite(h->usc);
        for (int64_t i = 0; i < nt && h->uniform; i++) if (!(fabs((h->val[i] - h->ulo) * h->usc - (double)i) < 0.25)) h->uniform = 0;
    }
    int64_t q = 0; for (int32_t i = 0; i < h->nlut; i++) { double p = h->lo + (h->sc > 0 ? i / h->sc : 0); while (q < nt - 1 && h->mid[q] <= p) q++; h->lut[i] = (int32_t)q; }
    h->mid2 = malloc((nt + 1) * 8); h->bits = calloc(nt, 8); if (!h->mid2 || !h->bits) return -3;
    h->mid2[0] = h->mid2[nt] = NAN; memcpy(h->mid2 + 1, h->mid, (nt - 1) * 8); for (int64_t i = 0; i < nt; i++) unord(dtype, table[i], (uint8_t *)&h->bits[i]);
    return 0;
}
/* frequencies: ntab x 256, each row sums to 4096 and holds a nonzero escape */
API int rb_tables(Model *m, int c, const uint8_t *map, int ntab, const uint16_t *freq) {
    if (c < 0 || c >= m->C || ntab < 1 || ntab > 256) return -1;
    Chan *h = &m->c[c]; int id[256]; if (h->ntab) return -5;
    for (int i = 0; i < 256; i++) if (map[i] >= ntab) return -2;
    for (int k = 0; k < ntab; k++) {
        const uint16_t *f = freq + (size_t)k * 256; int j = 0; while (j < m->ntab && memcmp(m->t[j].freq, f, 512)) j++;
        id[k] = j; if (j < m->ntab) continue;
        uint32_t s = 0; if (!f[ESC] || m->ntab >= 65535) return -4;
        for (int i = 0; i < 256; i++) { if (f[i] >= PT) return -4; s += f[i]; }
        if (s != PT) return -4;
        if (m->ntab == m->cap) {
            int cap = m->cap ? 2 * m->cap : 16; Table *t = realloc(m->t, (size_t)cap * sizeof *t); if (!t) return -3; m->t = t;
            uint8_t *d = realloc(m->sym, (size_t)cap * PT + 4); if (!d) return -3; m->sym = d; uint32_t *e = realloc(m->fc, (size_t)cap * 1024); if (!e) return -3; m->fc = e; m->cap = cap;
        }
        Table *t = &m->t[j]; uint8_t *d = m->sym + (size_t)j * PT; uint32_t *e = m->fc + (size_t)j * 256; memcpy(t->freq, f, 512); s = 0;
        for (int i = 0; i < 256; i++) { t->cum[i] = (uint16_t)s; e[i] = f[i] | s << 16; memset(d + s, i, f[i]); s += f[i]; }
        m->ntab++;
    }
    for (int i = 0; i < 256; i++) { h->tab[i] = (uint16_t)id[map[i]]; h->tab4[i] = id[map[i]] * (int)PT; }
    h->ntab = ntab; return 0;
}

/* inputs of the prediction that do not depend on the own channel, for rows a..b-1: acc[0..b-a-1] */
static void cross(const Model *m, int c, size_t a, size_t b, double *const *X, double *restrict acc) {
    const Chan *h = &m->c[c]; double z = h->bias; const size_t n = b - a;
    for (size_t t = 0; t < n; t++) acc[t] = h->bias;
    for (int i = 0; i < h->ncross; i++) {
        const double w = h->cw[i], *restrict x = X[h->cch[i]] + MAXLAG + a - h->clag[i];
        if (!a) z += w * (h->clag[i] ? m->c[h->cch[i]].base : X[h->cch[i]][MAXLAG]);
        for (size_t t = 0; t < n; t++) acc[t] += w * x[t];
    }
    if (!a) acc[0] = z;
}
static inline double own(const Chan *h, const double *x, size_t t, double a) {
    if (!t) { a += h->w[0] * h->base; a += h->w[1] * h->base; a += h->w[2] * h->base; return a; }
    x += MAXLAG + t; a += h->w[0] * x[-1]; a += h->w[1] * x[-2]; a += h->w[2] * x[-3]; return a;
}
static inline void pads(double *x) { for (int i = 0; i < MAXLAG; i++) x[i] = x[MAXLAG]; }

/* work area: C pointers, C x (MAXLAG + T) doubles, T doubles, T bytes of bit lengths */
typedef struct { double **X, *buf, *acc; uint8_t *bp; } Work;
static int work(Work *w, int C, size_t T) {
    w->X = malloc((size_t)C * sizeof(double *)); w->buf = malloc((size_t)C * (MAXLAG + T) * 8); w->acc = malloc(T * 8); w->bp = calloc(T, 1);
    if (!w->X || !w->buf || !w->acc || !w->bp) { free(w->X); free(w->buf); free(w->acc); free(w->bp); return -1; }
    for (int c = 0; c < C; c++) w->X[c] = w->buf + (size_t)c * (MAXLAG + T);
    return 0;
}
static void done(Work *w) { free(w->X); free(w->buf); free(w->acc); free(w->bp); }

/* tokens and contexts of a block. src[c]: channel c, rows stride[c] bytes apart. tok, ctx: C x T; rawv: C x T raw bits, rawn: their count */
INNER int scan_(const Model *m, size_t T, const uint8_t *const *src, const int64_t *stride, uint8_t *tok, uint8_t *ctx, uint64_t *rawv, uint8_t *rawn) {
    Work w; if (!T) return 0; if (work(&w, m->C, T)) return -3;
    for (int c = 0; c < m->C; c++) {
        const Chan *h = &m->c[c]; double *x = w.X[c]; const uint8_t *s = src[c]; uint8_t *tk = tok + (size_t)c * T, *cx = ctx + (size_t)c * T, *rn = rawn + (size_t)c * T; uint64_t *rv = rawv + (size_t)c * T;
        if (h->mode == CONST) {
            for (size_t t = 0; t < T; t++) { if (ordf(h->dtype, s + (int64_t)t * stride[c]) != h->cval) { done(&w); return -10 - c; } x[MAXLAG + t] = clean(h->dtype, h->cval); }
            pads(x); memset(tk, 0, T); memset(cx, 0, T); memset(rn, 0, T); continue;
        }
        cross(m, c, 0, T, w.X, w.acc); int b1 = 16, b2 = 16, pr = 0;
        for (size_t t = 0; t < T; t++) {
            int64_t o = ordf(h->dtype, s + (int64_t)t * stride[c]), r = 0; double p = own(h, x, t, w.acc[t]); int esc = 0;
            if (h->mode == TABLE) {
                int64_t lo = 0, hi = h->nt - 1; while (lo < hi) { int64_t md = (lo + hi) >> 1; if (h->ord[md] < o) lo = md + 1; else hi = md; }
                if (h->ord[lo] != o) esc = 1; else r = lo - nearest(h, p);
            } else if (h->mode == GRID) {
                double v = clean(h->dtype, o); int64_t n = gidx(h, v); if (gord(h, gval(h, n)) != o) { if (gord(h, gval(h, n - 1)) == o) n--; else if (gord(h, gval(h, n + 1)) == o) n++; else esc = 1; }
                if (!esc) r = n - gidx(h, p);
            } else if (o & ((INT64_C(1) << h->shift) - 1)) esc = 1;
            else r = (int64_t)((uint64_t)(o >> h->shift) - (uint64_t)(ordp(h->dtype, p) >> h->shift));
            int neg = 0, own2 = (b1 + b2) >> 1, cr = w.bp[t]; own2 = own2 > 15 ? 15 : own2;
            cx[t] = (uint8_t)(h->mv ? moved(h, p, t ? x[MAXLAG + t - 1] : p, own2, pr, &neg) : (h->uo ? own2 : 0) * 16 + (h->uc ? (cr > 15 ? 15 : cr) : 0));
            int64_t rr = neg ? (int64_t)(0 - (uint64_t)r) : r;
            uint64_t z = ((uint64_t)rr << 1) ^ (uint64_t)(rr >> 63); int b = blen(z), k = z < 16 ? (int)z : 16 + (b - 5) * 4 + (int)((z >> (b - 3)) & 3);
            if (k == ESC) esc = 1;
            if (h->ntab && !m->t[h->tab[cx[t]]].freq[k]) esc = 1;      /* a token the model has never seen in this context */
            if (esc) { tk[t] = ESC; rn[t] = h->dtype == F32 ? 32 : 64; rv[t] = (uint64_t)o; b = 16; }
            else { tk[t] = (uint8_t)k; rn[t] = z < 16 ? 0 : (uint8_t)(b - 3); rv[t] = z < 16 ? 0 : z & ((UINT64_C(1) << (b - 3)) - 1); }
            pr = esc ? 0 : (r > 0) - (r < 0); b2 = b1; b1 = b; w.bp[t] = (uint8_t)b; x[MAXLAG + t] = h->carry && !r && !esc && isfinite(p) ? p : clean(h->dtype, o); if (!t) pads(x);
        }
    }
    done(&w); return 0;
}

/* The order of the symbols. K coded channels, L lanes, rows in N chunks of `size`: channel k runs in lane k % L and codes its
 * chunk i in step (k / L) * M + k % L + i. In a step the lanes take turns row by row; rows that only some lanes have follow. */
typedef struct { int K, L, *ch; size_t T, size, N, M, steps; } Plan;
static inline int lanes(int K, size_t T) { return K >= 4 && T >= 64 && (uint64_t)T * (uint64_t)K >= 4096 ? 4 : 1; }
static int plan(Plan *p, const Model *m, size_t T) {
    p->ch = malloc((size_t)m->C * sizeof(int) + 1); if (!p->ch) return -1;
    p->K = 0; for (int c = 0; c < m->C; c++) if (m->c[c].mode != CONST) p->ch[p->K++] = c;
    p->T = T; p->L = lanes(p->K, T);
    p->size = p->L == 1 || T >= 512 ? 64 : T / 8; p->N = (T + p->size - 1) / p->size; p->M = p->N > (size_t)p->L ? p->N : (size_t)p->L;
    p->steps = p->K ? (size_t)((p->K - 1) / p->L) * p->M + (p->K - 1) % p->L + p->N : 0; return 0;
}
/* what lane j does in step s: channel number k (or -1) and rows *a..*b-1 */
static inline int turn(const Plan *p, size_t s, int j, size_t *a, size_t *b) {
    if (s < (size_t)j) return -1; size_t g = (s - j) / p->M, i = (s - j) % p->M; if (i >= p->N || g * p->L + j >= (size_t)p->K) return -1;
    *a = i * p->size; *b = *a + p->size < p->T ? *a + p->size : p->T; return (int)(g * p->L + j);
}

API int64_t rb_bound(const Model *m, size_t T) { return 64 + (int64_t)m->C * (int64_t)T * 11; }
INNER int64_t encode_(const Model *m, size_t T, const uint8_t *const *src, const int64_t *stride, uint8_t *out, int64_t cap) {
    size_t N = (size_t)m->C * T; if (!T || cap < rb_bound(m, T)) return -1;
    uint8_t *tok = malloc(N), *ctx = malloc(N), *rn = malloc(N); uint64_t *rv = malloc(N * 8), *ord = malloc(N * 8); uint16_t *wd = malloc(N * 2 + 2); int64_t ret = -3; Plan p = {0};
    if (!tok || !ctx || !rn || !rv || !wd || !ord || plan(&p, m, T)) goto end;
    if ((ret = scan_(m, T, src, stride, tok, ctx, rv, rn))) goto end;
    for (int c = 0; c < m->C; c++) if (m->c[c].mode != CONST && !m->c[c].ntab) { ret = -4; goto end; }
    size_t n = 0;                                      /* index x 4 + lane, in decoding order */
    for (size_t s = 0; s < p.steps; s++) {
        size_t a[4], b[4], len = p.size; int k[4], on = 0;
        for (int j = 0; j < p.L; j++) { k[j] = turn(&p, s, j, &a[j], &b[j]); if (k[j] >= 0) { on = 1; if (b[j] - a[j] < len) len = b[j] - a[j]; } }
        if (!on) continue;
        for (size_t i = 0; i < len; i++) for (int j = 0; j < p.L; j++) if (k[j] >= 0) ord[n++] = ((uint64_t)p.ch[k[j]] * T + a[j] + i) << 2 | (unsigned)j;
        for (int j = 0; j < p.L; j++) if (k[j] >= 0) for (size_t t = a[j] + len; t < b[j]; t++) ord[n++] = ((uint64_t)p.ch[k[j]] * T + t) << 2 | (unsigned)j;
    }
    size_t nw = 0; uint32_t st[4] = {1u << 16, 1u << 16, 1u << 16, 1u << 16};
    for (size_t q = n; q-- > 0;) {
        size_t i = ord[q] >> 2; uint32_t x = st[ord[q] & 3]; const Table *t = &m->t[m->c[i / T].tab[ctx[i]]]; int s = tok[i]; uint32_t f = t->freq[s];
        if (!f) { ret = -20; goto end; }
        if (x >= (uint64_t)f << 20) { wd[nw++] = (uint16_t)x; x >>= 16; }
        st[ord[q] & 3] = ((x / f) << PB) + x % f + t->cum[s];
    }
    memcpy(out, st, 4 * (size_t)p.L); int64_t at = 4 * p.L; while (nw) { uint16_t v = wd[--nw]; memcpy(out + at, &v, 2); at += 2; }
    /* raw bits, first bit lowest, bytes placed backward from the end */
    int64_t q = 0; uint8_t *back = out + cap; uint64_t a = 0; int na = 0;
    for (size_t o = 0; o < n; o++) { size_t i = ord[o] >> 2; for (int left = rn[i], pos = 0; left > 0;) { int g = left > 32 ? 32 : left; a |= ((rv[i] >> pos) & ((UINT64_C(1) << g) - 1)) << na; na += g; pos += g; left -= g; while (na >= 8) { back[-(++q)] = (uint8_t)a; a >>= 8; na -= 8; } } }
    if (na) back[-(++q)] = (uint8_t)a;
    memmove(out + at, back - q, q); ret = at + q;
end: free(tok); free(ctx); free(rn); free(rv); free(wd); free(ord); free(p.ch); return ret;
}

typedef struct { const Chan *h; double *x, acc[64]; uint8_t *bp, *prev, *d; int64_t st; int b1, b2, pr; } Lane;
typedef struct { const uint8_t *sym; const uint32_t *fc; const uint8_t *rp, *end; uint64_t bit; } In;       /* bit: raw bits taken so far */
static uint8_t TB[256], TG[256]; static uint64_t TV[256];                                /* token -> bit length, raw bits, value without them */
static void tokens(void) {
    if (TB[1]) return;
    for (int k = 0; k < 255; k++) { int b = k < 16 ? blen((uint64_t)k) : (k - 16) / 4 + 5, g = k < 16 ? 0 : b - 3; TG[k] = (uint8_t)g; TV[k] = k < 16 ? (uint64_t)k : (uint64_t)(4 + ((k - 16) & 3)) << g; if (k != 1) TB[k] = (uint8_t)b; }
    TB[1] = 1;
}
static inline uint64_t raw(In *in, int g) {            /* g <= 56 */
    uint64_t v; memcpy(&v, in->end - 8 - (in->bit >> 3), 8); v = __builtin_bswap64(v) >> (in->bit & 7); in->bit += (unsigned)g; return v & ((UINT64_C(1) << g) - 1);
}
static inline int one(Lane *l, uint32_t *state, In *in, size_t t, double acc) {          /* one value; returns 1 for a damaged block */
    const Chan *h = l->h; double *x = l->x + t; const int dt = h->dtype; int o2 = (l->b1 + l->b2) >> 1, cr = l->prev[t], neg = 0; o2 = o2 > 15 ? 15 : o2; cr = cr > 15 ? 15 : cr;
    double p = acc; p += h->w[0] * x[-1]; p += h->w[1] * x[-2]; p += h->w[2] * x[-3];
    const int cx = h->mv ? moved(h, p, t ? x[-1] : p, o2, l->pr, &neg) : (h->uo ? o2 << 4 : 0) | (h->uc ? cr : 0);
    uint32_t s = *state; const size_t tb = h->tab[cx]; const int k = in->sym[tb * PT + (s & (PT - 1))]; const uint32_t e = in->fc[tb * 256 + (size_t)k];
    s = (e & 65535) * (s >> PB) + (s & (PT - 1)) - (e >> 16); { uint16_t v; memcpy(&v, in->rp, 2); const int low = s < 65536; s = low ? s << 16 | v : s; in->rp += 2 * low; } *state = s;
    int64_t o; int b;
    if (__builtin_expect(k == ESC, 0)) { uint64_t v = raw(in, 32); if (dt == F32) o = (int32_t)(uint32_t)v; else { v |= raw(in, 32) << 32; o = (int64_t)v; } b = 16; l->pr = 0; *x = clean(dt, o); }
    else {
        const int g = TG[k]; uint64_t z; if (__builtin_expect(g > 56, 0)) { z = raw(in, 32); z |= raw(in, g - 32) << 32; } else z = raw(in, g);
        z |= TV[k]; b = TB[k]; int64_t r = (int64_t)(z >> 1) ^ -(int64_t)(z & 1); r = (int64_t)(((uint64_t)r ^ (uint64_t)-(int64_t)neg) + (uint64_t)neg); l->pr = (r > 0) - (r < 0);
        if (h->mode == GRID) { double v = gval(h, (int64_t)((uint64_t)gidx(h, p) + (uint64_t)r)); o = gord(h, v); *x = isfinite(v) ? v : 0.0; }
        else if (h->mode == TABLE) { int64_t i = (int64_t)((uint64_t)nearest(h, p) + (uint64_t)r); if (i < 0 || i >= h->nt) return 1; o = h->ord[i]; *x = h->val[i]; }
        else { o = (int64_t)(((uint64_t)(ordp(dt, p) >> h->shift) + (uint64_t)r) << h->shift); *x = h->carry && !r && isfinite(p) ? p : clean(dt, o); }
    }
    if (l->d) unord(dt, o, l->d + (int64_t)t * l->st);
    l->b2 = l->b1; l->b1 = b; l->bp[t] = (uint8_t)b; if (!t) for (int i = 1; i <= MAXLAG; i++) x[-i] = x[0];
    return 0;
}
/* last: only channels 0..last are wanted (dst has only those). PAD: more than one step can read past either end */
#define PAD 4096
INNER int decode_(const Model *m, const uint8_t *in, int64_t len, size_t T, uint8_t *const *dst, const int64_t *stride, int last) {
    if (!T) return 0; Work w = {0}; Plan p = {0}; uint8_t *buf = 0, *bps = 0; int ret = -3; if (last >= m->C || last < 0) last = m->C - 1; tokens();
    if (len < 0 || plan(&p, m, T)) return -3;
    if (work(&w, m->C, T)) { free(p.ch); return -3; }
    buf = calloc((size_t)len + 2 * PAD, 1); bps = calloc(5, T); if (!buf || !bps) goto end;
    ret = -2; memcpy(buf + PAD, in, (size_t)len); if (len < 4 * p.L) goto end;
    for (int c = 0; c < m->C; c++) {
        const Chan *h = &m->c[c]; if (h->mode != CONST) { if (!h->ntab) goto end; continue; }
        double v = clean(h->dtype, h->cval), *x = w.X[c]; for (size_t t = 0; t < T; t++) x[MAXLAG + t] = v;
        pads(x); if (c <= last && dst[c]) for (size_t t = 0; t < T; t++) unord(h->dtype, h->cval, dst[c] + (int64_t)t * stride[c]);
    }
    int want = -1; for (int k = 0; k < p.K; k++) if (p.ch[k] <= last) want = k;
    if (want < 0) { ret = 0; goto end; }
    size_t steps = (size_t)(want / p.L) * p.M + want % p.L + p.N; const int all = want == p.K - 1;
    uint32_t st[4] = {0}; memcpy(st, buf + PAD, 4 * (size_t)p.L); In r = {m->sym, m->fc, buf + PAD + 4 * p.L, buf + PAD + len, 0}; Lane ln[4];
    for (size_t s = 0; s < steps; s++) {
        size_t a[4], b[4], n = p.size; int on[4], cnt = 0, bad = 0;
        for (int j = 0; j < p.L; j++) {
            int k = turn(&p, s, j, &a[j], &b[j]); if (k < 0) continue; Lane *l = &ln[j]; const int c = p.ch[k];
            if (!a[j]) { l->h = &m->c[c]; l->x = w.X[c] + MAXLAG; l->x[-1] = l->x[-2] = l->x[-3] = l->h->base; l->bp = bps + (size_t)(k % 5) * T; l->prev = k ? bps + (size_t)((k + 4) % 5) * T : w.bp; l->d = c <= last ? dst[c] : 0; l->st = c <= last ? stride[c] : 0; l->b1 = l->b2 = 16; l->pr = 0; }
            cross(m, c, a[j], b[j], w.X, l->acc); on[cnt++] = j; if (b[j] - a[j] < n) n = b[j] - a[j];
        }
        if (!cnt) continue;
        if (cnt == 4) for (size_t i = 0; i < n; i++) {
            bad |= one(&ln[0], &st[0], &r, a[0] + i, ln[0].acc[i]); bad |= one(&ln[1], &st[1], &r, a[1] + i, ln[1].acc[i]);
            bad |= one(&ln[2], &st[2], &r, a[2] + i, ln[2].acc[i]); bad |= one(&ln[3], &st[3], &r, a[3] + i, ln[3].acc[i]);
        } else for (size_t i = 0; i < n; i++) for (int q = 0; q < cnt; q++) { int j = on[q]; bad |= one(&ln[j], &st[j], &r, a[j] + i, ln[j].acc[i]); }
        for (int q = 0; q < cnt; q++) { int j = on[q]; for (size_t t = a[j] + n; t < b[j]; t++) bad |= one(&ln[j], &st[j], &r, t, ln[j].acc[t - a[j]]); }
        if (bad || r.rp > r.end || r.rp > r.end - ((r.bit + 7) >> 3)) goto end;           /* checked after every step: PAD covers one */
    }
    if (all) for (int j = 0; j < p.L; j++) if (st[j] != 1u << 16) goto end;
    ret = 0;
end: done(&w); free(p.ch); free(buf); free(bps); return ret;
}
/* ---- many blocks at once ------------------------------------------------------------------------------------------- */
#if defined(__x86_64__)
#define MANY 1
#include <cpuid.h>
#include <immintrin.h>
/* a lane of eight blocks: the state between rows, and the up to 64 rows of the current step, eight blocks side by side */
typedef struct {
    double h1[8], h2[8], h3[8], acc[512], x[512]; int64_t out[512]; int32_t b1[8], b2[8], pr[8], s[8], len[8], prev[512], bo[512]; const Chan *h; int first;
} __attribute__((aligned(64))) Slot;
typedef struct { const uint8_t *base; int32_t rp[8], rb[8], end[8], rb0[8]; } Flow;       /* byte of the next word, bit of the next raw bit (in a reversed copy) */
/* the value of row i for block c alone, from the state s, the word at rp and the raw bits at rb; its element of the slot is still as before the row */
static __attribute__((noinline)) int rare_(Slot *S, const Flow *F, const Model *m, int i, int first, int c, uint32_t s, int32_t rp, int32_t rb) {
    double xx[MAXLAG + 2]; uint8_t bp[2], prev[2]; int64_t o = 0; const int t = !first; double *x = xx + MAXLAG; x[t - 1] = S->h1[c]; x[t - 2] = S->h2[c]; x[t - 3] = S->h3[c]; prev[t] = (uint8_t)S->prev[i * 8 + c];
    Lane l; l.h = S->h; l.x = x; l.bp = bp; l.prev = prev; l.d = (uint8_t *)&o; l.st = 0; l.b1 = S->b1[c]; l.b2 = S->b2[c]; l.pr = S->pr[c];
    In in = {m->sym, m->fc, F->base + rp, F->base + F->end[c], (uint64_t)(uint32_t)(rb - F->rb0[c])};
    if (one(&l, &s, &in, (size_t)t, S->acc[i * 8 + c])) return 1;
    S->b1[c] = l.b1; S->b2[c] = l.b2; S->pr[c] = l.pr; S->h3[c] = first ? x[0] : S->h2[c]; S->h2[c] = first ? x[0] : S->h1[c]; S->h1[c] = x[t]; S->x[i * 8 + c] = x[t]; S->bo[i * 8 + c] = bp[t];
    if (S->h->dtype == F32) memcpy((int32_t *)S->out + i * 8 + c, &o, 4); else S->out[i * 8 + c] = o;
    return 0;
}
#define LV 2
#include "rbt_many.h"
#undef LV
#define LV 5
#include "rbt_many.h"
#undef LV
#endif

/* CRC-32 as in zlib, by carry-less multiplication where the processor has it */
static uint32_t CT[8][256];
static void crcs(void) {
    if (__atomic_load_n(&CT[7][255], __ATOMIC_ACQUIRE)) return;
    for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? c >> 1 ^ 0xedb88320u : c >> 1; CT[0][i] = c; }
    for (int i = 0; i < 256; i++) for (int k = 1; k < 8; k++) if (k < 7 || i < 255) CT[k][i] = CT[k - 1][i] >> 8 ^ CT[0][CT[k - 1][i] & 255];
    __atomic_store_n(&CT[7][255], CT[6][255] >> 8 ^ CT[0][CT[6][255] & 255], __ATOMIC_RELEASE);
}
static uint32_t crc_soft(uint32_t c, const uint8_t *p, size_t n) {                       /* c: without the final inversion */
    for (; n >= 8; n -= 8, p += 8) { uint64_t v; memcpy(&v, p, 8); v ^= c; c = CT[7][v & 255] ^ CT[6][v >> 8 & 255] ^ CT[5][v >> 16 & 255] ^ CT[4][v >> 24 & 255] ^ CT[3][v >> 32 & 255] ^ CT[2][v >> 40 & 255] ^ CT[1][v >> 48 & 255] ^ CT[0][v >> 56]; }
    while (n--) c = c >> 8 ^ CT[0][(c ^ *p++) & 255];
    return c;
}
#if MANY
__attribute__((target("pclmul,sse4.1"))) static uint32_t crc_fold(uint32_t c, const uint8_t *p, size_t n) {      /* n >= 64 */
    __m128i a = _mm_loadu_si128((const __m128i *)p), b = _mm_loadu_si128((const __m128i *)p + 1), d = _mm_loadu_si128((const __m128i *)p + 2), e = _mm_loadu_si128((const __m128i *)p + 3);
    const __m128i k4 = _mm_set_epi64x(0x1c6e41596, 0x154442bd4), k1 = _mm_set_epi64x(0x0ccaa009e, 0x1751997d0); a = _mm_xor_si128(a, _mm_cvtsi32_si128((int)c));
#define FOLD(x, y, k) _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x, k, 0x00), _mm_clmulepi64_si128(x, k, 0x11)), y)
    for (p += 64, n -= 64; n >= 64; p += 64, n -= 64) { const __m128i *q = (const __m128i *)p; a = FOLD(a, _mm_loadu_si128(q), k4); b = FOLD(b, _mm_loadu_si128(q + 1), k4); d = FOLD(d, _mm_loadu_si128(q + 2), k4); e = FOLD(e, _mm_loadu_si128(q + 3), k4); }
    a = FOLD(a, b, k1); a = FOLD(a, d, k1); a = FOLD(a, e, k1);
    uint8_t rest[16]; _mm_storeu_si128((__m128i *)rest, a); return crc_soft(crc_soft(0, rest, 16), p, n);        /* the rest is a message with the same remainder */
}
static int has(int lv) {                                /* asked of the processor itself: __builtin_cpu_supports finds nothing in a zig DLL */
    unsigned a, b, c, d; if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    if (lv == 0) return (c >> 1 & 1) && (c >> 19 & 1);
    if (!(c >> 27 & 1)) return 0; unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));      /* which registers the system saves */
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(b >> 5 & 1) || (lo & 6) != 6) return 0;
    return lv == 2 || ((lo & 0xe6) == 0xe6 && (b >> 16 & 1) && (b >> 17 & 1) && (b >> 30 & 1) && (b >> 31 & 1));
}
#else
static int has(int lv) { (void)lv; return 0; }
#endif
static inline uint32_t crc(int fold, uint32_t c, const uint8_t *p, size_t n) {
#if MANY
    if (fold && n >= 64) return crc_fold(c, p, n);
#endif
    (void)fold; return crc_soft(c, p, n);
}
API int rb_level(void) { return has(5) ? 5 : has(2) ? 2 : 0; }
API uint32_t rb_crc(const uint8_t *p, int64_t n) { crcs(); return ~crc(has(0), ~0u, p, (size_t)n); }
/* a(x) b(x) mod P(x), bits reversed; crc of A then B = mul(crc(A), x^(8 |B|)) ^ crc(B) */
static uint32_t gf(uint32_t a, uint32_t b) { uint32_t r = 0; for (int i = 0; i < 32; i++) { r ^= b & -(a >> 31); a <<= 1; b = b >> 1 ^ (0xedb88320u & -(b & 1)); } return r; }
static uint32_t power(uint64_t n) { uint32_t r = 0x80000000u, s = 0x00800000u; for (; n; n >>= 1) { if (n & 1) r = gf(r, s); s = gf(s, s); } return r; }

/* how a channel leaves: as it is, a float32 as float64 times by[c], or an int64 cut to 4, 2 or 1 bytes */
enum { SAME = 0, WIDE = 1, CUT4 = 2, CUT2 = 3, CUT1 = 4 };
typedef struct { const Model *m; int last, *kind; const double *by; uint8_t *const *dst; const int64_t *stride; int fold; } Out;
static void put(const Out *o, int c, uint8_t *d, const uint8_t *v, size_t n) {           /* n <= 64 coded values v, contiguous */
    const int64_t st = o->stride[c];
#define PUT(T, E) for (size_t i = 0; i < n; i++) { T y = E; memcpy(d + (int64_t)i * st, &y, sizeof y); } break
    const uint32_t *w = (const uint32_t *)v; const uint64_t *q = (const uint64_t *)v;
    switch (o->kind[c]) {
        case CUT4: PUT(uint32_t, (uint32_t)q[i]); case CUT2: PUT(uint16_t, (uint16_t)q[i]); case CUT1: PUT(uint8_t, (uint8_t)q[i]); case WIDE: PUT(uint64_t, q[i]);
        default: if (o->m->c[c].dtype == F32) { PUT(uint32_t, w[i]); } else { PUT(uint64_t, q[i]); }
    }
}
static size_t coded(const Out *o, int c, uint8_t *v, size_t n) {                         /* float32 -> float64 where asked; returns bytes */
    if (o->m->c[c].dtype != F32) return 8 * n;
    if (o->kind[c] != WIDE) return 4 * n;
    float f[64]; double d[64]; const double by = o->by[c]; memcpy(f, v, 4 * n); for (size_t i = 0; i < n; i++) d[i] = f[i] * by;
    memcpy(v, d, 8 * n); return 8 * n;
}
typedef struct { int nbuf, *slot, *prev; } Need;                                          /* slot[c]: where channel c is kept for later ones, or -1; prev[k]: bit lengths of coded channel k are used */
static int need(Need *n, const Model *m, const Plan *p, int last) {
    const int C = m->C; int *use = malloc((size_t)C * 4 + 4), *own = malloc((size_t)C * 4 + 4), *num = malloc((size_t)C * 4 + 4); n->slot = malloc((size_t)C * 4 + 4); n->prev = calloc((size_t)p->K + 1, 4); n->nbuf = 0;
    int r = -1; if (!use || !own || !num || !n->slot || !n->prev) goto end;
    for (int c = 0; c < C; c++) { use[c] = -1; num[c] = -1; } for (int k = 0; k < p->K; k++) num[p->ch[k]] = k;
    for (int k = 0; k < p->K; k++) { const Chan *h = &m->c[p->ch[k]]; for (int i = 0; i < h->ncross; i++) use[h->cch[i]] = k; if (k && h->uc && !h->mv) n->prev[k - 1] = 1; }
    for (int c = 0; c < C; c++) {                      /* a place is free again four coded channels after its last use; constants keep theirs */
        n->slot[c] = -1; if (use[c] < 0) continue; int j = 0; if (num[c] >= 0) while (j < n->nbuf && own[j] + 4 > num[c]) j++; else j = n->nbuf;
        n->slot[c] = j; own[j] = num[c] < 0 ? 1 << 29 : use[c]; if (j == n->nbuf) n->nbuf++;
    }
    r = 0; (void)last;
end: free(use); free(own); free(num); return r;
}
#if MANY
typedef int (*Rows)(Slot *, Flow *, const Model *, int, const int *, int);
/* up to 8 blocks of four lanes (L = 4) or 32 blocks of one lane; ids: their numbers. bad[i]: the block is damaged */
static int batch(const Out *o, Rows rows, const Plan *P, const Need *nd, int cnt, const uint8_t *const *in, const int64_t *len, const int64_t *T, const int64_t *row, uint32_t *sum, int *bad, uint8_t **mem, size_t *cap) {
    const Model *m = o->m; const int L = P->L, C = m->C, K = P->K; const size_t Tm = (size_t)T[cnt - 1], W = MAXLAG + Tm, nc = (size_t)o->last + 1; size_t total = PAD; for (int i = 0; i < cnt; i++) { if (len[i] < 4 * L || len[i] > 1 << 26) return 1; total += 2 * ((size_t)len[i] + PAD); }
    if (total > 1 << 28) return 1;
    const size_t s0 = (total + 63) & ~(size_t)63, s1 = 5 * sizeof(Slot), s2 = 4 * sizeof(Flow) + 64, s3 = (size_t)cnt * (size_t)C * sizeof(double *) + 64, s4 = (size_t)cnt * (size_t)nd->nbuf * W * 8 + 64, s5 = (size_t)cnt * 5 * Tm + 64, s6 = (size_t)cnt * nc * 4 + 64, all = s0 + s1 + s2 + s3 + s4 + s5 + s6 + 64;
    if (all > *cap) { free(*mem); *mem = malloc(all); *cap = *mem ? all : 0; if (!*mem) return 1; }
    uint8_t *a = (uint8_t *)(((uintptr_t)*mem + 63) & ~(uintptr_t)63), *base = a; Slot *S = (Slot *)(a += s0); Flow *F = (Flow *)(a += s1); double **X = (double **)(a += s2), *buf = (double *)(((uintptr_t)(a += s3) + 63) & ~(uintptr_t)63); uint8_t *bps = (a += s4); a += s5; uint32_t *cr = (uint32_t *)(((uintptr_t)a + 63) & ~(uintptr_t)63);
    memset(S, 0, 4 * sizeof *S); memset(F, 0, 4 * sizeof *F); for (int j = 0; j < 4; j++) F[j].base = base;
    Plan pl[32]; size_t at = PAD / 2, Nm[4] = {0}, top = 0; memset(base, 0, at);
    for (int i = 0; i < cnt; i++) {
        const int f = L == 4 ? 0 : i >> 3, e = i & 7; const size_t n = (size_t)len[i]; Flow *g = &F[f]; bad[i] = 0; pl[i] = *P; pl[i].T = (size_t)T[i]; pl[i].size = L == 1 || T[i] >= 512 ? 64 : (size_t)T[i] / 8; pl[i].N = ((size_t)T[i] + pl[i].size - 1) / pl[i].size;
        if (pl[i].N > Nm[f]) Nm[f] = pl[i].N; if (pl[i].N > top) top = pl[i].N;
        memcpy(base + at, in[i], n); memset(base + at + n, 0, PAD); g->rp[e] = (int32_t)at + 4 * L; g->end[e] = (int32_t)(at + n);
        uint32_t st[4]; memcpy(st, base + at, 16 < n ? 16 : n); for (int j = 0; j < L; j++) S[L == 4 ? j : f].s[e] = (int32_t)st[j];
        at += n + PAD; for (size_t q = 0; q < n; q++) base[at + q] = in[i][n - 1 - q]; memset(base + at + n, 0, PAD); g->rb[e] = g->rb0[e] = (int32_t)(at * 8); at += n + PAD;
        for (int c = 0; c < C; c++) X[(size_t)i * (size_t)C + (size_t)c] = nd->slot[c] < 0 ? 0 : buf + ((size_t)i * (size_t)nd->nbuf + (size_t)nd->slot[c]) * W;
    }
    for (int c = 0; c < C; c++) {
        const Chan *h = &m->c[c]; if (h->mode != CONST) continue; const double v = clean(h->dtype, h->cval); uint64_t w[64]; uint8_t e[8] = {0}; unord(h->dtype, h->cval, e); const size_t z = h->dtype == F32 ? 4 : 8; for (int i = 0; i < 64; i++) memcpy((uint8_t *)w + (size_t)i * z, e, z);
        const size_t full = c <= o->last ? coded(o, c, (uint8_t *)w, 64) / 64 : 0;
        for (int i = 0; i < cnt; i++) {
            double *x = X[(size_t)i * (size_t)C + (size_t)c]; if (x) for (size_t t = 0; t < MAXLAG + (size_t)T[i]; t++) x[t] = v;
            if (c > o->last) continue; uint32_t r = ~0u;
            for (int64_t t = 0; t < T[i]; t += 64) { const size_t n = T[i] - t < 64 ? (size_t)(T[i] - t) : 64; if (o->dst[c]) put(o, c, o->dst[c] + (row[i] + t) * o->stride[c], (uint8_t *)w, n); if (sum) r = crc(o->fold, r, (uint8_t *)w, n * full); }
            cr[(size_t)i * nc + (size_t)c] = ~r;
        }
    }
    int want = -1; for (int k = 0; k < K; k++) if (P->ch[k] <= o->last) want = k;
    const int G = want < 0 ? 0 : want / L + 1, extra = want < 0 ? 0 : want % L; uint32_t run[32][4]; double tmp[64];
    for (int g = 0; g < G + (extra > 0); g++) for (size_t s = 0; s < (g < G ? top : (size_t)extra); s++) {
        int on[4], nn = 0, use[4]; size_t A[32][4];
        for (int j = 0; j < 4; j++) {                  /* lane j: channel k, for block i its rows A .. A + len - 1 */
            Slot *l = &S[j]; int k, live = 0; const int tail = L == 4 && s < (size_t)j; k = L == 4 ? (tail ? g - 1 : g) * 4 + j : g; if (k < 0 || k >= K || (L == 1 && j * 8 >= cnt)) continue;
            const int c = P->ch[k]; const Chan *h = &m->c[c]; memset(l->len, 0, 32); l->first = L == 4 ? s == (size_t)j : !s; l->h = h; use[nn] = k;
            for (int e = 0; e < 8; e++) {
                const int i = L == 4 ? e : j * 8 + e; if (i >= cnt || bad[i] || (g < G && s >= pl[i].N)) continue;
                const size_t q = L == 1 ? s : tail ? pl[i].N + s - (size_t)j : s - (size_t)j, a0 = q * pl[i].size, b0 = a0 + pl[i].size < pl[i].T ? a0 + pl[i].size : pl[i].T, n = b0 - a0;
                A[i][j] = a0; l->len[e] = (int)n; live = 1; if (!q) { l->h1[e] = l->h2[e] = l->h3[e] = h->base; l->b1[e] = l->b2[e] = 16; l->pr[e] = 0; run[i][j] = ~0u; }
                if (h->ncross) { cross(m, c, a0, b0, X + (size_t)i * (size_t)C, tmp); for (size_t t = 0; t < n; t++) l->acc[t * 8 + (size_t)e] = tmp[t]; }
                if (h->uc && !h->mv) { const uint8_t *r = bps + ((size_t)i * 5 + (size_t)((k + 4) % 5)) * Tm + a0; if (k) for (size_t t = 0; t < n; t++) l->prev[t * 8 + (size_t)e] = r[t]; else for (size_t t = 0; t < n; t++) l->prev[t * 8 + (size_t)e] = 0; }
            }
            if (!live) continue;
            if (!h->ncross) for (int t = 0; t < 512; t++) l->acc[t] = h->bias;
            on[nn++] = j;
        }
        if (!nn) continue;
        const uint32_t wrong = (uint32_t)rows(S, F, m, nn, on, L == 4);
        for (int i = 0; i < cnt; i++) {
            if (bad[i]) continue; Flow *f = &F[L == 4 ? 0 : i >> 3]; const int e = i & 7;
            if (wrong >> i & 1 || f->rp[e] > f->end[e] || f->rp[e] > f->end[e] - ((f->rb[e] - f->rb0[e] + 7) >> 3)) bad[i] = 1;
        }
        for (int q = 0; q < nn; q++) {
            const int j = on[q], k = use[q], c = P->ch[k]; Slot *l = &S[j]; const Chan *h = l->h; const int f4 = h->dtype == F32, w = c <= o->last && (o->dst[c] || sum);
            for (int e = 0; e < 8; e++) {
                const size_t n = (size_t)l->len[e]; if (!n) continue; const int i = L == 4 ? e : j * 8 + e; const size_t a0 = A[i][j]; double *x = X[(size_t)i * (size_t)C + (size_t)c];
                if (x) { x += MAXLAG + a0; for (size_t t = 0; t < n; t++) x[t] = l->x[t * 8 + (size_t)e]; if (!a0) for (int t = 1; t <= MAXLAG; t++) x[-t] = x[0]; }
                if (nd->prev[k]) { uint8_t *r = bps + ((size_t)i * 5 + (size_t)(k % 5)) * Tm + a0; for (size_t t = 0; t < n; t++) r[t] = (uint8_t)l->bo[t * 8 + (size_t)e]; }
                if (!w) continue; uint64_t v[64];
                if (f4) { const uint32_t *y = (const uint32_t *)l->out + e; uint32_t *z = (uint32_t *)v; for (size_t t = 0; t < n; t++) z[t] = y[t * 8]; } else for (size_t t = 0; t < n; t++) v[t] = (uint64_t)l->out[t * 8 + (size_t)e];
                const size_t nb = coded(o, c, (uint8_t *)v, n); if (o->dst[c]) put(o, c, o->dst[c] + (row[i] + (int64_t)a0) * o->stride[c], (uint8_t *)v, n);
                if (sum) { run[i][j] = crc(o->fold, run[i][j], (uint8_t *)v, nb); if (a0 + n == pl[i].T) cr[(size_t)i * nc + (size_t)c] = ~run[i][j]; }
            }
        }
    }
    for (int i = 0; i < cnt; i++) {
        if (bad[i]) continue;
        if (want == K - 1) for (int j = 0; j < L; j++) if (S[L == 4 ? j : i >> 3].s[i & 7] != 1 << 16) bad[i] = 1;
        if (!sum) continue; const uint32_t p4 = power(4 * (uint64_t)T[i]), p8 = gf(p4, p4); uint32_t r = 0;
        for (int c = 0; c <= o->last; c++) r = gf(r, m->c[c].dtype == F32 && o->kind[c] != WIDE ? p4 : p8) ^ cr[(size_t)i * nc + (size_t)c];
        sum[i] = r;
    }
    return 0;
}
#endif
/* n blocks, shortest first. in[i], len[i]: block i, T[i] rows, which go to rows row[i].. of the output; dst[c]: row 0 of channel c or 0, rows
 * stride[c] bytes apart, kind[c] and by[c] as above. sum[i]: CRC-32 of the coded values of channels 0..last, one channel after another (sum may be 0).
 * status[i]: 0 or negative. next: a shared counter that starts at 0: threads that call with the same arguments share the work. force: 0 the
 * best instruction set, 1 none, 2 AVX2 */
INNER int many_(const Model *m, int n, const uint8_t *const *in, const int64_t *len, const int64_t *T, const int64_t *row, uint8_t *const *dst, const int64_t *stride, int *kind, const double *by, int last, uint32_t *sum, int32_t *status, int64_t *next, int force) {
    if (last < 0 || last >= m->C) return -1;
    for (int i = 0; i < n; i++) if (T[i] < 1 || (i && T[i] < T[i - 1])) return -1;
    tokens(); crcs(); Out o = {m, last, kind, by, dst, stride, has(0)}; Plan P = {0}; Need nd = {0}; uint8_t *mem = 0; size_t cap = 0; int64_t turn_ = 0; int ret = -3; int64_t *t1 = malloc((size_t)m->C * 8 + 8); uint8_t **d1 = malloc((size_t)m->C * sizeof(uint8_t *) + 8), *own = 0; size_t ownT = 0;
    if (!t1 || !d1 || plan(&P, m, (size_t)(n ? T[0] : 1)) || need(&nd, m, &P, last)) goto end;
    for (int k = 0; k < P.K; k++) if (!m->c[P.ch[k]].ntab) { ret = -2; goto end; }
    const int lv = force == 1 ? 0 : has(5) && force != 2 ? 5 : has(2) ? 2 : 0; (void)lv;
    for (int i = 0; i < n;) {
        Plan q = P; q.L = lanes(P.K, (size_t)T[i]);
        const int most = lv ? q.L == 4 ? 8 : 32 : 1; int e = i + 1; while (e < n && e - i < most && lanes(P.K, (size_t)T[e]) == q.L) e++;
        if (__atomic_load_n(next, __ATOMIC_RELAXED) <= turn_) { int64_t w = turn_; if (__atomic_compare_exchange_n(next, &w, turn_ + 1, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            int bad[32], redo = 1;
#if MANY
            if (lv && e - i >= 3) { redo = batch(&o, lv == 5 ? rows_5 : rows_2, &q, &nd, e - i, in + i, len + i, T + i, row + i, sum ? sum + i : 0, bad, &mem, &cap); if (!redo) for (int j = i; j < e; j++) status[j] = bad[j - i] ? -2 : 0; }
#endif
            if (redo) for (int j = i; j < e; j++) {    /* one by one */
                if ((size_t)T[j] > ownT) { free(own); ownT = (size_t)T[j]; own = malloc(ownT * 8 * ((size_t)last + 1)); if (!own) goto end; }
                for (int c = 0; c <= last; c++) { t1[c] = m->c[c].dtype == F32 ? 4 : 8; d1[c] = own + (size_t)c * 8 * (size_t)T[j]; }
                status[j] = decode_(m, in[j], len[j], (size_t)T[j], d1, t1, last); if (status[j]) continue;
                uint32_t r = ~0u; for (int c = 0; c <= last; c++) for (int64_t t = 0; t < T[j]; t += 64) { uint64_t v[64]; const size_t k = T[j] - t < 64 ? (size_t)(T[j] - t) : 64; memcpy(v, d1[c] + t * t1[c], k * (size_t)t1[c]); const size_t nb = coded(&o, c, (uint8_t *)v, k); if (dst[c]) put(&o, c, dst[c] + (row[j] + t) * stride[c], (uint8_t *)v, k); if (sum) r = crc(o.fold, r, (uint8_t *)v, nb); }
                if (sum) sum[j] = ~r;
            }
        } }
        turn_++; i = e;
    }
    ret = 0;
end: free(P.ch); free(nd.slot); free(nd.prev); free(mem); free(own); free(t1); free(d1); return ret;
}
/* The arithmetic mode belongs to the thread and others change it (torch.set_flush_denormal): it is set to round to nearest
 * with denormals kept, and put back afterwards. */
#if defined(__SSE2__)
#include <immintrin.h>
typedef unsigned Mode;
static Mode enter(void) { Mode a = _mm_getcsr(); _mm_setcsr(0x1f80); return a; }
static void leave(Mode a) { _mm_setcsr(a); }
#elif defined(__aarch64__)
typedef uint64_t Mode;
static Mode enter(void) { Mode a; __asm__ volatile("mrs %0, fpcr" : "=r"(a)); __asm__ volatile("msr fpcr, %0" : : "r"((uint64_t)0)); return a; }
static void leave(Mode a) { __asm__ volatile("msr fpcr, %0" : : "r"(a)); }
#else
typedef int Mode;
static Mode enter(void) { return 0; }
static void leave(Mode a) { (void)a; }
#endif
API int rb_channel(Model *m, int c, int mode, int dtype, int shift, int64_t cval, double bias, double base, const double *w3, int ncross,
                   const int32_t *cch, const int32_t *clag, const double *cw, int64_t nt, const int64_t *table, int uo, int uc, int carry,
                   int mv, int omin, double unit, double ref, double step) {
    Mode a = enter(); int r = channel_(m, c, mode, dtype, shift, cval, bias, base, w3, ncross, cch, clag, cw, nt, table, uo, uc, carry, mv, omin, unit, ref, step); leave(a); return r;
}
API int rb_scan(const Model *m, size_t T, const uint8_t *const *src, const int64_t *stride, uint8_t *tok, uint8_t *ctx, uint64_t *rawv, uint8_t *rawn) { Mode a = enter(); int r = scan_(m, T, src, stride, tok, ctx, rawv, rawn); leave(a); return r; }
API int64_t rb_encode(const Model *m, size_t T, const uint8_t *const *src, const int64_t *stride, uint8_t *out, int64_t cap) { Mode a = enter(); int64_t r = encode_(m, T, src, stride, out, cap); leave(a); return r; }
API int rb_decode(const Model *m, const uint8_t *in, int64_t len, size_t T, uint8_t *const *dst, const int64_t *stride, int last) { Mode a = enter(); int r = decode_(m, in, len, T, dst, stride, last); leave(a); return r; }
API int rb_many(const Model *m, int n, const uint8_t *const *in, const int64_t *len, const int64_t *T, const int64_t *row, uint8_t *const *dst, const int64_t *stride, int *kind, const double *by, int last, uint32_t *sum, int32_t *status, int64_t *next, int force) {
    Mode a = enter(); int r = many_(m, n, in, len, T, row, dst, stride, kind, by, last, sum, status, next, force); leave(a); return r;
}
INNER void widen_(size_t T, const float *x, double by, uint8_t *y, int64_t stride) { for (size_t t = 0; t < T; t++) { double d = x[t] * by; memcpy(y + (int64_t)t * stride, &d, 8); } }
/* 1 when every row of x is a float32 number times `by`, rounded to a double, bit for bit; y gets the float32 numbers */
INNER int narrow_(size_t T, const uint8_t *x, int64_t stride, double by, float *y) { uint64_t bad = 0; for (size_t t = 0; t < T; t++) { double d, e; uint64_t a, b; memcpy(&d, x + (int64_t)t * stride, 8); y[t] = (float)(d / by); e = y[t] * by; memcpy(&a, &d, 8); memcpy(&b, &e, 8); bad |= a ^ b; } return !bad; }
API void rb_widen(size_t T, const float *x, double by, uint8_t *y, int64_t stride) { Mode a = enter(); widen_(T, x, by, y, stride); leave(a); }
API int rb_narrow(size_t T, const uint8_t *x, int64_t stride, double by, float *y) { Mode a = enter(); int r = narrow_(T, x, stride, by, y); leave(a); return r; }
/* 0 with a = 1 + 2^-30, b = 1 - 2^-30, c = -1 unless the compiler fused the multiplication and the addition */
API double rb_selftest(double a, double b, double c) { double z = a * b; z += c; return z; }

#ifdef RBT_PYMODULE     /* an empty Python module, so that ordinary build tools ship the library; it is used through ctypes */
#include <Python.h>
static struct PyModuleDef D = {PyModuleDef_HEAD_INIT, "_rbt", 0, -1, 0};
PyMODINIT_FUNC PyInit__rbt(void) { return PyModule_Create(&D); }
#endif

/* fdlr - the whole-number front end of mlcodec.rules, in C.

   A great deal of published float data was computed from whole numbers: a catalogue angle is a whole number of
   milliseconds times a unit, a weather field is a reference plus a 16-bit level times a step, a monitoring rate is a
   counter increase divided by the scrape window. This library finds that rule from the values alone, returns the whole
   numbers, and rebuilds the floats bit for bit. The entropy coding of the whole numbers is not here (src_c/fdli.c).

   What is in this file
     fdlr_detect / fdlr_apply      value = T(ref + n * step)  (form 0)  or  T(n * step)  (form 1), plus a correction in
                                   float steps, kept one per value or one per level
     fdlr_grid / fdlr_grid_apply   value = T(n * g / M) for a decimal M: exact, no correction
     fdlr_rank / fdlr_unrank       each value as its rank among the distinct values, and the ordered list of those
     fdlr_windows                  the scrape window in milliseconds shared by every column of a row
     fdlr_count_fwd / _inv         value = n * 1000 / T, n a whole counter increase
     fdlr_fcount_fwd / _inv        value = the increase of a float seconds counter on a 2^-K grid, divided by the window
                                   and cut at 16 decimals by the exporter
     fdlr_cal_fwd / _inv           a calibrated float32 image back to the whole detector counts it was computed from
                                   (SDSS frames, GALEX intensity maps), given the calibration; fdlr_bilinear
     fdlr_med_fwd / _inv           the 2-D median predictor (LOCO-I) on whole numbers and its inverse
     fdlr_split / fdlr_join        one field of a table of fixed-size records out of / into the record buffer
     fdlr_gcd                      the common divisor of a whole-number stream
     fdlr_cut16 / fdlr_q2f         a double cut at 16 decimals as a whole number of 1e-16; that number back to a double

   Arithmetic. The rebuild side uses only IEEE-754 double operations that are correctly rounded on every machine
   (+ - * / rint ldexp, conversions) in a fixed order, and no fused multiply-add: build with -ffp-contract=off and
   without fast-math (build_lib.py does). The two decimal helpers use whole-number arithmetic (128-bit), not the C
   library's printf / strtod. The same stream therefore rebuilds the same bits on every machine.

   Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md). */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__clang__) || defined(__GNUC__)
#pragma STDC FP_CONTRACT OFF
#endif
#ifdef _WIN32
#define FDLR_API __declspec(dllexport)
#else
#define FDLR_API __attribute__((visibility("default")))
#endif

typedef unsigned __int128 u128;

typedef struct {
    double ref, step;
    int64_t nmin;       /* the smallest whole number: the first index of a per-level correction table */
    uint64_t ncorr;     /* entries in corr: the number of values, or of levels */
    int32_t form;       /* 0: T(ref + n * step), n >= 0.  1: T(n * step), n of either sign */
    int32_t levels;     /* 1: corr is indexed by n - nmin; 0: by position */
    int64_t *corr;      /* allocated here; release with fdlr_free */
} fdlr_rule;

/* ---------------------------------------------------------------- floats as ordered whole numbers */
static inline int64_t ord8(double x) { int64_t v; memcpy(&v, &x, 8); return v < 0 ? -(v & INT64_MAX) - 1 : v; }
static inline double unord8(int64_t o) { uint64_t u = o < 0 ? ((uint64_t)(-(o + 1)) | 0x8000000000000000ULL) : (uint64_t)o; double x; memcpy(&x, &u, 8); return x; }
static inline int64_t ord4(float x) { int32_t v; memcpy(&v, &x, 4); return v < 0 ? -(int64_t)(v & 0x7FFFFFFF) - 1 : v; }
static inline float unord4(int64_t o) { uint32_t u = o < 0 ? ((uint32_t)(uint64_t)(-(o + 1)) | 0x80000000u) : (uint32_t)(uint64_t)o; float x; memcpy(&x, &u, 4); return x; }
static inline int64_t wsub(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }   /* wrapping: exact to invert */
static inline int64_t wadd(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
static inline int bitlen(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }
static inline uint64_t uabs(int64_t v) { return v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v; }
static inline int64_t d2i(double x) { return x != x ? 0 : x >= 4.6e18 ? (int64_t)1 << 62 : x <= -4.6e18 ? -((int64_t)1 << 62) : (int64_t)x; }   /* never undefined */
static inline double getv(const void *src, size_t i, int w) { if (w == 8) { double x; memcpy(&x, (const char *)src + 8 * i, 8); return x; } float f; memcpy(&f, (const char *)src + 4 * i, 4); return (double)f; }
static inline int64_t ordv(const void *src, size_t i, int w) { if (w == 8) { double x; memcpy(&x, (const char *)src + 8 * i, 8); return ord8(x); } float f; memcpy(&f, (const char *)src + 4 * i, 4); return ord4(f); }
static inline int64_t ordp(double p, int w) { return w == 8 ? ord8(p) : ord4((float)p); }

FDLR_API void fdlr_free(void *p) { free(p); }
FDLR_API int fdlr_version(void) { return 1; }

/* ---------------------------------------------------------------- sorting doubles */
static void sort_u64(uint64_t *a, uint64_t *t, size_t n)
{
    size_t h[8][256]; memset(h, 0, sizeof h);
    for (size_t i = 0; i < n; i++) { uint64_t v = a[i]; for (int p = 0; p < 8; p++) h[p][(v >> (8 * p)) & 255]++; }
    uint64_t *s = a, *d = t;
    for (int p = 0; p < 8; p++) {
        size_t *c = h[p], sum = 0; int one = 0;
        for (int b = 0; b < 256; b++) if (c[b] == n) one = 1;
        if (one) continue;                                   /* every key has this byte: nothing to do */
        for (int b = 0; b < 256; b++) { size_t k = c[b]; c[b] = sum; sum += k; }
        for (size_t i = 0; i < n; i++) { uint64_t v = s[i]; d[c[(v >> (8 * p)) & 255]++] = v; }
        uint64_t *x = s; s = d; d = x;
    }
    if (s != a) memcpy(a, s, n * 8);
}

static int sort_doubles(double *x, size_t n)              /* ascending; 0 on success */
{
    uint64_t *a = (uint64_t *)x, *t = malloc(n * 8 + 8);
    if (!t) return -1;
    for (size_t i = 0; i < n; i++) { uint64_t b = a[i]; a[i] = (b >> 63) ? ~b : (b | 0x8000000000000000ULL); }
    sort_u64(a, t, n);
    for (size_t i = 0; i < n; i++) { uint64_t b = a[i]; a[i] = (b >> 63) ? (b & 0x7FFFFFFFFFFFFFFFULL) : ~b; }
    free(t); return 0;
}

/* ---------------------------------------------------------------- the step finder */
#define NGS 50

/* Compensated sums (Neumaier). A step for whole numbers near 1e8 must be right to about 1e-16 of itself; a plain
   running sum over 260,000 products was measured 1.7e-13 off (the catalogue's declinations: 32.2 bits a record
   instead of 25.9), a thousand float steps, far outside the +-16 the polish below searches. */
typedef struct { double s, c; } ksum;
static inline void kadd(ksum *k, double v) { double t = k->s + v; k->c += fabs(k->s) >= fabs(v) ? (k->s - t) + v : (v - t) + k->s; k->s = t; }
static inline double kval(const ksum *k) { return k->s + k->c; }

/* one candidate description of the data: whole numbers nn[], prediction T(ref + nn * step) or T(nn * step) */
static int try_form(const void *src, size_t n, int w, int form, double ref, double step, const int64_t *nn, int64_t nmin, int64_t nmax,
                    double *best_cost, fdlr_rule *r, int64_t *nout)
{
    int64_t *d = malloc(n * 8 + 8);
    if (!d) return -1;
    uint64_t dmax = 0;
    for (size_t i = 0; i < n; i++) {
        double p = form ? (double)nn[i] * step : ref + (double)nn[i] * step;
        d[i] = wsub(ordv(src, i, w), ordp(p, w));
        uint64_t a = uabs(d[i]); if (a > dmax) dmax = a;
    }
    uint64_t range = (uint64_t)(nmax - nmin) + 1;
    int64_t *tab = NULL; int lev = 0; uint64_t tmax = 0;
    if (range <= 4 * (uint64_t)n) {                        /* is the correction a function of the whole number alone? */
        tab = calloc(range, 8); uint8_t *seen = calloc(range, 1);
        if (!tab || !seen) { free(tab); free(seen); free(d); return -1; }
        lev = 1;
        for (size_t i = 0; i < n; i++) {
            uint64_t k = (uint64_t)(nn[i] - nmin);
            if (!seen[k]) { seen[k] = 1; tab[k] = d[i]; } else if (tab[k] != d[i]) { lev = 0; break; }
        }
        free(seen);
        if (lev) for (uint64_t k = 0; k < range; k++) { uint64_t a = uabs(tab[k]); if (a > tmax) tmax = a; }
        else { free(tab); tab = NULL; }
    }
    double cl = lev ? (double)(bitlen(tmax) + 1) * (double)range : -1, cv = (double)(bitlen(dmax) + 1) * (double)n;
    int use_lev = lev && cl <= cv;                         /* the per-level table wins a tie: it is the shorter stream */
    double cost = use_lev ? cl : cv;
    if (*best_cost < 0 || cost < *best_cost) {
        *best_cost = cost;
        free(r->corr);
        r->ref = form ? 0.0 : ref; r->step = step; r->form = form; r->nmin = nmin; r->levels = use_lev;
        if (use_lev) { r->corr = tab; r->ncorr = range; tab = NULL; }
        else { r->corr = d; r->ncorr = n; d = NULL; }
        memcpy(nout, nn, n * 8);
    }
    free(tab); free(d); return 0;
}

/* 1: a rule was found (r and nout are filled; release r->corr with fdlr_free). 0: no rule. -1: out of memory. */
FDLR_API int fdlr_detect(const void *src, size_t n, int w, double noise, int max_bits, fdlr_rule *r, int64_t *nout)
{
    memset(r, 0, sizeof *r);
    if ((w != 4 && w != 8) || n < 16 || max_bits < 1 || max_bits > 62) return 0;
    double *x = malloc(n * 8), *xs = malloc(n * 8), *u = NULL; int64_t *nn = NULL; int rc = 0;
    if (!x || !xs) { rc = -1; goto done; }
    for (size_t i = 0; i < n; i++) { x[i] = getv(src, i, w); if (!(x[i] - x[i] == 0)) goto done; }   /* a nan or an infinity: no rule */
    memcpy(xs, x, n * 8);
    if (sort_doubles(xs, n)) { rc = -1; goto done; }
    u = malloc(n * 8); nn = malloc(n * 8 + 8);
    if (!u || !nn) { rc = -1; goto done; }
    size_t nu = 0;
    for (size_t i = 0; i < n; i++) if (!nu || xs[i] != u[nu - 1]) u[nu++] = xs[i];
    if (nu < 8) goto done;                                 /* too few distinct values to find a step from their gaps */
    double big = fabs(u[0]) > fabs(u[nu - 1]) ? fabs(u[0]) : fabs(u[nu - 1]);
    if (big < 1e-300) big = 1e-300;
    double gs[NGS]; size_t ng = 0, cnt = 0; double thr = noise * big;   /* the 50 smallest gaps above float noise */
    for (size_t i = 0; i + 1 < nu; i++) {
        double g = u[i + 1] - u[i];
        if (!(g > thr)) continue;
        cnt++;
        if (ng == NGS && !(g < gs[NGS - 1])) continue;
        size_t k = ng < NGS ? ng++ : NGS - 1;
        while (k > 0 && gs[k - 1] > g) { gs[k] = gs[k - 1]; k--; }
        gs[k] = g;
    }
    if (cnt < 4) goto done;
    double med = (ng & 1) ? gs[ng / 2] : (gs[ng / 2 - 1] + gs[ng / 2]) / 2;
    double anchor = u[nu / 2];                             /* the dense middle, not the minimum */
    size_t pa = 0; { size_t lo = 0, hi = n; while (lo < hi) { size_t m = (lo + hi) / 2; if (xs[m] < anchor) lo = m + 1; else hi = m; } pa = lo; }
    /* Candidates for the step. First the median of the smallest gaps over 1..4: robust where float32 rounding leaves
       each gap a little off (a packed field). Then, for a table that is sparse on its grid (20,000 stars over 86 million
       milliseconds: the smallest gaps are 3, 5, 6 units, their median over 1..4 is no unit at all), each of the 12
       smallest distinct gaps over 1..8, kept only if nine tenths of the 50 smallest gaps are whole multiples of it.
       Every candidate still has to carry every value to within a quarter step below, so a wrong one costs time only;
       the first that passes is the largest step for its gap. */
    double cand[4 + 12 * 8]; int ncand = 0;
    for (int k = 1; k <= 4; k++) cand[ncand++] = med / k;
    { int nq = 0; double prev = 0; for (size_t i = 0; i < ng && nq < 12; i++) { if (gs[i] == prev) continue; prev = gs[i]; nq++; for (int k = 1; k <= 8; k++) cand[ncand++] = gs[i] / k; } }
    for (int ci = 0; ci < ncand; ci++) {
        double st = cand[ci];
        if (!(st > 0)) continue;
        if (ci >= 4) { size_t okc = 0; for (size_t i = 0; i < ng; i++) { double f = gs[i] / st, q = rint(f); if (q >= 1 && fabs(f - q) < 0.2) okc++; } if (10 * okc < 9 * ng) continue; }
        ksum sgk = {0, 0}, skk = {0, 0}; size_t use = 0;   /* least squares over every gap that is a small multiple */
        for (double lim = 16; lim <= 4096 && use < 4; lim *= 16) {   /* small = up to 16 steps; wider only when too few are */
            sgk.s = sgk.c = skk.s = skk.c = 0; use = 0;
            for (size_t i = 0; i + 1 < nu; i++) { double g = u[i + 1] - u[i], kk = rint(g / st); if (kk >= 1 && kk <= lim) { kadd(&sgk, g * kk); kadd(&skk, kk * kk); use++; } }
        }
        if (use < 4) continue;
        st = kval(&sgk) / kval(&skk);
        if (!(st > 0)) continue;
        double m = 64.0; int ok = 1;
        for (;;) {                                         /* refine on the values nearest the anchor, then ever further out */
            double reach = st * m; size_t lo, hi;
            { size_t a = 0, b = pa; while (a < b) { size_t c = (a + b) / 2; if (fabs(xs[c] - anchor) <= reach) b = c; else a = c + 1; } lo = a; }
            { size_t a = pa, b = n; while (a < b) { size_t c = (a + b) / 2; if (fabs(xs[c] - anchor) <= reach) a = c + 1; else b = c; } hi = a; }
            ksum syn = {0, 0}, snn = {0, 0}; size_t off = 0;
            for (size_t i = lo; i < hi; i++) { double y = xs[i] - anchor, q = rint(y / st); kadd(&syn, y * q); kadd(&snn, q * q); off += fabs(y / st - q) > 0.25; }
            /* a real grid keeps every value of the reach within a quarter step; when a tenth of them are further off this
               is no grid, and the candidate is dropped here instead of after forty doublings (a catalogue of computed
               positions, where nothing is on a grid, took 0.2 s a column before this line) */
            if (10 * off > hi - lo) { ok = 0; break; }
            if (kval(&snn) > 0) st = kval(&syn) / kval(&snn);
            if (lo == 0 && hi == n) break;
            m *= 2;
            if (m > 1099511627776.0 || !(st > 0)) { ok = 0; break; }
        }
        if (!ok || !(st > 0)) continue;
        double fmax = 0; ksum sn = {0, 0}, sx = {0, 0};
        for (size_t i = 0; i < n; i++) { double y = x[i] - anchor, q = rint(y / st), f = fabs(y / st - q); if (f > fmax) fmax = f; kadd(&sn, q); kadd(&sx, x[i]); }
        if (!(fmax <= 0.25)) continue;                     /* not a grid */
        double nbar = kval(&sn) / (double)n, xbar = kval(&sx) / (double)n; ksum sxy = {0, 0}, sqq = {0, 0};   /* joint refit of step and reference */
        for (size_t i = 0; i < n; i++) { double q = rint((x[i] - anchor) / st) - nbar; kadd(&sxy, q * (x[i] - xbar)); kadd(&sqq, q * q); }
        if (!(kval(&sqq) > 0)) continue;
        double s2 = kval(&sxy) / kval(&sqq), r2 = xbar - s2 * nbar;
        if (!(s2 > 0)) continue;
        double qmin = 0, qmax = 0;
        for (size_t i = 0; i < n; i++) { double q = rint((x[i] - r2) / s2); if (!i || q < qmin) qmin = q; if (!i || q > qmax) qmax = q; }
        if (!(qmax - qmin < 4e18) || !(fabs(qmin) < 4e18)) continue;
        double best = -1; int err = 0;
        if (bitlen((uint64_t)(qmax - qmin)) <= max_bits) { /* form 0: data that is genuinely shifted (a packed weather field) */
            double ref = r2 + qmin * s2;
            for (size_t i = 0; i < n; i++) nn[i] = (int64_t)(rint((x[i] - r2) / s2) - qmin);
            err |= try_form(src, n, w, 0, ref, s2, nn, 0, (int64_t)(qmax - qmin), &best, r, nout);
        }
        /* form 1: data that was COMPUTED as a whole number times a unit (a catalogue angle). T(n * s) is then the stored
           value to within a few float steps, while T(ref + n * s) with a fitted reference is hundreds of thousands of
           steps away at float64. It needs its own step, fitted through the origin, and whole numbers of either sign. */
        double f0 = 0, amax = 0;
        for (size_t i = 0; i < n; i++) { double q = rint(x[i] / s2), f = fabs(x[i] / s2 - q); if (f > f0) f0 = f; if (fabs(q) > amax) amax = fabs(q); }
        if (f0 < 0.25 && amax < 4e18 && bitlen((uint64_t)amax) <= max_bits) {
            double s0 = s2; int good = 1;
            for (int it = 0; it < 3 && good; it++) {
                ksum sxn = {0, 0}, snn = {0, 0};
                for (size_t i = 0; i < n; i++) { double q = rint(x[i] / s0); kadd(&sxn, x[i] * q); kadd(&snn, q * q); }
                if (!(kval(&snn) > 0)) { good = 0; break; }
                s0 = kval(&sxn) / kval(&snn);
                if (!(s0 > 0)) good = 0;
            }
            if (good) {
                int64_t lo = 0, hi = 0; f0 = 0; amax = 0;
                for (size_t i = 0; i < n; i++) { double q = rint(x[i] / s0), f = fabs(x[i] / s0 - q); if (f > f0) f0 = f; if (fabs(q) > amax) amax = fabs(q); }
                if (f0 < 0.25 && amax < 4e18 && bitlen((uint64_t)amax) <= max_bits) {
                    for (size_t i = 0; i < n; i++) { nn[i] = (int64_t)rint(x[i] / s0); if (!i || nn[i] < lo) lo = nn[i]; if (!i || nn[i] > hi) hi = nn[i]; }
                    /* the fitted step is a few float steps from the unit the data was computed with: take the neighbour
                       that leaves the smallest corrections (judged on up to 4096 values spread over the array) */
                    size_t stride = n / 4096 ? n / 4096 : 1; uint64_t sb; memcpy(&sb, &s0, 8);
                    double bscore = -1; int bj = 0;
                    for (int t = 0; t <= 32; t++) {
                        int j = (t + 1) / 2 * ((t & 1) ? 1 : -1);          /* 0, 1, -1, 2, -2, ... */
                        uint64_t cb = sb + (uint64_t)(int64_t)j; double s; memcpy(&s, &cb, 8);
                        double score = 0;
                        for (size_t i = 0; i < n; i += stride) score += (double)uabs(wsub(ordv(src, i, w), ordp((double)nn[i] * s, w)));
                        if (bscore < 0 || score < bscore) { bscore = score; bj = j; }
                        if (score == 0) break;
                    }
                    { uint64_t cb = sb + (uint64_t)(int64_t)bj; memcpy(&s0, &cb, 8); }
                    err |= try_form(src, n, w, 1, 0.0, s0, nn, lo, hi, &best, r, nout);
                }
            }
        }
        if (err) { free(r->corr); r->corr = NULL; rc = -1; goto done; }
        if (best >= 0) { rc = 1; goto done; }
    }
done:
    free(x); free(xs); free(u); free(nn);
    return rc;
}

/* ---------------------------------------------------------------- a grid that most values sit on */
static int cmp_dbl(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

/* The values that are NOT on the grid the rest sits on (a monitoring export where 99 % of a column is a whole number
   over 900 and the rest is something else: fdlr_detect, which wants every value, finds nothing there).
   All values must be finite (the caller replaces nan and infinities first). esc[i] = 1 for a value more than a fifth
   of a step, or more than 4096 float steps of the largest value, off the grid. Returns the number of such values when there are between 1 and tol * n of them, 0 when no
   grid holds the rest (or none is off it), -1 out of memory. The grid is found from the MOST FREQUENT gap between
   neighbouring distinct values (the smallest gaps, which fdlr_detect starts from, are the ones the stray values make). */
FDLR_API int64_t fdlr_outliers(const void *src, size_t n, int w, double noise, double tol, uint8_t *esc)
{
    if ((w != 4 && w != 8) || n < 64) return 0;
    double *xs = malloc(n * 8), *g = malloc(n * 8); int64_t rc = 0;
    if (!xs || !g) { free(xs); free(g); return -1; }
    for (size_t i = 0; i < n; i++) { xs[i] = getv(src, i, w); if (!(xs[i] - xs[i] == 0)) goto done; }
    if (sort_doubles(xs, n)) { rc = -1; goto done; }
    size_t nu = 0; uint32_t *mult = malloc(n * 4 + 4);
    if (!mult) { rc = -1; goto done; }
    for (size_t i = 0; i < n; i++) { if (!nu || xs[i] != xs[nu - 1]) { xs[nu] = xs[i]; mult[nu++] = 1; } else mult[nu - 1]++; }   /* xs: the distinct values, mult: how often each occurs */
    if (nu < 32) { free(mult); goto done; }
    double big = fabs(xs[0]) > fabs(xs[nu - 1]) ? fabs(xs[0]) : fabs(xs[nu - 1]), thr = noise * (big > 1e-300 ? big : 1e-300);
    size_t ng = 0;
    for (size_t i = 0; i + 1 < nu; i++) { double d = xs[i + 1] - xs[i]; if (d > thr) g[ng++] = d; }
    if (ng < 16) { free(mult); goto done; }
    qsort(g, ng, 8, cmp_dbl);
    double mode[3] = {0, 0, 0}; size_t mcnt[3] = {0, 0, 0};       /* the three most frequent gaps (runs equal to one part in a million) */
    for (size_t i = 0; i < ng;) {
        size_t j = i; ksum sm = {0, 0};
        while (j < ng && g[j] - g[i] <= 1e-6 * g[i]) { kadd(&sm, g[j]); j++; }
        size_t c = j - i; double v = kval(&sm) / (double)c;
        for (int k = 0; k < 3; k++) if (c > mcnt[k]) { for (int q = 2; q > k; q--) { mode[q] = mode[q - 1]; mcnt[q] = mcnt[q - 1]; } mode[k] = v; mcnt[k] = c; break; }
        i = j;
    }
    if (mcnt[0] < 8) { free(mult); goto done; }
    /* The largest candidate (a frequent gap over 1..4) whose grid, laid through the two ends of one such gap, holds all
       but 2 * tol of the VALUES, each counted as often as it occurs. Counting gaps instead fails on a column with few
       distinct values: its strays are a tenth of the distinct values and one hundredth of the values. */
    double st = 0;
    for (int k = 0; k < 3; k++) for (int d = 1; d <= 4; d++) {
        double c = mode[k] / d, a0 = 0; size_t in = 0; int have = 0;
        if (!(c > thr) || c <= st || !mcnt[k]) continue;
        for (size_t i = 0; i + 1 < nu && !have; i++) if (fabs((xs[i + 1] - xs[i]) / mode[k] - 1) < 1e-6) { a0 = xs[i]; have = 1; }
        if (!have) continue;
        for (size_t i = 0; i < nu; i++) { double f = (xs[i] - a0) / c; if (fabs(f - rint(f)) < 0.05) in += mult[i]; }
        if ((double)in >= (1 - 2 * tol) * (double)n) st = c;
    }
    if (!(st > 0)) { free(mult); goto done; }
    { ksum a = {0, 0}, b = {0, 0}; for (size_t i = 0; i < ng; i++) { double f = g[i] / st, q = rint(f); if (q >= 1 && q <= 4096 && fabs(f - q) < 0.05) { kadd(&a, g[i] * q); kadd(&b, q * q); } } if (kval(&b) > 0) st = kval(&a) / kval(&b); }
    size_t pa = nu / 2;                                         /* anchor: an end of a one-step gap nearest the middle (both ends are on the grid) */
    for (size_t d = 0; d < nu; d++) {
        size_t i = d & 1 ? nu / 2 + (d + 1) / 2 : nu / 2 - d / 2;
        if (i + 1 < nu && fabs((xs[i + 1] - xs[i]) / st - 1) < 0.05) { pa = i; break; }
    }
    double anchor = xs[pa], m = 64.0;
    for (;;) {                                                  /* outward refinement on the values that are on the grid */
        double reach = st * m; size_t lo, hi, off = 0; ksum syn = {0, 0}, snn = {0, 0};
        { size_t a = 0, b = pa; while (a < b) { size_t c = (a + b) / 2; if (fabs(xs[c] - anchor) <= reach) b = c; else a = c + 1; } lo = a; }
        { size_t a = pa, b = nu; while (a < b) { size_t c = (a + b) / 2; if (fabs(xs[c] - anchor) <= reach) a = c + 1; else b = c; } hi = a; }
        size_t tot = 0;                                         /* counted as often as each value occurs */
        for (size_t i = lo; i < hi; i++) { double y = xs[i] - anchor, q = rint(y / st); tot += mult[i]; if (fabs(y / st - q) > 0.2) off += mult[i]; else { kadd(&syn, y * q); kadd(&snn, q * q); } }
        if (10 * off > tot) { free(mult); goto done; }
        if (kval(&snn) > 0) st = kval(&syn) / kval(&snn);
        if (lo == 0 && hi == nu) break;
        m *= 2;
        if (m > 1099511627776.0 || !(st > 0)) { free(mult); goto done; }
    }
    free(mult);
    /* Tighten: a stray value a tenth of a step off the grid still pulled the step a little. Refit on the values within
       an ever smaller share of a step, as long as most values stay in (a float32 field keeps half a float step of
       rounding on every value, which can be a hundredth of a grid step: there the tightening stops early). */
    for (double lim = 2e-2; lim >= 2e-7; lim /= 10) {
        ksum syn = {0, 0}, snn = {0, 0}; size_t in = 0;
        for (size_t i = 0; i < nu; i++) { double y = xs[i] - anchor, q = rint(y / st); if (fabs(y / st - q) <= lim) { kadd(&syn, y * q); kadd(&snn, q * q); in++; } }
        if (2 * in < nu || !(kval(&snn) > 0)) break;
        st = kval(&syn) / kval(&snn);
    }
    /* off the grid: more than a fifth of a step away, or more than 4096 float steps OF THE LARGEST VALUE from the grid
       point (not of the value itself: near zero a float step is tiny, and 0.0 on the grid would count as off it) */
    size_t ne = 0; const double far = 4096 * big * (w == 8 ? 2.220446049250313e-16 : 1.1920928955078125e-07);
    for (size_t i = 0; i < n; i++) {
        double y = getv(src, i, w) - anchor, q = rint(y / st);
        esc[i] = fabs(y / st - q) > 0.2 || fabs(y - q * st) > far;
        ne += esc[i];
    }
    if (ne >= 1 && (double)ne <= tol * (double)n) rc = (int64_t)ne;
done:
    free(xs); free(g);
    return rc;
}

/* the floats back from the whole numbers. 0, or -1 when a whole number points outside the level table (damaged).
   The same arithmetic in the same order for every value; width, form and table kind are fixed for a call, so each
   combination gets its own loop instead of three tests a value. clang vectorises them; for float32 that was measured
   22-27 % slower than one value at a time (baseline x86-64 has no vector int64 -> double), so not there. */
#define APPLY_PRAGMA_8
#if defined(__clang__)
#define APPLY_PRAGMA_4 _Pragma("clang loop vectorize(disable)")
#else
#define APPLY_PRAGMA_4
#endif
#define APPLY_LOOP(W, FORM, LEV, DST, STRIDE) \
    APPLY_PRAGMA_##W for (size_t i = 0; i < n; i++) { \
        double p = FORM ? (double)nn[i] * step : ref + (double)nn[i] * step; \
        int64_t c; \
        if (LEV) { uint64_t k = (uint64_t)nn[i] - (uint64_t)nmin; if (k >= ncorr) return -1; c = corr[k]; } else c = corr[i]; \
        if (W == 8) { double v = unord8(wadd(ord8(p), c)); memcpy((DST) + (STRIDE) * i, &v, 8); } \
        else { float v = unord4(wadd(ord4((float)p), c)); memcpy((DST) + (STRIDE) * i, &v, 4); } \
    }
#define APPLY_ALL(DST, STRIDE8, STRIDE4) \
    if (w == 8) { if (form) { if (levels) APPLY_LOOP(8, 1, 1, DST, STRIDE8) else APPLY_LOOP(8, 1, 0, DST, STRIDE8) } \
                  else { if (levels) APPLY_LOOP(8, 0, 1, DST, STRIDE8) else APPLY_LOOP(8, 0, 0, DST, STRIDE8) } } \
    else { if (form) { if (levels) APPLY_LOOP(4, 1, 1, DST, STRIDE4) else APPLY_LOOP(4, 1, 0, DST, STRIDE4) } \
           else { if (levels) APPLY_LOOP(4, 0, 1, DST, STRIDE4) else APPLY_LOOP(4, 0, 0, DST, STRIDE4) } }
FDLR_API int fdlr_apply(const int64_t *nn, size_t n, double ref, double step, int form, int w, const int64_t *corr, size_t ncorr, int levels, int64_t nmin, void *out)
{
    if ((w != 4 && w != 8) || (!levels && ncorr != n)) return -1;
    char *o = out;
    APPLY_ALL(o, 8, 4)
    return 0;
}

/* the same, each value written straight into its field of a table of fixed-size records (no column, no join pass) */
FDLR_API int fdlr_apply_into(const int64_t *nn, size_t n, double ref, double step, int form, int w, const int64_t *corr, size_t ncorr, int levels, int64_t nmin, uint8_t *rec, size_t recsize, size_t offset)
{
    if ((w != 4 && w != 8) || (!levels && ncorr != n)) return -1;
    uint8_t *o = rec + offset;
    APPLY_ALL(o, recsize, recsize)
    return 0;
}
#undef APPLY_ALL
#undef APPLY_LOOP
#undef APPLY_PRAGMA_8
#undef APPLY_PRAGMA_4

/* ---------------------------------------------------------------- ranks: each float as its place among the distinct values */
/* A field that holds few distinct values (a packed weather field: 6,000 to 46,000 of them for a million pixels) is
   coded better as RANKS in the value-ordered list of its distinct values than as the whole numbers of its rule:
   levels that never occur take no room, so the differences between neighbours shrink (measured on four ERA5 surface
   fields: 0.2 to 11.7 % smaller than the rule). Known in image coding as histogram packing. It works on the bit
   patterns, so nan, infinities and -0.0 need no special case, and no rule has to exist.
   dict receives the distinct values in order (as the type itself, at most maxdict of them). Returns their number, or
   0 when there are more than maxdict, or -1 out of memory. */
static inline uint64_t okey(const void *src, size_t i, int w) { return (uint64_t)ordv(src, i, w) ^ 0x8000000000000000ULL; }

FDLR_API int64_t fdlr_rank(const void *src, size_t n, int w, uint32_t *rk, void *dict, size_t maxdict)
{
    if ((w != 4 && w != 8) || !n || maxdict > 0x7FFFFFFF) return 0;
    uint64_t *a = malloc(n * 8), *t = malloc(n * 8 + 8);
    if (!a || !t) { free(a); free(t); return -1; }
    for (size_t i = 0; i < n; i++) a[i] = okey(src, i, w);
    sort_u64(a, t, n);
    size_t d = 0;
    for (size_t i = 0; i < n; i++) if (!d || a[i] != a[d - 1]) { if (d == maxdict) { free(a); free(t); return 0; } a[d++] = a[i]; }
    for (size_t i = 0; i < n; i++) {
        uint64_t k = okey(src, i, w); size_t lo = 0, hi = d;
        while (hi - lo > 1) { size_t m = (lo + hi) / 2; if (a[m] <= k) lo = m; else hi = m; }
        rk[i] = (uint32_t)lo;
    }
    for (size_t i = 0; i < d; i++) {
        int64_t o = (int64_t)(a[i] ^ 0x8000000000000000ULL);
        if (w == 8) { double v = unord8(o); memcpy((char *)dict + 8 * i, &v, 8); } else { float v = unord4(o); memcpy((char *)dict + 4 * i, &v, 4); }
    }
    free(a); free(t);
    return (int64_t)d;
}

/* the floats back: out[i] = dict[rk[i]]. -1 when a rank points outside the dictionary (damaged) */
/* record fields written straight into the record buffer (no column copy, no join pass) */
FDLR_API int fdlr_lookup_into(const int64_t *rk, size_t n, const uint8_t *dict, size_t nd, size_t w, uint8_t *rec, size_t recsize, size_t offset)
{
    uint8_t *d = rec + offset;
    for (size_t i = 0; i < n; i++, d += recsize) {
        uint64_t k = (uint64_t)rk[i];
        if (k >= nd) return -1;
        if (w == 2) memcpy(d, dict + 2 * k, 2); else if (w == 4) memcpy(d, dict + 4 * k, 4); else if (w == 8) memcpy(d, dict + 8 * k, 8); else memcpy(d, dict + w * k, w);
    }
    return 0;
}

FDLR_API void fdlr_ints_into(const int64_t *v, size_t n, size_t w, int big, uint8_t *rec, size_t recsize, size_t offset)
{
    uint8_t *d = rec + offset;                    /* the low w bytes of each value, in the field's byte order (as numpy astype) */
    for (size_t i = 0; i < n; i++, d += recsize) {
        uint64_t u = (uint64_t)v[i];
        if (!big) { if (w == 2) { uint16_t x = (uint16_t)u; memcpy(d, &x, 2); } else if (w == 4) { uint32_t x = (uint32_t)u; memcpy(d, &x, 4); } else if (w == 8) memcpy(d, &u, 8); else for (size_t b = 0; b < w; b++) d[b] = (uint8_t)(u >> (8 * b)); }
        else for (size_t b = 0; b < w; b++) d[w - 1 - b] = (uint8_t)(u >> (8 * b));
    }
}

FDLR_API int fdlr_unrank(const int64_t *rk, size_t n, const void *dict, size_t nd, int w, void *out)
{
    /* one loop per width: a copy whose size is a constant is a single load and store, while memcpy with the width as a
       variable was a library call per value (2.2 ns a value on sao) */
#define UNRANK_W(W) for (size_t i = 0; i < n; i++) { uint64_t k = (uint64_t)rk[i]; if (k >= nd) return -1; memcpy((char *)out + W * i, (const char *)dict + W * k, W); }
    if (w == 8) UNRANK_W(8) else if (w == 4) UNRANK_W(4) else return -1;
#undef UNRANK_W
    return 0;
}

/* floats <-> their ordered whole numbers (sign-magnitude: one float step is a difference of 1) */
FDLR_API void fdlr_ordi(const void *src, size_t n, int w, int64_t *out) { for (size_t i = 0; i < n; i++) out[i] = ordv(src, i, w); }
FDLR_API void fdlr_unordi(const int64_t *o, size_t n, int w, void *out)
{
    for (size_t i = 0; i < n; i++) { if (w == 8) { double v = unord8(o[i]); memcpy((char *)out + 8 * i, &v, 8); } else { float v = unord4(o[i]); memcpy((char *)out + 4 * i, &v, 4); } }
}

FDLR_API void fdlr_addblk(int64_t *r, size_t n, const int64_t *lo, size_t blk)   /* r[i] += lo[i / blk] */
{
    for (size_t b = 0, i = 0; i < n; b++) { int64_t v = lo[b]; size_t e = i + blk < n ? i + blk : n; for (; i < e; i++) r[i] += v; }
}

/* ---------------------------------------------------------------- the decimal grid: value = T(n * g / M) */
static const int64_t GRID_M[] = {1, 2, 4, 5, 10, 20, 40, 100, 200, 1000, 2000, 10000, 20000, 100000, 200000, 1000000, 10000000, 100000000, 1000000000};

static uint64_t gcd64(uint64_t a, uint64_t b) { while (b) { uint64_t t = a % b; a = b; b = t; } return a; }

FDLR_API int64_t fdlr_gcd(const int64_t *a, size_t n)     /* of the nonzero values; 1 when there are none */
{
    uint64_t g = 0;
    for (size_t i = 0; i < n && g != 1; i++) if (a[i]) g = gcd64(g, uabs(a[i]));
    return g ? (int64_t)g : 1;
}

/* 1: every value is T(n / M) bit for bit, and n = base + m * g: nout holds m (>= 0), base the smallest n, g the common
   divisor of the n - base (memory in 4096-byte pages: g = 4096; a decimal field with a decimal offset, -38.4 + k * 0.00119:
   M = 100000, base = -3840000 + 119 * kmin, g = 119, m = k - kmin). 0: no decimal grid. */
FDLR_API int fdlr_grid(const void *src, size_t n, int w, int64_t *nout, int64_t *M, int64_t *g, int64_t *base)
{
    if ((w != 4 && w != 8) || !n) return 0;
    for (size_t k = 0; k < sizeof GRID_M / sizeof *GRID_M; k++) {
        double m = (double)GRID_M[k], top = w == 8 ? 4503599627370496.0 : 4194304.0; size_t i;
        for (i = 0; i < n; i++) {
            double x = getv(src, i, w), q = rint(x * m);
            /* The grid must be coarser than the float itself. Past 2^52 a double is no longer a whole count. A float32
               has 24 bits: EVERY float32 near 280 equals float32(n / 100000), so a grid is accepted only while n stays
               under 2^22, four float steps to a grid step at least (measured: without this, real 2 m temperature
               fields were "decimal" with 28-bit whole numbers, 10.4 bits a value instead of 7.6). Also stops nan, inf. */
            if (!(fabs(q) < top)) return 0;
            nout[i] = (int64_t)q;                             /* judged on the whole number: -0.0 rounds to 0 and is not on the grid */
            if (wsub(ordv(src, i, w), ordp((double)nout[i] / m, w))) break;
        }
        if (i < n) continue;
        int64_t lo = nout[0];
        for (i = 1; i < n; i++) if (nout[i] < lo) lo = nout[i];
        for (i = 0; i < n; i++) nout[i] -= lo;
        *M = GRID_M[k]; *base = lo; *g = fdlr_gcd(nout, n);
        if (*g > 1) for (i = 0; i < n; i++) nout[i] /= *g;
        return 1;
    }
    return 0;
}

FDLR_API void fdlr_grid_apply(const int64_t *nn, size_t n, int64_t M, int64_t g, int64_t base, int w, void *out)
{
    double m = (double)M;
    for (size_t i = 0; i < n; i++) {
        double p = (double)(int64_t)((uint64_t)base + (uint64_t)nn[i] * (uint64_t)g) / m;
        if (w == 8) memcpy((char *)out + 8 * i, &p, 8); else { float f = (float)p; memcpy((char *)out + 4 * i, &f, 4); }
    }
}

/* ---------------------------------------------------------------- decimal helpers, whole-number arithmetic only */
#define E16 10000000000000000ULL

/* floor(g * 10^16) for 0 < g < 512, exactly; 0 for anything else */
FDLR_API int64_t fdlr_cut16(double g)
{
    if (!(g > 0) || g >= 512.0) return 0;
    uint64_t b; memcpy(&b, &g, 8);
    int e = (int)((b >> 52) & 0x7FF); uint64_t mant = b & 0xFFFFFFFFFFFFFULL;
    if (e == 0) e = 1; else mant |= 1ULL << 52;
    int sh = 1075 - e;                                      /* g = mant * 2^-sh, sh >= 44 */
    if (sh >= 128) return 0;
    return (int64_t)(uint64_t)(((u128)mant * E16) >> sh);
}

/* q * 10^-16 as the nearest double (ties to even), for q > 0; 0.0 otherwise */
FDLR_API double fdlr_q2f(int64_t q)
{
    if (q <= 0) return 0.0;
    int k = 108 - bitlen((uint64_t)q);
    u128 num = (u128)(uint64_t)q << k, Q = num / E16, R = num % E16;
    uint64_t ql = (uint64_t)Q; int s = bitlen(ql) - 53;     /* the quotient has 54 or 55 bits */
    uint64_t mant = ql >> s, rem = ql & ((1ULL << s) - 1), half = 1ULL << (s - 1);
    if (rem > half || (rem == half && (R != 0 || (mant & 1)))) mant++;
    return ldexp((double)mant, s - k);
}

/* ---------------------------------------------------------------- monitoring rates */
static inline double dmax1(double a) { return a > 1 ? a : 1; }

static double near_share(const double *v, size_t n, double b)
{
    size_t c = 0;
    for (size_t i = 0; i < n; i++) { double x = v[i] * b / 1000, q = rint(x); if (fabs(x - q) < 1e-6 * dmax1(fabs(x))) c++; }
    return n ? (double)c / (double)n : 0;
}

/* cols: ncols columns of nrows float64 each, one after another. Tw[row] = the scrape window in ms that makes the
   counter columns whole (the base, or within 1 % of it). 1: found. 0: no column looks like a counter rate (base is set).
   -1: out of memory. */
FDLR_API int fdlr_windows(const double *cols, size_t ncols, size_t nrows, int64_t *Tw, int64_t *base)
{
    static const int64_t cand[] = {1000, 5000, 10000, 15000, 20000, 30000, 60000};
    enum { NC = sizeof cand / sizeof *cand };
    double sh[NC], top = -1;
    if (!ncols || !nrows) { *base = 20000; return 0; }
    for (int k = 0; k < NC; k++) {
        double s = 0;
        for (size_t c = 0; c < ncols; c++) s += near_share(cols + c * nrows, nrows, (double)cand[k]);
        sh[k] = s / (double)ncols; if (sh[k] > top) top = sh[k];
    }
    int64_t b = cand[NC - 1];
    for (int k = NC - 1; k >= 0; k--) if (sh[k] > top - 0.01) b = cand[k];
    *base = b;
    uint8_t *isint = malloc(ncols); double *e0 = malloc(nrows * 8);
    if (!isint || !e0) { free(isint); free(e0); return -1; }
    size_t nint = 0;
    for (size_t c = 0; c < ncols; c++) { isint[c] = near_share(cols + c * nrows, nrows, (double)b) > 0.9; nint += isint[c]; }
    if (!nint) { free(isint); free(e0); return 0; }
    for (size_t i = 0; i < nrows; i++) { e0[i] = 0; Tw[i] = b; }
    for (size_t c = 0; c < ncols; c++) {
        if (!isint[c]) continue;
        const double *v = cols + c * nrows;
        for (size_t i = 0; i < nrows; i++) { double x = v[i] * (double)b / 1000, e = fabs(x - rint(x)) / dmax1(fabs(x)); e0[i] += e < 1e-3 ? e : 1e-3; }
    }
    for (size_t i = 0; i < nrows; i++) {
        if (!(e0[i] > 1e-6 * (double)nint)) continue;      /* this row does not fit the base window: try the ones within 1 % */
        double be = e0[i];
        for (int64_t T = b - b / 100; T <= b + b / 100; T++) {
            double e = 0;
            for (size_t c = 0; c < ncols; c++) {
                if (!isint[c]) continue;
                double x = cols[c * nrows + i] * (double)T / 1000, q = fabs(x - rint(x)) / dmax1(fabs(x)); e += q < 1e-3 ? q : 1e-3;
            }
            if (e < be - 1e-12) { be = e; Tw[i] = T; }
        }
    }
    free(isint); free(e0); return 1;
}

static void carry(int64_t *a, const uint8_t *esc, size_t n)  /* an exception takes the last regular value: the stream stays smooth */
{
    int64_t prev = 0;
    for (size_t i = 0; i < n; i++) { if (esc[i]) a[i] = prev; else prev = a[i]; }
}

/* value = n * 1000 / T + d float steps. Returns the number of exceptions (rows where esc = 1: the caller stores their
   bits), or -1 when the column is not a counter rate. */
FDLR_API int64_t fdlr_count_fwd(const double *v, size_t n, const int64_t *Tw, int64_t *nn, int64_t *d, uint8_t *esc)
{
    size_t near = 0, ne = 0;
    for (size_t i = 0; i < n; i++) {
        double T = (double)Tw[i], x = v[i] * T / 1000, q = rint(x);
        int ok = fabs(x - q) < 1e-6 * dmax1(fabs(q));
        near += ok;
        if (!(fabs(q) < 2147483648.0)) q = 0;
        nn[i] = (int64_t)q;
        /* the correction is taken against what the DECODER will compute from the whole number: rint(-0.0) is -0.0 as a
           double and 0 as a whole number, and a column of -0.0 came back as +0.0 (a real export, found by its checksum) */
        d[i] = wsub(ord8(v[i]), ord8((double)nn[i] * 1000 / T));
        esc[i] = !ok || uabs(d[i]) >= 4096;
        ne += esc[i];
    }
    if ((double)near < 0.97 * (double)n || (double)ne > 0.03 * (double)n) return -1;
    carry(nn, esc, n); carry(d, esc, n);
    for (size_t i = 0; i < n; i++) if (esc[i]) d[i] = 0;
    return (int64_t)ne;
}

FDLR_API void fdlr_count_inv(const int64_t *nn, const int64_t *d, const int64_t *Tw, size_t n, double *out)
{
    for (size_t i = 0; i < n; i++) out[i] = unord8(wadd(ord8((double)nn[i] * 1000 / (double)Tw[i]), d[i]));
}

static const int64_t FC_D[] = {100, 1000, 10, 10000, 1000000};

/* value = cut16(m * 2^-K * 1000 / T) + dq * 1e-16, m = rint(n * 2^K / D) + J: the increase of a float seconds counter.
   K is one byte per block of bk rows (Kb, ceil(n / bk) of them), D one decimal for the column. Returns the number of
   exceptions, or -1 when the column is not of this kind, or -2 out of memory. */
FDLR_API int64_t fdlr_fcount_fwd(const double *v, size_t n, const int64_t *Tw, size_t bk, int64_t *nn, int64_t *J, int64_t *dq, uint8_t *Kb, int64_t *Dd, uint8_t *esc)
{
    if (!n || !bk) return -1;
    for (size_t i = 0; i < n; i++) if (!(v[i] >= 0) || !(v[i] < 90)) return -1;
    int64_t *m = malloc(n * 8);
    if (!m) return -2;
    for (size_t s = 0, b = 0; s < n; s += bk, b++) {
        size_t len = n - s < bk ? n - s : bk; int K = 45;
        for (int k = 0; k < 46; k++) {                       /* the coarsest binary grid that holds 97 % of the block */
            double slack = 1e-16 * 20 * ldexp(1.0, k);
            if (slack > 0.05) break;
            size_t c = 0;
            for (size_t i = 0; i < len; i++) { double y = ldexp(v[s + i] * (double)Tw[s + i] / 1000, k); if (fabs(y - rint(y)) < 0.02 + slack) c++; }
            if ((double)c >= 0.97 * (double)len) { K = k; break; }
        }
        Kb[b] = (uint8_t)K;
        for (size_t i = 0; i < len; i++) m[s + i] = d2i(rint(ldexp(v[s + i] * (double)Tw[s + i] / 1000, K)));
    }
    double besta = -1; int bestd = 0;
    for (int t = 0; t < (int)(sizeof FC_D / sizeof *FC_D); t++) {
        size_t big = 0;
        for (size_t i = 0; i < n; i++) {
            double c = ldexp(1.0, Kb[i / bk]) / (double)FC_D[t], q = rint((double)m[i] / c);
            int64_t j = wsub(m[i], d2i(rint(q * c)));
            if (uabs(j) > 2) big++;
        }
        double a = (double)big / (double)n;
        if (besta < 0 || a < besta - 0.02) { besta = a; bestd = t; }
    }
    *Dd = FC_D[bestd];
    size_t ne = 0;
    for (size_t i = 0; i < n; i++) {
        int K = Kb[i / bk]; double T = (double)Tw[i], c = ldexp(1.0, K) / (double)*Dd, q = rint((double)m[i] / c);
        int64_t j = wsub(m[i], d2i(rint(q * c)));
        double g = ldexp((double)m[i], -K) * 1000 / T;
        int64_t qv = d2i(rint(v[i] * 1e16)), dd = wsub(qv, fdlr_cut16(g));
        uint64_t vb, fb; double f = fdlr_q2f(qv); memcpy(&vb, &v[i], 8); memcpy(&fb, &f, 8);
        esc[i] = vb != fb || uabs(dd) >= 4096 || uabs(j) >= 4096 || !(fabs(q) < 2147483648.0);
        nn[i] = esc[i] ? 0 : (int64_t)q; J[i] = j; dq[i] = dd; ne += esc[i];
    }
    free(m);
    if ((double)ne > 0.03 * (double)n) return -1;
    carry(nn, esc, n); carry(J, esc, n); carry(dq, esc, n);
    for (size_t i = 0; i < n; i++) if (esc[i]) dq[i] = 0;
    return (int64_t)ne;
}

FDLR_API int fdlr_fcount_inv(const int64_t *nn, const int64_t *J, const int64_t *dq, const uint8_t *Kb, size_t nkb, int64_t Dd, const int64_t *Tw, size_t n, size_t bk, double *out)
{
    if (!bk || nkb < (n + bk - 1) / bk || Dd <= 0) return -1;
    for (size_t i = 0; i < n; i++) {
        int K = Kb[i / bk];
        if (K > 62) return -1;
        double c = ldexp(1.0, K) / (double)Dd;
        int64_t m2 = wadd(d2i(rint((double)nn[i] * c)), J[i]);
        double g = ldexp((double)m2, -K) * 1000 / (double)Tw[i];
        out[i] = fdlr_q2f(wadd(fdlr_cut16(g), dq[i]));
    }
    return 0;
}

/* ---------------------------------------------------------------- calibrated images back to whole counts */
/* A survey pipeline turns whole detector counts into calibrated float32 pixels with arithmetic that can be repeated
   bit for bit when the calibration it used is at hand (it is: the surveys ship it next to the image):
     form 0   pixel = round_k(float32((float32(n) - back[y][x]) * gain[x]))     SDSS frames: gain = the calibration
              vector (one value a column), back = the sky image, round_k = the mantissa rounded to nearest at `drop`
              dropped low bits (SDSS keeps 9 of 23)
     form 1   pixel = float32(float32(n) / gain[y][x]), 0 where gain <= 0       GALEX intensity = counts / exposure
   gain is W values (gain_per_pixel 0) or H * W; back is H * W or NULL (zeros). */
static inline float cal_fwd(int64_t n, float g, float b, int form, int drop)
{
    float v;
    if (form == 1) { if (!(g > 0)) return 0.0f; v = (float)n / g; }
    else v = ((float)n - b) * g;
    if (drop > 0) { uint32_t u; memcpy(&u, &v, 4); u = ((u + (1u << (drop - 1))) >> drop) << drop; memcpy(&v, &u, 4); }
    return v;
}

/* the `drop` of form 0: the largest number of low mantissa bits that are zero in at least 99 % of the nonzero pixels
   (0..23). Not the minimum over all pixels: one pixel written by another hand would set it to 0. */
FDLR_API int fdlr_cal_drop(const float *img, size_t n)
{
    size_t h[24] = {0}, tot = 0, acc = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t u; memcpy(&u, img + i, 4);
        if (!(u << 1)) continue;
        u &= 0x7FFFFF; h[u ? __builtin_ctz(u) : 23]++; tot++;
    }
    if (!tot) return 0;
    for (int d = 23; d > 0; d--) { acc += h[d]; if (100 * acc >= 99 * tot) return d; }
    return 0;
}

/* counts[i] = the whole number whose calibrated value is img[i] bit for bit; esc[i] = 1 where there is none within one
   count of the estimate (the caller keeps that pixel's bits; its count is the one before it, so the stream stays
   smooth). Returns the number of such pixels. */
FDLR_API int64_t fdlr_cal_fwd(const float *img, size_t H, size_t W, const float *gain, int gain_per_pixel, const float *back, int form, int drop, int64_t *counts, uint8_t *esc)
{
    int64_t ne = 0, prev = 0;
    for (size_t y = 0; y < H; y++) for (size_t x = 0; x < W; x++) {
        const size_t i = y * W + x; const float g = gain[gain_per_pixel ? i : x], b = back ? back[i] : 0.0f, v = img[i];
        uint32_t vb; memcpy(&vb, &v, 4);
        double e = form == 1 ? (g > 0 ? (double)v * (double)g : 0.0) : (double)v / (double)g + (double)b;
        int64_t n = d2i(rint(e)), hit = 0; int ok = 0;
        if (e == e && fabs(e) < 9e15) for (int k = 0; k < 3 && !ok; k++) {
            const int64_t c = n + (k == 0 ? 0 : k == 1 ? 1 : -1); const float r = cal_fwd(c, g, b, form, drop);
            uint32_t rb; memcpy(&rb, &r, 4);
            if (rb == vb) { ok = 1; hit = c; }
        }
        esc[i] = !ok; ne += !ok;
        counts[i] = ok ? (prev = hit) : prev;
    }
    return ne;
}

FDLR_API void fdlr_cal_inv(const int64_t *counts, size_t H, size_t W, const float *gain, int gain_per_pixel, const float *back, int form, int drop, float *img)
{
    for (size_t y = 0; y < H; y++) for (size_t x = 0; x < W; x++) {
        const size_t i = y * W + x;
        img[i] = cal_fwd(counts[i], gain[gain_per_pixel ? i : x], back ? back[i] : 0.0f, form, drop & 31);
    }
}

/* a coarse grid (gh x gw) read at the positions (yi[y], xi[x]) by linear interpolation, edges held: the sky image of an
   SDSS frame from its ALLSKY grid. Double arithmetic in a fixed order, then one conversion to float32. */
FDLR_API void fdlr_bilinear(const float *grid, size_t gh, size_t gw, const float *yi, size_t H, const float *xi, size_t W, float *out)
{
    for (size_t y = 0; y < H; y++) {
        double fy = floor((double)yi[y]), ty = (double)yi[y] - fy;
        long long y0 = (long long)fy, y1 = y0 + 1;
        if (y0 < 0) y0 = 0; if (y0 > (long long)gh - 1) y0 = (long long)gh - 1; if (y1 < 0) y1 = 0; if (y1 > (long long)gh - 1) y1 = (long long)gh - 1;
        for (size_t x = 0; x < W; x++) {
            double fx = floor((double)xi[x]), tx = (double)xi[x] - fx;
            long long x0 = (long long)fx, x1 = x0 + 1;
            if (x0 < 0) x0 = 0; if (x0 > (long long)gw - 1) x0 = (long long)gw - 1; if (x1 < 0) x1 = 0; if (x1 > (long long)gw - 1) x1 = (long long)gw - 1;
            double a = (1 - tx) * (double)grid[y0 * gw + x0] + tx * (double)grid[y0 * gw + x1], b = (1 - tx) * (double)grid[y1 * gw + x0] + tx * (double)grid[y1 * gw + x1];
            out[y * W + x] = (float)((1 - ty) * a + ty * b);
        }
    }
}

/* ---------------------------------------------------------------- the 2-D median predictor (LOCO-I) and its inverse */
static inline int64_t med3(int64_t a, int64_t b, int64_t c)  /* left, above, above-left */
{
    int64_t mn = a < b ? a : b, mx = a < b ? b : a;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return wsub(wadd(a, b), c);
}

/* residual = value - prediction, wrapping. First row: the value to the left (0 for the first); first column: the value
   above. Every prediction uses values the decoder already has. */
FDLR_API void fdlr_med_fwd(const int64_t *a, size_t rows, size_t cols, int64_t *r)
{
    for (size_t i = rows; i-- > 0;) {
        const int64_t *p = a + i * cols, *up = i ? p - cols : NULL; int64_t *q = r + i * cols;
        for (size_t j = cols; j-- > 0;) {
            int64_t pred = !i ? (j ? p[j - 1] : 0) : !j ? up[0] : med3(p[j - 1], up[j], up[j - 1]);
            q[j] = wsub(p[j], pred);
        }
    }
}

FDLR_API void fdlr_med_inv(const int64_t *r, size_t rows, size_t cols, int64_t *a)
{
    for (size_t i = 0; i < rows; i++) {
        int64_t *p = a + i * cols; const int64_t *up = i ? p - cols : NULL, *q = r + i * cols;
        for (size_t j = 0; j < cols; j++) {
            int64_t pred = !i ? (j ? p[j - 1] : 0) : !j ? up[0] : med3(p[j - 1], up[j], up[j - 1]);
            p[j] = wadd(q[j], pred);
        }
    }
}

/* ---------------------------------------------------------------- fixed-size records */
FDLR_API void fdlr_split(const void *rec, size_t nrec, size_t recsize, size_t offset, size_t width, void *out)
{
    const char *s = (const char *)rec + offset; char *d = out;
#define SPLIT_W(W) for (size_t i = 0; i < nrec; i++, s += recsize, d += W) memcpy(d, s, W)
    switch (width) { case 1: SPLIT_W(1); break; case 2: SPLIT_W(2); break; case 4: SPLIT_W(4); break; case 8: SPLIT_W(8); break; default: SPLIT_W(width); }
#undef SPLIT_W
}

FDLR_API void fdlr_join(const void *col, size_t nrec, size_t recsize, size_t offset, size_t width, void *rec)
{
    const char *s = col; char *d = (char *)rec + offset;   /* fixed widths get a fixed-size copy the compiler inlines */
#define JOIN_W(W) for (size_t i = 0; i < nrec; i++, s += W, d += recsize) memcpy(d, s, W)
    switch (width) { case 1: JOIN_W(1); break; case 2: JOIN_W(2); break; case 4: JOIN_W(4); break; case 8: JOIN_W(8); break; default: JOIN_W(width); }
#undef JOIN_W
}

/*
 * dcx16: lossless coder for 16-bit integer depth (one plane of uint16, 0 = no depth measured).
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 *
 * Why it exists: the float coder (dcx_core.h) works on float32 bit patterns, where one millimetre of integer depth is
 * thousands of steps and most of the low bits are always zero. Here:
 *  1. Pixels are integers. If a frame uses few of the values in its range (stereo cameras do), the list of used
 *     values is sent and pixels become their ranks in it.
 *  2. Pixels without depth are a map of their own. Inside a hole the prediction goes on, so a hole does not spoil its
 *     neighbours. Shrinking a picture by two averages pixels with holes and leaves 1, 2 or 3 quarters of the depth
 *     there: such a pixel is coded as that share, and its neighbours see the full depth.
 *  3. Eight predictors, weighted by their recent errors around the pixel, then the mean error of the context is removed.
 *  4. "Same as the left neighbour?" is asked first; the error is a short row of yes/no decisions whose chances are
 *     mixed from four contexts (logistic mixing, as in lpaq) and coded with a carryless 32-bit arithmetic coder.
 *  5. A frame may start from the state that another frame (the key frame of the clip) left.
 *  6. A frame is cut into up to 4 strips, each coded on its own, so 4 threads can work on one frame.
 * Integers, and IEEE single precision without fused operations (compile with -ffp-contract=off, never with -ffast-math):
 * every machine writes the same bytes. No global state: any number of threads.
 *
 * Packet: strips, + 16 if it starts from a state | bytes of each strip, 4 each | strips.
 * Strip:  flags (1 has holes, 2 ranks, 4 all pixels zero, 8 shares) | check of the place, the size and the pixels, 4 bytes
 *         | unless all zero: smallest value, largest value (2 bytes each) | coded data. Little endian; the coded data is big endian.
 */
#ifndef DCX16_H
#define DCX16_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#include <float.h>
#if defined(FLT_EVAL_METHOD) && FLT_EVAL_METHOD != 0
#error "dcx16 needs float arithmetic in single precision (32-bit x86: -msse2 -mfpmath=sse)"
#endif
#define D16_INL static inline __attribute__((always_inline))
enum { D16_IN = 4, D16_PRED = 8, D16_NODES = 72, D16_A = 24, D16_B = 100, D16_C = 160, D16_D = 17 * 9,
       D16_LIMIT = 60, D16_KEEP = 24, D16_RATE = 6, D16_W0 = (1 << 14) * 3 / 10,                  /* weights: 1 << 14 is one */
       D16_START_RATE = 40960, D16_LAST_RATE = 1064, D16_KEEP_RATE = 2560, D16_HEAD = 5, D16_STRIPS = 4, D16_STRIPS_MAX = 15,
       D16_SIDE_MAX = 65535, D16_AREA_MAX = 1 << 28,             /* keep every size and index far inside 32 bits */
       D16_PIXEL_MAX = 64 };                                     /* no pixel takes more bytes: 40 decisions of 12 bits */
enum { D16_HOLES = 1, D16_RANKS = 2, D16_EMPTY = 4, D16_SHARES = 8, D16_FROM = 16 };
enum { D16_OK = 0, D16_E_MEM = -2, D16_E_DATA = -3, D16_E_STATE = -1 };

typedef struct { uint16_t p, n; } D16Bit;                        /* chance of a 1 (16 bits), how often seen */
typedef struct { int16_t s; uint16_t p, r, spare; } D16Odds;     /* log odds of a 1 (256 = e), its chance, how fast it learns */
typedef struct {                                                 /* what coding a strip teaches; the D16Odds come first */
    D16Odds a[D16_A][D16_NODES], b[D16_B][D16_NODES], c[D16_C][D16_NODES], d[D16_D][D16_NODES], part[16][D16_NODES],
            same[D16_IN][1024], used[3][1024], used0[1];
    D16Bit hole[4096], sign[256], share[2048], which[2][8][8];
    int16_t w[4][D16_NODES][D16_IN], wsame[32][D16_IN], wused[D16_IN]; int32_t bias[1024], bn[1024];
} D16State;
typedef struct {                                                 /* tables */
    int16_t stretch[4096]; uint16_t squash[4096], rate[64]; uint32_t div[1024];
} D16Tables;
typedef struct {                                                 /* arithmetic coder; the hot loop keeps a copy of its own, in registers */
    uint64_t low, range, x; uint8_t *out; size_t n, cap; const uint8_t *i, *e; const D16Tables *t;
} D16Coder;

D16_INL int d16_lg(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
D16_INL int d16_min(int a, int b) { return a < b ? a : b; }
D16_INL int d16_abs(int v) { return v < 0 ? -v : v; }
D16_INL int d16_sign(int v) { return (v > 0) - (v < 0); }
D16_INL int d16_clip(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }
D16_INL int d16_med(int a, int b, int c) { int mx = a > b ? a : b, mn = a < b ? a : b; return c >= mx ? mn : c <= mn ? mx : a + b - c; }

static int d16_squash(int d)                                     /* 4096 / (1 + e^(-d / 256)), by interpolation */
{
    static const int t[33] = {1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,2047,2549,2994,3348,3607,3785,3901,
                              3975,4024,4050,4068,4079,4085,4089,4092,4093,4094};
    int w = d & 127;
    if (d > 2047) return 4095;
    if (d < -2047) return 1;
    d = (d >> 7) + 16;
    return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}

static void d16_tables(D16Tables *c)
{
    int pi = 0;
    for (int x = -2047; x <= 2047; x++) { int v = d16_squash(x); for (; pi <= v; pi++) c->stretch[pi] = (int16_t)x; }
    for (; pi < 4096; pi++) c->stretch[pi] = 2047;
    for (int i = 0; i < 4096; i++) c->squash[i] = (uint16_t)d16_squash(i - 2048);
    for (int i = 0; i < 64; i++) c->rate[i] = (uint16_t)(655360 / (10 * i + 16));
    c->div[0] = 0; for (int i = 1; i < 1024; i++) c->div[i] = (1u << 24) / (uint32_t)i;
}

/* binary arithmetic coder, 64 bits: x is the distance from the low end of the interval */
D16_INL void d16_refill(D16Coder *c, const int enc)
{
    if (c->range >> 32) return;
    if (enc) { for (int i = 0; i < 4; i++) c->out[c->n + i] = (uint8_t)(c->low >> (56 - 8 * i)); c->n += 4; c->low <<= 32; }
    else {                                                       /* e is the end of the packet; 8 zero bytes follow it */
        const uint8_t *i = c->i; c->x = c->x << 32 | (uint32_t)i[0] << 24 | (uint32_t)i[1] << 16 | (uint32_t)i[2] << 8 | i[3]; c->i = i + (i <= c->e ? 4 : 0);
    }
    c->range <<= 32;
}
D16_INL void d16_carry(D16Coder *c, uint64_t add)
{
    c->low += add;
    if (c->low < add) { uint8_t *o = c->out + c->n; do o--; while (!++*o); }                      /* into the bytes already written */
}
D16_INL int d16_split(D16Coder *c, int bit, uint32_t p, const int enc)       /* p: chance of a 1, 16 bits */
{
    uint64_t b = (c->range >> 16) * p, m;
    if (!enc) bit = c->x < b;
    m = (uint64_t)bit - 1;                                       /* all ones for a 0 */
    if (enc) d16_carry(c, b & m); else c->x -= b & m;
    c->range = (b & ~m) | ((c->range - b) & m);
    d16_refill(c, enc); return bit;
}
D16_INL void d16_learn(const D16Coder *c, D16Bit *b, int bit)
{
    int t = (bit ? 65535 : 0) - b->p;
    b->p = (uint16_t)(b->p + ((t * (int64_t)c->t->rate[b->n]) >> 16)); if (b->n < D16_LIMIT) b->n++;
}
/* One decision, its chance mixed from four contexts. The rates fall as 1 / n: r - r * r. Both versions compute the same numbers
 * (D16_PLAIN chooses the second, for tests). */
D16_INL int d16_mixed(D16Coder *c, D16Odds *const *s, int16_t *w, int bit, const int enc)
{
#if defined(__SSE2__) && !defined(D16_PLAIN)
    const __m128i s0 = _mm_loadl_epi64((const __m128i *)s[0]), s1 = _mm_loadl_epi64((const __m128i *)s[1]);
    const __m128i s2 = _mm_loadl_epi64((const __m128i *)s[2]), s3 = _mm_loadl_epi64((const __m128i *)s[3]);
    const __m128i a = _mm_unpacklo_epi16(s0, s1), b = _mm_unpacklo_epi16(s2, s3), sp = _mm_unpacklo_epi32(a, b);
    __m128i st = sp, p = _mm_srli_si128(sp, 8), r = _mm_unpackhi_epi32(a, b), wt = _mm_loadl_epi64((const __m128i *)w), m, e, h;
    int d, q, err;
    h = _mm_madd_epi16(_mm_move_epi64(st), wt); d = (_mm_cvtsi128_si32(h) + _mm_cvtsi128_si32(_mm_shuffle_epi32(h, 1))) >> 14;
    d = d16_clip(d, -2047, 2047); q = c->t->squash[d + 2048];
    bit = d16_split(c, bit, (uint32_t)q << 4, enc); err = ((bit << 12) - q) * D16_RATE;
    e = _mm_set1_epi16((short)err); wt = _mm_adds_epi16(wt, _mm_add_epi16(_mm_mulhi_epi16(st, e), _mm_srli_epi16(_mm_mullo_epi16(st, e), 15)));
    _mm_storel_epi64((__m128i *)w, wt);
    m = _mm_set1_epi16((short)-bit); p = _mm_xor_si128(p, m); p = _mm_xor_si128(_mm_sub_epi16(p, _mm_mulhi_epu16(p, r)), m);
    { const __m128i last = _mm_set1_epi16(D16_LAST_RATE); r = _mm_sub_epi16(r, _mm_mulhi_epu16(r, r)); r = _mm_add_epi16(_mm_subs_epu16(r, last), last); }
    { const int p0 = _mm_extract_epi16(p, 0), p1 = _mm_extract_epi16(p, 1), p2 = _mm_extract_epi16(p, 2), p3 = _mm_extract_epi16(p, 3), r0 = _mm_extract_epi16(r, 0), r1 = _mm_extract_epi16(r, 1), r2 = _mm_extract_epi16(r, 2), r3 = _mm_extract_epi16(r, 3);
#define D16_PUT(k) { const uint64_t v = (uint64_t)(uint16_t)c->t->stretch[p##k >> 4] | (uint64_t)p##k << 16 | (uint64_t)r##k << 32; memcpy(s[k], &v, 8); }
      D16_PUT(0) D16_PUT(1) D16_PUT(2) D16_PUT(3)
#undef D16_PUT
    }
    return bit;
#else
    int d = 0, q, err;
    for (int k = 0; k < D16_IN; k++) d += s[k]->s * w[k];
    d = d16_clip(d >> 14, -2047, 2047); q = c->t->squash[d + 2048];
    bit = d16_split(c, bit, (uint32_t)q << 4, enc); err = ((bit << 12) - q) * D16_RATE;
    for (int k = 0; k < D16_IN; k++) w[k] = (int16_t)d16_clip(w[k] + ((s[k]->s * err + 0x8000) >> 16), -32768, 32767);
    for (int k = 0; k < D16_IN; k++) {
        const uint32_t m = bit ? 65535 : 0, p = s[k]->p ^ m, r = s[k]->r; uint32_t v = r - (r * r >> 16);
        s[k]->p = (uint16_t)((p - (p * r >> 16)) ^ m); s[k]->r = (uint16_t)(v < D16_LAST_RATE ? D16_LAST_RATE : v); s[k]->s = c->t->stretch[s[k]->p >> 4];
    }
    return bit;
#endif
}
/* one decision from one context */
D16_INL int d16_single(D16Coder *c, D16Bit *b, int bit, const int enc)
{
    uint32_t p = b->p < 32 ? 32 : b->p > 65503 ? 65503 : b->p;
    bit = d16_split(c, bit, p, enc);
    d16_learn(c, b, bit); return bit;
}
/* k bits as they are */
D16_INL int d16_raw(D16Coder *c, int v, int k, const int enc)
{
    int r = 0;
    while (k--) {
        uint64_t m; int bit; c->range >>= 1;
        bit = enc ? v >> k & 1 : c->x >= c->range; m = 0 - (uint64_t)bit; r = r << 1 | bit;
        if (enc) d16_carry(c, c->range & m); else c->x -= c->range & m;
    }
    d16_refill(c, enc); return r;
}

typedef struct { D16Odds *a, *b, *c, *d; D16State *m; int q, sq; } D16Ctx;     /* q: which weights; sq: context of the sign */
D16_INL int d16_node(D16Coder *c, const D16Ctx *x, int n, int bit, const int enc)
{
    D16Odds *s[D16_IN] = {x->a + n, x->b + n, x->c + n, x->d + n};
    return d16_mixed(c, s, x->m->w[x->q][n], bit, enc);
}
/* A signed number. Nodes: 0 zero?, 1 sign, 2-18 length (asked from `start` up or down), 19-34 the first bit after the
 * leading one, 35-66 the second; the rest are stored as they are */
D16_INL int d16_value(D16Coder *c, const D16Ctx *x, int v, int start, int not0, const int enc)
{
    int neg, a = d16_abs(v), e = start, len = enc ? d16_lg((uint32_t)a) - 1 : 0, r = 1;
    if (!not0 && d16_node(c, x, 0, v == 0, enc)) return 0;
    neg = d16_single(c, x->m->sign + x->sq, v < 0, enc);
    if (d16_node(c, x, 2 + e, len > e, enc)) { e++; while (e < 16 && d16_node(c, x, 2 + e, len > e, enc)) e++; }
    else while (e > 0 && !d16_node(c, x, 1 + e, len > e - 1, enc)) e--;
    if (e) {
        r = 2 | d16_node(c, x, 18 + e, a >> (e - 1) & 1, enc);
        if (e > 1) r = r << 1 | d16_node(c, x, 34 + (e - 1) * 2 % 32 + (r & 1), a >> (e - 2) & 1, enc);
        if (e > 2) r = r << (e - 2) | d16_raw(c, a & ((1 << (e - 2)) - 1), e - 2, enc);
    }
    return neg ? -r : r;
}

/* how many quarters of the expected depth p explain v best; 4: v is not a share */
D16_INL int d16_quarters(int v, int p)
{
    int k;
    if (v * 8 >= p * 7 || v * 8 < p) return 4;
    k = d16_clip((v * 8 + p) / (2 * p), 1, 3);
    return d16_abs(v * 4 - p * k) * 16 <= p * k ? k : 4;
}

/* The mean of the predictions less w, each weighted by 1 / (1 + its recent error)^2, in eighths. IEEE single precision in a fixed order and
 * without fused operations (-ffp-contract=off): the same on every machine */
D16_INL int d16_blend(const int32_t *A, const int32_t *G, const int32_t *Q, const int32_t *p, int w)
{
#if defined(__SSE2__) && !defined(D16_PLAIN)
#define D16_L(q) _mm_loadu_si128((const __m128i *)(q))
    const __m128 one = _mm_set1_ps(1); const __m128i ww = _mm_set1_epi32(w);
    __m128 u = _mm_div_ps(one, _mm_cvtepi32_ps(_mm_add_epi32(_mm_add_epi32(D16_L(A), D16_L(G)), D16_L(Q))));
    __m128 v = _mm_div_ps(one, _mm_cvtepi32_ps(_mm_add_epi32(_mm_add_epi32(D16_L(A + 4), D16_L(G + 4)), D16_L(Q + 4))));
    __m128 n, d; u = _mm_mul_ps(u, u); v = _mm_mul_ps(v, v);
    n = _mm_add_ps(_mm_mul_ps(u, _mm_cvtepi32_ps(_mm_sub_epi32(D16_L(p), ww))), _mm_mul_ps(v, _mm_cvtepi32_ps(_mm_sub_epi32(D16_L(p + 4), ww)))); d = _mm_add_ps(u, v);
    { __m128 lo = _mm_unpacklo_ps(n, d), hi = _mm_unpackhi_ps(n, d); lo = _mm_add_ps(lo, hi); lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));     /* (0 + 2) + (1 + 3) */
      return _mm_cvttss_si32(_mm_mul_ss(_mm_div_ss(lo, _mm_shuffle_ps(lo, lo, 1)), _mm_set_ss(8))); }
#else
    float n[4], d[4], num, den;
    for (int k = 0; k < 4; k++) {
        float u = 1.0f / (float)(A[k] + G[k] + Q[k]), v = 1.0f / (float)(A[k + 4] + G[k + 4] + Q[k + 4]), a, b; u = u * u; v = v * v;
        a = u * (float)(p[k] - w); b = v * (float)(p[k + 4] - w); n[k] = a + b; d[k] = u + v;
    }
    num = (n[0] + n[2]) + (n[1] + n[3]); den = (d[0] + d[2]) + (d[1] + d[3]); num = num / den; return (int)(num * 8.0f);
#endif
}
D16_INL int d16_lgf(int v) { union { float f; int32_t i; } u; u.f = (float)v; v = (u.i >> 23) - 126; return v < 0 ? 0 : v; }     /* d16_lg for 0 <= v < 2^24, in a form that compilers vectorise */

/* v: ranks, 1..top, 0 = hole; value_of: rank -> depth; rank_of: depth -> rank of the largest used value not above it */
D16_INL int d16_plane(D16Coder *coder, D16State *m, uint16_t *v, int W, int H, int top, int holes, int shares,
                      const uint16_t *value_of, const uint16_t *rank_of, const int enc)
{
    static const uint8_t START[D16_A] = {0,0,0,0,0,0,0,0,0,1,1,1,2,2,3,3,4,4,5,5,6,6,7,7};
    enum { NP = D16_PRED };
    const size_t S = (size_t)W + 8, ints = S * (3 + 2 + 3 * NP + 5);
    int32_t *F = calloc(ints * 4 + S * 5, 1), *E = F ? F + S * 3 : 0, *P = F ? E + S * 2 : 0, *Q = F ? P + S * 2 * NP + 4 * NP : 0;   /* filled depth, errors, errors of the predictors, their sums over three pixels above */
    int32_t *U = F ? P + S * 3 * NP + 4 : 0, *up_act = U, *up_sign = U + S, *up_ln = U + S * 2, *up_gn = U + S * 3, *up_eq = U + S * 4;    /* what the row above says about each pixel */
    uint8_t *Z = F ? (uint8_t *)(F + ints) : 0, *T = F ? Z + S * 3 : 0;                                                       /* holes, shares */
    D16Coder co = *coder;
    if (!F) return D16_E_MEM;
    for (int y = 0; y < H; y++) {
        int32_t *f = F + (y % 3) * S + 4, *g = F + ((y + 2) % 3) * S + 4, *gg = F + ((y + 1) % 3) * S + 4;
        int32_t *e = E + (y & 1) * S + 4, *eu = E + (~y & 1) * S + 4;
        int32_t *pe = P + ((y & 1) * S + 4) * NP, *pu = P + ((~y & 1) * S + 4) * NP;
        uint8_t *t = T + (y & 1) * S + 4, *tu = T + (~y & 1) * S + 4;
        uint8_t *z = Z + (y % 3) * S + 4, *zu = Z + ((y + 2) % 3) * S + 4, *zz = Z + ((y + 1) % 3) * S + 4;
        uint16_t *row = v + (size_t)y * W; uint32_t hist = 0;
        if (enc && co.cap - co.n < (size_t)W * D16_PIXEL_MAX + 64) {
            size_t cap = co.cap + co.cap / 2 + (size_t)W * D16_PIXEL_MAX + 64; uint8_t *q = realloc(co.out, cap);
            if (!q) { free(F); return D16_E_MEM; }
            co.out = q; co.cap = cap;
        }
        f[-1] = f[-2] = g[0]; e[-1] = e[-2] = eu[0]; z[-1] = z[-2] = z[-3] = zu[0]; t[-1] = tu[0];
        memcpy(pe - NP, pu, NP * 4); memcpy(pe - 2 * NP, pu, NP * 4);
        for (int i = 0; i < W * NP; i++) Q[i] = pu[i - NP] + pu[i] + pu[i + NP] + 1;
        for (int x = 0; x < W; x++) up_act[x] = 2 * d16_abs(eu[x]) + d16_abs(eu[x + 1]) + d16_abs(eu[x - 1]);
        for (int x = 0; x < W; x++) up_ln[x] = d16_min(d16_lgf(d16_abs(eu[x])), 9);
        for (int x = 0; x < W; x++) up_sign[x] = 40 + 3 * d16_sign(eu[x]) + 9 * d16_sign(g[x] - g[x - 1]) + 27 * d16_sign(g[x + 1] - g[x]);
        for (int x = 0; x < W; x++) up_gn[x] = d16_min((d16_lgf(d16_abs(g[x] - g[x - 1])) + d16_lgf(d16_abs(g[x + 1] - g[x])) + 1) >> 1, 6);
        for (int x = 0; x < W; x++) up_eq[x] = (g[x] == g[x - 1]) << 1 | (g[x + 1] == g[x]) << 2 | (gg[x] == gg[x - 1]) << 3 | (g[x - 1] == g[x - 2]) << 4 | (g[x + 2] == g[x + 1]) << 5;
        for (int x = 0; x < W; x++) {
            const int w = f[x - 1], n = g[x], nw = g[x - 1], ne = g[x + 1], ww = f[x - 2], nne = gg[x + 1], ew = e[x - 1];
            int32_t *O = pe + x * NP; const int32_t *A = O - NP, *B = pu + x * NP;
            const int32_t p[NP] = {d16_med(w, n, nw), w, n, w + ne - n, n + ne - nne, (w + n + 1) >> 1, 2 * w - ww, ne};
            uint32_t act; int hole = 0, p8, p0, pr, qa, bc, val, err, same;

            if (holes) {
                int c = z[x - 1] | zu[x] << 1 | zu[x + 1] << 2 | zu[x - 1] << 3 | z[x - 2] << 4 | zu[x + 2] << 5 | zz[x] << 6
                      | zz[x + 1] << 7 | zz[x - 1] << 8 | zu[x - 2] << 9 | zu[x + 3] << 10 | z[x - 3] << 11;
                hole = d16_single(&co, m->hole + c, enc ? row[x] == 0 : 0, enc);
            }
            z[x] = (uint8_t)hole; t[x] = 0;

            p0 = p8 = w * 8 + d16_blend(A, O - 2 * NP, Q + x * NP, p, w);
            /* the context: how large the errors around are */
            act = (uint32_t)(2 * d16_abs(ew) + d16_abs(e[x - 2]) + up_act[x]);
            { int l = d16_lg(act | 2); qa = act < 4 ? (int)act : 2 * l - 2 + (int)(act >> (l - 2) & 1); qa = qa > D16_A - 1 ? D16_A - 1 : qa; }
            bc = d16_sign(ew) + up_sign[x] + 81 * d16_min(qa >> 1, 11);
            p8 += (int)((m->bias[bc] * (int64_t)co.t->div[m->bn[bc]]) >> 24);
            pr = d16_clip((p8 + 4) >> 3, 1, top);

            if (hole) {
                f[x] = pr; e[x] = (ew + eu[x]) / 2; for (int k = 0; k < NP; k++) O[k] = (A[k] + B[k]) >> 1;
                if (!enc) row[x] = 0;
                continue;
            }
            {
                const int gn = up_gn[x], eq = up_eq[x], gw = d16_min(d16_lg((uint32_t)d16_abs(w - nw)), 6), lw = d16_min(d16_lg((uint32_t)d16_abs(ew)), 9);
                const int dw = d16_clip(w - pr, -8, 8), dn = d16_clip(n - pr, -4, 4), nh = d16_min(zu[x] + zu[x + 1] + z[x - 1], 2), q0 = (w == ww) | (eq & 30);
                D16Odds *s[D16_IN] = {m->same[0] + (q0 | gw << 5), m->same[1] + (q0 | d16_abs(dw) << 5),
                                      m->same[2] + (d16_min(qa, 15) | d16_min(gw, 3) << 4 | gn << 6),
                                      m->same[3] + ((hist & 15) | (eq >> 1 & 1) << 4 | (eq >> 2 & 1) << 5 | (eq >> 5) << 6 | (dn > 0) << 7 | (dn < 0) << 8 | (dw != 0) << 9)};
                same = d16_mixed(&co, s, m->wsame[q0], enc ? row[x] == w : 0, enc); hist = hist << 1 | (uint32_t)same;
                if (!same && shares) {
                int nearby = z[x - 1] | zu[x] << 1 | zu[x + 1] << 2 | zu[x - 1] << 3 | (t[x - 1] > 0) << 4 | (tu[x] > 0) << 5 | (tu[x + 1] > 0) << 6 | (tu[x - 1] > 0) << 7;
                int full = value_of[pr], k = enc ? d16_quarters(value_of[row[x]], full) : 4;
                if (d16_single(&co, m->share + (nearby | d16_min(qa >> 2, 5) << 8), k < 4, enc)) {
                    int two = t[x - 1] * 2, up = tu[x], qe = d16_min(qa, 7), base, d; D16Ctx X;      /* a half, or one or three */
                    if (d16_single(&co, m->which[0][two] + up, k == 2, enc)) k = 2; else k = d16_single(&co, m->which[1][two] + up, k == 3, enc) ? 3 : 1;
                    base = rank_of[(full * k + 2) >> 2];
                    X.a = m->part[qe]; X.b = m->part[8 + k]; X.c = m->part[12]; X.d = m->part[13 + (t[x - 1] > 0)]; X.m = m; X.q = 0; X.sq = 0;
                    d = d16_value(&co, &X, enc ? row[x] - base : 0, 0, 0, enc); if (!enc) row[x] = (uint16_t)(base + d);
                    val = (value_of[row[x]] * 4 + k / 2) / k; val = d16_clip(rank_of[val > 65535 ? 65535 : val], 1, top);
                    t[x] = (uint8_t)k; f[x] = val; e[x] = (val - pr) / 2; for (int j = 0; j < NP; j++) O[j] = (A[j] + B[j]) >> 1;
                    continue;
                }
                }
                if (same) { val = w; err = w - pr; }
                else {
                    D16Ctx X = {m->a[qa], m->b[lw * 10 + up_ln[x]], m->c[(gw * 7 + gn) * 3 + nh], m->d[(dw + 8) * 9 + dn + 4], m, qa > 14 ? 3 : qa > 8 ? 2 : qa > 3, (dw + 8) * 9 + dn + 4};
                    err = d16_value(&co, &X, enc ? row[x] - pr : 0, START[qa], w == pr, enc); val = pr + err;
                }
            }
            if (!enc) row[x] = (uint16_t)val;
            f[x] = val; e[x] = err; for (int k = 0; k < NP; k++) O[k] = d16_abs(val - p[k]);
            m->bias[bc] += val * 8 - p0; if (++m->bn[bc] > 255) { m->bn[bc] >>= 1; m->bias[bc] /= 2; }
        }
        for (int i = W; i < W + 4; i++) { t[i] = 0; f[i] = f[W - 1]; e[i] = e[W - 1]; z[i] = z[W - 1]; memcpy(pe + i * NP, pe + (W - 1) * NP, NP * 4); }
    }
    free(F); *coder = co; return D16_OK;
}

static D16State *d16_state(const D16State *from)
{
    D16State *m = malloc(sizeof *m); D16Odds *o = (D16Odds *)m; D16Bit *b;
    if (!m) return 0;
    if (from) { memcpy(m, from, sizeof *m); return m; }
    memset(m, 0, sizeof *m); b = m->hole;
    for (size_t i = 0; i < offsetof(D16State, hole) / sizeof *o; i++) { o[i].p = 32768; o[i].r = D16_START_RATE; }
    for (size_t i = 0; i < (offsetof(D16State, w) - offsetof(D16State, hole)) / sizeof *b; i++) b[i].p = 32768;
    for (size_t i = 0; i < (offsetof(D16State, bias) - offsetof(D16State, w)) / 2; i++) (&m->w[0][0][0])[i] = D16_W0;
    return m;
}
/* before a state is handed on: let the next frame adapt quickly */
static void d16_state_settle(D16State *m)
{
    D16Odds *o = (D16Odds *)m; D16Bit *b = m->hole;
    for (size_t i = 0; i < offsetof(D16State, hole) / sizeof *o; i++) if (o[i].r < D16_KEEP_RATE) o[i].r = D16_KEEP_RATE;
    for (size_t i = 0; i < (offsetof(D16State, w) - offsetof(D16State, hole)) / sizeof *b; i++) if (b[i].n > D16_KEEP) b[i].n = D16_KEEP;
}
/* which values occur: every flag from the flags before it */
D16_INL void d16_used(D16Coder *co, D16State *m, uint8_t *used, int lo, int hi, const int enc)
{
    int c = 0;
    for (int v = lo; v <= hi; v++) {
        D16Odds *s[D16_IN] = {m->used[0] + (c & 3), m->used[1] + c, m->used[2] + (c & 63), m->used0};
        used[v] = (uint8_t)d16_mixed(co, s, m->wused, used[v], enc); c = (c << 1 | used[v]) & 1023;
    }
}
static void d16_rank_of(const uint16_t *value_of, int top, uint16_t *rank_of)
{
    int k = 1; for (int v = 0; v < 65536; v++) { while (k < top && value_of[k + 1] <= v) k++; rank_of[v] = (uint16_t)k; }
}
/* of the place, the size and the pixels, so a packet read with another width is refused */
static uint32_t d16_check(const uint16_t *px, int W, int H, ptrdiff_t stride, int place)
{
    uint32_t h = (2166136261u ^ (uint32_t)W) * 16777619u; h = (h ^ (uint32_t)H) * 16777619u; h = (h ^ (uint32_t)place) * 16777619u;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) h = (h ^ px[y * stride + x]) * 16777619u;
    h ^= h >> 15; h *= 0x85ebca6bu; return h ^ h >> 13;
}
typedef struct { D16Coder co; uint8_t used[65536]; uint16_t value_of[65537], rank_of[65536]; } D16Work;

/* One strip. from: the state to start from, or NULL. *left: if left is not NULL, the state after it (free() it) */
static int d16_strip_encode(const uint16_t *px, int W, int H, ptrdiff_t stride, int place, const D16Tables *tab, const D16State *from, D16State **left, uint8_t **out, size_t *size)
{
    const size_t N = (size_t)W * H; D16Work *k = calloc(1, sizeof *k); D16State *m = d16_state(from); uint16_t *v = malloc(N * 2);
    D16Coder *c = k ? &k->co : 0; int holes, lo = 0, hi = 0, count = 0, shares = 0, ranks, top = 0, r = D16_E_MEM; uint32_t check;
    if (!k || !m || !v) goto end;
    c->cap = 110000 + N / 2; if (!(c->out = malloc(c->cap))) goto end;                              /* the table of used values fits */
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) k->used[px[y * stride + x]] = 1;
    holes = k->used[0]; for (int i = 1; i < 65536; i++) if (k->used[i]) { if (!count) lo = i; hi = i; count++; }
    if (holes && count) {                                                                          /* do pixels beside holes hold shares? */
        int64_t nearby = 0, hit = 0;
        for (int y = 0; y < H; y++) for (int x = 2; x + 1 < W; x++) {
            const uint16_t *q = px + y * stride + x; if (*q && q[-1] && q[-2] && !q[1]) { nearby++; hit += d16_quarters(q[0], q[-1]) < 4; }
        }
        shares = hit * 4 > nearby && hit > 8;
    }
    ranks = count < (hi - lo + 1) * 3 / 4; check = d16_check(px, W, H, stride, place);
    c->out[0] = (uint8_t)(count ? holes | ranks << 1 | shares << 3 : D16_EMPTY);
    for (int i = 0; i < 4; i++) c->out[1 + i] = (uint8_t)(check >> 8 * i);
    c->n = D16_HEAD; r = D16_OK;
    if (count) {
        c->out[c->n++] = lo & 255; c->out[c->n++] = (uint8_t)(lo >> 8); c->out[c->n++] = hi & 255; c->out[c->n++] = (uint8_t)(hi >> 8);
        c->t = tab; c->range = ~0ull;
        if (ranks) d16_used(c, m, k->used, lo, hi, 1);
        for (int i = lo; i <= hi; i++) if (!ranks || k->used[i]) { k->value_of[++top] = (uint16_t)i; k->rank_of[i] = (uint16_t)top; }
        k->rank_of[0] = 0; for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) v[(size_t)y * W + x] = k->rank_of[px[y * stride + x]];
        d16_rank_of(k->value_of, top, k->rank_of);
        r = d16_plane(c, m, v, W, H, top, holes, shares, k->value_of, k->rank_of, 1);
        if (!r) { d16_carry(c, 0xffffffffu); for (int i = 0; i < 4; i++) c->out[c->n++] = (uint8_t)(c->low >> (56 - 8 * i)); }     /* the rest reads as zeros */
    }
    if (!r) {
        uint8_t *q = realloc(c->out, c->n); *out = q ? q : c->out; *size = c->n; c->out = 0;
        if (left) { d16_state_settle(m); *left = m; m = 0; }
    }
end:
    if (k) free(k->co.out);
    free(k); free(m); free(v); return r;
}

static int d16_strip_decode(const uint8_t *in, size_t n, int W, int H, uint16_t *px, ptrdiff_t stride, int place, const D16Tables *tab, const D16State *from, D16State **left)
{
    const size_t N = (size_t)W * H; D16Work *k = 0; D16State *m = 0; uint16_t *v = 0; uint8_t *pad = 0; D16Coder *c;
    int f, lo, hi, ranks, top = 0, r = D16_E_MEM; uint32_t check;
    if (n < D16_HEAD) return D16_E_DATA;
    f = in[0]; if (f > 15 || ((f & D16_EMPTY) && (f != D16_EMPTY || n != D16_HEAD))) return D16_E_DATA;
    check = in[1] | in[2] << 8 | in[3] << 16 | (uint32_t)in[4] << 24;
    if (!(m = d16_state(from))) return D16_E_MEM;
    if (f & D16_EMPTY) { for (int y = 0; y < H; y++) memset(px + y * stride, 0, (size_t)W * 2); r = D16_OK; goto end; }
    r = D16_E_DATA; if (n < D16_HEAD + 8 || n % 4 != (D16_HEAD + 8) % 4) goto end;                /* the coder writes 4 bytes at a time */
    lo = in[5] | in[6] << 8; hi = in[7] | in[8] << 8; ranks = f & D16_RANKS; if (!lo || hi < lo) goto end;
    r = D16_E_MEM; k = calloc(1, sizeof *k); v = malloc(N * 2); pad = calloc(n + 8, 1); if (!k || !v || !pad) goto end;
    memcpy(pad, in, n);
    c = &k->co; c->t = tab; c->range = ~0ull; c->i = pad + D16_HEAD + 4; c->e = pad + n;
    for (int i = 0; i < 8; i++) c->x = c->x << 8 | *c->i++;
    if (ranks) d16_used(c, m, k->used, lo, hi, 0);
    for (int i = lo; i <= hi; i++) if (!ranks || k->used[i]) k->value_of[++top] = (uint16_t)i;
    r = D16_E_DATA; if (!top) goto end;
    d16_rank_of(k->value_of, top, k->rank_of);
    r = d16_plane(c, m, v, W, H, top, f & D16_HOLES, f & D16_SHARES, k->value_of, k->rank_of, 0);
    if (!r && c->i != c->e + 4) r = D16_E_DATA;                       /* the decoder reads exactly what was written */
    if (!r) for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) px[y * stride + x] = k->value_of[v[(size_t)y * W + x]];
end:
    if (!r && d16_check(px, W, H, stride, place) != check) r = D16_E_DATA;
    if (!r && left) { d16_state_settle(m); *left = m; m = 0; }
    free(k); free(m); free(v); free(pad); return r;
}

/* ---- a frame: strips, and a state for each ---- */
typedef struct { int n; D16State *s[D16_STRIPS_MAX]; } D16States;
typedef void (*D16Run)(void *ctx, void (*fn)(void *, int), void *arg, int jobs);                  /* runs fn(arg, 0 .. jobs - 1), in any order */
typedef struct {
    const uint16_t *px; uint16_t *to; const uint8_t *in[D16_STRIPS_MAX]; uint8_t *out[D16_STRIPS_MAX]; size_t size[D16_STRIPS_MAX];
    int W, H, n, r[D16_STRIPS_MAX]; ptrdiff_t stride; const D16States *from; D16States *left; D16Tables t;
} D16Job;

static void d16_states_free(D16States *s) { if (s) { for (int i = 0; i < s->n; i++) free(s->s[i]); free(s); } }
static int d16_strips(int W, int H)
{
    const int64_t by_area = (int64_t)W * H / 16384, by_rows = H / 16, n = by_area < by_rows ? by_area : by_rows;
    return n < 1 ? 1 : n > D16_STRIPS ? D16_STRIPS : (int)n;
}
static void d16_job(void *arg, int i)
{
    D16Job *j = arg; const int y = (int)((int64_t)j->H * i / j->n), h = (int)((int64_t)j->H * (i + 1) / j->n) - y; const ptrdiff_t at = y * j->stride;
    const D16State *from = j->from ? j->from->s[i] : 0; D16State **left = j->left ? &j->left->s[i] : 0;
    j->r[i] = j->to ? d16_strip_decode(j->in[i], j->size[i], j->W, h, j->to + at, j->stride, y, &j->t, from, left)
                    : d16_strip_encode(j->px + at, j->W, h, j->stride, y, &j->t, from, left, &j->out[i], &j->size[i]);
}
static int d16_jobs(D16Job *j, D16States **left, D16Run run, void *ctx)
{
    int r = D16_OK;
    d16_tables(&j->t);
    if (left) { if (!(j->left = calloc(1, sizeof *j->left))) return D16_E_MEM; j->left->n = j->n; }
    if (run) run(ctx, d16_job, j, j->n); else for (int i = 0; i < j->n; i++) d16_job(j, i);
    for (int i = 0; i < j->n; i++) if (j->r[i]) r = r == D16_E_MEM ? r : j->r[i];
    if (left) { if (r) d16_states_free(j->left); else *left = j->left; }
    return r;
}
/* run: how to run the strips in parallel, or NULL. A state fits frames that have as many strips as the one it is from */
static int d16_encode(const uint16_t *px, int W, int H, ptrdiff_t stride, const D16States *from, D16States **left, uint8_t **out, size_t *size, D16Run run, void *ctx)
{
    D16Job j; int r; size_t n; uint8_t *q;
    memset(&j, 0, sizeof j); j.px = px; j.W = W; j.H = H; j.stride = stride; j.from = from; j.n = d16_strips(W, H);
    if (from && from->n != j.n) return D16_E_STATE;
    if (!(r = d16_jobs(&j, left, run, ctx))) {
        n = 1 + 4 * (size_t)j.n; for (int i = 0; i < j.n; i++) n += j.size[i];
        if (!(q = malloc(n))) { r = D16_E_MEM; if (left) { d16_states_free(*left); *left = 0; } }
        else {
            *out = q; *size = n; *q++ = (uint8_t)(j.n | (from ? D16_FROM : 0));
            for (int i = 0; i < j.n; i++) for (int k = 0; k < 4; k++) *q++ = (uint8_t)(j.size[i] >> 8 * k);
            for (int i = 0; i < j.n; i++) { memcpy(q, j.out[i], j.size[i]); q += j.size[i]; }
        }
    }
    for (int i = 0; i < j.n; i++) free(j.out[i]);
    return r;
}
static int d16_decode(const uint8_t *in, size_t n, int W, int H, uint16_t *px, ptrdiff_t stride, const D16States *from, D16States **left, D16Run run, void *ctx)
{
    D16Job j; size_t at;
    memset(&j, 0, sizeof j); j.to = px; j.W = W; j.H = H; j.stride = stride; j.from = from; j.n = n ? in[0] & 15 : 0; at = 1 + 4 * (size_t)j.n;
    if (!j.n || in[0] > 31 || j.n > H || n < at || !(in[0] & D16_FROM) != !from || (from && from->n != j.n)) return D16_E_DATA;
    for (int i = 0; i < j.n; i++) {
        const uint8_t *q = in + 1 + 4 * i; j.size[i] = q[0] | q[1] << 8 | q[2] << 16 | (size_t)q[3] << 24;
        if (j.size[i] > n - at) return D16_E_DATA;
        j.in[i] = in + at; at += j.size[i];
    }
    return at != n ? D16_E_DATA : d16_jobs(&j, left, run, ctx);
}
#endif /* DCX16_H */

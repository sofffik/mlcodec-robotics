/* d16: lossless coder for 16-bit depth frames, every frame alone. Research code. Copyright (c) 2026 Sofia Budman.
 *
 * 1. If the frame uses few of the values in its range (stereo cameras do), a list of them is sent and pixels become their ranks.
 * 2. Pixels without depth (0) are a map of their own; inside a hole the prediction goes on, so its edge does not spoil the neighbours.
 *    Shrinking a picture by two averages pixels with holes: such a pixel holds 1, 2 or 3 quarters of the depth. It is coded as
 *    that share and the full depth is what its neighbours see.
 * 3. Several predictors, each weighted by its recent errors around the pixel; then the mean error of the pixel's context is taken off.
 * 4. "Same as the left neighbour?" is asked first. The error is a short row of yes/no decisions; the chance of each is mixed from three contexts (logistic mixing, as in lpaq).
 * Integers only, so every machine gives the same bytes. Arithmetic coder: carryless, 32 bits, 16-bit chances. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define INL static inline __attribute__((always_inline))
#define NIN 4
#ifndef LR
#define LR 6
#endif
#ifndef W0
#define W0 (65536 * 3 / 10)
#endif
#ifndef LIM
#define LIM 60
#endif
#ifndef POW
#define POW 2
#endif
enum { NODES = 72, NA = 24, NB = 100, NC = 160, ND = 17 * 9, HOLEC = 4096, EQC = 1024 };

typedef struct { uint16_t p, n; } Bit;
typedef struct { uint32_t x1, x2, x; uint8_t *o; const uint8_t *i, *e; } Co;
static int16_t STR[4096]; static uint16_t SQ[4096]; static uint16_t RATE[64]; static uint32_t RCP[1024], RDIV[1024]; static uint16_t RC2[1024]; static int ready;

static int squash_(int d) {                                     /* 4096 / (1 + e^(-d / 256)), by interpolation */
    static const int t[33] = {1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,2047,2549,2994,3348,3607,3785,3901,3975,4024,4050,4068,4079,4085,4089,4092,4093,4094};
    if (d > 2047) return 4095; if (d < -2047) return 1;
    int w = d & 127; d = (d >> 7) + 16; return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}
static void setup(void) {
    if (ready) return;
    int pi = 0; for (int x = -2047; x <= 2047; x++) { int v = squash_(x); for (int j = pi; j <= v; j++) STR[j] = (int16_t)x; pi = v + 1; } for (; pi < 4096; pi++) STR[pi] = 2047;
    for (int i = 0; i < 4096; i++) SQ[i] = (uint16_t)squash_(i - 2048);
    for (int i = 0; i < 64; i++) RATE[i] = (uint16_t)(65536 / (i + 1.6));
    for (int i = 0; i < 1024; i++) RCP[i] = (uint32_t)(4294967295.0 / (POW == 2 ? (i + 1.0) * (i + 1.0) * 64 : (i + 1.0) * (i + 1.0) * (i + 1.0) * (i + 1.0)));
    for (int i = 0; i < 1024; i++) { double q = 65535.0 / ((i + 1.0) * (i + 1.0)); RC2[i] = (uint16_t)(q < 1 ? 1 : q); RDIV[i] = i ? (1u << 24) / (uint32_t)i : 0; }
    ready = 1;
}

#ifdef METER                                                    /* where the bits go: 0 table, 1 holes, 2 shares, 3 same as left, 4 value */
#include <math.h>
API double cost[8]; static int cls;
#define CLS(n) (cls = (n))
#else
#define CLS(n) ((void)0)
#endif
/* one decision; s[k]: its state in context k; w: the mixer's weights */
INL int code(Co *c, Bit *const *s, int32_t *w, int limit, int bit, const int enc) {
    int st[NIN]; int64_t dot = 0;
    for (int k = 0; k < NIN; k++) { st[k] = STR[s[k]->p >> 4]; dot += (int64_t)st[k] * w[k]; }
    int d = (int)(dot >> 16); d = d > 2047 ? 2047 : d < -2047 ? -2047 : d; int p = SQ[d + 2048];                     /* chance of 1, 12 bits */
#ifdef METER
    if (enc) cost[cls] -= log2((bit ? p : 4096 - p) / 4096.0);
#endif
    uint32_t r = c->x2 - c->x1, mid = c->x1 + (uint32_t)(((uint64_t)r * p) >> 12);
    if (!enc) bit = c->x <= mid;
    if (bit) c->x2 = mid; else c->x1 = mid + 1;
    while (((c->x1 ^ c->x2) >> 24) == 0) {
        if (enc) *c->o++ = (uint8_t)(c->x2 >> 24); else c->x = c->x << 8 | (c->i < c->e ? *c->i++ : 0);
        c->x1 <<= 8; c->x2 = c->x2 << 8 | 255;
    }
    int err = ((bit << 12) - p) * LR;
    for (int k = 0; k < NIN; k++) {
        w[k] += (st[k] * err + 0x2000) >> 14;
        Bit *b = s[k]; int t = (bit ? 65535 : 0) - b->p; b->p = (uint16_t)(b->p + ((t * (int64_t)RATE[b->n]) >> 16)); if (b->n < limit) b->n++;
    }
    return bit;
}

INL int renorm(Co *c, int bit, uint32_t mid, const int enc) {
    if (!enc) bit = c->x <= mid;
    if (bit) c->x2 = mid; else c->x1 = mid + 1;
    while (((c->x1 ^ c->x2) >> 24) == 0) {
        if (enc) *c->o++ = (uint8_t)(c->x2 >> 24); else c->x = c->x << 8 | (c->i < c->e ? *c->i++ : 0);
        c->x1 <<= 8; c->x2 = c->x2 << 8 | 255;
    }
    return bit;
}
INL int code1(Co *c, Bit *b, int bit, const int enc) {
    uint32_t p = b->p; p = p < 32 ? 32 : p > 65503 ? 65503 : p;
    bit = renorm(c, bit, c->x1 + (uint32_t)(((uint64_t)(c->x2 - c->x1) * p) >> 16), enc);
    int t = (bit ? 65535 : 0) - b->p; b->p = (uint16_t)(b->p + ((t * (int64_t)RATE[b->n]) >> 16)); if (b->n < LIM) b->n++;
    return bit;
}
INL int raw(Co *c, int bit, const int enc) { return renorm(c, bit, c->x1 + ((c->x2 - c->x1) >> 1), enc); }

typedef struct {
    Bit a[NA][NODES], b[NB][NODES], c[NC][NODES], d[ND][NODES], pa[16][NODES], h[3][HOLEC], h0[1], q[NIN][EQC], k[NIN][4096], kk[2][8][8];
    int32_t w[NODES][4][NIN], wh[64][NIN], wq[32][NIN], wk[8][NIN]; int32_t bias[1024], bn[1024];
} Model;

INL int lg(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
INL int mini(int a, int b) { return a < b ? a : b; }
INL int iabs(int v) { return v < 0 ? -v : v; }
INL int med(int a, int b, int c) { int mx = a > b ? a : b, mn = a < b ? a : b; return c >= mx ? mn : c <= mn ? mx : a + b - c; }

typedef struct { Bit *a, *b, *c, *d; Model *m; int q; } Ctx;
/* share of the depth, in quarters, that explains v best when p is expected; 4: all of it */
INL int share(int v, int p) { if (v * 8 >= p * 7 || v * 8 < p) return 4; int k = (v * 8 + p) / (2 * p); k = k < 1 ? 1 : k > 3 ? 3 : k; return iabs(v * 4 - p * k) * 16 <= p * k ? k : 4; }
INL int node(Co *co, Ctx *x, int n, int bit, const int enc) { Bit *s[NIN] = {x->a + n, x->b + n, x->c + n, x->d + n}; return code(co, s, x->m->w[n][x->q], LIM, bit, enc); }

/* nodes: 0 zero, 1 sign, 2-18 length in unary, 19-34 first bit after the leading one by length, 35-66 second, 67.. rest by place */
INL int value(Co *co, Ctx *x, int v, int start, const int enc) { (void)start;
    if (node(co, x, 0, v == 0, enc)) return 0;
    int neg = node(co, x, 1, v < 0, enc), a = iabs(v), e = 0, L = enc ? lg((uint32_t)a) - 1 : 0;
    e = start; if (node(co, x, 2 + e, L > e, enc)) { e++; while (e < 16 && node(co, x, 2 + e, L > e, enc)) e++; } else while (e > 0 && !node(co, x, 1 + e, L > e - 1, enc)) e--;
    int r = 1;
    for (int i = e - 1; i >= 0; i--) {
        int t = e - 1 - i, n = t == 0 ? 18 + e : t == 1 ? 34 + (e - 1) * 2 % 32 + (r & 1) : 67 + (i < 4 ? i : 4);
        r = r << 1 | (t >= 2 ? raw(co, a >> i & 1, enc) : node(co, x, n, a >> i & 1, enc));
    }
    return neg ? -r : r;
}

#define NP 6
static const uint8_t START[NA] = {0,0,0,0,0,0,0,0,0,1,1,1,2,2,3,3,4,4,5,5,6,6,7,7};
/* v: ranks or values (0 = hole); f: the same plane with the holes filled by the prediction */
INL void plane(Co *co, Model *m, uint16_t *v, int W, int H, int top, int holes, int parts, const uint16_t *val_of, const uint16_t *rank_of, const int enc) {
    int S = W + 8; int32_t *F = calloc((size_t)S * 3, 4), *E = calloc((size_t)S * 2, 4), *P = calloc((size_t)S * 2 * NP, 4); uint8_t *Z = calloc((size_t)S * 3, 1), *T = calloc((size_t)S * 2, 1);
    for (int y = 0; y < H; y++) {
        int32_t *f = F + (y % 3) * S + 4, *g = F + ((y + 2) % 3) * S + 4, *gg = F + ((y + 1) % 3) * S + 4, *e = E + (y & 1) * S + 4, *eu = E + (~y & 1) * S + 4, *pe = P + ((y & 1) * S + 4) * NP, *pu = P + ((~y & 1) * S + 4) * NP;
        uint8_t *t = T + (y & 1) * S + 4, *tu = T + (~y & 1) * S + 4, *z = Z + (y % 3) * S + 4, *zu = Z + ((y + 2) % 3) * S + 4, *zz = Z + ((y + 1) % 3) * S + 4;
        if (!y) { for (int i = -4; i < W + 4; i++) g[i] = gg[i] = 0; }
        f[-1] = f[-2] = g[0]; e[-1] = e[-2] = eu[0]; z[-1] = z[-2] = zu[0]; z[-3] = zu[0]; t[-1] = tu[0]; memcpy(pe - NP, pu, NP * 4); memcpy(pe - 2 * NP, pu, NP * 4);
        uint32_t hist = 0; uint16_t *row = v + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            int w = f[x - 1], n = g[x], nw = g[x - 1], ne = g[x + 1], ww = f[x - 2], nn = gg[x], nne = gg[x + 1]; int hole = 0;
            if (holes) { CLS(1);
                int c0 = z[x - 1] | zu[x] << 1 | zu[x + 1] << 2 | zu[x - 1] << 3, c1 = c0 | z[x - 2] << 4 | zu[x + 2] << 5 | zz[x] << 6 | zz[x + 1] << 7 | zz[x - 1] << 8 | zu[x - 2] << 9 | zu[x + 3] << 10 | z[x - 3] << 11;
                int eq = lg((uint32_t)iabs(e[x - 1]) + iabs(eu[x]) + iabs(eu[x + 1])); eq = eq > 7 ? 7 : eq; int gr = lg((uint32_t)iabs(n - nw) + iabs(ne - n)); gr = gr > 7 ? 7 : gr;
                Bit *s[NIN] = {m->h[0] + c0, m->h[1] + c1, m->h[2] + (c0 | eq << 4 | gr << 7), m->h0};
                (void)s; hole = code1(co, m->h[1] + c1, enc ? row[x] == 0 : 0, enc);
            }
            z[x] = (uint8_t)hole; t[x] = 0;
            int p[NP] = {med(w, n, nw), w, n, w + ne - n, n + ne - nne, (w + n + 1) >> 1}; int64_t num = 0, den = 0;
            int32_t *A = pe + (x - 1) * NP, *B = pu + x * NP, *C = pu + (x + 1) * NP, *D = pu + (x - 1) * NP, *G = pe + (x - 2) * NP;
            uint32_t dn1 = 0, sk[NP], lo = ~0u; for (int k = 0; k < NP; k++) { sk[k] = (uint32_t)(A[k] + B[k] + C[k] + D[k] + G[k]); lo = sk[k] < lo ? sk[k] : lo; }
            int cut = lg(lo) - 4; cut = cut < 0 ? 0 : cut;                                   /* keep the ratios of large errors */
            for (int k = 0; k < NP; k++) { uint32_t s = sk[k] >> cut, u = RC2[s > 1023 ? 1023 : s]; num += (int64_t)u * (p[k] - w); dn1 += u; }
            int sh = lg(dn1) - 10; if (sh > 0) num >>= sh, dn1 >>= sh;
            int p8 = w * 8 + (int)((num * (int64_t)RDIV[dn1 > 1023 ? 1023 : dn1] + (1 << 20)) >> 21); (void)den;
            int ew = e[x - 1], en = eu[x], ene = eu[x + 1], enw = eu[x - 1];
            uint32_t en1 = (uint32_t)(2 * iabs(ew) + 2 * iabs(en) + iabs(ene) + iabs(enw) + iabs(e[x - 2]));
            int l1 = lg(en1), qa = en1 < 4 ? (int)en1 : 2 * l1 - 2 + (int)(en1 >> (l1 - 2) & 1); qa = qa > NA - 1 ? NA - 1 : qa;
            int bc = ((ew > 0) - (ew < 0) + 1) + 3 * ((en > 0) - (en < 0) + 1) + 9 * ((n > nw) - (n < nw) + 1) + 27 * ((ne > n) - (ne < n) + 1) + 81 * ((qa >> 1) > 11 ? 11 : qa >> 1);
            int p0 = p8;
            p8 += (int)((m->bias[bc] * (int64_t)RDIV[m->bn[bc]]) >> 24);

            int pr = (p8 + 4) >> 3; pr = pr < 1 ? 1 : pr > top ? top : pr; int val;
            if (hole) {
                val = pr; f[x] = val; e[x] = (ew + en) / 2; for (int k = 0; k < NP; k++) pe[x * NP + k] = (A[k] + B[k]) / 2;
                if (!enc) row[x] = 0;
                continue;
            }
            if (parts) {
 CLS(2);                                                                                                   /* 1-3 quarters of the depth? */
                int hn = z[x - 1] | zu[x] << 1 | zu[x + 1] << 2 | zu[x - 1] << 3 | (t[x - 1] > 0) << 4 | (tu[x] > 0) << 5 | (tu[x + 1] > 0) << 6 | (tu[x - 1] > 0) << 7, any = hn != 0, nk = any + (hn > 15) + (z[x - 1] | zu[x]) * 3;
                Bit *s[NIN] = {m->k[0] + hn, m->k[1] + (t[x - 1] | tu[x] << 2 | tu[x + 1] << 4 | z[x - 1] << 6 | zu[x] << 7 | tu[x - 1] << 8), m->k[2] + (qa | any << 5 | (hn > 15) << 6), m->k[3] + (hist & 7) + (any << 3)};
                (void)s; (void)nk;
                int full = val_of[pr], k = enc && row[x] ? share(val_of[row[x]], full) : 4; 
                int is = code1(co, m->k[1] + (hn | mini(qa >> 2, 5) << 8 | 0), k < 4, enc);

                if (is) {
                    int two = t[x - 1] * 2 % 8, up = tu[x];                                                                 /* which: a half first, then one or three */
                    if (code1(co, m->kk[0][two] + up, k == 2, enc)) k = 2; else k = code1(co, m->kk[1][two] + up, k == 3, enc) ? 3 : 1;
                    int base = rank_of[(full * k + 2) >> 2], qe = qa > 7 ? 7 : qa; Ctx X = {m->a[qe], m->b[k], m->c[k], m->d[k], m, 0};
                    X.a = m->pa[qe]; X.b = m->pa[8 + k]; X.c = m->pa[12]; X.d = m->pa[13 + (t[x - 1] > 0)];
                    int d = value(co, &X, enc ? row[x] - base : 0, 0, enc); if (!enc) row[x] = (uint16_t)(base + d);
                    t[x] = (uint8_t)k; val = (val_of[row[x]] * 4 + k / 2) / k; val = rank_of[val > 65535 ? 65535 : val]; val = val > top ? top : val < 1 ? 1 : val; f[x] = val; e[x] = (val - pr) / 2; for (int j = 0; j < NP; j++) pe[x * NP + j] = (A[j] + B[j]) / 2;
                    continue;
                }
            }
            int lw = lg((uint32_t)iabs(ew)), ln = lg((uint32_t)iabs(en)); lw = lw > 9 ? 9 : lw; ln = ln > 9 ? 9 : ln;
            int gw = lg((uint32_t)iabs(w - nw)), gn = lg((uint32_t)iabs(n - nw)), ge = lg((uint32_t)iabs(ne - n)); gw = gw > 6 ? 6 : gw; gn = (gn + ge + 1) / 2; gn = gn > 6 ? 6 : gn;
            int dw = w - pr, dn = n - pr; dw = dw > 8 ? 8 : dw < -8 ? -8 : dw; dn = dn > 4 ? 4 : dn < -4 ? -4 : dn;
            int nh = zu[x] + zu[x + 1] + z[x - 1]; nh = nh > 1 ? 2 : nh;
            Ctx X = {m->a[qa], m->b[lw * 10 + ln], m->c[(gw * 7 + gn) * 3 + nh], m->d[(dw + 8) * 9 + dn + 4], m, qa > 14 ? 3 : qa > 8 ? 2 : qa > 3};
            int q0 = (w == ww) | (n == nw) << 1 | (ne == n) << 2 | (nn == gg[x - 1]) << 3 | (g[x - 1] == g[x - 2]) << 4, same;
            CLS(3); { int qe = qa > 15 ? 15 : qa; Bit *s[NIN] = {m->q[0] + (q0 | (gw << 5)), m->q[1] + (q0 | (iabs(dw) << 5)), m->q[2] + (qe | (gw > 3 ? 3 : gw) << 4 | (gn << 6)), m->q[3] + ((hist & 15) | (n == nw) << 4 | (ne == n) << 5 | (g[x + 2] == ne) << 6 | (dn > 0) << 7 | (dn < 0) << 8 | (dw != 0) << 9)};
              same = code(co, s, m->wq[q0], LIM, enc ? row[x] == w : 0, enc); hist = hist << 1 | same; }
            CLS(4); int err = same ? w - pr : value(co, &X, enc ? row[x] - pr : 0, START[qa], enc); val = pr + err; if (!enc) row[x] = (uint16_t)val;
            f[x] = val; e[x] = err; for (int k = 0; k < NP; k++) pe[x * NP + k] = iabs(val - p[k]);
            m->bias[bc] += val * 8 - p0; if (++m->bn[bc] > 255) { m->bn[bc] >>= 1; m->bias[bc] /= 2; }
        }
        for (int i = W; i < W + 4; i++) { t[i] = 0; f[i] = f[W - 1]; e[i] = e[W - 1]; z[i] = z[W - 1]; memcpy(pe + i * NP, pe + (W - 1) * NP, NP * 4); }
    }
    free(F); free(E); free(P); free(Z); free(T);
}

API int64_t d16_model_size(void) { return sizeof(Model); }
#ifndef KEEP
#define KEEP 24
#endif
static Model *fresh(const Model *from) {
    Model *m = malloc(sizeof *m); if (!m) return 0;
    if (from) { memcpy(m, from, sizeof *m); Bit *b = (Bit *)m; for (size_t i = 0; i < offsetof(Model, w) / sizeof(Bit); i++) if (b[i].n > KEEP) b[i].n = KEEP; return m; } Bit *b = (Bit *)m; size_t n = offsetof(Model, w) / sizeof(Bit);
    for (size_t i = 0; i < n; i++) b[i].p = 32768, b[i].n = 0;
    for (int i = 0; i < NODES; i++) for (int j = 0; j < 4; j++) for (int k = 0; k < NIN; k++) m->w[i][j][k] = W0;
    for (int i = 0; i < 64; i++) for (int k = 0; k < NIN; k++) m->wh[i][k] = W0, m->wq[i & 31][k] = W0, m->wk[i & 7][k] = W0;
    memset(m->bias, 0, sizeof m->bias); memset(m->bn, 0, sizeof m->bn); return m;
}
/* which values occur: adaptive bits with the last two flags as context */
INL void table(Co *co, Model *m, uint8_t *used, int lo, int hi, const int enc) { CLS(0);
    int c = 0; for (int v = lo; v <= hi; v++) { Bit *s[NIN] = {m->h[0] + 16 + (c & 3), m->h[1] + (c & 1023), m->h[2] + (c & 63), m->h0}; used[v] = (uint8_t)code(co, s, m->wh[63], 60, used[v], enc); c = c << 1 | used[v]; }
}

/* out: room for 3 * W * H + 70000 bytes. mode: -1 choose, 0 values, 1 ranks. Layout: flags, smallest value, largest value, coded data */
/* rank of every number: of the largest used value that is not above it, at least 1 */
static void ranks(const uint16_t *val_of, int top, uint16_t *rank_of) { int k = 1; for (int v = 0; v < 65536; v++) { while (k < top && val_of[k + 1] <= v) k++; rank_of[v] = (uint16_t)k; } }

API int64_t d16_encode(const uint16_t *in, int W, int H, uint8_t *out, int mode, const Model *from, Model *left) {
    setup(); size_t N = (size_t)W * H; uint8_t *used = calloc(65536, 1); int holes = 0, lo = 65535, hi = 0, cnt = 0;
    for (size_t i = 0; i < N; i++) { used[in[i]] = 1; }
    holes = used[0]; for (int v = 1; v < 65536; v++) if (used[v]) { if (!cnt) lo = v; hi = v; cnt++; }
    int parts = 0;                                      /* worth asking for shares? count pixels beside a hole that hold one */
    if (holes) { int64_t near = 0, hit = 0; for (int y = 0; y < H; y++) for (int x = 2; x < W; x++) { const uint16_t *q = in + (size_t)y * W + x; if (*q && q[-1] && q[-2] && x + 1 < W && !q[1]) near++, hit += share(q[0], q[-1]) < 4; } parts = hit * 4 > near && hit > 8; }
    out[0] = (uint8_t)holes; if (!cnt) { out[0] = 4; free(used); if (left) { Model *m = fresh(from); memcpy(left, m, sizeof *m); free(m); } return 1; }
    int rank = mode < 0 ? cnt < (hi - lo + 1) * 3 / 4 : mode; out[0] |= rank << 1 | parts << 3; out[1] = lo & 255; out[2] = lo >> 8; out[3] = hi & 255; out[4] = hi >> 8;
    uint16_t *v = malloc(N * 2), *map = calloc(65536, 2); Model *m = fresh(from); Co c = {0, 0xffffffffu, 0, out + 5, 0, 0}; int top = 0;
    if (rank) { table(&c, m, used, lo, hi, 1); for (int i = lo; i <= hi; i++) if (used[i]) map[i] = (uint16_t)++top; }
    else { top = hi - lo + 1; for (int i = lo; i <= hi; i++) map[i] = (uint16_t)(i - lo + 1); }
    uint16_t *back = calloc(65537, 2); for (int i = lo; i <= hi; i++) if (map[i]) back[map[i]] = (uint16_t)i;
    for (size_t i = 0; i < N; i++) v[i] = map[in[i]];
    ranks(back, top, map); plane(&c, m, v, W, H, top, holes, parts, back, map, 1); for (int i = 0; i < 4; i++) { *c.o++ = (uint8_t)(c.x1 >> 24); c.x1 <<= 8; }
    if (left) memcpy(left, m, sizeof *m); free(back); free(used); free(v); free(map); free(m); return c.o - out;
}
API int d16_decode(const uint8_t *in, int64_t n, int W, int H, uint16_t *out, const Model *from, Model *left) {
    setup(); size_t N = (size_t)W * H; if (n < 1) return -1; if (in[0] == 4) { memset(out, 0, N * 2); if (left) { Model *m = fresh(from); memcpy(left, m, sizeof *m); free(m); } return 0; }
    if (n < 5 || in[0] > 15 || (in[0] & 4)) return -1;
    int holes = in[0] & 1, rank = in[0] >> 1 & 1, parts = in[0] >> 3, lo = in[1] | in[2] << 8, hi = in[3] | in[4] << 8, top = 0; if (!lo || hi < lo) return -1;
    Co c = {0, 0xffffffffu, 0, 0, in + 5, in + n}; for (int i = 0; i < 4; i++) c.x = c.x << 8 | (c.i < c.e ? *c.i++ : 0);
    uint16_t *map = calloc(65537, 2); uint8_t *used = calloc(65536, 1); Model *m = fresh(from);
    if (rank) { table(&c, m, used, lo, hi, 0); for (int i = lo; i <= hi; i++) if (used[i]) map[++top] = (uint16_t)i; }
    else { top = hi - lo + 1; for (int i = 1; i <= top; i++) map[i] = (uint16_t)(lo + i - 1); }
    uint16_t *inv = malloc(65536 * 2); ranks(map, top, inv);
    plane(&c, m, out, W, H, top, holes, parts, map, inv, 0); for (size_t i = 0; i < N; i++) out[i] = map[out[i]];
    if (left) memcpy(left, m, sizeof *m); free(inv); free(map); free(used); free(m); return 0;
}

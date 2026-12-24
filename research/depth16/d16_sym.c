/* d16: lossless coder for 16-bit depth frames, every frame decodes alone. Research code. Copyright (c) 2026 Sofia Budman.
 *
 * 1. If the frame uses few of the values in its range (stereo cameras do), a list of them is sent and pixels become their ranks.
 * 2. Pixels without depth (0) are a map of their own; inside a hole the prediction goes on, so its edge does not spoil the neighbours.
 *    Shrinking a picture by two averages pixels with holes: such a pixel holds 1, 2 or 3 quarters of the depth. It is coded as that
 *    share, and its neighbours see the full depth.
 * 3. Several predictors, each weighted by its recent errors around the pixel; then the mean error of the pixel's context is taken off.
 * 4. One symbol of 16 per pixel: exact, +-1, +-2, wider classes with raw bits, "same as left", "same as above". Its chances are the mean of
 *    four adaptive tables, chosen by four contexts. rANS, 64-bit state, 16-bit chances; the encoder notes the symbols and codes them backwards.
 * Integers only: every machine gives the same bytes. A first version with binary decisions and logistic mixing is d16_mix.c. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define INL static inline __attribute__((always_inline))
#ifndef FAST
#define FAST 6                                     /* slowest adaptation of a table: 2^-FAST */
#endif
enum { NT = 4, NA = 24 * 3, NB = 100, NC = 153, ND = 256, NP = 6 };

typedef struct { uint16_t c[16]; uint16_t n, pad[7]; } Tab;                 /* c[i]: chance of a symbol <= i, times 65536; c[15] is not used */
typedef struct { uint16_t p, n; } Bit;
typedef struct { uint64_t x; const uint8_t *i, *e; uint32_t (*s)[2]; size_t k; } Co;
typedef struct { Tab a[NA], b[NB], c[NC], d[ND], part[8]; Bit hole[4096], is[4096], half[8][4], three[8][4], used[1024]; int32_t bias[1024]; } Model;
static uint16_t RCP[1024], RATE[64]; static uint32_t RDIV[1024]; static int ready;
#ifdef METER                                       /* where the bits go: 0 list of values, 1 holes, 2 shares, 3 symbols, 4 raw bits */
#include <math.h>
API double cost[8]; static int cls;
#define CLS(n) (cls = (n))
#define PAY(f) (cost[cls] -= log2((f) / 65536.0))
#else
#define CLS(n) ((void)0)
#define PAY(f) ((void)0)
#endif

static void setup(void) {
    if (ready) return;
    for (int i = 0; i < 1024; i++) { double q = 65535.0 / ((i + 1.0) * (i + 1.0)); RCP[i] = (uint16_t)(q < 1 ? 1 : q); RDIV[i] = i ? (1u << 24) / (uint32_t)i : 0; }
    for (int i = 0; i < 64; i++) RATE[i] = (uint16_t)(65536 / (i + 1.6));
    ready = 1;
}
INL int lg(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
INL int iabs(int v) { return v < 0 ? -v : v; }
INL int med(int a, int b, int c) { int mx = a > b ? a : b, mn = a < b ? a : b; return c >= mx ? mn : c <= mn ? mx : a + b - c; }
INL int mini(int a, int b) { return a < b ? a : b; }

/* ---- coder: an interval [start, start + freq) of 65536 ---- */
INL void note(Co *c, uint32_t start, uint32_t freq) { c->s[c->k][0] = start; c->s[c->k++][1] = freq; PAY(freq); }
INL void take(Co *c, uint32_t start, uint32_t freq) {
    c->x = freq * (c->x >> 16) + (c->x & 65535) - start;
    if (c->x < (1ull << 32)) { uint32_t w = 0; if (c->e - c->i >= 4) { memcpy(&w, c->i, 4); c->i += 4; } c->x = c->x << 32 | w; }
}
static uint8_t *finish(Co *c, uint8_t *out) {      /* writes the words so that the decoder reads them forwards */
    uint64_t x = 1ull << 32; size_t n = 0; uint32_t *w = malloc((c->k + 2) * 4);
    for (size_t k = c->k; k--;) { uint32_t f = c->s[k][1]; if (x >= (uint64_t)f << 48) { w[n++] = (uint32_t)x; x >>= 32; } x = (x / f << 16) + x % f + c->s[k][0]; }
    memcpy(out, &x, 8); out += 8; while (n--) { memcpy(out, w + n, 4); out += 4; } free(w); return out;
}
INL int bit1(Co *c, Bit *b, int bit, const int enc) {
    uint32_t p = b->p; p = p < 24 ? 24 : p > 65512 ? 65512 : p;
    if (!enc) bit = (uint32_t)(c->x & 65535) < p;
    if (enc) { if (bit) note(c, 0, p); else note(c, p, 65536 - p); } else { if (bit) take(c, 0, p); else take(c, p, 65536 - p); }
    int t = (bit ? 65535 : 0) - b->p; b->p = (uint16_t)(b->p + ((t * (int64_t)RATE[b->n]) >> 16)); if (b->n < 60) b->n++;
    return bit;
}
INL int raw(Co *c, int v, int bits, const int enc) {
    int sh = 16 - bits; if (enc) { note(c, (uint32_t)v << sh, 1u << sh); return v; }
    v = (int)((c->x & 65535) >> sh); take(c, (uint32_t)v << sh, 1u << sh); return v;
}
INL void learn(Tab *t, int s) {
    int r = 2 + (t->n > 2) + (t->n > 7) + (t->n > 20); if (r > 4 && FAST > 5 && t->n > 50) r = 6; r = r > FAST ? FAST : r; if (t->n < 255) t->n++;
    for (int i = 0; i < 16; i++) { uint16_t up = (uint16_t)((65535 - t->c[i]) >> r), dn = (uint16_t)(t->c[i] >> r), m = (uint16_t)-(i >= s); t->c[i] = (uint16_t)(t->c[i] + (up & m) - (dn & ~m)); }
}
/* the mean of four tables; every symbol keeps a chance of at least 8 / 65536 */
INL int symbol(Co *c, Tab *const *t, int s, const int enc) {
    uint16_t q[17]; q[0] = 0;
    for (int i = 0; i < 16; i++) { uint16_t v = (uint16_t)((t[0]->c[i] >> 2) + (t[1]->c[i] >> 2) + (t[2]->c[i] >> 2) + (t[3]->c[i] >> 2)); q[i + 1] = (uint16_t)((((uint32_t)v * 65408u) >> 16) + 8 * (i + 1)); }
    if (!enc) { uint16_t x = (uint16_t)c->x; int k = 0; for (int i = 1; i < 16; i++) k += q[i] <= x; s = k; }
    uint32_t lo = q[s], hi = s == 15 ? 65536 : q[s + 1];
    if (enc) note(c, lo, hi - lo); else take(c, lo, hi - lo);
    for (int k = 0; k < NT; k++) learn(t[k], s);
    return s;
}
/* error e as a symbol and raw bits. 0; 1-2: 1; 3-4: 2; 5-6: 3-4; 7-8: 5-8; 9-10: 9-24; 11-12: 25-152; 13: more; 14 left; 15 above */
static const int LOW[7] = {0, 1, 2, 3, 5, 9, 25}, BITS[7] = {0, 0, 0, 1, 2, 4, 7};
INL int error_(Co *c, Tab *const *t, int e, int left, int up, int *kind, const int enc) {
    int s = 0, a = iabs(e), k = 0;
    if (enc) {
        if (e && e == left) s = 14; else if (e && e == up) s = 15;
        else if (a > 152) s = 13; else { k = a > 24 ? 6 : a > 8 ? 5 : a > 4 ? 4 : a > 2 ? 3 : a; s = k ? 2 * k - (e > 0) : 0; }
    }
    CLS(3); s = symbol(c, t, s, enc); *kind = s; CLS(4);
    if (s == 0) return 0; if (s == 14) return left; if (s == 15) return up;
    if (s == 13) { int v = raw(c, enc ? (e + 65536) >> 9 : 0, 8, enc) << 9; return v + raw(c, enc ? (e + 65536) & 511 : 0, 9, enc) - 65536; }
    k = (s + 1) >> 1; a = LOW[k]; if (BITS[k]) a += raw(c, enc ? iabs(e) - LOW[k] : 0, BITS[k], enc);
    return s & 1 ? a : -a;
}

/* share of the depth, in quarters, that explains v best when p is expected; 4: all of it */
INL int share(int v, int p) { if (v * 8 >= p * 7 || v * 8 < p) return 4; int k = (v * 8 + p) / (2 * p); k = k < 1 ? 1 : k > 3 ? 3 : k; return iabs(v * 4 - p * k) * 16 <= p * k ? k : 4; }

INL void plane(Co *co, Model *m, uint16_t *v, int W, int H, int top, int holes, int parts, const uint16_t *val_of, const uint16_t *rank_of, const int enc) {
    int S = W + 8; int32_t *F = calloc((size_t)S * 3, 4), *E = calloc((size_t)S * 2, 4), *P = calloc((size_t)S * 2 * NP, 4); uint8_t *Z = calloc((size_t)S * 3, 1), *T = calloc((size_t)S * 2, 1);
    for (int y = 0; y < H; y++) {
        int32_t *f = F + (y % 3) * S + 4, *g = F + ((y + 2) % 3) * S + 4, *gg = F + ((y + 1) % 3) * S + 4, *e = E + (y & 1) * S + 4, *eu = E + (~y & 1) * S + 4, *pe = P + ((y & 1) * S + 4) * NP, *pu = P + ((~y & 1) * S + 4) * NP;
        uint8_t *t = T + (y & 1) * S + 4, *tu = T + (~y & 1) * S + 4, *z = Z + (y % 3) * S + 4, *zu = Z + ((y + 2) % 3) * S + 4, *zz = Z + ((y + 1) % 3) * S + 4;
        if (!y) for (int i = -4; i < W + 4; i++) g[i] = gg[i] = 0;
        f[-1] = f[-2] = g[0]; e[-1] = e[-2] = eu[0]; z[-1] = z[-2] = z[-3] = zu[0]; t[-1] = tu[0]; memcpy(pe - NP, pu, NP * 4); memcpy(pe - 2 * NP, pu, NP * 4);
        uint32_t hist = 0; uint16_t *row = v + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            int w = f[x - 1], n = g[x], nw = g[x - 1], ne = g[x + 1], ww = f[x - 2], nn = gg[x], nne = gg[x + 1], hole = 0;
            if (holes) {
                int c1 = z[x - 1] | zu[x] << 1 | zu[x + 1] << 2 | zu[x - 1] << 3 | z[x - 2] << 4 | zu[x + 2] << 5 | zz[x] << 6 | zz[x + 1] << 7 | zz[x - 1] << 8 | zu[x - 2] << 9 | zu[x + 3] << 10 | z[x - 3] << 11;
                CLS(1); hole = bit1(co, m->hole + c1, enc ? row[x] == 0 : 0, enc);
            }
            z[x] = (uint8_t)hole; t[x] = 0;
            int32_t *A = pe + (x - 1) * NP, *B = pu + x * NP, *C = pu + (x + 1) * NP, *D = pu + (x - 1) * NP, *G = pe + (x - 2) * NP, *O = pe + x * NP;
            if (hole && z[x - 1]) {                                     /* deep in a hole: carry on */
                f[x] = w; e[x] = e[x - 1]; memcpy(O, A, NP * 4); if (!enc) row[x] = 0; hist = hist << 1 | 1; continue;
            }
            int p[NP] = {med(w, n, nw), w, n, w + ne - n, n + ne - nne, (w + n + 1) >> 1}; int64_t num = 0; uint32_t den = 0;
            for (int k = 0; k < NP; k++) { uint32_t s = (uint32_t)(A[k] + B[k] + C[k] + D[k] + G[k]), u = RCP[s > 1023 ? 1023 : s]; num += (int64_t)u * (p[k] - w); den += u; }
            int sh = lg(den) - 10; if (sh > 0) num >>= sh, den >>= sh;                                                   /* num / den, by a table */
            int p8 = w * 8 + (int)((num * (int64_t)RDIV[den > 1023 ? 1023 : den] + (1 << 20)) >> 21), p0 = p8;           /* eighths */
            int ew = e[x - 1], en = eu[x], ene = eu[x + 1], enw = eu[x - 1];
            uint32_t s5 = (uint32_t)(2 * iabs(ew) + 2 * iabs(en) + iabs(ene) + iabs(enw) + iabs(e[x - 2]));
            int l1 = lg(s5), qa = s5 < 4 ? (int)s5 : 2 * l1 - 2 + (int)(s5 >> (l1 - 2) & 1); qa = mini(qa, 23);
            int bc = ((ew > 0) - (ew < 0) + 1) + 3 * ((en > 0) - (en < 0) + 1) + 9 * ((n > nw) - (n < nw) + 1) + 27 * ((ne > n) - (ne < n) + 1) + 81 * (qa >> 1);
            p8 += m->bias[bc] >> 8; int pr = (p8 + 4) >> 3; pr = pr < 1 ? 1 : pr > top ? top : pr; int val;
            if (hole) {
                f[x] = pr; e[x] = (ew + en) / 2; for (int k = 0; k < NP; k++) O[k] = (A[k] + B[k]) / 2;
                if (!enc) row[x] = 0;
                hist = hist << 1 | 1; continue;
            }
            int kind;
            if (parts && (z[x - 1] | zu[x] | zu[x + 1] | zu[x - 1] | t[x - 1] | tu[x] | tu[x + 1] | tu[x - 1] | zu[x + 2] | tu[x + 2])) {
                CLS(2); int hn = z[x - 1] | zu[x] << 1 | zu[x + 1] << 2 | zu[x - 1] << 3 | (t[x - 1] > 0) << 4 | (tu[x] > 0) << 5 | (tu[x + 1] > 0) << 6 | (tu[x - 1] > 0) << 7 | (zu[x + 2] | (tu[x + 2] > 0)) << 8 | (t[x - 1] & 3) << 9 | (qa > 6) << 11;
                int whole = val_of[pr], k = enc ? share(val_of[row[x]], whole) : 4;
                if (bit1(co, m->is + hn, k < 4, enc)) {
                    if (bit1(co, m->half[t[x - 1]] + tu[x], k == 2, enc)) k = 2; else k = bit1(co, m->three[t[x - 1]] + tu[x], k == 3, enc) ? 3 : 1;
                    int base = rank_of[(whole * k + 2) >> 2]; Tab *q = m->part + mini(qa / 3, 7), *u[NT] = {q, q, q, q};
                    int d = error_(co, u, enc ? row[x] - base : 0, 0, 0, &kind, enc); if (!enc) row[x] = (uint16_t)(base + d < 1 ? 1 : base + d > top ? top : base + d);
                    t[x] = (uint8_t)k; val = (val_of[row[x]] * 4 + k / 2) / k; val = rank_of[val > 65535 ? 65535 : val];
                    f[x] = val; e[x] = (val - pr) / 2; for (int j = 0; j < NP; j++) O[j] = (A[j] + B[j]) / 2;
                    hist <<= 1; continue;
                }
            }
            int lw = mini(lg((uint32_t)iabs(ew)), 9), ln = mini(lg((uint32_t)iabs(en)), 9), dl = w - pr, du = n - pr, dw = dl > 8 ? 8 : dl < -8 ? -8 : dl, dn = du > 4 ? 4 : du < -4 ? -4 : du;
            int nh = zu[x] + zu[x + 1] + z[x - 1]; nh = mini(nh, 2);
            int eq = (w == ww) | (n == nw) << 1 | (ne == n) << 2 | (nn == gg[x - 1]) << 3 | (nw == g[x - 2]) << 4 | (int)(hist & 7) << 5;
            Tab *u[NT] = {m->a + qa * 3 + nh, m->b + lw * 10 + ln, m->c + (dw + 8) * 9 + dn + 4, m->d + eq};
            int err = error_(co, u, enc ? row[x] - pr : 0, dl, du == dl ? 0 : du, &kind, enc); val = pr + err; if (!enc) { val = val < 1 ? 1 : val > top ? top : val; row[x] = (uint16_t)val; }
            hist = hist << 1 | (val == w); f[x] = val; e[x] = err; for (int k = 0; k < NP; k++) O[k] = iabs(val - p[k]);
            int d = val * 8 - p0; d = d > 4096 ? 4096 : d < -4096 ? -4096 : d; m->bias[bc] += ((d << 8) - m->bias[bc]) >> 6;
        }
        for (int i = W; i < W + 4; i++) { t[i] = 0; f[i] = f[W - 1]; e[i] = e[W - 1]; z[i] = z[W - 1]; memcpy(pe + i * NP, pe + (W - 1) * NP, NP * 4); }
    }
    free(F); free(E); free(P); free(Z); free(T);
}

API int64_t d16_model_size(void) { return sizeof(Model); }
static Model *fresh(const Model *from) {
    Model *m = malloc(sizeof *m); if (!m) return 0;
    if (from) { memcpy(m, from, sizeof *m); Bit *b = m->hole; for (size_t i = 0; i < (offsetof(Model, bias) - offsetof(Model, hole)) / sizeof(Bit); i++) if (b[i].n > 24) b[i].n = 24; return m; }
    static const uint8_t F0[16] = {40, 28, 28, 18, 18, 18, 18, 14, 14, 10, 10, 6, 6, 4, 16, 8};                          /* of 256: a guess to start from */
    Tab *t = m->a; for (size_t i = 0; i < offsetof(Model, hole) / sizeof(Tab); i++) { int s = 0; for (int k = 0; k < 16; k++) { s += F0[k]; t[i].c[k] = (uint16_t)(s >= 256 ? 65535 : s * 256); } t[i].n = 0; }
    Bit *b = m->hole; for (size_t i = 0; i < (offsetof(Model, bias) - offsetof(Model, hole)) / sizeof(Bit); i++) b[i].p = 32768, b[i].n = 0;
    memset(m->bias, 0, sizeof m->bias); return m;
}
INL void table(Co *co, Model *m, uint8_t *used, int lo, int hi, const int enc) { CLS(0); int c = 0; for (int v = lo; v <= hi; v++) { used[v] = (uint8_t)bit1(co, m->used + (c & 1023), used[v], enc); c = c << 1 | used[v]; } }
/* rank of every number: of the largest used value that is not above it, at least 1 */
static void ranks(const uint16_t *val_of, int top, uint16_t *rank_of) { int k = 1; for (int v = 0; v < 65536; v++) { while (k < top && val_of[k + 1] <= v) k++; rank_of[v] = (uint16_t)k; } }

/* out: room for 9 * W * H + 80000 bytes. mode: -1 choose, 0 values, 1 ranks. from: model to start with or 0; left: takes the model at the end or 0 */
API int64_t d16_encode(const uint16_t *in, int W, int H, uint8_t *out, int mode, const Model *from, Model *left) {
    setup(); size_t N = (size_t)W * H; uint8_t *used = calloc(65536, 1); int lo = 65535, hi = 0, cnt = 0, parts = 0; Model *m = fresh(from);
    for (size_t i = 0; i < N; i++) used[in[i]] = 1;
    int holes = used[0]; for (int v = 1; v < 65536; v++) if (used[v]) { if (!cnt) lo = v; hi = v; cnt++; }
    if (!cnt) { out[0] = 4; free(used); if (left) memcpy(left, m, sizeof *m); free(m); return 1; }
    if (holes) {                                                    /* worth asking for shares? count pixels beside a hole that hold one */
        int64_t near = 0, hit = 0; for (int y = 0; y < H; y++) for (int x = 2; x + 1 < W; x++) { const uint16_t *q = in + (size_t)y * W + x; if (*q && q[-1] && q[-2] && !q[1]) near++, hit += share(q[0], q[-1]) < 4; } parts = hit * 4 > near && hit > 8;
    }
    int rank = mode < 0 ? cnt < (hi - lo + 1) * 3 / 4 : mode; out[0] = (uint8_t)(holes | rank << 1 | parts << 3); out[1] = lo & 255; out[2] = lo >> 8; out[3] = hi & 255; out[4] = hi >> 8;
    uint16_t *v = malloc(N * 2), *map = calloc(65536, 2), *back = calloc(65537, 2); int top = 0; Co c = {0}; c.s = malloc((N * 7 + 65536) * 8);
    if (rank) { table(&c, m, used, lo, hi, 1); for (int i = lo; i <= hi; i++) if (used[i]) map[i] = (uint16_t)++top; }
    else { top = hi - lo + 1; for (int i = lo; i <= hi; i++) map[i] = (uint16_t)(i - lo + 1); }
    for (int i = lo; i <= hi; i++) if (map[i]) back[map[i]] = (uint16_t)i;
    for (size_t i = 0; i < N; i++) v[i] = map[in[i]];
    ranks(back, top, map); plane(&c, m, v, W, H, top, holes, parts, back, map, 1); int64_t n = finish(&c, out + 5) - out;
    if (left) memcpy(left, m, sizeof *m); free(c.s); free(back); free(used); free(v); free(map); free(m); return n;
}
API int d16_decode(const uint8_t *in, int64_t n, int W, int H, uint16_t *out, const Model *from, Model *left) {
    setup(); size_t N = (size_t)W * H; if (n < 1) return -1;
    if (in[0] == 4) { memset(out, 0, N * 2); if (left) { Model *m = fresh(from); memcpy(left, m, sizeof *m); free(m); } return 0; }
    if (n < 13 || in[0] > 15 || (in[0] & 4)) return -1;
    int holes = in[0] & 1, rank = in[0] >> 1 & 1, parts = in[0] >> 3, lo = in[1] | in[2] << 8, hi = in[3] | in[4] << 8, top = 0; if (!lo || hi < lo) return -1;
    Co c = {0}; memcpy(&c.x, in + 5, 8); c.i = in + 13; c.e = in + n;
    uint16_t *map = calloc(65537, 2), *inv = malloc(65536 * 2); uint8_t *used = calloc(65536, 1); Model *m = fresh(from);
    if (rank) { table(&c, m, used, lo, hi, 0); for (int i = lo; i <= hi; i++) if (used[i]) map[++top] = (uint16_t)i; }
    else { top = hi - lo + 1; for (int i = 1; i <= top; i++) map[i] = (uint16_t)(lo + i - 1); }
    int bad = !top; if (!bad) { ranks(map, top, inv); plane(&c, m, out, W, H, top, holes, parts, map, inv, 0); for (size_t i = 0; i < N; i++) out[i] = map[out[i]]; bad = c.x != 1ull << 32 || c.i != c.e; }
    if (left) memcpy(left, m, sizeof *m); free(map); free(inv); free(used); free(m); return bad ? -1 : 0;
}

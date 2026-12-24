/* fdli - lossless coder for whole numbers (8/16/32/64-bit, signed or not, 1-D or a grid with a row length).
 *
 * Why it exists: the codec's float paths were also carrying integer streams (a checkpoint's integer tensors, the whole
 * numbers recovered from "float = reference + n * step" data, quantisation residuals), and lost to generic coders
 * there. This is the integer path of our own.
 *
 * How a stream is coded
 *   1. prediction, exact in 64-bit wrapping arithmetic, one rule for the stream, chosen by coded cost on a sample:
 *        0 none (values minus the smallest one)      1 (1-L)         2 (1-L)^2        3 (1-L)(1-U)
 *        4 (1-L)^2 (1-U)                             5 median of left, upper, left+upper-diagonal (LOCO-I)
 *        6 (1-U)                 L = the previous value, U = the value one row up (needs a row length)
 *      residuals are folded to unsigned (zigzag)
 *   2. token: a value below 16 is its own token; above, token = bit length and the two bits after the leading one
 *      (256 tokens cover 64 bits), the remaining bits are written as they are. A block whose values are all below
 *      256 may use the value itself as the token.
 *   3. context for the token, chosen per block by coded cost: none | bit length of the previous value | mean bit
 *      length of the previous value and the value one row up
 *   4. tokens: static 12-bit frequency tables per block and context, four interleaved rANS states in [2^15, 2^31),
 *      16-bit words
 *
 * Whole-number arithmetic only, including the encoder's choices (the cost table is a fixed-point log2 computed with
 * integers), so every compiler and CPU writes and reads the same bytes. Little-endian hosts.
 *
 * Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0; any commercial use needs a written licence (LICENSE.md).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define FDLI_API __declspec(dllexport)
#else
#define FDLI_API __attribute__((visibility("default")))
#endif

#define BLKV ((size_t)1 << 18)
#define SAMP ((size_t)1 << 16)   /* values of a sampled block that vote on the predictor */
#define NSAMP 4                  /* sampled blocks */
#define PB 12
#define PT (1u << PB)
#define NSYM 256
#define NCTX 16
#define RLOW (1u << 15)
#define HDR 48                   /* magic, version, width, signed, predictor, n, row length, minimum, blocks, 0, checksum of the values */
#define NPRED 7
#define PRED_RAW 255
#define VERSION 3                /* written; version 2 streams are still read */

static const uint8_t KH[NPRED] = {0, 1, 2, 1, 2, 0, 0}, KV[NPRED] = {0, 0, 0, 1, 1, 0, 1};
static const uint8_t NEEDS_ROWS[NPRED] = {0, 0, 0, 1, 1, 1, 1};

typedef struct { uint32_t xmax, rcp, bias; uint16_t cmpl, shift; } Enc;
typedef struct {                         /* the encoder's work area */
    uint8_t *tok, *dir, *nbl, *bits, *rans;
    uint32_t h[6][NCTX][NSYM];           /* [context mode + 3 * direct] */
    uint16_t F[NCTX][NSYM];
    Enc enc[NCTX][NSYM];
} Wk;

static uint32_t LG[PT + 1];
static uint8_t NBT[NSYM];                /* token -> bit length class (capped at 15) */
static uint8_t BL8[NSYM], TBR[NSYM], ZR[NSYM];   /* bit length of a byte; raw bits after a token; zeros */
static uint64_t TBASE[NSYM], IDB[NSYM];  /* value of a token with its raw bits zero; the identity */
static int tabs_ready;

/* Phase timers of the decoder, for research/intcoder/speed/prof_job.py. Built only with -DFDLI_PROF; one thread only.
   slots, nanoseconds: 0 work memory, 1 tables, 2 symbols of blocks without context and without raw bits, 3 without
   context with raw bits, 4 context = previous value, 5 context = previous and upper value, 6 values from residuals,
   7 checksum; 8..11 = the number of values behind slots 2..5; 12 raw bits (a pass of its own since the stepped decoder) */
#ifdef FDLI_PROF
#ifdef _WIN32
#include <windows.h>
static inline uint64_t prof_now(void) { LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f); return (uint64_t)((double)c.QuadPart * 1e9 / (double)f.QuadPart); }
#else
#include <time.h>
static inline uint64_t prof_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
#endif
static uint64_t PROF[16];
#define PROF_T(v) uint64_t v = prof_now()
#define PROF_ADD(k, t0) (PROF[k] += prof_now() - (t0))
#define PROF_CNT(k, n) (PROF[k] += (uint64_t)(n))
FDLI_API void fdli_prof(uint64_t *out, int reset) { if (out) memcpy(out, PROF, sizeof PROF); if (reset) memset(PROF, 0, sizeof PROF); }
#else
#define PROF_T(v) do { } while (0)
#define PROF_ADD(k, t0) do { } while (0)
#define PROF_CNT(k, n) do { } while (0)
#endif

static inline int bl64(uint64_t v) { return v ? 64 - __builtin_clzll(v) : 0; }
static inline int bl32(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }

static uint32_t ilog2fix(uint32_t x)                 /* log2(x) * 65536, rounded down, integers only */
{
    uint32_t n = 31u - (uint32_t)__builtin_clz(x), r = n << 16;
    uint64_t y = (uint64_t)x << (31 - n);
    for (int i = 15; i >= 0; i--) {
        y = (y * y) >> 31;
        if (y >> 32) { r |= 1u << i; y >>= 1; }
    }
    return r;
}

static void tabs_init(void)
{
    if (tabs_ready) return;
    for (uint32_t i = 1; i <= PT; i++) LG[i] = ilog2fix(i);
    for (int s = 0; s < NSYM; s++) {
        int n = s < 16 ? bl32((uint32_t)s) : 4 + ((s - 16) >> 2) + 1;
        NBT[s] = (uint8_t)(n > 15 ? 15 : n);
        BL8[s] = (uint8_t)bl32((uint32_t)s); IDB[s] = (uint64_t)s; ZR[s] = 0;
        if (s < 16) { TBASE[s] = (uint64_t)s; TBR[s] = 0; }
        else { int nn = 4 + ((s - 16) >> 2); TBR[s] = (uint8_t)(nn - 2); TBASE[s] = (uint64_t)1 << nn | (uint64_t)((s - 16) & 3) << (nn - 2); }
    }
    tabs_ready = 1;
}

/* counts -> frequencies that sum to PT, every used symbol at least 1 */
static void normalise(const uint32_t *cnt, uint32_t total, uint16_t *f)
{
    uint32_t sum = 0;
    int big = -1;
    for (int s = 0; s < NSYM; s++) {
        if (!cnt[s]) { f[s] = 0; continue; }
        uint64_t v = ((uint64_t)cnt[s] << PB) / total;
        if (!v) v = 1;
        f[s] = (uint16_t)v; sum += (uint32_t)v;
        if (big < 0 || cnt[s] > cnt[big]) big = s;
    }
    if (sum <= PT) { f[big] = (uint16_t)(f[big] + (PT - sum)); return; }
    uint32_t over = sum - PT;
    while (over) {
        int b = -1;
        for (int s = 0; s < NSYM; s++) if (f[s] > 1 && (b < 0 || f[s] > f[b])) b = s;
        uint32_t take = (uint32_t)f[b] - 1; if (take > over) take = over;
        f[b] = (uint16_t)(f[b] - take); over -= take;
    }
}

static uint64_t tokenise(const uint64_t *u, size_t m, uint8_t *tok, uint8_t *nbl, uint64_t *any)
{
    uint64_t raw = 0, mx = 0;
    for (size_t i = 0; i < m; i++) {
        uint64_t v = u[i]; mx |= v;
        if (v < 16) { tok[i] = (uint8_t)v; nbl[i] = (uint8_t)bl64(v); }
        else {
            int n = 63 - __builtin_clzll(v);
            tok[i] = (uint8_t)(16 + (n - 4) * 4 + (int)((v >> (n - 2)) & 3));
            nbl[i] = (uint8_t)(n + 1 > 15 ? 15 : n + 1);
            raw += (uint64_t)(n - 2);
        }
    }
    *any = mx; return raw;
}

/* the context of value i (i > 0) under mode 1 or 2 */
static inline unsigned ctx_of(const uint8_t *nbl, size_t i, size_t stride, int mode)
{
    unsigned k = nbl[i - 1];
    if (mode == 2) k = (k + (i >= stride ? nbl[i - stride] : 0u) + 1) >> 1;
    return k;
}

/* coded size of tokens with these counts under their own tables, tables included, in 1/65536 bit */
static uint64_t tables_cost(const uint32_t h[NCTX][NSYM])
{
    uint16_t f[NSYM];
    uint64_t c = 0;
    for (int k = 0; k < NCTX; k++) {
        uint32_t total = 0; int last = -1;
        for (int s = 0; s < NSYM; s++) if (h[k][s]) { total += h[k][s]; last = s; }
        if (!total) continue;
        normalise(h[k], total, f);
        uint64_t tb = 8;
        for (int s = 0; s <= last; s++) {
            if (!f[s]) { tb += 1; continue; }
            tb += 5 + (uint64_t)(bl32(f[s]) - 1);
            c += (uint64_t)h[k][s] * (((uint64_t)PB << 16) - LG[f[s]]);
        }
        c += tb << 16;
    }
    return c;
}

/* Tokens, bit lengths and the counts of every configuration of one block, in one pass; picks the cheapest.
   cfg = context mode | direct << 2. Leaves W->tok, W->dir, W->nbl and W->h for encode_block. */
static uint64_t choose_block(Wk *W, const uint64_t *u, size_t m, size_t stride, int *cfg, int v3)
{
    uint64_t any, raw = tokenise(u, m, W->tok, W->nbl, &any), best = ~(uint64_t)0;
    int direct = any < 256, nm = (stride && stride < m) ? 3 : 2;
    const uint8_t *tok = W->tok, *nbl = W->nbl;
    memset(W->h, 0, direct ? sizeof W->h : sizeof W->h / 2);
    if (direct) for (size_t i = 0; i < m; i++) W->dir[i] = (uint8_t)u[i];
    size_t q = v3 ? (m + 3) / 4 : m + 1, s = 0;        /* s: the step of value i inside its lane (version 2: one lane) */
    for (size_t i = 0; i < m; i++, s++) {
        if (s == q) s = 0;
        unsigned c1 = s ? nbl[i - 1] : 0, c2 = (s && nm == 3) ? (c1 + (s >= stride ? nbl[i - stride] : 0u) + 1) >> 1 : 0, t = tok[i];
        W->h[0][0][t]++; W->h[1][c1][t]++;
        if (nm == 3) W->h[2][c2][t]++;
        if (direct) {
            unsigned d = W->dir[i];
            W->h[3][0][d]++; W->h[4][c1][d]++;
            if (nm == 3) W->h[5][c2][d]++;
        }
    }
    for (int mode = 0; mode < nm; mode++) {
        uint64_t c = tables_cost(W->h[mode]) + (raw << 16);
        if (c < best) { best = c; *cfg = mode; }
        if (direct) {
            c = tables_cost(W->h[3 + mode]);
            if (c < best) { best = c; *cfg = mode | 4; }
        }
    }
    return best + ((uint64_t)(8 * 11) << 16);
}

typedef struct { uint8_t *p; uint64_t acc; int nb; } BW;
static inline void bw_put(BW *w, uint64_t v, int n)        /* n <= 32 */
{
    w->acc |= v << w->nb; w->nb += n;
    if (w->nb >= 32) { uint32_t t = (uint32_t)w->acc; memcpy(w->p, &t, 4); w->p += 4; w->acc >>= 32; w->nb -= 32; }
}
static inline uint8_t *bw_end(BW *w)
{
    while (w->nb > 0) { *w->p++ = (uint8_t)w->acc; w->acc >>= 8; w->nb -= 8; }
    return w->p;
}
static inline void wr32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static inline void wr64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static inline uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static uint64_t hash64(const uint8_t *p, size_t len)          /* checksum of the original bytes; a wrong raw bit cannot pass unnoticed */
{
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)len, v;
    for (; len >= 8; p += 8, len -= 8) { memcpy(&v, p, 8); h = (h ^ v) * 0x9E3779B97F4A7C15ull; h ^= h >> 29; }
    v = 0; memcpy(&v, p, len);
    h = (h ^ v) * 0xBF58476D1CE4E5B9ull; h ^= h >> 32; h *= 0x94D049BB133111EBull; return h ^ (h >> 29);
}

/* stream version 3: the same kind of checksum in four independent lanes of 8 bytes (32 bytes a round), so the four
   multiply chains run side by side; it can be fed in pieces of any multiple of 32 bytes, then the tail */
#define HK 0x9E3779B97F4A7C15ull
typedef struct { uint64_t h[4]; } H4;
static void h4_init(H4 *H, uint64_t len)
{
    H->h[0] = HK ^ len; H->h[1] = 0xC2B2AE3D27D4EB4Full ^ len; H->h[2] = 0x165667B19E3779F9ull ^ len; H->h[3] = 0x27D4EB2F165667C5ull ^ len;
}
static void h4_run(H4 *H, const uint8_t *p, size_t len)     /* len: a multiple of 32 */
{
    uint64_t a = H->h[0], b = H->h[1], c = H->h[2], d = H->h[3], v0, v1, v2, v3;
    for (; len >= 32; p += 32, len -= 32) {
        memcpy(&v0, p, 8); memcpy(&v1, p + 8, 8); memcpy(&v2, p + 16, 8); memcpy(&v3, p + 24, 8);
        a = (a ^ v0) * HK; b = (b ^ v1) * HK; c = (c ^ v2) * HK; d = (d ^ v3) * HK;
        a ^= a >> 29; b ^= b >> 29; c ^= c >> 29; d ^= d >> 29;
    }
    H->h[0] = a; H->h[1] = b; H->h[2] = c; H->h[3] = d;
}
static uint64_t h4_end(H4 *H, const uint8_t *p, size_t len)  /* the last len < 32 bytes */
{
    uint64_t v; int j = 0;
    for (; len >= 8; p += 8, len -= 8, j++) { memcpy(&v, p, 8); H->h[j] = (H->h[j] ^ v) * HK; H->h[j] ^= H->h[j] >> 29; }
    v = 0; memcpy(&v, p, len);
    uint64_t h = H->h[0];
    for (j = 1; j < 4; j++) { h = (h ^ H->h[j]) * HK; h ^= h >> 29; }
    h = (h ^ v) * 0xBF58476D1CE4E5B9ull; h ^= h >> 32; h *= 0x94D049BB133111EBull; return h ^ (h >> 29);
}
static uint64_t hash4(const uint8_t *p, size_t len)
{
    H4 H; h4_init(&H, len); size_t a = len & ~(size_t)31;
    h4_run(&H, p, a); return h4_end(&H, p + a, len - a);
}
static uint64_t hash_v(int ver, const uint8_t *p, size_t len) { return ver >= 3 ? hash4(p, len) : hash64(p, len); }

/* stream version 3, blocks with a context: lane j of the four rANS states holds the values j*q .. j*q+len_j-1 of the
   block (q = ceil(m / 4)); the context of a value is taken from its own lane only, so the four lanes decode as four
   independent chains. ctx3: the context of value i at step s of its lane. */
static inline void lanes(size_t m, size_t *q, size_t L[4])
{
    *q = (m + 3) / 4;
    for (int j = 0; j < 4; j++) L[j] = m > (size_t)j * *q ? (m - (size_t)j * *q < *q ? m - (size_t)j * *q : *q) : 0;
}
static inline unsigned ctx3(const uint8_t *nbl, size_t i, size_t s, size_t stride, int mode)
{
    if (!s) return 0;
    unsigned k = nbl[i - 1];
    if (mode == 2) k = (k + (s >= stride ? nbl[i - stride] : 0u) + 1) >> 1;
    return k;
}

/* block: flags u8, context mask u16, bit-stream bytes u32, rANS bytes u32 | bit stream (tables, raw bits) | rANS.
   Call right after choose_block() on the same block. */
static size_t encode_block(Wk *W, const uint64_t *u, size_t m, size_t stride, int cfg, uint8_t *out, size_t cap, int v3)
{
    int mode = cfg & 3, direct = cfg >> 2;
    const uint8_t *sym = direct ? W->dir : W->tok, *nbl = W->nbl;
    const uint32_t (*h)[NSYM] = W->h[mode + 3 * direct];
    BW bw = {W->bits, 0, 0};
    unsigned mask = 0;
    for (int k = 0; k < NCTX; k++) {
        uint32_t total = 0; int last = -1;
        for (int s = 0; s < NSYM; s++) if (h[k][s]) { total += h[k][s]; last = s; }
        if (!total) continue;
        mask |= 1u << k;
        normalise(h[k], total, W->F[k]);
        uint32_t acc = 0;
        bw_put(&bw, (uint64_t)last, 8);
        for (int s = 0; s <= last; s++) {
            uint32_t f = W->F[k][s];
            if (!f) { bw_put(&bw, 0, 1); continue; }
            int L = bl32(f);
            bw_put(&bw, 1, 1); bw_put(&bw, (uint64_t)L, 4); bw_put(&bw, f & ((1u << (L - 1)) - 1), L - 1);
            Enc *e = &W->enc[k][s];
            e->xmax = f << 19; e->cmpl = (uint16_t)(PT - f);
            if (f < 2) { e->rcp = ~0u; e->shift = 0; e->bias = acc + PT - 1; }
            else {
                uint32_t sh = 0;
                while (f > (1u << sh)) sh++;
                e->rcp = (uint32_t)((((uint64_t)1 << (sh + 31)) + f - 1) / f); e->shift = (uint16_t)(sh - 1); e->bias = acc;
            }
            acc += f;
        }
    }
    if (!direct)
        for (size_t i = 0; i < m; i++) {
            uint64_t v = u[i];
            if (v < 16) continue;
            int r = 63 - __builtin_clzll(v) - 2;
            uint64_t low = v & (((uint64_t)1 << r) - 1);
            if (r > 31) { bw_put(&bw, low & 0x7FFFFFFFu, 31); bw_put(&bw, low >> 31, r - 31); }
            else bw_put(&bw, low, r);
        }
    size_t blen = (size_t)(bw_end(&bw) - W->bits);
    size_t rcap = 2 * m + 64;
    uint8_t *wend = W->rans + rcap, *wp = wend;
    uint32_t x[4] = {RLOW, RLOW, RLOW, RLOW};
#define RENC(J, K, SY) { const Enc *e = &W->enc[K][SY]; uint32_t xi = x[J];                                    \
        if (xi >= e->xmax) { uint16_t t = (uint16_t)xi; wp -= 2; memcpy(wp, &t, 2); xi >>= 16; }                    \
        uint32_t q_ = (uint32_t)(((uint64_t)xi * e->rcp) >> 32) >> e->shift; x[J] = xi + e->bias + q_ * e->cmpl; }
    if (mode && v3) {                                    /* the exact reverse of the decoder's order: steps, lanes in turn */
        size_t q, L[4]; lanes(m, &q, L);
        for (size_t s = q; s-- > 0;)
            for (int j = 4; j-- > 0;) {
                if (s >= L[j]) continue;
                size_t i = (size_t)j * q + s;
                RENC(j, ctx3(nbl, i, s, stride, mode), sym[i])
            }
    } else
        for (size_t i = m; i-- > 0;) {
            unsigned k = (mode && i) ? ctx_of(nbl, i, stride, mode) : 0;
            RENC(i & 3, k, sym[i])
        }
#undef RENC
    size_t rlen = 16 + (size_t)(wend - wp), need = 11 + blen + rlen;
    if (need > cap) return 0;
    out[0] = (uint8_t)cfg; out[1] = (uint8_t)mask; out[2] = (uint8_t)(mask >> 8);
    wr32(out + 3, (uint32_t)blen); wr32(out + 7, (uint32_t)rlen);
    memcpy(out + 11, W->bits, blen);
    for (int j = 0; j < 4; j++) wr32(out + 11 + blen + 4 * (size_t)j, x[j]);
    memcpy(out + 11 + blen + 16, wp, (size_t)(wend - wp));
    return need;
}

/* ---- decoding ----------------------------------------------------------------------------------------------------
   A block is decoded in steps of CH values, each step in three passes that stay inside the first-level cache:
   symbols (the rANS states and nothing else), raw bits (their positions are a running sum, so the reads do not wait
   for one another), then the caller turns the residuals into values. With a context, the table of a symbol is
   chosen by the class of the value before it; that class is read from a byte table of its own (CN), so the only
   thing one symbol waits for from the previous one is a single load. */
#define CH 1024

typedef struct {
    uint32_t D[NCTX * PT];               /* symbol | (frequency - 1) << 8 | (slot - start) << 20, at context << 12 | slot */
    uint8_t CN[NCTX * PT];               /* bit-length class of that symbol: the context it hands to the next value */
    unsigned dirty;                      /* contexts whose tables are not known to be zero */
    uint8_t *clsbuf, *cls, *up;          /* context from the row above: the classes of the block; up[i] = the class one row up */
    uint8_t *tb;                         /* version 3, blocks with a context: the symbols of the whole block (lanes) */
    const uint8_t *bs, *rp, *rend;       /* the block: bit stream, rANS words */
    const uint8_t *RB;
    uint64_t bitpos, bitlim;
    uint32_t x[4];
    size_t done, m;
    unsigned k;
    int mode, rmax, konst, lowent, quart;
} Dk;

/* reads the tables of a block and sets the states; 0, -1 = damaged, -9 = no memory */
static int blk_begin(Dk *S, const uint8_t *in, size_t len, size_t m, size_t stride, int ver)
{
    if (len < 11 + 16) return -1;
    int cfg = in[0], mode = cfg & 3, direct = cfg >> 2;
    unsigned mask = in[1] | (unsigned)in[2] << 8;
    size_t blen = rd32(in + 3), rlen = rd32(in + 7);
    if (cfg > 7 || mode > 2 || (mode == 2 && !stride) || blen > len - 11 || rlen != len - 11 - blen || rlen < 16) return -1;
    if (mode == 0 && !(mask & 1)) return -1;
    const uint8_t *bs = in + 11, *NB = direct ? BL8 : NBT, *RB = direct ? ZR : TBR;
    uint64_t pos = 0, lim = (uint64_t)blen * 8;      /* 8 bytes may be read at any position up to lim + 64: the rANS part follows */
    int rmax = 0;
    for (int k = 0; k < NCTX; k++) {
        uint32_t *D = S->D + ((size_t)k << PB); uint8_t *CN = S->CN + ((size_t)k << PB);
        if (!(mask >> k & 1)) {                      /* an unused context decodes to nothing harmful */
            if (mode && (S->dirty >> k & 1)) { memset(D, 0, PT * 4); memset(CN, 0, PT); S->dirty &= ~(1u << k); }
            continue;
        }
        S->dirty |= 1u << k;
        if (pos + 8 > lim) return -1;
        uint64_t wv; memcpy(&wv, bs + (pos >> 3), 8);
        int last = (int)((wv >> (pos & 7)) & 255); pos += 8;
        uint32_t acc = 0;
        for (int s = 0; s <= last; s++) {
            memcpy(&wv, bs + (pos >> 3), 8); wv >>= pos & 7;
            if (!(wv & 1)) { if (++pos > lim) return -1; continue; }
            int L = (int)(wv >> 1 & 15);
            if (L < 1 || L > 13) return -1;
            uint32_t f = (1u << (L - 1)) | ((uint32_t)(wv >> 5) & ((1u << (L - 1)) - 1));
            pos += 4 + (uint64_t)L;
            if (pos > lim || f > PT - acc) return -1;
            uint32_t base = (uint32_t)s | (f - 1) << 8;
            for (uint32_t j = 0; j < f; j++) D[acc + j] = base | j << 20;
            memset(CN + acc, NB[s], f);
            acc += f;
            if (RB[s] > rmax) rmax = RB[s];
        }
        if (acc != PT) return -1;
    }
    if (mode == 2 && !S->clsbuf) {
        size_t pre = stride < BLKV ? stride : BLKV;
        S->clsbuf = (uint8_t *)calloc(pre + BLKV, 1);
        if (!S->clsbuf) return -9;
        S->cls = S->clsbuf + pre; S->up = S->clsbuf;
    }
    S->quart = ver >= 3 && mode;
    if (S->quart && !S->tb && !(S->tb = (uint8_t *)malloc(BLKV))) return -9;
    S->bs = bs; S->bitpos = pos; S->bitlim = lim; S->RB = RB;
    S->rp = bs + blen; S->rend = S->rp + rlen;
    for (int j = 0; j < 4; j++) { S->x[j] = rd32(S->rp); S->rp += 4; }
    S->mode = mode; S->rmax = rmax; S->done = 0; S->m = m; S->k = 0;
    S->konst = mode == 0 && rmax == 0 && ((S->D[0] >> 8) & (PT - 1)) == PT - 1;   /* one token with the whole range: nothing was coded */
    S->lowent = mode == 0 && rlen * 8 < m;           /* under a bit a symbol: refills are rare, a predicted branch is cheaper */
    return 0;
}

/* one rANS symbol from state X with the table entry at Q; the refill without a branch (two bytes are always readable) */
#define RDEC(X, Q) t = D[Q]; X = (((t >> 8) & (PT - 1)) + 1) * (X >> PB) + (t >> 20);
#define RFILL(X) { uint32_t m_ = (uint32_t)0 - (uint32_t)(X < RLOW); uint16_t w_; memcpy(&w_, rp, 2); X = (X << (16 & m_)) | (w_ & m_); rp += 2 & m_; }
#define RFILL_BR(X) if (X < RLOW) { uint16_t w_; memcpy(&w_, rp, 2); rp += 2; X = (X << 16) | w_; }
#define SYM0(X, J) RDEC(X, X & (PT - 1)) RFILL(X) tok[i + J] = (uint8_t)t;
#define SYM0B(X, J) RDEC(X, X & (PT - 1)) RFILL_BR(X) tok[i + J] = (uint8_t)t;
#define SYM1(X, J) { size_t q_ = k << PB | (X & (PT - 1)); k = CN[q_]; RDEC(X, q_) RFILL(X) tok[i + J] = (uint8_t)t; }
#define SYM2(X, J) { size_t q_ = k << PB | (X & (PT - 1)), c_ = CN[q_]; cls[i + J] = (uint8_t)c_; k = (c_ + up[i + J + 1] + 1) >> 1; RDEC(X, q_) RFILL(X) tok[i + J] = (uint8_t)t; }

/* version 3, a block with a context: all its symbols, lane by lane in steps (see lanes()); 0 or -1 = damaged */
#define LQ1(X, K, TP) { size_t q_ = K << PB | (X & (PT - 1)); K = CN[q_]; RDEC(X, q_) RFILL(X) TP[s] = (uint8_t)t; }
#define LQ2(X, K, TP, CP, UP) { size_t q_ = K << PB | (X & (PT - 1)); unsigned c_ = CN[q_]; CP[s] = (uint8_t)c_;      \
        K = (c_ + (UP) + 1) >> 1; RDEC(X, q_) RFILL(X) TP[s] = (uint8_t)t; }
static int sym_lanes(Dk *S, size_t stride)
{
    const uint32_t *D = S->D; const uint8_t *CN = S->CN, *rp = S->rp, *rend = S->rend;
    size_t m = S->m, q, L[4]; lanes(m, &q, L);
    uint8_t *tk = S->tb, *t0 = tk, *t1 = tk + q, *t2 = tk + 2 * q, *t3 = tk + 3 * q;
    uint32_t x0 = S->x[0], x1 = S->x[1], x2 = S->x[2], x3 = S->x[3], t;
    size_t k0 = 0, k1 = 0, k2 = 0, k3 = 0, s = 0, end = L[3];
    PROF_T(p0);
    if (S->mode == 1)
        for (; s < end && rend - rp >= 8; s++) { LQ1(x0, k0, t0) LQ1(x1, k1, t1) LQ1(x2, k2, t2) LQ1(x3, k3, t3) }
    else {
        uint8_t *c = S->cls, *c0 = c, *c1 = c + q, *c2 = c + 2 * q, *c3 = c + 3 * q;
        size_t e1 = stride - 1 < end ? stride - 1 : end;            /* steps whose next value has no value one row up */
        for (; s < e1 && rend - rp >= 8; s++) { LQ2(x0, k0, t0, c0, 0u) LQ2(x1, k1, t1, c1, 0u) LQ2(x2, k2, t2, c2, 0u) LQ2(x3, k3, t3, c3, 0u) }
        if (s == e1)
            for (; s < end && rend - rp >= 8; s++) {
                size_t r = s + 1 - stride;
                LQ2(x0, k0, t0, c0, c0[r]) LQ2(x1, k1, t1, c1, c1[r]) LQ2(x2, k2, t2, c2, c2[r]) LQ2(x3, k3, t3, c3, c3[r])
            }
    }
    uint32_t X[4] = {x0, x1, x2, x3}; size_t K[4] = {k0, k1, k2, k3};
    for (; s < q; s++)                                               /* the end of the lanes: every read checked */
        for (int j = 0; j < 4; j++) {
            if (s >= L[j]) continue;
            size_t i = (size_t)j * q + s, qq = K[j] << PB | (X[j] & (PT - 1));
            uint32_t xi = X[j]; t = D[qq]; xi = (((t >> 8) & (PT - 1)) + 1) * (xi >> PB) + (t >> 20);
            if (xi < RLOW) { if (rend - rp < 2) return -1; uint16_t w16; memcpy(&w16, rp, 2); rp += 2; xi = (xi << 16) | w16; }
            X[j] = xi; tk[i] = (uint8_t)t;
            unsigned cc = CN[qq];
            if (S->mode == 1) K[j] = cc;
            else { S->cls[i] = (uint8_t)cc; K[j] = (cc + (s + 1 >= stride ? S->cls[i + 1 - stride] : 0u) + 1) >> 1; }
        }
    for (int j = 0; j < 4; j++) S->x[j] = X[j];
    S->rp = rp;
    PROF_ADD(3 + S->mode, p0); PROF_CNT(9 + S->mode, m);
    return 0;
}

/* the next cnt values of the block as folded residuals in u (tok: scratch of cnt bytes); 0 or -1 = damaged */
static int blk_run(Dk *S, uint8_t *tok, uint64_t *u, size_t cnt)
{
    size_t i = 0;
    if (S->quart) tok = S->tb + S->done;                 /* the symbols are decoded already (sym_lanes) */
    else {
        const uint32_t *D = S->D; const uint8_t *CN = S->CN, *rp = S->rp, *rend = S->rend;
        uint32_t x0 = S->x[0], x1 = S->x[1], x2 = S->x[2], x3 = S->x[3], t;
        size_t k = S->k;
        PROF_T(p0);
        if (S->konst) { memset(tok, (int)(D[0] & 255), cnt); i = cnt; }
        else if (S->mode == 0) {                         /* no context: the four states are independent */
            if (S->lowent) for (; i + 4 <= cnt && rend - rp >= 8; i += 4) { SYM0B(x0, 0) SYM0B(x1, 1) SYM0B(x2, 2) SYM0B(x3, 3) }
            else for (; i + 4 <= cnt && rend - rp >= 8; i += 4) { SYM0(x0, 0) SYM0(x1, 1) SYM0(x2, 2) SYM0(x3, 3) }
        } else if (S->mode == 1) {
            for (; i + 4 <= cnt && rend - rp >= 8; i += 4) { SYM1(x0, 0) SYM1(x1, 1) SYM1(x2, 2) SYM1(x3, 3) }
        } else {
            uint8_t *cls = S->cls + S->done; const uint8_t *up = S->up + S->done;
            for (; i + 4 <= cnt && rend - rp >= 8; i += 4) { SYM2(x0, 0) SYM2(x1, 1) SYM2(x2, 2) SYM2(x3, 3) }
        }
        S->x[0] = x0; S->x[1] = x1; S->x[2] = x2; S->x[3] = x3;
        for (; i < cnt; i++) {                           /* the end of the block: every read checked */
            uint32_t xi = S->x[i & 3]; size_t q = k << PB | (xi & (PT - 1));
            t = D[q]; xi = (((t >> 8) & (PT - 1)) + 1) * (xi >> PB) + (t >> 20);
            if (xi < RLOW) {
                if (rend - rp < 2) return -1;
                uint16_t w16; memcpy(&w16, rp, 2); rp += 2; xi = (xi << 16) | w16;
            }
            S->x[i & 3] = xi; tok[i] = (uint8_t)t;
            if (S->mode == 1) k = CN[q];
            else if (S->mode == 2) { size_t b = S->done + i, c = CN[q]; S->cls[b] = (uint8_t)c; k = (c + S->up[b + 1] + 1) >> 1; }
        }
        S->rp = rp; S->k = (unsigned)k;
        PROF_ADD(S->mode ? 3 + S->mode : S->rmax ? 3 : 2, p0); PROF_CNT(S->mode ? 9 + S->mode : S->rmax ? 9 : 8, cnt);
    }
    S->done += cnt;
    PROF_T(p1);
    if (S->rmax == 0) for (i = 0; i < cnt; i++) u[i] = tok[i];          /* without raw bits a token is the value */
    else {
        const uint8_t *RB = S->RB, *bs = S->bs;
        uint64_t pos = S->bitpos, lim = S->bitlim;
        if (S->rmax <= 56 && pos + (uint64_t)cnt * (uint64_t)S->rmax <= lim)   /* cannot run past the bit stream: no checks */
            for (i = 0; i < cnt; i++) {
                unsigned s = tok[i], nb = RB[s]; uint64_t w; memcpy(&w, bs + (pos >> 3), 8);
                u[i] = TBASE[s] | ((w >> (pos & 7)) & (((uint64_t)1 << nb) - 1)); pos += nb;
            }
        else
            for (i = 0; i < cnt; i++) {
                unsigned s = tok[i], nb = RB[s]; uint64_t w, v;
                if (pos + nb > lim) return -1;
                memcpy(&w, bs + (pos >> 3), 8);
                v = (w >> (pos & 7)) & (((uint64_t)1 << (nb > 32 ? 32 : nb)) - 1);
                if (nb > 32) { memcpy(&w, bs + ((pos + 32) >> 3), 8); v |= ((w >> (pos & 7)) & (((uint64_t)1 << (nb - 32)) - 1)) << 32; }
                u[i] = TBASE[s] | v; pos += nb;
            }
        S->bitpos = pos;
    }
    PROF_ADD(12, p1);
    return 0;
}

static int blk_end(const Dk *S)
{
    return (S->done != S->m || S->rp != S->rend || S->x[0] != RLOW || S->x[1] != RLOW || S->x[2] != RLOW || S->x[3] != RLOW) ? -1 : 0;
}

static inline uint64_t med(uint64_t a, uint64_t b, uint64_t c)       /* LOCO-I median, without branches */
{
    int64_t sa = (int64_t)a, sb = (int64_t)b, sc = (int64_t)c;
    uint64_t lt = (uint64_t)0 - (uint64_t)(sa < sb), lo = (a & lt) | (b & ~lt), hi = (b & lt) | (a & ~lt);
    uint64_t r = a + b - c, m1 = (uint64_t)0 - (uint64_t)(sc <= (int64_t)lo), m2 = (uint64_t)0 - (uint64_t)(sc >= (int64_t)hi);
    r = (r & ~m1) | (hi & m1);
    return (r & ~m2) | (lo & m2);
}
static inline uint64_t zig(uint64_t r) { return (r << 1) ^ (uint64_t)((int64_t)r >> 63); }
static inline uint64_t unzig(uint64_t z) { return (z >> 1) ^ (0 - (z & 1)); }

/* x -> folded residuals of predictor p (p != 0), in place: every step reads only values at lower indices */
static void residuals(uint64_t *x, size_t n, size_t s, int p)
{
    if (p == 5) {
        for (size_t i = n; i-- > 0;) {
            uint64_t a = i ? x[i - 1] : 0, pr = a;
            if (i >= s) pr = med(a, x[i - s], i > s ? x[i - s - 1] : 0);
            x[i] = zig(x[i] - pr);
        }
        return;
    }
    for (int k = 0; k < KH[p]; k++) for (size_t i = n; i-- > 1;) x[i] -= x[i - 1];
    for (int k = 0; k < KV[p]; k++) for (size_t i = n; i-- > s;) x[i] -= x[i - s];
    for (size_t i = 0; i < n; i++) x[i] = zig(x[i]);
}

#define XV(v) ((((uint64_t)(v)) ^ sb) - sb)                        /* a stored value as the 64-bit number the encoder saw */
#define GZ(j) ((size_t)(j) <= i ? XV(d[i - (j)]) : (uint64_t)0)       /* j values back, or 0 before the start */

/* Values a .. a+m-1 from their folded residuals u, written straight into the output. Earlier values are read back
   from the output; the closed forms below are the polynomial predictors with zeros before the start, which is what
   the encoder's passes compute. sb = the sign bit of the type when it is signed and narrower than 64 bits, else 0. */
#define RECON(NAME, UT)                                                                                              \
static void NAME(void *dst, const uint64_t *u, size_t a, size_t m, size_t s, int p, uint64_t sb, uint64_t mn)        \
{                                                                                                                    \
    typedef UT __attribute__((aligned(1), may_alias)) T;                                                             \
    T *d = (T *)dst;                                                                                                 \
    size_t i = a, e = a + m, safe = s + 2;                                                                           \
    if (p == 0) { for (; i < e; i++) d[i] = (UT)(u[i - a] + mn); return; }                                           \
    for (; i < e && i < safe; i++) {                             /* the first values: some neighbours do not exist */\
        uint64_t pr;                                                                                                 \
        switch (p) {                                                                                                 \
        case 1: pr = GZ(1); break;                                                                                   \
        case 2: pr = 2 * GZ(1) - GZ(2); break;                                                                       \
        case 3: pr = GZ(1) + GZ(s) - GZ(s + 1); break;                                                               \
        case 4: pr = 2 * GZ(1) - GZ(2) + GZ(s) - 2 * GZ(s + 1) + GZ(s + 2); break;                                   \
        case 5: pr = GZ(1); if (i >= s) pr = med(pr, XV(d[i - s]), i > s ? XV(d[i - s - 1]) : 0); break;             \
        default: pr = GZ(s); break;                                                                                  \
        }                                                                                                            \
        d[i] = (UT)(unzig(u[i - a]) + pr);                                                                           \
    }                                                                                                                \
    if (i >= e) return;                                                                                              \
    uint64_t l1 = XV(d[i - 1]), l2 = XV(d[i - 2]);                                                                   \
    if (p == 1) for (; i < e; i++) { l1 += unzig(u[i - a]); d[i] = (UT)l1; }                                         \
    else if (p == 2) for (; i < e; i++) { uint64_t v = unzig(u[i - a]) + 2 * l1 - l2; l2 = l1; l1 = v; d[i] = (UT)v; } \
    else if (p == 3) for (; i < e; i++) { l1 += unzig(u[i - a]) + (uint64_t)d[i - s] - (uint64_t)d[i - s - 1]; d[i] = (UT)l1; } \
    else if (p == 4) for (; i < e; i++) {                                                                            \
        uint64_t v = unzig(u[i - a]) + 2 * l1 - l2 + (uint64_t)d[i - s] - 2 * (uint64_t)d[i - s - 1] + (uint64_t)d[i - s - 2]; \
        l2 = l1; l1 = v; d[i] = (UT)v; }                                                                             \
    else if (p == 5) for (; i < e; i++) { l1 = unzig(u[i - a]) + med(l1, XV(d[i - s]), XV(d[i - s - 1])); d[i] = (UT)l1; l1 = XV((UT)l1); } \
    else for (; i < e; i++) d[i] = (UT)(unzig(u[i - a]) + (uint64_t)d[i - s]);                                        \
}
RECON(recon8, uint8_t)
RECON(recon16, uint16_t)
RECON(recon32, uint32_t)
RECON(recon64, uint64_t)

static Wk *wk_new(void)
{
    Wk *W = (Wk *)calloc(1, sizeof(Wk));
    if (!W) return NULL;
    W->tok = (uint8_t *)malloc(3 * BLKV); W->bits = (uint8_t *)malloc(8 * BLKV + NCTX * NSYM * 2 + 64); W->rans = (uint8_t *)malloc(2 * BLKV + 64);
    if (!W->tok || !W->bits || !W->rans) { free(W->tok); free(W->bits); free(W->rans); free(W); return NULL; }
    W->dir = W->tok + BLKV; W->nbl = W->dir + BLKV;
    return W;
}
static void wk_free(Wk *W) { if (W) { free(W->tok); free(W->bits); free(W->rans); free(W); } }

FDLI_API size_t fdli_bound(size_t n, int w) { return HDR + n * (size_t)w + 64; }

static size_t store_raw(const void *src, size_t n, int w, int sgn, uint8_t *o, size_t cap, int ver)
{
    if (cap < HDR + n * (size_t)w) return 0;
    memset(o, 0, HDR); memcpy(o, "FDLI", 4);
    o[4] = (uint8_t)ver; o[5] = (uint8_t)w; o[6] = (uint8_t)sgn; o[7] = PRED_RAW; wr64(o + 8, n); wr64(o + 40, hash_v(ver, (const uint8_t *)src, n * (size_t)w));
    memcpy(o + HDR, src, n * (size_t)w);
    return HDR + n * (size_t)w;
}

/* cost of predictor p on a few windows of the stream, in 1/65536 bit. A window is preceded by as many values as the
   predictor looks back, so its residuals are the ones the whole stream would have. */
static uint64_t sample_cost(Wk *W, const uint64_t *x, size_t n, size_t stride, int p, uint64_t mn, uint64_t *tmp, int v3)
{
    size_t nblk = (n + BLKV - 1) / BLKV, ns = nblk < NSAMP ? nblk : NSAMP;
    size_t pad = p == 0 ? 0 : p == 5 ? stride + 1 : (size_t)KH[p] + (size_t)KV[p] * stride;
    uint64_t c = 0;
    if (v3) { size_t k = (n + SAMP - 1) / SAMP; ns = k < NSAMP ? k : NSAMP; }   /* version 3: windows spread over the whole stream */
    for (size_t j = 0; j < ns; j++) {
        size_t b = ns > 1 ? j * (nblk - 1) / (ns - 1) : 0, a = b * BLKV, m = n - a < SAMP ? n - a : SAMP;
        if (v3) { m = n < SAMP ? n : SAMP; a = ns > 1 ? j * (n - m) / (ns - 1) : 0; }
        size_t start = a > pad ? a - pad : 0, len = a + m - start;
        int cfg;
        if (p == 0) for (size_t i = 0; i < len; i++) tmp[i] = x[start + i] - mn;
        else { memcpy(tmp, x + start, len * 8); residuals(tmp, len, stride, p); }
        c += choose_block(W, tmp + (a - start), m, stride, &cfg, v3);
    }
    return c;
}

/* -> bytes written, 0 on failure (bad arguments, no memory, cap below fdli_bound). ver: the stream version to write,
   2 or 3 (2 only to test that old streams still decode) */
FDLI_API size_t fdli_encode_v(const void *src, size_t n, int w, int is_signed, size_t stride, void *out, size_t cap, int ver)
{
    if ((w != 1 && w != 2 && w != 4 && w != 8) || cap < fdli_bound(n, w) || (ver != 2 && ver != 3)) return 0;
    int v3 = ver >= 3;
    tabs_init();
    uint8_t *o = (uint8_t *)out;
    if (stride >= n) stride = 0;
    size_t nblk = (n + BLKV - 1) / BLKV;
    uint64_t *x = (uint64_t *)malloc((n + 1) * 8), *tmp = (uint64_t *)malloc((SAMP + stride + 8) * 8);
    Wk *W = wk_new();
    size_t res = 0;
    if (!x || !tmp || !W) goto done;
    const uint8_t *sp = (const uint8_t *)src;
    if (w == 1) { if (is_signed) for (size_t i = 0; i < n; i++) x[i] = (uint64_t)(int64_t)(int8_t)sp[i]; else for (size_t i = 0; i < n; i++) x[i] = sp[i]; }
    else if (w == 2) for (size_t i = 0; i < n; i++) { uint16_t t; memcpy(&t, sp + 2 * i, 2); x[i] = is_signed ? (uint64_t)(int64_t)(int16_t)t : t; }
    else if (w == 4) for (size_t i = 0; i < n; i++) { uint32_t t; memcpy(&t, sp + 4 * i, 4); x[i] = is_signed ? (uint64_t)(int64_t)(int32_t)t : t; }
    else memcpy(x, sp, n * 8);
    int64_t mn = n ? (int64_t)x[0] : 0;
    for (size_t i = 1; i < n; i++) if ((int64_t)x[i] < mn) mn = (int64_t)x[i];
    uint64_t bestc = ~(uint64_t)0; int bp = 0;
    for (int p = 0; p < NPRED && n; p++) {
        if (NEEDS_ROWS[p] && !stride) continue;
        uint64_t c = sample_cost(W, x, n, stride, p, (uint64_t)mn, tmp, v3);
        if (c < bestc) { bestc = c; bp = p; }
    }
    if (bp == 0) for (size_t i = 0; i < n; i++) x[i] -= (uint64_t)mn;
    else residuals(x, n, stride, bp);
    memset(o, 0, HDR); memcpy(o, "FDLI", 4);
    o[4] = (uint8_t)ver; o[5] = (uint8_t)w; o[6] = (uint8_t)is_signed; o[7] = (uint8_t)bp;
    wr64(o + 8, n); wr64(o + 16, stride); wr64(o + 24, (uint64_t)mn); wr32(o + 32, (uint32_t)nblk); wr64(o + 40, hash_v(ver, sp, n * (size_t)w));
    size_t pos = HDR + 4 * nblk, lim = HDR + n * (size_t)w;      /* at or above the raw size: stored raw instead */
    int ok = 1;
    for (size_t b = 0; b < nblk && ok; b++) {
        size_t a = b * BLKV, m = n - a < BLKV ? n - a : BLKV; int cfg;
        choose_block(W, x + a, m, stride, &cfg, v3);
        size_t l = pos < lim ? encode_block(W, x + a, m, stride, cfg, o + pos, lim - pos, v3) : 0;
        if (!l) { ok = 0; break; }
        wr32(o + HDR + 4 * b, (uint32_t)l); pos += l;
    }
    res = ok ? pos : store_raw(src, n, w, is_signed, o, cap, ver);
done:
    free(x); free(tmp); wk_free(W);
    return res;
}
FDLI_API size_t fdli_encode(const void *src, size_t n, int w, int is_signed, size_t stride, void *out, size_t cap)
{
    return fdli_encode_v(src, n, w, is_signed, stride, out, cap, VERSION);
}

/* fills the static tables; called once when the library is loaded, so that no two threads fill them at once */
FDLI_API void fdli_init(void) { tabs_init(); }

/* 0 = decoded; negative = the stream is damaged or does not match n and w */
FDLI_API int fdli_decode(const void *in, size_t inlen, void *dst, size_t n, int w)
{
    const uint8_t *p = (const uint8_t *)in;
    if (inlen < HDR || memcmp(p, "FDLI", 4) || (p[4] != 2 && p[4] != 3) || p[5] != w || rd64(p + 8) != n) return -1;
    int ver = p[4];
    if (w != 1 && w != 2 && w != 4 && w != 8) return -1;
    tabs_init();
    int pred = p[7];
    if (pred == PRED_RAW) {
        if (inlen != HDR + n * (size_t)w) return -2;
        memcpy(dst, p + HDR, n * (size_t)w); return hash_v(ver, (const uint8_t *)dst, n * (size_t)w) == rd64(p + 40) ? 0 : -7;
    }
    uint64_t stride64 = rd64(p + 16), mn = rd64(p + 24);
    size_t nblk = rd32(p + 32), stride = (size_t)stride64;
    if (pred >= NPRED || stride64 >= (n ? n : 1) || (NEEDS_ROWS[pred] && !stride) || nblk != (n + BLKV - 1) / BLKV) return -3;
    if ((inlen - HDR) / 4 < nblk) return -3;
    PROF_T(pa);
    Dk *S = (Dk *)malloc(sizeof(Dk));
    PROF_ADD(0, pa);
    int rc = -4;
    if (!S) return rc;
    S->dirty = 0xFFFF; S->clsbuf = NULL; S->tb = NULL;
    uint64_t sb = (p[6] && w < 8) ? (uint64_t)1 << (8 * w - 1) : 0, u[CH];
    uint8_t tok[CH], *db = (uint8_t *)dst;
    size_t pos = HDR + 4 * nblk, hashed = 0;            /* version 3: bytes of the output already in the checksum */
    H4 H; h4_init(&H, (uint64_t)n * (uint64_t)w);
    for (size_t b = 0; b < nblk; b++) {
        size_t a = b * BLKV, m = n - a < BLKV ? n - a : BLKV, l = rd32(p + HDR + 4 * b);
        PROF_T(pt);
        int e = l > inlen - pos ? -1 : blk_begin(S, p + pos, l, m, stride, ver);
        PROF_ADD(1, pt);
        if (!e && S->quart) e = sym_lanes(S, stride);
        if (e) { rc = e == -9 ? -4 : -5; goto done; }
        for (size_t off = 0; off < m; off += CH) {
            size_t cnt = m - off < CH ? m - off : CH;
            if (blk_run(S, tok, u, cnt)) { rc = -5; goto done; }
            PROF_T(pr);
            if (w == 1) recon8(dst, u, a + off, cnt, stride, pred, sb, mn);
            else if (w == 2) recon16(dst, u, a + off, cnt, stride, pred, sb, mn);
            else if (w == 4) recon32(dst, u, a + off, cnt, stride, pred, sb, mn);
            else recon64(dst, u, a + off, cnt, stride, pred, sb, mn);
            PROF_ADD(6, pr);
            if (ver >= 3) {                              /* the checksum of what was just written, while it is in the cache */
                PROF_T(ph);
                size_t av = ((a + off + cnt) * (size_t)w) & ~(size_t)31;
                h4_run(&H, db + hashed, av - hashed); hashed = av;
                PROF_ADD(7, ph);
            }
        }
        if (blk_end(S)) { rc = -5; goto done; }
        pos += l;
    }
    if (pos != inlen) { rc = -6; goto done; }
    { PROF_T(ph);
      rc = (ver >= 3 ? h4_end(&H, db + hashed, n * (size_t)w - hashed) : hash64(db, n * (size_t)w)) == rd64(p + 40) ? 0 : -7;
      PROF_ADD(7, ph); }
done:
    { PROF_T(pf);
      free(S->clsbuf); free(S->tb); free(S);
      PROF_ADD(0, pf); }
    return rc;
}

/* ---- copy mode: a greedy LITERAL / COPY parse of one piece (values compared whole, matches of 3 values or more) ---- */
#define LZ_MIN 3
#define LZ_HB 17
static inline uint64_t lz_load(const uint8_t *s, size_t i, int w)
{
    if (w == 1) return s[i];
    if (w == 2) { uint16_t v; memcpy(&v, s + 2 * i, 2); return v; }
    if (w == 4) { uint32_t v; memcpy(&v, s + 4 * i, 4); return v; }
    uint64_t v; memcpy(&v, s + 8 * i, 8); return v;
}
static inline uint32_t lz_hash(const uint64_t *x)
{
    uint64_t h = (x[0] * 0x9E3779B97F4A7C15ull) ^ (x[1] * 0xC2B2AE3D27D4EB4Full) ^ (x[2] * 0x165667B19E3779F9ull);
    return (uint32_t)((h ^ (h >> 29)) * 0x9E3779B97F4A7C15ull >> (64 - LZ_HB));
}
static inline size_t lz_len(const uint64_t *x, size_t j, size_t i, size_t n)
{
    size_t k = 0;
    while (i + k < n && x[j + k] == x[i + k]) k++;
    return k;
}

/* src: n values of width w. Fills lit (the literal values, width w), and per match: litrun (literals before it),
   lens (length - 3), dist (distance in values; 0 = the same distance as the previous match). Returns the number of
   matches, *nlit = number of literals; (size_t)-1 when out of memory. Every output array must hold n entries. */
FDLI_API size_t fdli_lz_parse(const void *src, size_t n, int w, void *lit, uint32_t *litrun, uint32_t *lens, uint32_t *dist, size_t *nlit)
{
    const uint8_t *s = (const uint8_t *)src; uint8_t *lo = (uint8_t *)lit;
    uint64_t *x = (uint64_t *)malloc((n + 4) * 8); uint32_t *tab = (uint32_t *)calloc((size_t)1 << LZ_HB, 4);
    size_t nm = 0, nl = 0, i = 0, start = 0, last = 0;
    if (!x || !tab) { free(x); free(tab); return (size_t)-1; }
    for (size_t k = 0; k < n; k++) x[k] = lz_load(s, k, w);
    while (i + LZ_MIN <= n) {
        uint32_t h = lz_hash(x + i), c = tab[h];
        size_t best = 0, d = 0;
        tab[h] = (uint32_t)(i + 1);
        if (c) { size_t j = c - 1, k = lz_len(x, j, i, n); if (k >= LZ_MIN) { best = k; d = i - j; } }
        if (last && i >= last) { size_t k = lz_len(x, i - last, i, n); if (k >= LZ_MIN && k + 1 >= best) { best = k; d = last; } }
        if (best >= LZ_MIN && best < 32 && i + 1 + LZ_MIN <= n) {            /* one step of lazy matching */
            uint32_t c2 = tab[lz_hash(x + i + 1)];
            if (c2 && c2 - 1 < i + 1 && lz_len(x, c2 - 1, i + 1, n) > best + 1) best = 0;
        }
        if (best < LZ_MIN) { i++; continue; }
        for (size_t q = start; q < i; q++) memcpy(lo + (nl++) * (size_t)w, s + q * (size_t)w, (size_t)w);
        litrun[nm] = (uint32_t)(i - start); lens[nm] = (uint32_t)(best - LZ_MIN); dist[nm] = d == last ? 0 : (uint32_t)d; nm++;
        for (size_t q = i + 1; q < i + best && q + LZ_MIN <= n; q++) tab[lz_hash(x + q)] = (uint32_t)(q + 1);
        i += best; start = i; last = d;
    }
    for (size_t q = start; q < n; q++) memcpy(lo + (nl++) * (size_t)w, s + q * (size_t)w, (size_t)w);
    *nlit = nl;
    free(x); free(tab);
    return nm;
}

/* the inverse; 0 = rebuilt, negative = the four streams do not describe n values */
/* 16 bytes at a time; may write up to 15 bytes past q + nb and read as far past r (the caller checks the room) */
static inline void cp16(uint8_t *q, const uint8_t *r, size_t nb)
{
    for (size_t b = 0; b < nb; b += 16) memcpy(q + b, r + b, 16);
}

FDLI_API int fdli_lz_expand(const void *lit, size_t nlit, const uint32_t *litrun, const uint32_t *lens, const uint32_t *dist, size_t nm, void *dst, size_t n, int w)
{
    const uint8_t *li = (const uint8_t *)lit; uint8_t *d = (uint8_t *)dst;
    size_t pos = 0, lp = 0, last = 0, W = (size_t)w, dend = n * W, lend = nlit * W;
    for (size_t k = 0; k < nm; k++) {
        size_t lr = litrun[k], L = (size_t)lens[k] + LZ_MIN, dd = dist[k] ? dist[k] : last;
        if (lr > nlit - lp || lr > n - pos) return -1;
        size_t nb = lr * W; uint8_t *q = d + pos * W; const uint8_t *r = li + lp * W;
        if (pos * W + nb + 16 <= dend && lp * W + nb + 16 <= lend) cp16(q, r, nb);    /* room to copy past the end */
        else memcpy(q, r, nb);
        pos += lr; lp += lr;
        if (!dd || dd > pos || L > n - pos) return -1;
        q = d + pos * W; r = q - dd * W; nb = L * W;
        size_t back = dd * W;
        if (back >= 16 && pos * W + nb + 16 <= dend) cp16(q, r, nb);                   /* each 16 bytes read are written already */
        else if (back >= nb) memcpy(q, r, nb);                                          /* no overlap */
        else {
            size_t b = 0;
            if (back >= 8) for (; b + 8 <= nb; b += 8) { uint64_t v; memcpy(&v, r + b, 8); memcpy(q + b, &v, 8); }
            for (; b < nb; b++) q[b] = r[b];
        }
        pos += L; last = dd;
    }
    if (nlit - lp != n - pos) return -1;
    memcpy(d + pos * W, li + lp * W, (nlit - lp) * W);
    return 0;
}

/* ---- copy mode, optimal parse: the cheapest LITERAL / COPY description of the piece under a price model ---------- */
#define LZ_DEPTH 12                /* candidates looked at per position */
#define LZ_LONG 48                 /* a match this long is taken whole, and ends the search at its position */
#define LZ_VB 18                   /* value-count table bits */
static inline uint32_t lg16(uint32_t x) { return ilog2fix(x) >> 12; }           /* log2(x) in 1/16 bit */
static inline uint32_t lz_mprice(size_t len, size_t d, int rep)
{
    uint32_t pl = 16 + 2 * lg16((uint32_t)(len - LZ_MIN + 1)), pd = rep ? 24 : 16 * 3 + lg16((uint32_t)d);
    return 64 + pl + pd;                                                        /* 4 bits for the literal-run entry */
}

FDLI_API size_t fdli_lz_parse_opt(const void *src, size_t n, int w, void *lit, uint32_t *litrun, uint32_t *lens, uint32_t *dist, size_t *nlit)
{
    const uint8_t *s = (const uint8_t *)src; uint8_t *lo = (uint8_t *)lit;
    size_t nv = (size_t)1 << LZ_VB, nm = 0, nl = 0;
    uint64_t *x = (uint64_t *)malloc((n + 4) * 8), *vk = (uint64_t *)malloc(nv * 8);
    uint32_t *vc = (uint32_t *)calloc(nv, 4), *head = (uint32_t *)calloc((size_t)1 << LZ_HB, 4), *prev = (uint32_t *)malloc((n + 1) * 4);
    uint32_t *cost = (uint32_t *)malloc((n + 2) * 4), *flen = (uint32_t *)malloc((n + 2) * 4), *fdist = (uint32_t *)malloc((n + 2) * 4), *rep = (uint32_t *)calloc(n + 2, 4);
    uint16_t *lp = (uint16_t *)malloc((n + 1) * 2);
    if (!x || !vk || !vc || !head || !prev || !cost || !flen || !fdist || !rep || !lp) { nm = (size_t)-1; goto done; }
    for (size_t k = 0; k < n; k++) x[k] = lz_load(s, k, w);
    /* literal price: -log2 of the value's share of the piece (a full table gives every value the mean price) */
    { size_t used = 0; int full = 0;
      for (size_t k = 0; k < n && !full; k++) {
          size_t h = (size_t)((x[k] * 0x9E3779B97F4A7C15ull) >> (64 - LZ_VB));
          while (vc[h] && vk[h] != x[k]) h = (h + 1) & (nv - 1);
          if (!vc[h]) { if (used * 2 > nv) { full = 1; break; } vk[h] = x[k]; used++; }
          vc[h]++;
      }
      uint32_t ln = lg16((uint32_t)(n ? n : 1));
      for (size_t k = 0; k < n; k++) {
          uint32_t c = 1;
          if (!full) { size_t h = (size_t)((x[k] * 0x9E3779B97F4A7C15ull) >> (64 - LZ_VB)); while (vk[h] != x[k]) h = (h + 1) & (nv - 1); c = vc[h]; }
          uint32_t pr = full ? 16 * 12 : ln - lg16(c) + 8;
          lp[k] = (uint16_t)(pr > 500 ? 500 : pr);                            /* capped: 2^22 values x 500 stays inside 32 bits */
      } }
    for (size_t k = 0; k <= n + 1; k++) cost[k] = 0xFFFFFFFFu;
    cost[0] = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t c0 = cost[i], r0 = rep[i];
        if (c0 + lp[i] < cost[i + 1]) { cost[i + 1] = c0 + lp[i]; flen[i + 1] = 0; rep[i + 1] = r0; }
        if (i + LZ_MIN > n) continue;
        uint32_t h = lz_hash(x + i), c = head[h];
        prev[i] = c; head[h] = (uint32_t)(i + 1);
        size_t bestlen = 0, bestd = 0, covered = LZ_MIN - 1;
        for (int depth = -1; depth < LZ_DEPTH; depth++) {
            size_t j, d;
            if (depth < 0) { if (!r0 || r0 > i) continue; d = r0; j = i - d; }           /* the last distance first */
            else { if (!c) break; j = c - 1; d = i - j; c = prev[j]; if (d == r0) continue; }
            if (bestlen && x[j + bestlen] != x[i + bestlen] && depth >= 0) continue;     /* cannot be longer than the best so far */
            size_t L = lz_len(x, j, i, n);
            if (L < LZ_MIN) continue;
            int isrep = d == r0;
            if (isrep || L > covered) {                 /* the nearest candidate sets every length it is the first to reach */
                size_t from = isrep ? LZ_MIN : covered + 1, top = L > LZ_LONG ? LZ_LONG : L;
                for (size_t l = from; l <= top; l++) {
                    uint32_t cc = c0 + lz_mprice(l, d, isrep);
                    if (cc < cost[i + l]) { cost[i + l] = cc; flen[i + l] = (uint32_t)l; fdist[i + l] = (uint32_t)d; rep[i + l] = (uint32_t)d; }
                }
                if (L > LZ_LONG) {
                    uint32_t cc = c0 + lz_mprice(L, d, isrep);
                    if (cc < cost[i + L]) { cost[i + L] = cc; flen[i + L] = (uint32_t)L; fdist[i + L] = (uint32_t)d; rep[i + L] = (uint32_t)d; }
                }
                if (L > covered) covered = L;
            }
            if (L > bestlen) { bestlen = L; bestd = d; }
            if (L >= LZ_LONG) break;
        }
        if (bestlen > LZ_LONG) {                         /* a long match: jump over it, the positions inside cost a literal each */
            size_t e = i + bestlen;
            for (size_t q = i + 1; q < e; q++) {
                if (q + LZ_MIN <= n) { uint32_t hq = lz_hash(x + q); prev[q] = head[hq]; head[hq] = (uint32_t)(q + 1); }
                if (cost[q] != 0xFFFFFFFFu && cost[q] + lp[q] < cost[q + 1]) { cost[q + 1] = cost[q] + lp[q]; flen[q + 1] = 0; rep[q + 1] = rep[q]; }
            }
            i = e - 1; (void)bestd;
        }
    }
    /* walk back, turning the path into the four streams (written in reverse into the tails of the arrays, then moved) */
    { size_t pos = n, km = 0;
      while (pos) { if (flen[pos]) { km++; pos -= flen[pos]; } else pos--; }
      nm = km; pos = n; size_t k = km, run = 0, lastd;
      while (pos) {
          if (flen[pos]) { k--; lens[k] = flen[pos] - LZ_MIN; dist[k] = fdist[pos]; if (k + 1 < km) litrun[k + 1] = (uint32_t)run; run = 0; pos -= flen[pos]; }
          else { run++; pos--; }
      }
      if (km) litrun[0] = (uint32_t)run;
      /* literals in forward order, and the distance stream with 0 for "same as the previous match" */
      pos = 0; lastd = 0;
      for (k = 0; k < km; k++) {
          for (size_t q = 0; q < litrun[k]; q++, pos++) memcpy(lo + (nl++) * (size_t)w, s + pos * (size_t)w, (size_t)w);
          size_t d = dist[k]; pos += (size_t)lens[k] + LZ_MIN;
          dist[k] = d == lastd ? 0 : (uint32_t)d; lastd = d;
      }
      for (; pos < n; pos++) memcpy(lo + (nl++) * (size_t)w, s + pos * (size_t)w, (size_t)w);
      *nlit = nl; }
done:
    free(x); free(vk); free(vc); free(head); free(prev); free(cost); free(flen); free(fdist); free(rep); free(lp);
    return nm;
}

/* ---- copy mode 2 (piece kind FDLY): short copies at the four last distances ----------------------------------------
   As fdli_lz_parse_opt, with two differences found by comparing with xz on token ids (research/intcoder/speed,
   run T1): a copy at one of the four last distances may be a single value long (a new distance still needs three),
   and the distance stream says which of the four (0..3) or gives a new distance as d + 3. The four distances move as
   in LZMA: the one used goes to the front, a new one is pushed in front. Lengths are stored minus 1. */
#define LZ2_REPS 4
static inline uint32_t lz2_mprice(size_t len, size_t d, int rep)
{
    uint32_t pl = 16 + 2 * lg16((uint32_t)len), pd = rep == 0 ? 24 : rep > 0 ? 40 : 16 * 3 + lg16((uint32_t)d);
    return 64 + pl + pd;
}
static inline void lz2_push(uint32_t *r, uint32_t d)          /* a copy at distance d: d to the front */
{
    int j = 0;
    while (j < LZ2_REPS - 1 && r[j] != d) j++;
    for (; j > 0; j--) r[j] = r[j - 1];
    r[0] = d;
}

/* depth: candidates looked at per position; longlen: a copy this long is taken whole (the defaults of
   fdli_lz_parse_opt2: 256 and 128; on token ids 12 / 48 -> 256 / 128 -> 1024 / 256 gave 2.201 -> 2.159 -> 2.152 bits a
   token, research/intcoder/speed/PREDICTIONS.md, C2) */
FDLI_API size_t fdli_lz_parse_opt2d(const void *src, size_t n, int w, void *lit, uint32_t *litrun, uint32_t *lens, uint32_t *dist, size_t *nlit, int depth, int longlen)
{
    const size_t LONG2 = longlen < 8 ? 8 : (size_t)longlen; const int DEPTH2 = depth < 1 ? 1 : depth;
    const uint8_t *s = (const uint8_t *)src; uint8_t *lo = (uint8_t *)lit;
    size_t nv = (size_t)1 << LZ_VB, nm = 0, nl = 0;
    uint64_t *x = (uint64_t *)malloc((n + 4) * 8), *vk = (uint64_t *)malloc(nv * 8);
    uint32_t *vc = (uint32_t *)calloc(nv, 4), *head = (uint32_t *)calloc((size_t)1 << LZ_HB, 4), *prev = (uint32_t *)malloc((n + 1) * 4);
    uint32_t *cost = (uint32_t *)malloc((n + 2) * 4), *flen = (uint32_t *)malloc((n + 2) * 4), *fdist = (uint32_t *)malloc((n + 2) * 4);
    uint32_t *R = (uint32_t *)calloc((n + 2) * LZ2_REPS, 4);           /* the four distances on the best path to each position */
    uint16_t *lp = (uint16_t *)malloc((n + 1) * 2);
    if (!x || !vk || !vc || !head || !prev || !cost || !flen || !fdist || !R || !lp) { nm = (size_t)-1; goto done; }
    for (size_t k = 0; k < n; k++) x[k] = lz_load(s, k, w);
    { size_t used = 0; int full = 0;                          /* literal prices, as in fdli_lz_parse_opt */
      for (size_t k = 0; k < n && !full; k++) {
          size_t h = (size_t)((x[k] * 0x9E3779B97F4A7C15ull) >> (64 - LZ_VB));
          while (vc[h] && vk[h] != x[k]) h = (h + 1) & (nv - 1);
          if (!vc[h]) { if (used * 2 > nv) { full = 1; break; } vk[h] = x[k]; used++; }
          vc[h]++;
      }
      uint32_t ln = lg16((uint32_t)(n ? n : 1));
      for (size_t k = 0; k < n; k++) {
          uint32_t c = 1;
          if (!full) { size_t h = (size_t)((x[k] * 0x9E3779B97F4A7C15ull) >> (64 - LZ_VB)); while (vk[h] != x[k]) h = (h + 1) & (nv - 1); c = vc[h]; }
          uint32_t pr = full ? 16 * 12 : ln - lg16(c) + 8;
          lp[k] = (uint16_t)(pr > 500 ? 500 : pr);
      } }
    for (size_t k = 0; k <= n + 1; k++) cost[k] = 0xFFFFFFFFu;
    cost[0] = 0;
#define SETR(P, FROM, D) { memcpy(R + (P) * LZ2_REPS, FROM, LZ2_REPS * 4); if (D) lz2_push(R + (P) * LZ2_REPS, (uint32_t)(D)); }
    for (size_t i = 0; i < n; i++) {
        uint32_t c0 = cost[i], *ri = R + i * LZ2_REPS;
        if (c0 + lp[i] < cost[i + 1]) { cost[i + 1] = c0 + lp[i]; flen[i + 1] = 0; SETR(i + 1, ri, 0) }
        size_t bestlen = 0;
        for (int j = 0; j < LZ2_REPS; j++) {                 /* copies at the four last distances, from one value */
            size_t d = ri[j];
            if (!d || d > i) continue;
            int dup = 0; for (int q = 0; q < j; q++) dup |= ri[q] == d;
            if (dup) continue;
            size_t L = lz_len(x, i - d, i, n), top = L > LONG2 ? LONG2 : L;
            for (size_t l = 1; l <= top; l++) {
                uint32_t cc = c0 + lz2_mprice(l, d, j);
                if (cc < cost[i + l]) { cost[i + l] = cc; flen[i + l] = (uint32_t)l; fdist[i + l] = (uint32_t)d; SETR(i + l, ri, d) }
            }
            if (L > LONG2) { uint32_t cc = c0 + lz2_mprice(L, d, j); if (cc < cost[i + L]) { cost[i + L] = cc; flen[i + L] = (uint32_t)L; fdist[i + L] = (uint32_t)d; SETR(i + L, ri, d) } }
            if (L > bestlen) bestlen = L;
        }
        if (i + LZ_MIN > n) continue;
        uint32_t h = lz_hash(x + i), c = head[h];
        prev[i] = c; head[h] = (uint32_t)(i + 1);
        size_t covered = LZ_MIN - 1;
        for (int depth = 0; depth < DEPTH2 && c; depth++) {   /* new distances, from three values */
            size_t j = c - 1, d = i - j; c = prev[j];
            int isrep = 0; for (int q = 0; q < LZ2_REPS; q++) isrep |= ri[q] == d;
            if (isrep) continue;
            if (bestlen && x[j + bestlen] != x[i + bestlen]) continue;
            size_t L = lz_len(x, j, i, n);
            if (L < LZ_MIN) continue;
            if (L > covered) {
                size_t top = L > LONG2 ? LONG2 : L;
                for (size_t l = covered + 1; l <= top; l++) {
                    uint32_t cc = c0 + lz2_mprice(l, d, -1);
                    if (cc < cost[i + l]) { cost[i + l] = cc; flen[i + l] = (uint32_t)l; fdist[i + l] = (uint32_t)d; SETR(i + l, ri, d) }
                }
                if (L > LONG2) { uint32_t cc = c0 + lz2_mprice(L, d, -1); if (cc < cost[i + L]) { cost[i + L] = cc; flen[i + L] = (uint32_t)L; fdist[i + L] = (uint32_t)d; SETR(i + L, ri, d) } }
                covered = L;
            }
            if (L > bestlen) bestlen = L;
            if (L >= LONG2) break;
        }
        if (bestlen > LONG2) {                             /* a long copy: jump over it, the positions inside cost a literal each */
            size_t e = i + bestlen;
            for (size_t q = i + 1; q < e; q++) {
                if (q + LZ_MIN <= n) { uint32_t hq = lz_hash(x + q); prev[q] = head[hq]; head[hq] = (uint32_t)(q + 1); }
                if (cost[q] != 0xFFFFFFFFu && cost[q] + lp[q] < cost[q + 1]) { cost[q + 1] = cost[q] + lp[q]; flen[q + 1] = 0; SETR(q + 1, R + q * LZ2_REPS, 0) }
            }
            i = e - 1;
        }
    }
#undef SETR
    { size_t pos = n, km = 0;                                /* the path back to front, then the streams front to back */
      while (pos) { if (flen[pos]) { km++; pos -= flen[pos]; } else pos--; }
      nm = km; pos = n; size_t k = km, run = 0;
      while (pos) {
          if (flen[pos]) { k--; lens[k] = flen[pos]; dist[k] = fdist[pos]; if (k + 1 < km) litrun[k + 1] = (uint32_t)run; run = 0; pos -= flen[pos]; }
          else { run++; pos--; }
      }
      if (km) litrun[0] = (uint32_t)run;
      uint32_t rr[LZ2_REPS] = {0, 0, 0, 0};
      pos = 0;
      for (k = 0; k < km; k++) {
          for (size_t q = 0; q < litrun[k]; q++, pos++) memcpy(lo + (nl++) * (size_t)w, s + pos * (size_t)w, (size_t)w);
          uint32_t d = dist[k]; int j = 0;
          while (j < LZ2_REPS && rr[j] != d) j++;
          pos += lens[k]; lens[k] -= 1;
          dist[k] = j < LZ2_REPS ? (uint32_t)j : d + LZ2_REPS - 1;    /* 0..3 a repeat distance, else d + 3 */
          lz2_push(rr, d);
      }
      for (; pos < n; pos++) memcpy(lo + (nl++) * (size_t)w, s + pos * (size_t)w, (size_t)w);
      *nlit = nl; }
done:
    free(x); free(vk); free(vc); free(head); free(prev); free(cost); free(flen); free(fdist); free(R); free(lp);
    return nm;
}

FDLI_API size_t fdli_lz_parse_opt2(const void *src, size_t n, int w, void *lit, uint32_t *litrun, uint32_t *lens, uint32_t *dist, size_t *nlit)
{
    return fdli_lz_parse_opt2d(src, n, w, lit, litrun, lens, dist, nlit, 256, 128);
}

/* the inverse of fdli_lz_parse_opt2's streams; 0 = rebuilt, negative = they do not describe n values */
FDLI_API int fdli_lz_expand2(const void *lit, size_t nlit, const uint32_t *litrun, const uint32_t *lens, const uint32_t *dist, size_t nm, void *dst, size_t n, int w)
{
    const uint8_t *li = (const uint8_t *)lit; uint8_t *d = (uint8_t *)dst;
    size_t pos = 0, lp = 0, W = (size_t)w, dend = n * W, lend = nlit * W;
    uint32_t rr[LZ2_REPS] = {0, 0, 0, 0};
    for (size_t k = 0; k < nm; k++) {
        size_t lr = litrun[k], L = (size_t)lens[k] + 1, code = dist[k], dd;
        if (lr > nlit - lp || lr > n - pos) return -1;
        size_t nb = lr * W; uint8_t *q = d + pos * W; const uint8_t *r = li + lp * W;
        if (pos * W + nb + 16 <= dend && lp * W + nb + 16 <= lend) cp16(q, r, nb);
        else memcpy(q, r, nb);
        pos += lr; lp += lr;
        if (code < LZ2_REPS) dd = rr[code];
        else { dd = code - (LZ2_REPS - 1); if (L < LZ_MIN) return -1; }
        if (!dd || dd > pos || L > n - pos) return -1;
        lz2_push(rr, (uint32_t)dd);
        q = d + pos * W; r = q - dd * W; nb = L * W;
        size_t back = dd * W;
        if (back >= 16 && pos * W + nb + 16 <= dend) cp16(q, r, nb);
        else if (back >= nb) memcpy(q, r, nb);
        else {
            size_t b = 0;
            if (back >= 8) for (; b + 8 <= nb; b += 8) { uint64_t v; memcpy(&v, r + b, 8); memcpy(q + b, &v, 8); }
            for (; b < nb; b++) q[b] = r[b];
        }
        pos += L;
    }
    if (nlit - lp != n - pos) return -1;
    memcpy(d + pos * W, li + lp * W, (nlit - lp) * W);
    return 0;
}

/* ---- rank form (piece kind FDLR), the decoder's side in C ------------------------------------------------------------
   vals: the nv distinct values in ascending order (width w), cnt: their counts, rk: n ranks. Rank r stands for the
   value with the r-th largest count, ties in ascending value order (the encoder's np.lexsort((vals, -cnt))); the table
   is built by a stable radix sort on the count (no comparison sort), then out[j] = table[rk[j]].
   0 = done, -1 = a rank out of range, -4 = no memory. */
FDLI_API int fdli_unrank(const void *vals, const uint32_t *cnt, size_t nv, const uint32_t *rk, size_t n, void *out, int w)
{
    if (!nv) return n ? -1 : 0;
    uint32_t *a = (uint32_t *)malloc(nv * 4), *b = (uint32_t *)malloc(nv * 4);
    uint8_t *tab = (uint8_t *)malloc(nv * (size_t)w);
    if (!a || !b || !tab) { free(a); free(b); free(tab); return -4; }
    for (size_t i = 0; i < nv; i++) a[i] = (uint32_t)i;
    for (int sh = 0; sh < 32; sh += 8) {                       /* key = ~count: ascending key = descending count */
        size_t h[257] = {0};
        for (size_t i = 0; i < nv; i++) h[((~cnt[a[i]]) >> sh & 255) + 1]++;
        if (h[((~cnt[a[0]]) >> sh & 255) + 1] == nv) continue;   /* every key has this digit: the pass changes nothing */
        for (int k = 0; k < 256; k++) h[k + 1] += h[k];
        for (size_t i = 0; i < nv; i++) b[h[(~cnt[a[i]]) >> sh & 255]++] = a[i];
        uint32_t *t = a; a = b; b = t;
    }
    const uint8_t *v = (const uint8_t *)vals; size_t W = (size_t)w; int rc = 0;
    for (size_t i = 0; i < nv; i++) memcpy(tab + i * W, v + (size_t)a[i] * W, W);
    uint32_t bad = 0;
    if (w == 1) { const uint8_t *T = tab; uint8_t *o = (uint8_t *)out; for (size_t j = 0; j < n; j++) { uint32_t r = rk[j]; bad |= r >= nv; o[j] = T[r < nv ? r : 0]; } }
    else if (w == 2) { uint16_t *o = (uint16_t *)out; for (size_t j = 0; j < n; j++) { uint32_t r = rk[j]; bad |= r >= nv; memcpy(o + j, tab + (size_t)(r < nv ? r : 0) * 2, 2); } }
    else if (w == 4) { uint32_t *o = (uint32_t *)out; for (size_t j = 0; j < n; j++) { uint32_t r = rk[j]; bad |= r >= nv; memcpy(o + j, tab + (size_t)(r < nv ? r : 0) * 4, 4); } }
    else { uint64_t *o = (uint64_t *)out; for (size_t j = 0; j < n; j++) { uint32_t r = rk[j]; bad |= r >= nv; memcpy(o + j, tab + (size_t)(r < nv ? r : 0) * 8, 8); } }
    if (bad) rc = -1;
    free(a); free(b); free(tab);
    return rc;
}

/* ---- CRC-32 (the zlib / IEEE polynomial; the same value as zlib.crc32) at hardware speed -----------------------------
   The rules front end keeps a CRC-32 of every rebuilt file (format-v1); zlib's portable code ran at 3-4.5 GB/s, 11 % of
   the sao decode (research/intcoder/speed, W1). x86-64: carry-less multiply folding (PCLMULQDQ; the method and the
   constants of Intel's "Fast CRC computation for generic polynomials using PCLMULQDQ", as in Chromium's zlib);
   AArch64: the CRC32X instruction; elsewhere, or without them, slicing by 8. Chosen at run time. */
static uint32_t CRCT[8][256];
static int crc_ready;
static void crc_init(void)
{
    if (crc_ready) return;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        CRCT[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; i++)
        for (int t = 1; t < 8; t++) CRCT[t][i] = CRCT[0][CRCT[t - 1][i] & 255] ^ (CRCT[t - 1][i] >> 8);
    crc_ready = 1;
}
static uint32_t crc_soft(uint32_t c, const uint8_t *p, size_t n)    /* c: the running register (already inverted) */
{
    for (; n >= 8; p += 8, n -= 8) {
        uint32_t a, b; memcpy(&a, p, 4); memcpy(&b, p + 4, 4); a ^= c;
        c = CRCT[7][a & 255] ^ CRCT[6][(a >> 8) & 255] ^ CRCT[5][(a >> 16) & 255] ^ CRCT[4][a >> 24]
          ^ CRCT[3][b & 255] ^ CRCT[2][(b >> 8) & 255] ^ CRCT[1][(b >> 16) & 255] ^ CRCT[0][b >> 24];
    }
    while (n--) c = CRCT[0][(c ^ *p++) & 255] ^ (c >> 8);
    return c;
}

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
__attribute__((target("pclmul,sse4.1")))
static uint32_t crc_clmul(uint32_t crc, const uint8_t *buf, size_t len)   /* len >= 64, a multiple of 16; crc: register */
{
    const __m128i k1k2 = _mm_set_epi64x(0x01c6e41596ll, 0x0154442bd4ll), k3k4 = _mm_set_epi64x(0x00ccaa009ell, 0x01751997d0ll);
    const __m128i k5k0 = _mm_set_epi64x(0, 0x0163cd6124ll), poly = _mm_set_epi64x(0x01f7011641ll, 0x01db710641ll);
    __m128i x0, x1, x2, x3, x4, x5, x6, x7, x8;
    x1 = _mm_loadu_si128((const __m128i *)(buf + 0x00)); x2 = _mm_loadu_si128((const __m128i *)(buf + 0x10));
    x3 = _mm_loadu_si128((const __m128i *)(buf + 0x20)); x4 = _mm_loadu_si128((const __m128i *)(buf + 0x30));
    x1 = _mm_xor_si128(x1, _mm_cvtsi32_si128((int)crc));
    x0 = k1k2; buf += 64; len -= 64;
    while (len >= 64) {
        x5 = _mm_clmulepi64_si128(x1, x0, 0x00); x6 = _mm_clmulepi64_si128(x2, x0, 0x00);
        x7 = _mm_clmulepi64_si128(x3, x0, 0x00); x8 = _mm_clmulepi64_si128(x4, x0, 0x00);
        x1 = _mm_clmulepi64_si128(x1, x0, 0x11); x2 = _mm_clmulepi64_si128(x2, x0, 0x11);
        x3 = _mm_clmulepi64_si128(x3, x0, 0x11); x4 = _mm_clmulepi64_si128(x4, x0, 0x11);
        x1 = _mm_xor_si128(_mm_xor_si128(x1, x5), _mm_loadu_si128((const __m128i *)(buf + 0x00)));
        x2 = _mm_xor_si128(_mm_xor_si128(x2, x6), _mm_loadu_si128((const __m128i *)(buf + 0x10)));
        x3 = _mm_xor_si128(_mm_xor_si128(x3, x7), _mm_loadu_si128((const __m128i *)(buf + 0x20)));
        x4 = _mm_xor_si128(_mm_xor_si128(x4, x8), _mm_loadu_si128((const __m128i *)(buf + 0x30)));
        buf += 64; len -= 64;
    }
    x0 = k3k4;
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00); x1 = _mm_clmulepi64_si128(x1, x0, 0x11); x1 = _mm_xor_si128(_mm_xor_si128(x1, x2), x5);
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00); x1 = _mm_clmulepi64_si128(x1, x0, 0x11); x1 = _mm_xor_si128(_mm_xor_si128(x1, x3), x5);
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00); x1 = _mm_clmulepi64_si128(x1, x0, 0x11); x1 = _mm_xor_si128(_mm_xor_si128(x1, x4), x5);
    while (len >= 16) {
        x2 = _mm_loadu_si128((const __m128i *)buf);
        x5 = _mm_clmulepi64_si128(x1, x0, 0x00); x1 = _mm_clmulepi64_si128(x1, x0, 0x11); x1 = _mm_xor_si128(_mm_xor_si128(x1, x2), x5);
        buf += 16; len -= 16;
    }
    x2 = _mm_clmulepi64_si128(x1, x0, 0x10);
    x3 = _mm_setr_epi32(~0, 0, ~0, 0);
    x1 = _mm_srli_si128(x1, 8); x1 = _mm_xor_si128(x1, x2);
    x0 = k5k0;
    x2 = _mm_srli_si128(x1, 4); x1 = _mm_and_si128(x1, x3); x1 = _mm_clmulepi64_si128(x1, x0, 0x00); x1 = _mm_xor_si128(x1, x2);
    x0 = poly;
    x2 = _mm_and_si128(x1, x3); x2 = _mm_clmulepi64_si128(x2, x0, 0x10);
    x2 = _mm_and_si128(x2, x3); x2 = _mm_clmulepi64_si128(x2, x0, 0x00);
    x1 = _mm_xor_si128(x1, x2);
    return (uint32_t)_mm_extract_epi32(x1, 1);
}
#include <cpuid.h>
static int crc_hw(void)                                 /* CPUID leaf 1, ECX: bit 1 PCLMULQDQ, bit 19 SSE4.1 */
{
    static int h = -1;
    if (h < 0) { unsigned a, b, c, d; h = __get_cpuid(1, &a, &b, &c, &d) && (c >> 1 & 1) && (c >> 19 & 1); }
    return h;
}
#elif defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
static inline uint32_t crc_x(uint32_t c, uint64_t v) { __asm__(".arch_extension crc\n\tcrc32x %w0, %w0, %x1" : "+r"(c) : "r"(v)); return c; }
static inline uint32_t crc_b(uint32_t c, uint8_t v) { __asm__(".arch_extension crc\n\tcrc32b %w0, %w0, %w1" : "+r"(c) : "r"((uint32_t)v)); return c; }
static int crc_hw(void) { static int h = -1; if (h < 0) h = (getauxval(AT_HWCAP) & (1ul << 7)) != 0; return h; }   /* HWCAP_CRC32 */
static uint32_t crc_arm(uint32_t c, const uint8_t *p, size_t n)
{
    for (; n >= 32; p += 32, n -= 32) {
        uint64_t a, b, d, e; memcpy(&a, p, 8); memcpy(&b, p + 8, 8); memcpy(&d, p + 16, 8); memcpy(&e, p + 24, 8);
        c = crc_x(crc_x(crc_x(crc_x(c, a), b), d), e);
    }
    for (; n >= 8; p += 8, n -= 8) { uint64_t a; memcpy(&a, p, 8); c = crc_x(c, a); }
    while (n--) c = crc_b(c, *p++);
    return c;
}
#else
static int crc_hw(void) { return 0; }
#endif

/* crc: the value so far (0 to start), as zlib.crc32(data, crc) takes it */
FDLI_API uint32_t fdli_crc32(const void *data, size_t n, uint32_t crc)
{
    const uint8_t *p = (const uint8_t *)data; uint32_t c = ~crc;
    crc_init();
#if defined(__x86_64__) || defined(_M_X64)
    if (n >= 64 && crc_hw()) { size_t m = n & ~(size_t)15; c = crc_clmul(c, p, m); p += m; n -= m; }
#elif defined(__aarch64__) && defined(__linux__)
    if (crc_hw()) return ~crc_arm(c, p, n);
#endif
    return ~crc_soft(c, p, n);
}

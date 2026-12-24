/* RVL lossless depth coder, written from the description in A. D. Wilson, "Fast Lossless Depth Image Compression", ISS 2017. */
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
typedef struct { uint32_t *p, word; int n; } S;
static inline void put(S *s, uint32_t v) {
    do { uint32_t x = v & 7; v >>= 3; if (v) x |= 8; s->word = s->word << 4 | x; if (++s->n == 8) { *s->p++ = s->word; s->n = 0; s->word = 0; } } while (v);
}
static inline uint32_t get(S *s) {
    uint32_t v = 0, x; int b = 0;
    do { if (!s->n) { s->word = *s->p++; s->n = 8; } x = s->word >> 28; s->word <<= 4; s->n--; v |= (x & 7) << b; b += 3; } while (x & 8);
    return v;
}
/* out: room for 4 * n + 16 bytes */
API int64_t rvl_encode(const uint16_t *a, int64_t n, uint32_t *out) {
    S s = {out, 0, 0}; const uint16_t *e = a + n; int prev = 0;
    while (a < e) {
        uint32_t z = 0, k = 0; const uint16_t *q;
        while (a < e && !*a) a++, z++;
        put(&s, z);
        for (q = a; q < e && *q; q++) k++;
        put(&s, k);
        while (k--) { int d = *a - prev; put(&s, (uint32_t)(d << 1) ^ (uint32_t)(d >> 31)); prev = *a++; }
    }
    if (s.n) *s.p++ = s.word << 4 * (8 - s.n);
    return (s.p - out) * 4;
}
API void rvl_decode(uint32_t *in, uint16_t *a, int64_t n) {
    S s = {in, 0, 0}; int prev = 0;
    while (n > 0) {
        uint32_t z = get(&s), k; n -= z; memset(a, 0, 2 * (size_t)z); a += z; k = get(&s); n -= k;
        while (k--) { uint32_t u = get(&s); prev += (int)(u >> 1) ^ -(int)(u & 1); *a++ = (uint16_t)prev; }
    }
}

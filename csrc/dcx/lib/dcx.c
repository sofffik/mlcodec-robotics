/*
 * libdcx implementation: the same coders as the FFmpeg dcx/dcxv codecs (the headers in dcx/), without FFmpeg.
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 *
 * The encoder codes frames one after the other; the FFmpeg encoder overlaps the motion search of frame N+1 with
 * the coding of frame N, which (by design) does not change the bytes, so both write identical packets.
 */
#define LIBDCX_BUILD
#include <stdlib.h>
#include <string.h>
#include "dcx.h"
#include "../dcx/dcx_core.h"
#include "../dcx/dcx16.h"
#include "../dcx/dcxv_core.h"
#include "../dcx/dcxv3.h"

#define MAXS 16

const char *dcx_version(void) { return "1.4.0"; }
void dcx_free(void *p) { free(p); }

/* ------------------------------------------------------------------ depth */
int dcx_depth_encode(const float *px, int width, int height, ptrdiff_t stride, uint8_t **out, size_t *out_size)
{
    DcxBuf b;
    if (!px || width <= 0 || height <= 0 || stride < width || !out || !out_size) return DCX_E_ARG;
    memset(&b, 0, sizeof(b));
    if (dcx_encode_frame((const uint32_t *)px, width, height, (int)stride, &b) < 0 || b.err) { free(b.d); return DCX_E_MEM; }
    *out = b.d;
    *out_size = b.n;
    return 0;
}

int dcx_depth_decode(const uint8_t *in, size_t size, int width, int height, float *px, ptrdiff_t stride)
{
    if (!in || !size || width <= 0 || height <= 0 || stride < width || !px) return DCX_E_ARG;
    return dcx_decode_frame(in, size, width, height, (uint32_t *)px, (int)stride) < 0 ? DCX_E_DATA : 0;
}

/* ------------------------------------------------------------------ video: layout shared by encoder and decoder */
typedef struct Layout {
    int w, h, format, bits, planes, lcw, lch, ns, pw[3], ph[3], y0[MAXS][3], y1[MAXS][3];
} Layout;

static int format_info(int f, int *bits, int *planes, int *lcw, int *lch)
{
    if (f < 1 || f > 8) return -1;
    *bits = f >= 5 ? 10 : 8;
    switch ((f - 1) % 4) {
    case 0: *planes = 3; *lcw = 1; *lch = 1; break;     /* 4:2:0 */
    case 1: *planes = 3; *lcw = 1; *lch = 0; break;     /* 4:2:2 */
    case 2: *planes = 3; *lcw = 0; *lch = 0; break;     /* 4:4:4 */
    default: *planes = 1; *lcw = 0; *lch = 0; break;    /* grey */
    }
    return 0;
}

/* the slice split of libavcodec/dcxvenc.c and dcxvdec.c */
static int layout(Layout *L, int w, int h, int format, int ns)
{
    int i, p;
    if (w <= 0 || h <= 0 || format_info(format, &L->bits, &L->planes, &L->lcw, &L->lch) < 0) return -1;
    L->w = w; L->h = h; L->format = format;
    if (ns > MAXS) ns = MAXS;
    if (ns > h / (2 * DCXV_BS)) ns = h / (2 * DCXV_BS);
    if (ns < 1) ns = 1;
    L->ns = ns;
    for (p = 0; p < L->planes; p++) {
        L->pw[p] = p ? (w + (1 << L->lcw) - 1) >> L->lcw : w;
        L->ph[p] = p ? (h + (1 << L->lch) - 1) >> L->lch : h;
    }
    for (i = 0; i < ns; i++) {
        int m = ~((1 << L->lch) - 1);
        int y0 = (h * i / ns) & m, y1 = i == ns - 1 ? h : (h * (i + 1) / ns) & m;
        for (p = 0; p < L->planes; p++) {
            int sh = p ? L->lch : 0;
            L->y0[i][p] = y0 >> sh;
            L->y1[i][p] = i == ns - 1 ? L->ph[p] : y1 >> sh;
        }
    }
    return 0;
}

static void layout_geom(const Layout *L, Dcxv3Geom *g)
{
    int i, p;
    memset(g, 0, sizeof(*g));
    g->bits = L->bits; g->planes = L->planes; g->ns = L->ns;
    for (p = 0; p < L->planes; p++) { g->pw[p] = L->pw[p]; g->ph[p] = L->ph[p]; }
    for (i = 0; i < L->ns; i++) for (p = 0; p < L->planes; p++) { g->y0[i][p] = L->y0[i][p]; g->y1[i][p] = L->y1[i][p]; }
}

typedef struct SliceState {
    DcxvModel m[3];
    uint8_t *modes[3];
    int8_t *mvx[3], *mvy[3];
} SliceState;

static int slices_alloc(SliceState *s, const Layout *L)
{
    int i, p;
    for (i = 0; i < L->ns; i++)
        for (p = 0; p < L->planes; p++) {
            size_t nb = (size_t)((L->pw[p] + DCXV_BS - 1) / DCXV_BS) * ((L->y1[i][p] - L->y0[i][p] + DCXV_BS - 1) / DCXV_BS + 1);
            if (dcxv_model_alloc(&s[i].m[p]) < 0) return -1;
            s[i].modes[p] = calloc(nb, 1); s[i].mvx[p] = calloc(nb, 1); s[i].mvy[p] = calloc(nb, 1);
            if (!s[i].modes[p] || !s[i].mvx[p] || !s[i].mvy[p]) return -1;
        }
    return 0;
}

static void slices_free(SliceState *s)
{
    int i, p;
    for (i = 0; i < MAXS; i++)
        for (p = 0; p < 3; p++) {
            dcxv_model_free(&s[i].m[p]);
            free(s[i].modes[p]); free(s[i].mvx[p]); free(s[i].mvy[p]);
            s[i].modes[p] = NULL; s[i].mvx[p] = s[i].mvy[p] = NULL;
        }
}

/* frame buffers owned by the library: tightly packed planes */
static int frames_alloc(void *buf[3], const Layout *L)
{
    int p;
    for (p = 0; p < L->planes; p++)
        if (!(buf[p] = calloc((size_t)L->pw[p] * L->ph[p] + 64, L->bits == 10 ? 2 : 1))) return -1;
    return 0;
}

static void copy_in(void *dst[3], const void *const src[3], const ptrdiff_t st[3], const Layout *L)
{
    int p, y, bps = L->bits == 10 ? 2 : 1;
    for (p = 0; p < L->planes; p++)
        for (y = 0; y < L->ph[p]; y++)
            memcpy((uint8_t *)dst[p] + (size_t)y * L->pw[p] * bps, (const uint8_t *)src[p] + y * st[p], (size_t)L->pw[p] * bps);
}

/* code one plane of one slice; ref == NULL for keyframes. enc = 1 encode, 0 decode. */
static void code_slice_plane(DcxCoder *c, SliceState *s, const Layout *L, int i, int p, void *cur, const void *ref, int enc)
{
    int bw = (L->pw[p] + DCXV_BS - 1) / DCXV_BS;
    if (L->bits == 10) {
        DcxvRef_10 r;
        if (ref) {
            r.Q = (const uint16_t *)ref; r.qs = L->pw[p]; r.w = L->pw[p]; r.h = L->ph[p];
            r.mvx = s[i].mvx[p]; r.mvy = s[i].mvy[p]; r.bw = bw; r.y0 = L->y0[i][p];
        }
        dcxv2_code_plane_10(c, &s[i].m[p], (uint16_t *)cur, L->pw[p], L->pw[p], L->y0[i][p], L->y1[i][p], ref ? &r : NULL,
                            s[i].modes[p], enc);
    } else {
        DcxvRef r;
        if (ref) {
            r.Q = (const uint8_t *)ref; r.qs = L->pw[p]; r.w = L->pw[p]; r.h = L->ph[p];
            r.mvx = s[i].mvx[p]; r.mvy = s[i].mvy[p]; r.bw = bw; r.y0 = L->y0[i][p];
        }
        dcxv2_code_plane(c, &s[i].m[p], (uint8_t *)cur, L->pw[p], L->pw[p], L->y0[i][p], L->y1[i][p], ref ? &r : NULL,
                         s[i].modes[p], enc);
    }
}

static void search_slice_plane(SliceState *s, const Layout *L, int i, int p, const void *cur, const void *ref, int full)
{
    int bw = (L->pw[p] + DCXV_BS - 1) / DCXV_BS;
    if (L->bits == 10) {
        DcxvRef_10 r;
        r.Q = (const uint16_t *)ref; r.qs = L->pw[p]; r.w = L->pw[p]; r.h = L->ph[p];
        r.mvx = s[i].mvx[p]; r.mvy = s[i].mvy[p]; r.bw = bw; r.y0 = L->y0[i][p];
        dcxv2_decide_10((const uint16_t *)cur, L->pw[p], L->pw[p], L->y1[i][p], &r, s[i].modes[p], full);
    } else {
        DcxvRef r;
        r.Q = (const uint8_t *)ref; r.qs = L->pw[p]; r.w = L->pw[p]; r.h = L->ph[p];
        r.mvx = s[i].mvx[p]; r.mvy = s[i].mvy[p]; r.bw = bw; r.y0 = L->y0[i][p];
        dcxv2_decide((const uint8_t *)cur, L->pw[p], L->pw[p], L->y1[i][p], &r, s[i].modes[p], full);
    }
}

/* ------------------------------------------------------------------ encoder */
struct DcxvEncoder {
    Layout L;
    int gop, full, version;
    Dcxv3Enc *v3;
    long long n;
    void *cur[3], *prev[3];
    SliceState s[MAXS];
};

void dcxv_encoder_free(DcxvEncoder *e)
{
    int p;
    if (!e) return;
    if (e->v3) { dcxv3_enc_free(e->v3); free(e->v3); }
    slices_free(e->s);
    for (p = 0; p < 3; p++) { free(e->cur[p]); free(e->prev[p]); }
    free(e);
}

DcxvEncoder *dcxv_encoder_create(int width, int height, int format, int gop, int slices, int exhaustive)
{
    DcxvEncoder *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    if (layout(&e->L, width, height, format, slices > 0 ? slices : 12) < 0) { free(e); return NULL; }
    e->gop = gop > 0 ? gop : 12;
    e->full = exhaustive ? 1 : 0;
    e->version = 2;
    if (slices_alloc(e->s, &e->L) < 0 || frames_alloc(e->cur, &e->L) < 0 || frames_alloc(e->prev, &e->L) < 0
        || dcxv_encoder_set_version(e, 3) < 0) {          /* version 3 is the default since 1.4 */
        dcxv_encoder_free(e);
        return NULL;
    }
    return e;
}

int dcxv_encoder_set_version(DcxvEncoder *e, int version)
{
    if (!e || (version != 2 && version != 3)) return DCX_E_ARG;
    if (e->n) return DCX_E_ORDER;                 /* only before the first frame */
    if (version == 3 && !e->v3) {
        Dcxv3Geom g;
        layout_geom(&e->L, &g);
        if (!(e->v3 = malloc(sizeof(*e->v3)))) return DCX_E_MEM;
        if (dcxv3_enc_init(e->v3, &g) < 0) { dcxv3_enc_free(e->v3); free(e->v3); e->v3 = NULL; return DCX_E_MEM; }
        e->v3->gop = e->gop;
    }
    e->version = version;
    return 0;
}

/* version 3: per slice side info + contexts, then the frame's maps and tables, then per slice the streams */
static int encode_v3(DcxvEncoder *e, int key, uint8_t **packet, size_t *packet_size)
{
    const Layout *L = &e->L;
    DcxBuf hdr, out[MAXS];
    ptrdiff_t st[3];
    const void *cur[3], *ref[3];
    uint8_t *mo[3], *q;
    int8_t *mx[3], *my[3];
    int i, p, err = 0;
    size_t size;
    for (p = 0; p < 3; p++) { st[p] = L->pw[p]; cur[p] = e->cur[p]; ref[p] = e->prev[p]; }
    for (i = 0; i < L->ns; i++) {
        if (!key)
            for (p = 0; p < L->planes; p++) search_slice_plane(e->s, L, i, p, e->cur[p], e->prev[p], e->full);
        for (p = 0; p < 3; p++) { mo[p] = e->s[i].modes[p]; mx[p] = e->s[i].mvx[p]; my[p] = e->s[i].mvy[p]; }
        dcxv3_enc_analyse(e->v3, i, key, cur, st, ref, st, mo, mx, my);
    }
    memset(&hdr, 0, sizeof(hdr));
    memset(out, 0, sizeof(out));
    if (dcxv3_enc_frame(e->v3, key, &hdr) < 0) err = 1;
    size = 4 + hdr.n;
    for (i = 0; i < L->ns && !err; i++) {
        if (dcxv3_enc_slice(e->v3, i, key, &out[i]) < 0) err = 1;
        size += 4 + out[i].n;
    }
    if (err || !(q = malloc(size))) {
        free(hdr.d);
        for (i = 0; i < L->ns; i++) free(out[i].d);
        return DCX_E_MEM;
    }
    *packet = q;
    *packet_size = size;
    *q++ = (uint8_t)key;
    *q++ = 3;                                  /* bitstream version 3 */
    *q++ = (uint8_t)L->format;
    *q++ = (uint8_t)L->ns;
    memcpy(q, hdr.d, hdr.n);
    q += hdr.n;
    free(hdr.d);
    for (i = 0; i < L->ns; i++) {
        uint32_t n = (uint32_t)out[i].n;
        q[0] = (uint8_t)n; q[1] = (uint8_t)(n >> 8); q[2] = (uint8_t)(n >> 16); q[3] = (uint8_t)(n >> 24);
        q += 4;
        memcpy(q, out[i].d, out[i].n);
        q += out[i].n;
        free(out[i].d);
    }
    return 0;
}

int dcxv_encode(DcxvEncoder *e, const void *const planes[3], const ptrdiff_t strides[3],
                uint8_t **packet, size_t *packet_size, int *keyframe)
{
    const Layout *L;
    DcxBuf out[MAXS];
    int i, p, key;
    size_t size = 4;
    uint8_t *q;
    if (!e || !planes || !strides || !packet || !packet_size) return DCX_E_ARG;
    L = &e->L;
    for (p = 0; p < L->planes; p++) if (!planes[p]) return DCX_E_ARG;
    copy_in(e->cur, planes, strides, L);
    key = e->n % e->gop == 0;
    if (e->version == 3) {
        int r = encode_v3(e, key, packet, packet_size);
        if (r < 0) return r;
        for (p = 0; p < L->planes; p++) { void *t = e->prev[p]; e->prev[p] = e->cur[p]; e->cur[p] = t; }
        e->n++;
        if (keyframe) *keyframe = key;
        return 0;
    }
    memset(out, 0, sizeof(out));
    for (i = 0; i < L->ns; i++) {
        DcxCoder c;
        if (!key)
            for (p = 0; p < L->planes; p++) search_slice_plane(e->s, L, i, p, e->cur[p], e->prev[p], e->full);
        dcx_enc_init(&c, &out[i]);
        for (p = 0; p < L->planes; p++) {
            if (key) dcxv_model_reset(&e->s[i].m[p]);
            code_slice_plane(&c, e->s, L, i, p, e->cur[p], key ? NULL : e->prev[p], 1);
        }
        dcx_enc_flush(&c);
        if (out[i].err) { for (p = 0; p <= i; p++) free(out[p].d); return DCX_E_MEM; }
        size += 4 + out[i].n;
    }
    if (!(q = malloc(size))) { for (i = 0; i < L->ns; i++) free(out[i].d); return DCX_E_MEM; }
    *packet = q;
    *packet_size = size;
    *q++ = (uint8_t)key;
    *q++ = 2;                                  /* bitstream version 2 */
    *q++ = (uint8_t)L->format;
    *q++ = (uint8_t)L->ns;
    for (i = 0; i < L->ns; i++) {
        uint32_t n = (uint32_t)out[i].n;
        q[0] = (uint8_t)n; q[1] = (uint8_t)(n >> 8); q[2] = (uint8_t)(n >> 16); q[3] = (uint8_t)(n >> 24);
        q += 4;
        memcpy(q, out[i].d, out[i].n);
        q += out[i].n;
        free(out[i].d);
    }
    for (p = 0; p < L->planes; p++) { void *t = e->prev[p]; e->prev[p] = e->cur[p]; e->cur[p] = t; }
    e->n++;
    if (keyframe) *keyframe = key;
    return 0;
}

/* ------------------------------------------------------------------ threads: a small pool, the caller works too */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
typedef CRITICAL_SECTION PoolMutex;
typedef CONDITION_VARIABLE PoolCond;
typedef HANDLE PoolThread;
#define pool_lock(m)       EnterCriticalSection(m)
#define pool_unlock(m)     LeaveCriticalSection(m)
#define pool_wait(c, m)    SleepConditionVariableCS(c, m, INFINITE)
#define pool_wake_all(c)   WakeAllConditionVariable(c)
#else
#include <pthread.h>
#include <unistd.h>
typedef pthread_mutex_t PoolMutex;
typedef pthread_cond_t PoolCond;
typedef pthread_t PoolThread;
#define pool_lock(m)       pthread_mutex_lock(m)
#define pool_unlock(m)     pthread_mutex_unlock(m)
#define pool_wait(c, m)    pthread_cond_wait(c, m)
#define pool_wake_all(c)   pthread_cond_broadcast(c)
#endif

typedef struct Pool {
    int nworkers, njobs, next, left, gen, stop;
    void (*fn)(void *ctx, int job);
    void *ctx;
    PoolMutex mu;
    PoolCond go, done;
    PoolThread th[MAXS];
} Pool;

static int cpu_count(void)
{
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
#endif
}

/* runs jobs until none is left; called and returns with p->mu held */
static void pool_work(Pool *p)
{
    while (p->next < p->njobs) {
        int j = p->next++;
        pool_unlock(&p->mu);
        p->fn(p->ctx, j);
        pool_lock(&p->mu);
        if (--p->left == 0) pool_wake_all(&p->done);
    }
}

static void pool_loop(Pool *p)
{
    int seen = 0;
    pool_lock(&p->mu);
    for (;;) {
        while (p->gen == seen && !p->stop) pool_wait(&p->go, &p->mu);
        if (p->stop) break;
        seen = p->gen;
        pool_work(p);
    }
    pool_unlock(&p->mu);
}
#ifdef _WIN32
static DWORD WINAPI pool_main(LPVOID a) { pool_loop((Pool *)a); return 0; }
#else
static void *pool_main(void *a) { pool_loop((Pool *)a); return NULL; }
#endif

/* nworkers threads besides the caller; NULL (everything then runs on the caller) if none can be made */
static Pool *pool_create(int nworkers)
{
    Pool *p;
    int i;
    if (nworkers < 1 || !(p = calloc(1, sizeof(*p)))) return NULL;
#ifdef _WIN32
    InitializeCriticalSection(&p->mu);
    InitializeConditionVariable(&p->go);
    InitializeConditionVariable(&p->done);
#else
    if (pthread_mutex_init(&p->mu, NULL)) { free(p); return NULL; }
    if (pthread_cond_init(&p->go, NULL)) { pthread_mutex_destroy(&p->mu); free(p); return NULL; }
    if (pthread_cond_init(&p->done, NULL)) { pthread_cond_destroy(&p->go); pthread_mutex_destroy(&p->mu); free(p); return NULL; }
#endif
    for (i = 0; i < nworkers && i < MAXS; i++) {
#ifdef _WIN32
        if (!(p->th[i] = CreateThread(NULL, 0, pool_main, p, 0, NULL))) break;
#else
        if (pthread_create(&p->th[i], NULL, pool_main, p)) break;
#endif
    }
    p->nworkers = i;
    return p;
}

static void pool_free(Pool *p)
{
    int i;
    if (!p) return;
    pool_lock(&p->mu);
    p->stop = 1;
    pool_wake_all(&p->go);
    pool_unlock(&p->mu);
    for (i = 0; i < p->nworkers; i++) {
#ifdef _WIN32
        WaitForSingleObject(p->th[i], INFINITE);
        CloseHandle(p->th[i]);
#else
        pthread_join(p->th[i], NULL);
#endif
    }
#ifdef _WIN32
    DeleteCriticalSection(&p->mu);
#else
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->go);
    pthread_mutex_destroy(&p->mu);
#endif
    free(p);
}

/* fn(ctx, 0 .. njobs-1) on the pool's threads and the caller; returns when all are done */
static void pool_run(Pool *p, void (*fn)(void *, int), void *ctx, int njobs)
{
    int j;
    if (!p || !p->nworkers || njobs < 2) { for (j = 0; j < njobs; j++) fn(ctx, j); return; }
    pool_lock(&p->mu);
    p->fn = fn; p->ctx = ctx; p->njobs = njobs; p->next = 0; p->left = njobs; p->gen++;
    pool_wake_all(&p->go);
    pool_work(p);
    while (p->left) pool_wait(&p->done, &p->mu);
    pool_unlock(&p->mu);
}

/* ------------------------------------------------------------------ 16-bit integer depth */
static int d16_size_ok(int w, int h, ptrdiff_t stride)
{
    return w > 0 && h > 0 && w <= D16_SIDE_MAX && h <= D16_SIDE_MAX && (int64_t)w * h <= D16_AREA_MAX && stride >= w;
}
/* threads for this frame only; *threads: 0 = one per CPU */
static void d16_run(void *threads, void (*fn)(void *, int), void *arg, int jobs)
{
    int n = *(int *)threads; Pool *p;
    if (n <= 0) n = cpu_count();
    p = pool_create((n < jobs ? n : jobs) - 1);
    pool_run(p, fn, arg, jobs);
    pool_free(p);
}

int dcx_depth16_encode(const uint16_t *px, int width, int height, ptrdiff_t stride, const DcxDepth16State *from,
                       DcxDepth16State **left, uint8_t **out, size_t *out_size, int threads)
{
    if (!px || !d16_size_ok(width, height, stride) || !out || !out_size) return DCX_E_ARG;
    return d16_encode(px, width, height, stride, (const D16States *)from, (D16States **)left, out, out_size, d16_run, &threads);
}

int dcx_depth16_decode(const uint8_t *in, size_t size, int width, int height, uint16_t *px, ptrdiff_t stride,
                       const DcxDepth16State *from, DcxDepth16State **left, int threads)
{
    if (!in || !size || !d16_size_ok(width, height, stride) || !px) return DCX_E_ARG;
    return d16_decode(in, size, width, height, px, stride, (const D16States *)from, (D16States **)left, d16_run, &threads);
}

int dcx_depth16_needs_state(const uint8_t *in, size_t size)
{
    if (!in) return DCX_E_ARG;
    return !size || in[0] > 31 || !(in[0] & 15) ? DCX_E_DATA : in[0] / D16_FROM;
}

void dcx_depth16_state_free(DcxDepth16State *s) { d16_states_free((D16States *)s); }

/* ------------------------------------------------------------------ decoder */
struct DcxvDecoder {
    Layout L;
    int ready, have_ref, threads, key, pool_size;   /* pool_size: workers asked for when the pool was made */
    int version, simd, pairs, err[MAXS];
    Dcxv3Dec *v3;
    void *cur[3], *prev[3];
    SliceState s[MAXS];
    const uint8_t *data[MAXS];
    uint32_t len[MAXS];
    Pool *pool;
};

void dcxv_decoder_free(DcxvDecoder *d)
{
    int p;
    if (!d) return;
    pool_free(d->pool);
    slices_free(d->s);
    if (d->v3) { dcxv3_dec_free(d->v3); free(d->v3); }
    for (p = 0; p < 3; p++) { free(d->cur[p]); free(d->prev[p]); }
    free(d);
}

DcxvDecoder *dcxv_decoder_create(int width, int height)
{
    DcxvDecoder *d;
    if (width <= 0 || height <= 0) return NULL;
    if (!(d = calloc(1, sizeof(*d)))) return NULL;
    d->L.w = width; d->L.h = height;
    d->simd = -1;
    return d;
}

int dcxv_decoder_set_threads(DcxvDecoder *d, int threads)
{
    if (!d || threads < 0) return DCX_E_ARG;
    d->threads = threads;
    pool_free(d->pool);                        /* made again, at the new size, by the next frame */
    d->pool = NULL;
    d->pool_size = 0;
    return 0;
}

int dcxv_decoder_set_simd(DcxvDecoder *d, int simd)
{
    if (!d || simd < -1 || simd >= DCXV3_SIMD_KINDS) return DCX_E_ARG;
    d->simd = simd;
    if (d->v3) d->v3->simd = dcxv3_pick_simd(&d->v3->g, simd);
    return 0;
}

int dcxv_decoder_get_simd(const DcxvDecoder *d)
{
    if (!d) return DCX_E_ARG;
    if (d->v3) return d->v3->simd;
    return d->simd < 0 ? dcxv3_default_simd() : d->simd && dcxv3_cpu_simd() && dcxv3_simd_ok(d->simd) ? d->simd : 0;
}

/* version 3: one slice, or two slices of a pair in lockstep */
static void decode_v3_job(void *ctx, int j)
{
    DcxvDecoder *d = ctx;
    const Layout *L = &d->L;
    ptrdiff_t st[3];
    int p, i0 = d->pairs ? 2 * j : j, cnt = d->pairs && i0 + 1 < L->ns ? 2 : 1;
    for (p = 0; p < 3; p++) st[p] = L->pw[p];
    d->err[j] = dcxv3_dec_slices(d->v3, i0, cnt, d->cur, st, (const void *const *)d->prev, st) < 0;
}

/* one slice of the current frame: its own range-coded stream and statistics, so the slices run in parallel */
static void decode_slice_job(void *ctx, int i)
{
    DcxvDecoder *d = ctx;
    const Layout *L = &d->L;
    DcxCoder c;
    int p;
    dcx_dec_init(&c, d->data[i], d->len[i]);
    for (p = 0; p < L->planes; p++) {
        if (d->key) dcxv_model_reset(&d->s[i].m[p]);
        code_slice_plane(&c, d->s, L, i, p, d->cur[p], d->key ? NULL : d->prev[p], 0);
    }
}

int dcxv_packet_format(const uint8_t *b, size_t n)
{
    if (!b || n < 4 || (b[1] != 2 && b[1] != 3) || b[2] < 1 || b[2] > 8 || b[3] < 1 || b[3] > MAXS) return DCX_E_DATA;
    return b[2];
}

int dcxv_decode(DcxvDecoder *d, const uint8_t *b, size_t n, void *const planes[3], const ptrdiff_t strides[3], int *format)
{
    size_t pos = 4;
    int i, p, key, fmt, ns, bps, nt, ver;
    Layout *L;
    if (!d || !b || !planes || !strides) return DCX_E_ARG;
    if ((fmt = dcxv_packet_format(b, n)) < 0) return fmt;
    key = b[0] & 1;
    ns = b[3];
    ver = b[1];
    L = &d->L;
    if (!d->ready || L->format != fmt || L->ns != ns || d->version != ver) {   /* (re)build the layout for this stream */
        int w = L->w, h = L->h;
        Layout nl;
        if (layout(&nl, w, h, fmt, ns) < 0 || nl.ns != ns) return DCX_E_DATA;
        slices_free(d->s);
        for (p = 0; p < 3; p++) { free(d->cur[p]); free(d->prev[p]); d->cur[p] = d->prev[p] = NULL; }
        *L = nl;
        if (d->v3) { dcxv3_dec_free(d->v3); free(d->v3); d->v3 = NULL; }
        if (frames_alloc(d->cur, L) < 0 || frames_alloc(d->prev, L) < 0) { d->ready = 0; return DCX_E_MEM; }
        if (ver == 2 && slices_alloc(d->s, L) < 0) { d->ready = 0; return DCX_E_MEM; }
        if (ver == 3) {
            Dcxv3Geom g;
            layout_geom(L, &g);
            if (!(d->v3 = malloc(sizeof(*d->v3)))) { d->ready = 0; return DCX_E_MEM; }
            if (dcxv3_dec_init(d->v3, &g, d->simd) < 0) { dcxv3_dec_free(d->v3); free(d->v3); d->v3 = NULL; d->ready = 0; return DCX_E_MEM; }
        }
        d->version = ver;
        d->ready = 1;
        d->have_ref = 0;
    }
    if (!key && !d->have_ref) return DCX_E_ORDER;
    for (p = 0; p < L->planes; p++) if (!planes[p]) return DCX_E_ARG;
    if (ver == 3) {
        int r = dcxv3_dec_packet(d->v3, b, n), nj;
        if (r == -2) return DCX_E_MEM;
        if (r == -4) return DCX_E_ORDER;
        if (r < 0) return DCX_E_DATA;
        nt = d->threads ? d->threads : cpu_count();
        if (nt > ns) nt = ns;
        d->pairs = dcxv3_use_pairs(ns, nt);
        nj = d->pairs ? (ns + 1) / 2 : ns;
        if (nt > nj) nt = nj;
        if (nt > 1 && d->pool_size < nt - 1) {
            pool_free(d->pool);
            d->pool = pool_create(nt - 1);
            d->pool_size = nt - 1;
        }
        pool_run(nt > 1 ? d->pool : NULL, decode_v3_job, d, nj);
        for (i = 0; i < nj; i++) if (d->err[i]) { d->have_ref = 0; return DCX_E_DATA; }
        goto out;
    }
    for (i = 0; i < ns; i++) {
        uint32_t len;
        if (n - pos < 4) return DCX_E_DATA;
        len = b[pos] | (b[pos + 1] << 8) | (b[pos + 2] << 16) | ((uint32_t)b[pos + 3] << 24);
        pos += 4;
        if (len > n - pos) return DCX_E_DATA;
        d->data[i] = b + pos;
        d->len[i] = len;
        pos += len;
    }
    d->key = key;
    nt = d->threads ? d->threads : cpu_count();
    if (nt > ns) nt = ns;
    if (nt > 1 && d->pool_size < nt - 1) {    /* grows to the slice count of the stream */
        pool_free(d->pool);
        d->pool = pool_create(nt - 1);
        d->pool_size = nt - 1;
    }
    pool_run(nt > 1 ? d->pool : NULL, decode_slice_job, d, ns);
out:
    bps = L->bits == 10 ? 2 : 1;
    for (p = 0; p < L->planes; p++) {
        int y;
        for (y = 0; y < L->ph[p]; y++)
            memcpy((uint8_t *)planes[p] + y * strides[p], (uint8_t *)d->cur[p] + (size_t)y * L->pw[p] * bps, (size_t)L->pw[p] * bps);
        { void *t = d->prev[p]; d->prev[p] = d->cur[p]; d->cur[p] = t; }
    }
    d->have_ref = 1;
    if (format) *format = fmt;
    return 0;
}

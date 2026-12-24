/* Eight blocks of one model at once: included by rbt.c, once per instruction set (LV 2: AVX2, LV 5: AVX-512 F/DQ/VL/BW).
 *
 * All blocks use the same model, so the same channel of eight blocks takes the same path: the eight blocks are the eight
 * elements of a vector. The four lanes of a block (see Plan) stay four vectors in flight. A shorter block waits (its elements
 * are masked) at the end of every group of channels. Rare events (escapes, very long numbers) go through one(), the scalar
 * decoder, for the block that has them. The arithmetic is that of one(), operation by operation. */
#if LV == 5
#define TGT __attribute__((target("avx2,avx512f,avx512dq,avx512vl,avx512bw")))
#define N_(x) x##_5
#else
#define TGT __attribute__((target("avx2")))
#define N_(x) x##_2
#endif
#define FN static inline __attribute__((always_inline)) TGT
#define I __m256i
#if LV == 5
#define D __m512d
#define Q __m512i
#define M __mmask8
#define dset(x) _mm512_set1_pd(x)
#define dload(p) _mm512_loadu_pd(p)
#define dstore(p, v) _mm512_storeu_pd(p, v)
#define dadd(a, b) _mm512_add_pd(a, b)
#define dsub(a, b) _mm512_sub_pd(a, b)
#define dmul(a, b) _mm512_mul_pd(a, b)
#define dabs(a) _mm512_abs_pd(a)
#define dmin(a, b) _mm512_min_pd(a, b)
#define dmax(a, b) _mm512_max_pd(a, b)
#define dcmp(a, b, op) _mm512_cmp_pd_mask(a, b, op)
#define dsel(m, a, b) _mm512_mask_blend_pd(m, b, a)
#define dtrunc(a) _mm512_roundscale_pd(a, 11)
#define d2i(a) _mm512_cvttpd_epi32(a)
#define i2d(a) _mm512_cvtepi32_pd(a)
#define d2f(a) _mm512_cvtpd_ps(a)
#define f2d(a) _mm512_cvtps_pd(a)
#define dgat(p, i) _mm512_i32gather_pd(i, p, 8)
#define qgat(p, i, sc) _mm512_i32gather_epi64(i, p, sc)
#define m2i(m) _mm256_movm_epi32(m)
#define i2m(i) _mm256_movepi32_mask(i)
#define mand(a, b) (__mmask8)((a) & (b))
#define qset(x) _mm512_set1_epi64(x)
#define qstore(p, v) _mm512_storeu_si512(p, v)
#define qadd(a, b) _mm512_add_epi64(a, b)
#define qsub(a, b) _mm512_sub_epi64(a, b)
#define qand(a, b) _mm512_and_si512(a, b)
#define qor(a, b) _mm512_or_si512(a, b)
#define qxor(a, b) _mm512_xor_si512(a, b)
#define qsrl(a, x) _mm512_srl_epi64(a, x)
#define qsll(a, x) _mm512_sll_epi64(a, x)
#define qsrlv(a, b) _mm512_srlv_epi64(a, b)
#define qsllv(a, b) _mm512_sllv_epi64(a, b)
#define qneg(a) _mm512_movm_epi64(_mm512_movepi64_mask(a))
#define qwide(i) _mm512_cvtepu32_epi64(i)
#define qwides(i) _mm512_cvtepi32_epi64(i)
#define qlow(q) _mm512_cvtepi64_epi32(q)
#define q2d(q) _mm512_castsi512_pd(q)
#define d2q(d) _mm512_castpd_si512(d)
#define igat(p, i, sc) _mm256_i32gather_epi32((const int *)(p), i, sc)
#else
typedef struct { __m256d a, b; } D2; typedef struct { __m256i a, b; } Q2;
#define D D2
#define Q Q2
#define M D2
#define LOH(i) _mm256_castsi256_si128(i)
#define HIH(i) _mm256_extracti128_si256(i, 1)
#define DD(x, y) ((D2){x, y})
#define QQ(x, y) ((Q2){x, y})
FN D dset(double x) { __m256d v = _mm256_set1_pd(x); return DD(v, v); }
FN D dload(const double *p) { return DD(_mm256_loadu_pd(p), _mm256_loadu_pd(p + 4)); }
FN void dstore(double *p, D v) { _mm256_storeu_pd(p, v.a); _mm256_storeu_pd(p + 4, v.b); }
FN D dadd(D x, D y) { return DD(_mm256_add_pd(x.a, y.a), _mm256_add_pd(x.b, y.b)); }
FN D dsub(D x, D y) { return DD(_mm256_sub_pd(x.a, y.a), _mm256_sub_pd(x.b, y.b)); }
FN D dmul(D x, D y) { return DD(_mm256_mul_pd(x.a, y.a), _mm256_mul_pd(x.b, y.b)); }
FN D dabs(D x) { __m256d s = _mm256_set1_pd(-0.0); return DD(_mm256_andnot_pd(s, x.a), _mm256_andnot_pd(s, x.b)); }
FN D dmin(D x, D y) { return DD(_mm256_min_pd(x.a, y.a), _mm256_min_pd(x.b, y.b)); }
FN D dmax(D x, D y) { return DD(_mm256_max_pd(x.a, y.a), _mm256_max_pd(x.b, y.b)); }
#define dcmp(x, y, op) DD(_mm256_cmp_pd((x).a, (y).a, op), _mm256_cmp_pd((x).b, (y).b, op))
FN D dsel(M m, D x, D y) { return DD(_mm256_blendv_pd(y.a, x.a, m.a), _mm256_blendv_pd(y.b, x.b, m.b)); }
FN D dtrunc(D x) { return DD(_mm256_round_pd(x.a, 11), _mm256_round_pd(x.b, 11)); }
FN I d2i(D x) { return _mm256_set_m128i(_mm256_cvttpd_epi32(x.b), _mm256_cvttpd_epi32(x.a)); }
FN D i2d(I i) { return DD(_mm256_cvtepi32_pd(LOH(i)), _mm256_cvtepi32_pd(HIH(i))); }
FN __m256 d2f(D x) { return _mm256_set_m128(_mm256_cvtpd_ps(x.b), _mm256_cvtpd_ps(x.a)); }
FN D f2d(__m256 f) { return DD(_mm256_cvtps_pd(_mm256_castps256_ps128(f)), _mm256_cvtps_pd(_mm256_extractf128_ps(f, 1))); }
FN D dgat(const double *p, I i) { return DD(_mm256_i32gather_pd(p, LOH(i), 8), _mm256_i32gather_pd(p, HIH(i), 8)); }
#define qgat(p, i, sc) QQ(_mm256_i32gather_epi64((const long long *)(p), LOH(i), sc), _mm256_i32gather_epi64((const long long *)(p), HIH(i), sc))
FN I m2i(M m) { __m256 l = _mm256_castpd_ps(m.a), h = _mm256_castpd_ps(m.b); return _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(l, h, 0x88)), 0xd8); }
FN M i2m(I i) { return DD(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(LOH(i))), _mm256_castsi256_pd(_mm256_cvtepi32_epi64(HIH(i)))); }
FN M mand(M x, M y) { return DD(_mm256_and_pd(x.a, y.a), _mm256_and_pd(x.b, y.b)); }
FN Q qset(int64_t x) { __m256i v = _mm256_set1_epi64x(x); return QQ(v, v); }
FN void qstore(void *p, Q v) { _mm256_storeu_si256((__m256i *)p, v.a); _mm256_storeu_si256((__m256i *)p + 1, v.b); }
#define Q2OP(name, op) FN Q name(Q x, Q y) { return QQ(op(x.a, y.a), op(x.b, y.b)); }
Q2OP(qadd, _mm256_add_epi64) Q2OP(qsub, _mm256_sub_epi64) Q2OP(qand, _mm256_and_si256) Q2OP(qor, _mm256_or_si256) Q2OP(qxor, _mm256_xor_si256)
Q2OP(qsrlv, _mm256_srlv_epi64) Q2OP(qsllv, _mm256_sllv_epi64)
FN Q qsrl(Q x, __m128i n) { return QQ(_mm256_srl_epi64(x.a, n), _mm256_srl_epi64(x.b, n)); }
FN Q qsll(Q x, __m128i n) { return QQ(_mm256_sll_epi64(x.a, n), _mm256_sll_epi64(x.b, n)); }
FN Q qneg(Q x) { __m256i z = _mm256_setzero_si256(); return QQ(_mm256_cmpgt_epi64(z, x.a), _mm256_cmpgt_epi64(z, x.b)); }
FN Q qwide(I i) { return QQ(_mm256_cvtepu32_epi64(LOH(i)), _mm256_cvtepu32_epi64(HIH(i))); }
FN Q qwides(I i) { return QQ(_mm256_cvtepi32_epi64(LOH(i)), _mm256_cvtepi32_epi64(HIH(i))); }
FN I qlow(Q x) { __m256 l = _mm256_castsi256_ps(x.a), h = _mm256_castsi256_ps(x.b); return _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(l, h, 0x88)), 0xd8); }
FN D q2d(Q x) { return DD(_mm256_castsi256_pd(x.a), _mm256_castsi256_pd(x.b)); }
FN Q d2q(D x) { return QQ(_mm256_castpd_si256(x.a), _mm256_castpd_si256(x.b)); }
#define igat(p, i, sc) _mm256_i32gather_epi32((const int *)(p), i, sc)
#endif
#define iset(x) _mm256_set1_epi32(x)
#define iadd _mm256_add_epi32
#define isub _mm256_sub_epi32
#define iand _mm256_and_si256
#define ior _mm256_or_si256
#define ixor _mm256_xor_si256
#define igt _mm256_cmpgt_epi32
#define ieq _mm256_cmpeq_epi32
#define isel(m, a, b) _mm256_blendv_epi8(b, a, m)
#define iload(p) _mm256_loadu_si256((const __m256i *)(p))
#define istore(p, v) _mm256_storeu_si256((__m256i *)(p), v)

/* A row of a step goes through three stages, each for all lanes in turn: a stage waits long for memory, and the lanes fill that time.
 * What passes from stage to stage: */
typedef struct { D p; I neg, rare, tab, s, k, g, rb, rp; } N_(Mid);
/* 1: the prediction and the place in the decoding table. first: row 0 of the block */
FN void N_(aim)(const Slot *S, N_(Mid) *m_, int i, int first) {
    const Chan *h = S->h; const I zero = _mm256_setzero_si256(), b1 = iload(S->b1), b2 = iload(S->b2), s = iload(S->s); const D h1 = dload(S->h1);
    const D p = dadd(dadd(dadd(dload(S->acc + i * 8), dmul(dset(h->w[0]), h1)), dmul(dset(h->w[1]), dload(S->h2))), dmul(dset(h->w[2]), dload(S->h3)));
    const I o2 = _mm256_min_epi32(_mm256_srli_epi32(iadd(b1, b2), 1), iset(15)); I cx, neg = zero, rare = zero;
    if (h->mv) {
        const D m = dmul(dsub(p, first ? p : h1), dset(h->iunit)); neg = m2i(dcmp(m, dset(0), _CMP_LT_OQ));
        /* the limits .25 .5 .75 1.5 3 8 32 differ in the upper 13 bits of a double: a table instead of seven comparisons */
        const I top = iand(qlow(qsrl(d2q(m), _mm_cvtsi32_si128(32))), iset(0x7fffffff)); rare = igt(top, iset(0x7fefffff));
        const I g = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 6, 7)), _mm256_min_epi32(_mm256_max_epi32(isub(_mm256_srli_epi32(top, 19), iset(0x7f9)), zero), iset(15)));
        const I k = _mm256_max_epi32(_mm256_min_epi32(isub(o2, iset(h->omin)), iset(7)), zero), pp = isub(ixor(iload(S->pr), neg), neg);
        cx = iadd(_mm256_slli_epi32(iadd(iadd(iadd(k, k), k), iadd(pp, iset(1))), 3), g);
    } else { cx = zero; if (h->uo) cx = _mm256_slli_epi32(o2, 4); if (h->uc) cx = ior(cx, _mm256_min_epi32(iload(S->prev + i * 8), iset(15))); }
    m_->p = p; m_->neg = neg; m_->rare = rare; m_->s = s; m_->tab = igat(h->tab4, cx, 4);
}
/* 2: the token, the state and the places in the streams, which the next lane needs. Holds for rare events too: only their value is left to one() */
FN void N_(take)(Slot *S, N_(Mid) *m_, const uint8_t *base, const Model *m, I *rp, I *rb, I live, int full) {
    const I zero = _mm256_setzero_si256(), s = m_->s, at = iand(s, iset(PT - 1)), k = iand(igat(m->sym, iadd(m_->tab, at), 1), iset(255)), e = igat(m->fc, iadd(_mm256_srli_epi32(m_->tab, 4), k), 4), esc = ieq(k, iset(ESC));
    I ns = iadd(_mm256_mullo_epi32(iand(e, iset(65535)), _mm256_srli_epi32(s, PB)), isub(at, _mm256_srli_epi32(e, 16)));
    const I low = _mm256_cmpeq_epi32(_mm256_srli_epi32(ns, 16), zero), wd = iand(igat(base, *rp, 1), iset(65535)); ns = isel(low, ior(_mm256_slli_epi32(ns, 16), wd), ns);
    const I g = isel(esc, iset(S->h->dtype == F32 ? 32 : 64), iand(igt(k, iset(15)), isub(_mm256_srli_epi32(k, 2), iset(2))));
    m_->k = k; m_->g = g; m_->rb = *rb; m_->rp = *rp; m_->rare = ior(m_->rare, esc);
    istore(S->s, full ? ns : isel(live, ns, s)); *rp = iadd(*rp, iand(full ? low : iand(low, live), iset(2))); *rb = iadd(*rb, full ? g : iand(g, live));
}
/* 3: the value. Returns a bit per damaged block */
FN int N_(give)(Slot *S, const N_(Mid) *m_, Flow *F, const uint8_t *base, const Model *m, int i, int first, I live, int full) {
    const Chan *h = S->h; const int dt = h->dtype; const I zero = _mm256_setzero_si256(), k = m_->k, g = m_->g, neg = m_->neg, rb = m_->rb; const D p = m_->p; I rare = m_->rare;
    const I big = igt(k, iset(15)), sm = isub(zero, iadd(iadd(igt(k, zero), igt(k, iset(1))), iadd(igt(k, iset(3)), igt(k, iset(7))))), b = isel(big, iadd(g, iset(3)), sm);
    const I lead = isel(big, ior(iset(4), iand(k, iset(3))), k); I pr, bad = zero; D x; Q out = qset(0); I out4 = zero;
    if (h->mode != BITS) {
        rare = ior(rare, igt(g, iset(25)));
        const I v = iand(_mm256_srlv_epi32(igat(base, _mm256_srli_epi32(rb, 3), 1), iand(rb, iset(7))), isub(_mm256_sllv_epi32(iset(1), g), iset(1)));
        const I z = ior(_mm256_sllv_epi32(lead, g), v); I r = ixor(_mm256_srli_epi32(z, 1), isub(zero, iand(z, iset(1)))); r = isub(ixor(r, neg), neg);
        pr = _mm256_sign_epi32(iset(1), r);
        if (h->mode == GRID) {
            const D u = dmul(dsub(p, dset(h->ref)), dset(h->istep)); D n = dtrunc(dadd(u, dsel(dcmp(u, dset(0), _CMP_LT_OQ), dset(-0.5), dset(0.5)))); n = dsel(dcmp(dabs(u), dset(4503599627370496.0), _CMP_LT_OQ), n, dset(0));
            D vv = dadd(dset(h->ref), dmul(dadd(n, i2d(r)), dset(h->step)));
            if (dt == F32) { const __m256 f = d2f(vv); out4 = _mm256_castps_si256(f); vv = f2d(f); } else out = d2q(vv);
            x = dsel(dcmp(dabs(vv), dset(INFINITY), _CMP_LT_OQ), vv, dset(0));
        } else {
            I q;
            if (h->uniform) q = d2i(dmin(dmax(dadd(dmul(dsub(p, dset(h->ulo)), dset(h->usc)), dset(0.5)), dset(0)), dset((double)(h->nt - 1))));
            else {
                q = igat(h->lut, d2i(dmin(dmax(dmul(dsub(p, dset(h->lo)), dset(h->sc)), dset(0)), dset((double)(h->nlut - 1)))), 4); I move = zero;
                for (int c = 0; c < 3; c++) {          /* mid2[q] = mid[q-1], with nan, which is never greater nor less, at the ends */
                    const I dn = m2i(dcmp(dgat(h->mid2, q), p, _CMP_GT_OQ)), up = m2i(dcmp(dgat(h->mid2 + 1, q), p, _CMP_LE_OQ)); move = iand(ior(dn, up), live); q = iadd(q, isel(dn, dn, isub(zero, up)));
                    if (__builtin_expect(_mm256_testz_si256(move, move), 1)) break;
                }
                if (__builtin_expect(!_mm256_testz_si256(move, move), 0)) {      /* a table with very uneven steps: halving, as in nearest() */
                    I lo = zero, hi = iset((int)h->nt - 1);
                    for (int64_t n = h->nt - 1; n; n >>= 1) { const I md = _mm256_srli_epi32(iadd(lo, hi), 1), go = igt(hi, lo), up = iand(go, m2i(dcmp(dgat(h->mid2 + 1, md), p, _CMP_LE_OQ))); lo = isel(up, iadd(md, iset(1)), lo); hi = isel(_mm256_andnot_si256(up, go), md, hi); }
                    q = lo;
                }
            }
            q = iadd(q, r); const I c = _mm256_max_epi32(_mm256_min_epi32(q, iset((int)h->nt - 1)), zero); bad = ixor(ieq(c, q), iset(-1)); x = dgat(h->val, c);
            if (dt == F32) out4 = igat(h->bits, c, 8); else out = qgat(h->bits, c, 8);
        }
    } else {
        rare = ior(rare, igt(g, iset(56)));
        const Q gq = qwide(g), v = qand(qsrlv(qgat(base, _mm256_srli_epi32(rb, 3), 1), qwide(iand(rb, iset(7)))), qsub(qsllv(qset(1), gq), qset(1)));
        const Q z = qor(qsllv(qwide(lead), gq), v), nq = qwides(neg); Q r = qxor(qsrl(z, _mm_cvtsi32_si128(1)), qsub(qset(0), qand(z, qset(1)))); r = qsub(qxor(r, nq), nq);
        const I zz = ieq(k, zero); pr = _mm256_andnot_si256(zz, ior(ixor(isub(zero, iand(qlow(z), iset(1))), neg), iset(1)));
        const __m128i sh = _mm_cvtsi32_si128(h->shift); const M fin = dcmp(dabs(p), dset(INFINITY), _CMP_LT_OQ);
        if (dt == F32) {
            I t = iand(_mm256_castps_si256(d2f(dmax(dmin(p, dset(3.4e38)), dset(-3.4e38)))), m2i(fin)); t = ixor(t, _mm256_srli_epi32(_mm256_srai_epi32(t, 31), 1));
            I o = _mm256_sll_epi32(iadd(_mm256_sra_epi32(t, sh), qlow(r)), sh); out4 = ixor(o, _mm256_srli_epi32(_mm256_srai_epi32(o, 31), 1)); x = f2d(_mm256_castsi256_ps(out4));
        } else {
            Q t;
            if (dt == F64) { t = qand(d2q(p), qwides(m2i(fin))); t = qxor(t, qsrl(qneg(t), _mm_cvtsi32_si128(1))); }
            else { rare = ior(rare, ixor(m2i(dcmp(dabs(p), dset(2251799813685248.0), _CMP_LT_OQ)), iset(-1))); t = qsub(d2q(dadd(p, dset(6755399441055744.0))), d2q(dset(6755399441055744.0))); }
            if (h->shift) t = qor(qsrl(t, sh), qsll(qneg(t), _mm_cvtsi32_si128(64 - h->shift)));
            const Q o = qsll(qadd(t, r), sh);
            if (dt == F64) { out = qxor(o, qsrl(qneg(o), _mm_cvtsi32_si128(1))); x = q2d(out); }
            else { out = o; x = dsub(q2d(qadd(o, d2q(dset(6755399441055744.0)))), dset(6755399441055744.0)); const Q w = qadd(o, qset(INT64_C(1) << 51)); rare = ior(rare, ixor(ieq(qlow(qsrl(w, _mm_cvtsi32_si128(52))), zero), iset(-1))); }
        }
        if (dt != I64) x = dsel(dcmp(dabs(x), dset(INFINITY), _CMP_LT_OQ), x, dset(0));
        if (h->carry) x = dsel(mand(i2m(zz), fin), p, x);
    }
    rare = iand(rare, live); int wrong = 0; const D h1 = dload(S->h1), h2 = dload(S->h2); const I b1 = iload(S->b1);
    if (__builtin_expect(full && _mm256_testz_si256(rare, rare), 1)) {
        if (dt == F32) istore((int32_t *)S->out + i * 8, out4); else qstore((int64_t *)S->out + i * 8, out);
        dstore(S->x + i * 8, x); istore(S->bo + i * 8, b); istore(S->b2, b1); istore(S->b1, b); istore(S->pr, pr);
        dstore(S->h1, x); dstore(S->h2, first ? x : h1); dstore(S->h3, first ? x : h2);
    } else {                                           /* rows of blocks that are not live here may be done already: they stay */
        const I ok = _mm256_andnot_si256(rare, live); const M okd = i2m(ok);
        if (dt == F32) istore((int32_t *)S->out + i * 8, isel(ok, out4, iload((int32_t *)S->out + i * 8))); else dstore((double *)S->out + i * 8, dsel(okd, q2d(out), dload((double *)S->out + i * 8)));
        dstore(S->x + i * 8, dsel(okd, x, dload(S->x + i * 8))); istore(S->bo + i * 8, isel(ok, b, iload(S->bo + i * 8)));
        istore(S->b2, isel(ok, b1, iload(S->b2))); istore(S->b1, isel(ok, b, b1)); istore(S->pr, isel(ok, pr, iload(S->pr)));
        dstore(S->h1, dsel(okd, x, h1)); dstore(S->h2, dsel(okd, first ? x : h1, h2)); dstore(S->h3, dsel(okd, first ? x : h2, dload(S->h3)));
        int q = _mm256_movemask_ps(_mm256_castsi256_ps(rare));
        if (__builtin_expect(q, 0)) { int32_t s0[8], p0[8], r0[8]; istore(s0, m_->s); istore(p0, m_->rp); istore(r0, rb); for (; q; q &= q - 1) { const int c = __builtin_ctz(q); wrong |= rare_(S, F, m, i, first, c, (uint32_t)s0[c], p0[c], r0[c]) << c; } }
        bad = iand(bad, ok);
    }
    if (h->mode == TABLE) wrong |= _mm256_movemask_ps(_mm256_castsi256_ps(iand(bad, live)));
    return wrong;
}
/* a step: first the rows that all lanes of a block have, the lanes taking turns, then the other rows lane after lane. shared: the lanes read one stream */
FN int N_(steps)(Slot *S, Flow *F, const Model *m, const int cnt, const int *on, const int shared) {
    int32_t cm[4][8]; int bad = 0, top = 0, same = 64; const uint8_t *base = F->base; N_(Mid) z[4]; I rp[4], rb[4], lim[4];
    for (int c = 0; c < 8; c++) {
        int mn = 1 << 20; if (shared) for (int q = 0; q < cnt; q++) { const int l = S[on[q]].len[c]; if (l && l < mn) mn = l; }
        for (int q = 0; q < cnt; q++) { const int l = S[on[q]].len[c]; cm[q][c] = l < mn ? l : mn; if (cm[q][c] > top) top = cm[q][c]; if (cm[q][c] < same) same = cm[q][c]; }
    }
    for (int q = 0; q < cnt; q++) { lim[q] = iload(cm[q]); const int f = shared ? 0 : on[q]; rp[f] = iload(F[f].rp); rb[f] = iload(F[f].rb); }
#define STAGES(first, full) { \
        for (int q = 0; q < cnt; q++) N_(aim)(&S[on[q]], &z[q], i, first); \
        for (int q = 0; q < cnt; q++) { const int f = shared ? 0 : on[q]; N_(take)(&S[on[q]], &z[q], base, m, &rp[f], &rb[f], full ? iset(-1) : igt(lim[q], iset(i)), full); } \
        for (int q = 0; q < cnt; q++) { const int f = shared ? 0 : on[q]; bad |= N_(give)(&S[on[q]], &z[q], &F[f], base, m, i, first, full ? iset(-1) : igt(lim[q], iset(i)), full) << (shared ? 0 : 8 * on[q]); } }
    int i = 0; STAGES(S[on[q]].first, 0)
    for (i = 1; i < same; i++) STAGES(0, 1)
    for (; i < top; i++) STAGES(0, 0)
#undef STAGES
    if (shared) for (int q = 0; q < cnt; q++) {
        Slot *s = &S[on[q]]; int lo = 64, hi = 0; for (int c = 0; c < 8; c++) if (s->len[c] > cm[q][c]) { if (cm[q][c] < lo) lo = cm[q][c]; if (s->len[c] > hi) hi = s->len[c]; }
        for (i = lo; i < hi; i++) { const I live = _mm256_andnot_si256(igt(lim[q], iset(i)), igt(iload(s->len), iset(i))); N_(aim)(s, z, i, 0); N_(take)(s, z, base, m, rp, rb, live, 0); bad |= N_(give)(s, z, F, base, m, i, 0, live, 0); }
    }
    for (int q = 0; q < cnt; q++) { const int f = shared ? 0 : on[q]; istore(F[f].rp, rp[f]); istore(F[f].rb, rb[f]); }
    return bad;
}
TGT __attribute__((noinline)) static int N_(rows)(Slot *S, Flow *F, const Model *m, int cnt, const int *on, int shared) {
    static const int four[4] = {0, 1, 2, 3}; if (cnt == 4) return shared ? N_(steps)(S, F, m, 4, four, 1) : N_(steps)(S, F, m, 4, four, 0);
    return N_(steps)(S, F, m, cnt, on, shared);
}
#undef TGT
#undef N_
#undef FN
#undef I
#undef D
#undef Q
#undef M
#undef dset
#undef dload
#undef dstore
#undef dadd
#undef dsub
#undef dmul
#undef dabs
#undef dmin
#undef dmax
#undef dcmp
#undef dsel
#undef dtrunc
#undef d2i
#undef i2d
#undef d2f
#undef f2d
#undef dgat
#undef qgat
#undef m2i
#undef i2m
#undef mand
#undef qset
#undef qstore
#undef qadd
#undef qsub
#undef qand
#undef qor
#undef qxor
#undef qsrl
#undef qsll
#undef qsrlv
#undef qsllv
#undef qneg
#undef qwide
#undef qwides
#undef qlow
#undef q2d
#undef d2q
#undef igat
#undef LOH
#undef HIH
#undef DD
#undef QQ
#undef Q2OP
#undef iset
#undef iadd
#undef isub
#undef iand
#undef ior
#undef ixor
#undef igt
#undef ieq
#undef isel
#undef iload
#undef istore

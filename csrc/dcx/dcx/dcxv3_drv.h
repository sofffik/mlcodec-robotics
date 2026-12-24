/*
 * dcxv bitstream version 3: decoder driver of one sample size (side info, then samples with the vector or scalar
 * decoder). Included by dcxv3.h once per sample size with PIX, REF and N(name). No include guard.
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 */
static inline int N(dcxv3_dec_slices)(Dcxv3Dec *d, int i0, int cnt, void *const cur[3], const ptrdiff_t cs[3],
                               const void *const ref[3], const ptrdiff_t rs[3])
{
    int p, j;
    for (p = 0; p < d->g.planes; p++) {
        REF r[2];
        int w = d->g.pw[p];
        for (j = 0; j < cnt; j++) {
            int i = i0 + j;
            memset(&r[j], 0, sizeof(r[j]));
            if (d->key) continue;
            r[j].Q = (const PIX *)ref[p]; r[j].qs = rs[p]; r[j].w = w; r[j].h = d->g.ph[p];
            r[j].mvx = d->mvx[i][p]; r[j].mvy = d->mvy[i][p]; r[j].bw = (w + DCXV_BS - 1) / DCXV_BS; r[j].y0 = d->g.y0[i][p];
            {
                DcxCoder c;
                dcx_dec_init(&c, d->sp[i][p].side, d->sp[i][p].nside);
                N(dcxv3_side)(&c, &d->side[i][p], &r[j], d->modes[i][p], w, d->g.y0[i][p], d->g.y1[i][p], 0);
            }
        }
#ifdef DCXV3_SIMD
        if (d->simd) {
            N(Dcxv3Job) J[2];
            for (j = 0; j < cnt; j++) {
                int i = i0 + j;
                N(Dcxv3Job) *q = &J[j];
                q->P = (PIX *)cur[p]; q->ls = cs[p]; q->w = w; q->y0 = d->g.y0[i][p]; q->y1 = d->g.y1[i][p];
                q->ngroups = (q->y1 - q->y0 + DCXV3_KL - 1) / DCXV3_KL;
                q->r = d->key ? NULL : &r[j]; q->modes = d->modes[i][p]; q->pt = (PIX *)d->pt[i]; q->zrow = (const PIX *)d->zrow;
                q->cmap = d->map[p]; q->lut = d->lut[p]; q->words = d->sp[i][p].words; q->raw = d->sp[i][p].raw;
                q->sp = &d->sp[i][p];
#ifdef DCXV3_NEON
                q->nbx = (const uint8_t (*)[32])d->nbx;
#else
                q->pfx = (const int32_t (*)[8])d->pfx;
#endif
            }
#ifdef DCXV3_NEON
            if (d->simd == DCXV3_SIMD_NEON2) {
                if (N(dcxv3x_run2)(&J[0], cnt > 1 ? &J[1] : NULL) < 0) return -1;
            } else {
                for (j = 0; j < cnt; j++) if (N(dcxv3x_run1)(&J[j]) < 0) return -1;
            }
#else
            if ((d->simd == DCXV3_SIMD_PERMUTE ? N(dcxv3x_run_p) : N(dcxv3x_run_g))(&J[0], cnt > 1 ? &J[1] : NULL) < 0)
                return -1;
#endif
            continue;
        }
#endif
        for (j = 0; j < cnt; j++) {
            int i = i0 + j;
            if (N(dcxv3_dec_plane_c)((PIX *)cur[p], cs[p], w, d->g.y0[i][p], d->g.y1[i][p], d->key ? NULL : &r[j], d->modes[i][p],
                                     (PIX *)d->pt[i], d->map[p], d->lut[p], &d->sp[i][p]) < 0)
                return -1;
        }
    }
    return 0;
}

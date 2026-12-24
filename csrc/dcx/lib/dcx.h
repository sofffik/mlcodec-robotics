/*
 * libdcx: standalone C library for the dcx and dcxv lossless codecs (no FFmpeg needed).
 *
 * Copyright (c) 2026 Sofia Budman
 *
 * This copy is part of mlcodec-robotics and is licensed like the rest of it: PolyForm Noncommercial 1.0.0; any commercial
 * use needs a written licence from the author. See LICENSE.md. The original, in https://github.com/sofffik/ffmpeg-dcx,
 * is offered under other terms.
 *
 * Packets (except dcx16) are the same bytes the FFmpeg encoders write: a dcx depth frame from dcx_depth_encode() equals an
 * FFmpeg "dcx" packet (grayf32le), and a dcxv packet equals the FFmpeg "dcxv" packet for the same frames, format,
 * keyframe interval (-g) and slice count (-slices). All functions return 0 or a positive count on success and a
 * negative DCX_E... code on error. Buffers returned through uint8_t ** are released with dcx_free().
 */
#ifndef LIBDCX_H
#define LIBDCX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(LIBDCX_BUILD)
#define DCX_API __declspec(dllexport)
#elif defined(_WIN32) && defined(LIBDCX_DLL)
#define DCX_API __declspec(dllimport)
#elif defined(__GNUC__)
#define DCX_API __attribute__((visibility("default")))
#else
#define DCX_API
#endif

#define DCX_VERSION_MAJOR 1
#define DCX_VERSION_MINOR 4
#define DCX_VERSION_PATCH 0

#define DCX_E_ARG     (-1)    /* invalid argument */
#define DCX_E_MEM     (-2)    /* out of memory */
#define DCX_E_DATA    (-3)    /* corrupt or unsupported data */
#define DCX_E_ORDER   (-4)    /* a dcxv decoder got a non-key packet before its first keyframe */

/* dcxv sample formats; the numbers are the format codes stored in every dcxv packet */
enum DcxvFormat {
    DCXV_YUV420P = 1, DCXV_YUV422P = 2, DCXV_YUV444P = 3, DCXV_GRAY = 4,               /* 8-bit samples */
    DCXV_YUV420P10 = 5, DCXV_YUV422P10 = 6, DCXV_YUV444P10 = 7, DCXV_GRAY10 = 8        /* 10-bit, in uint16 */
};

DCX_API const char *dcx_version(void);
DCX_API void dcx_free(void *p);

/* ---- dcx: one 32-bit float depth frame, coded on its own ----
 * stride is in floats. The bit patterns are kept exactly (any float, including NaN and -0). */
DCX_API int dcx_depth_encode(const float *px, int width, int height, ptrdiff_t stride, uint8_t **out, size_t *out_size);
DCX_API int dcx_depth_decode(const uint8_t *in, size_t size, int width, int height, float *px, ptrdiff_t stride);

/* ---- dcx16: one frame of 16-bit integer depth (uint16, 0 = no depth), for depth cameras ----
 * Use this, not dcx_depth_encode(), for integer depth: as floats the same frame takes more space. stride is in samples.
 * Every frame can stand alone (from = NULL). To save a few per cent in a clip, keep the state its first frame leaves
 * (left != NULL) and pass it as `from` for the other frames, when encoding and when decoding: then a frame needs only
 * that first frame; both must have the same size. threads: a frame is coded in up to 4 strips, 0 = as many threads as
 * there are CPUs, 1 = only the calling thread; same bytes for any value. Sides up to 65535, up to 2^28 pixels. These packets have no FFmpeg encoder yet. A state is never changed by a call, so threads may share it. The decoder checks the pixels and
 * returns DCX_E_DATA for a damaged packet or a wrong state. */
typedef struct DcxDepth16State DcxDepth16State;
DCX_API int dcx_depth16_encode(const uint16_t *px, int width, int height, ptrdiff_t stride, const DcxDepth16State *from,
                               DcxDepth16State **left, uint8_t **out, size_t *out_size, int threads);
DCX_API int dcx_depth16_decode(const uint8_t *in, size_t size, int width, int height, uint16_t *px, ptrdiff_t stride,
                               const DcxDepth16State *from, DcxDepth16State **left, int threads);
/* 1 if the packet was coded from a state, 0 if it stands alone, negative if it is not a dcx16 packet */
DCX_API int dcx_depth16_needs_state(const uint8_t *in, size_t size);
DCX_API void dcx_depth16_state_free(DcxDepth16State *s);

/* ---- dcxv: video, frames coded in order, a keyframe every `gop` frames ----
 * Planes: Y, then U and V (not for GRAY formats). Chroma size: 4:2:0 = ((w+1)/2, (h+1)/2), 4:2:2 = ((w+1)/2, h).
 * 8-bit formats take uint8 samples, 10-bit formats uint16 samples (0..1023). Strides are in BYTES.
 * gop <= 0 means 12 and slices <= 0 means 12 (the FFmpeg defaults; a stream decodes on at most `slices` threads);
 * exhaustive = 1 is FFmpeg's -me 1. */
typedef struct DcxvEncoder DcxvEncoder;
typedef struct DcxvDecoder DcxvDecoder;

DCX_API DcxvEncoder *dcxv_encoder_create(int width, int height, int format, int gop, int slices, int exhaustive);
/* encodes the next frame; *keyframe is set to 1 for keyframes */
DCX_API int dcxv_encode(DcxvEncoder *e, const void *const planes[3], const ptrdiff_t strides[3],
                        uint8_t **packet, size_t *packet_size, int *keyframe);
DCX_API void dcxv_encoder_free(DcxvEncoder *e);
/* bitstream version of the packets: 3 (the default since 1.4; decodes 5-14x faster than 2 on x86-64 with AVX2, about
 * +0.5 % size) or 2. Only before the first frame. Every decoder of libdcx >= 1.3 reads both. */
DCX_API int dcxv_encoder_set_version(DcxvEncoder *e, int version);

DCX_API DcxvDecoder *dcxv_decoder_create(int width, int height);
/* threads that decode the slices of a frame in parallel (same output for any value): 0 = one per CPU (the default),
 * 1 = only the calling thread. A file decodes on at most as many threads as it has slices (-slices / slices=). */
DCX_API int dcxv_decoder_set_threads(DcxvDecoder *d, int threads);
/* reads the format from the packet (returned in *format); planes must be large enough for that format */
DCX_API int dcxv_decode(DcxvDecoder *d, const uint8_t *packet, size_t size, void *const planes[3],
                        const ptrdiff_t strides[3], int *format);
/* version-3 decoder kind: -1 = the fastest for this CPU (default), 0 = scalar, 1 = AVX2 with gathers (fastest on
 * Intel), 2 = AVX2 with permutes (fastest on AMD), 3 = NEON one slice-plane per step (AArch64), 4 = NEON two
 * slice-planes in lockstep. Same output for every value; a kind this build or this CPU cannot run falls back to
 * scalar. dcxv_decoder_get_simd returns the kind in use (or that will be used). */
DCX_API int dcxv_decoder_set_simd(DcxvDecoder *d, int simd);
DCX_API int dcxv_decoder_get_simd(const DcxvDecoder *d);
/* format of a packet without decoding it (or a negative error) */
DCX_API int dcxv_packet_format(const uint8_t *packet, size_t size);
DCX_API void dcxv_decoder_free(DcxvDecoder *d);

#ifdef __cplusplus
}
#endif
#endif /* LIBDCX_H */

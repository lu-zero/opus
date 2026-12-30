/*
 * opus_rs.h - C API of the pure-Rust Opus decoder.
 *
 * This library is independent of the reference libopus and is named
 * `opus_rs` so both can be installed side by side.
 *
 * All decoder handles are opaque.  Functions return the number of samples
 * per channel on success, or one of the negative OPUS_RS_* codes below.
 * `frame_size` is always a capacity in samples per channel.
 */

#ifndef OPUS_RS_H
#define OPUS_RS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(OPUS_RS_BUILD)
#define OPUS_RS_EXPORT __declspec(dllexport)
#elif defined(_WIN32)
#define OPUS_RS_EXPORT __declspec(dllimport)
#elif defined(__GNUC__)
#define OPUS_RS_EXPORT __attribute__((visibility("default")))
#else
#define OPUS_RS_EXPORT
#endif

/** Success. */
#define OPUS_RS_OK 0
/** Invalid argument or configuration. */
#define OPUS_RS_BAD_ARG -1
/** Malformed Opus packet. */
#define OPUS_RS_INVALID_PACKET -2
/** Valid input using an unsupported feature. */
#define OPUS_RS_UNSUPPORTED -3
/** Output buffer too small. */
#define OPUS_RS_BUFFER_TOO_SMALL -4
/** Internal error. */
#define OPUS_RS_INTERNAL -5

/** Opaque single-stream decoder. */
typedef struct OpusRsDecoder OpusRsDecoder;
/** Opaque multistream/projection decoder. */
typedef struct OpusRsMultistreamDecoder OpusRsMultistreamDecoder;

/**
 * Create a decoder for `channels` (1 or 2) at `sample_rate`
 * (8000, 12000, 16000, 24000 or 48000).
 *
 * Returns NULL on failure and stores an OPUS_RS_* code in `error` when it is
 * not NULL.
 */
OPUS_RS_EXPORT OpusRsDecoder *opus_rs_decoder_create(uint32_t sample_rate,
                                                    int channels,
                                                    int *error);

/** Destroy a decoder.  NULL is accepted. */
OPUS_RS_EXPORT void opus_rs_decoder_destroy(OpusRsDecoder *dec);

/**
 * Decode one packet to interleaved f32 PCM in -1..1.
 *
 * `pcm` must hold `frame_size * channels` values.  Returns samples per
 * channel or a negative OPUS_RS_* code.
 *
 * When `fec` is non-zero, `frame_size` is the number of samples per channel
 * to reconstruct (H) from the in-band FEC data of this packet, like the
 * `frame_size` argument of opus_decode() with `decode_fec = 1`.  It must be
 * a positive multiple of 2.5 ms.
 */
OPUS_RS_EXPORT int opus_rs_decode_float(OpusRsDecoder *dec,
                                        const uint8_t *data, size_t len,
                                        float *pcm, size_t frame_size,
                                        int fec);

/** Decode one packet to interleaved i16 PCM (same `fec` rules as above). */
OPUS_RS_EXPORT int opus_rs_decode(OpusRsDecoder *dec, const uint8_t *data,
                                  size_t len, int16_t *pcm, size_t frame_size,
                                  int fec);

/** Conceal a lost packet into interleaved f32 PCM. */
OPUS_RS_EXPORT int opus_rs_decode_loss_float(OpusRsDecoder *dec, float *pcm,
                                             size_t samples);

/** Conceal a lost packet into interleaved i16 PCM. */
OPUS_RS_EXPORT int opus_rs_decode_loss(OpusRsDecoder *dec, int16_t *pcm,
                                       size_t samples);

/** Enable or disable ignoring the extension container. */
OPUS_RS_EXPORT int opus_rs_decoder_set_ignore_extensions(OpusRsDecoder *dec,
                                                        int ignore);

/** Final range coder state of the last decoded frame. */
OPUS_RS_EXPORT uint32_t opus_rs_decoder_last_range(const OpusRsDecoder *dec);

/** Reset the decoder state. */
OPUS_RS_EXPORT void opus_rs_decoder_reset(OpusRsDecoder *dec);

/**
 * Set the output gain in Q7.8 dB (OPUS_SET_GAIN), -32768..=32767.
 * Returns OPUS_RS_OK or OPUS_RS_BAD_ARG.
 */
OPUS_RS_EXPORT int opus_rs_decoder_set_gain(OpusRsDecoder *dec, int32_t gain);

/** Get the output gain in Q7.8 dB. */
OPUS_RS_EXPORT int opus_rs_decoder_get_gain(const OpusRsDecoder *dec,
                                           int32_t *gain);

/**
 * Create a multistream/projection decoder from OpusHead extradata.
 *
 * Handles mapping families 0, 1, 2 and 255 (plain channel mapping) and
 * family 3 (projection; its demixing matrix is read from the OpusHead).
 */
OPUS_RS_EXPORT OpusRsMultistreamDecoder *
opus_rs_multistream_decoder_create(const uint8_t *extradata, size_t len,
                                   uint32_t sample_rate, int *error);

/**
 * Create a projection decoder for mapping family 3 with an explicit
 * column-wise Q15 demixing matrix (overrides the matrix in the OpusHead).
 */
OPUS_RS_EXPORT OpusRsMultistreamDecoder *
opus_rs_multistream_decoder_create_projection(const uint8_t *extradata,
                                              size_t len, uint32_t sample_rate,
                                              const int16_t *demixing_matrix,
                                              size_t demixing_len, int *error);

/** Destroy a multistream decoder.  NULL is accepted. */
OPUS_RS_EXPORT void
opus_rs_multistream_decoder_destroy(OpusRsMultistreamDecoder *dec);

/** Decode a multistream packet to interleaved f32 PCM. */
OPUS_RS_EXPORT int opus_rs_multistream_decode_float(
    OpusRsMultistreamDecoder *dec, const uint8_t *data, size_t len, float *pcm,
    size_t frame_size);

/** Decode a multistream packet to interleaved i16 PCM. */
OPUS_RS_EXPORT int opus_rs_multistream_decode(OpusRsMultistreamDecoder *dec,
                                              const uint8_t *data, size_t len,
                                              int16_t *pcm,
                                              size_t frame_size);

/**
 * Parse OpusHead extradata.  Output pointers may be NULL.
 */
OPUS_RS_EXPORT int opus_rs_head_parse(const uint8_t *extradata, size_t len,
                                     int *channels, int *mapping_family,
                                     int *streams, int *coupled_streams);

#ifdef __cplusplus
}
#endif

#endif /* OPUS_RS_H */

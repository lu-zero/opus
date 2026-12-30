/* Generate DRED reference data with libopus.
 *
 * Encodes a short deterministic PCM stream with DRED enabled, locates the
 * DRED extension (ID 126) in the packet padding, parses it with
 * opus_dred_parse() and prints the payload, the parsed metadata and hashes of
 * the recovered features/latents/state and of the DRED-synthesized audio.
 *
 * Build against a DRED-enabled libopus (see docs/DRED.md):
 *   cc -O2 -I include -I src -I celt -I dnn -o /tmp/gen_dred \
 *      tools/gen_dred_reference.c build-dred-static/src/libopus.a -lm -lpthread
 *
 * The tool uses libopus internals (opus_private.h, dred_decoder.h) on purpose:
 * the DRED container is not exposed through the public API and OpusDRED is an
 * opaque struct, so the reference values can only be extracted from inside.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include <opus.h>
#include "opus_private.h"
#include "dred_decoder.h"

#define FS 48000
#define FRAME_SIZE 960 /* 20 ms */
#define NUM_FRAMES 50  /* 1 s of input */
#define DRED_FRAMES 20 /* 200 ms of redundant history */
#define MAX_PACKET 1500

static unsigned int rng_state = 0x51ed270bu;

static unsigned int xs(void)
{
    unsigned int x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static uint64_t fnv1a(const void *data, size_t len, uint64_t h)
{
    const unsigned char *p = (const unsigned char *)data;
    size_t i;
    for (i = 0; i < len; i++) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static void gen_pcm(opus_int16 *pcm, int n)
{
    int i;
    for (i = 0; i < n; i++) {
        double t = i / (double)FS;
        double v = 8000.0 * sin(2 * M_PI * 440.0 * t)
                 + 4000.0 * sin(2 * M_PI * 1234.0 * t)
                 + 1500.0 * sin(2 * M_PI * 77.0 * t);
        int noise = (int)(xs() % 2001) - 1000;
        int s = (int)(v + noise);
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        pcm[i] = (opus_int16)s;
    }
}

static void print_hex(const unsigned char *data, int len)
{
    int i;
    for (i = 0; i < len; i++) printf("%02x", data[i]);
}

/* Locate the DRED extension the same way src/opus_decoder.c does. */
static int find_dred_ext(const unsigned char *packet, opus_int32 len,
                         opus_extension_data *out, int *padding_len_out)
{
    const unsigned char *frames[48];
    opus_int16 size[48];
    const unsigned char *padding;
    opus_int32 padding_len;
    OpusExtensionIterator iter;
    int nb_frames;
    int ret;

    ret = opus_packet_parse_impl(packet, len, 0, NULL, frames, size, NULL, NULL,
                                &padding, &padding_len);
    if (ret < 0) return ret;
    nb_frames = ret;
    if (padding_len_out) *padding_len_out = (int)padding_len;
    opus_extension_iterator_init(&iter, padding, padding_len, nb_frames);
    ret = opus_extension_iterator_find(&iter, out, DRED_EXTENSION_ID);
    return ret;
}

int main(void)
{
    OpusEncoder *enc;
    OpusDecoder *dec;
    OpusDREDDecoder *dred_dec;
    OpusDRED *dred;
    opus_int16 pcm[NUM_FRAMES * FRAME_SIZE];
    opus_int16 pcm_out[FRAME_SIZE];
    unsigned char packet[MAX_PACKET];
    unsigned char packets[NUM_FRAMES][MAX_PACKET];
    int packet_len[NUM_FRAMES];
    unsigned char dred_packet[MAX_PACKET];
    int dred_packet_len = 0;
    int dred_packet_index = -1;
    int err;
    int i;

    gen_pcm(pcm, NUM_FRAMES * FRAME_SIZE);

    enc = opus_encoder_create(FS, 1, OPUS_APPLICATION_VOIP, &err);
    if (!enc || err != OPUS_OK) {
        fprintf(stderr, "opus_encoder_create failed: %d\n", err);
        return 1;
    }
    opus_encoder_ctl(enc, OPUS_SET_BITRATE(24000));
    opus_encoder_ctl(enc, OPUS_SET_COMPLEXITY(10));
    opus_encoder_ctl(enc, OPUS_SET_PACKET_LOSS_PERC(20));
    opus_encoder_ctl(enc, OPUS_SET_DRED_DURATION(DRED_FRAMES));

    printf("# encoder: 48 kHz mono VOIP, 24 kbps, complexity 10, loss 20%%, DRED duration %d (10 ms units)\n", DRED_FRAMES);
    printf("# pcm: %d frames of %d samples, deterministic test signal\n", NUM_FRAMES, FRAME_SIZE);

    for (i = 0; i < NUM_FRAMES; i++) {
        opus_extension_data ext;
        int padding_len = 0;
        int nbytes;
        int found;

        nbytes = opus_encode(enc, pcm + i * FRAME_SIZE, FRAME_SIZE, packet, MAX_PACKET);
        if (nbytes < 0) {
            fprintf(stderr, "opus_encode frame %d failed: %d\n", i, nbytes);
            return 1;
        }
        memcpy(packets[i], packet, nbytes);
        packet_len[i] = nbytes;
        memset(&ext, 0, sizeof(ext));
        found = find_dred_ext(packet, nbytes, &ext, &padding_len);
        printf("pkt %02d size %4d frames %d padding %3d dred_ext %d", i, nbytes,
               opus_packet_get_nb_frames(packet, nbytes), padding_len, found);
        if (found > 0) {
            printf(" frame %d id %d len %d prefix", ext.frame, ext.id, ext.len);
            if (ext.len >= 2) printf(" '%c' %d", ext.data[0], ext.data[1]);
            printf(" data");
            print_hex(ext.data, ext.len);
            printf(" padding");
            print_hex(packet + nbytes - padding_len, padding_len);
            memcpy(dred_packet, packet, nbytes);
            dred_packet_len = nbytes;
            dred_packet_index = i;
        }
        printf("\n");
    }

    if (dred_packet_index < 0) {
        fprintf(stderr, "no DRED extension found in any packet\n");
        return 1;
    }

    printf("\n# last DRED packet: index %d, %d bytes\n", dred_packet_index, dred_packet_len);
    printf("# packet hex ");
    print_hex(dred_packet, dred_packet_len);
    printf("\n");

    dred_dec = opus_dred_decoder_create(&err);
    if (!dred_dec || err != OPUS_OK) {
        fprintf(stderr, "opus_dred_decoder_create failed: %d\n", err);
        return 1;
    }
    dred = opus_dred_alloc(&err);
    if (!dred || err != OPUS_OK) {
        fprintf(stderr, "opus_dred_alloc failed: %d\n", err);
        return 1;
    }

    {
        int dred_end = -1;
        int ret = opus_dred_parse(dred_dec, dred, dred_packet, dred_packet_len,
                                  FS, FS, &dred_end, 0);
        uint64_t h_features = 0xcbf29ce484222325ULL;
        uint64_t h_state = 0xcbf29ce484222325ULL;
        uint64_t h_latents = 0xcbf29ce484222325ULL;
        int audio_samples;

        printf("dred_parse ret %d (available samples), dred_end %d\n", ret, dred_end);
        if (ret < 0) {
            fprintf(stderr, "opus_dred_parse failed: %d\n", ret);
            return 1;
        }
        printf("dred_offset %d (2.5 ms units) nb_latents %d process_stage %d\n",
               dred->dred_offset, dred->nb_latents, dred->process_stage);

        h_features = fnv1a(dred->fec_features,
                           (size_t)(2 * dred->nb_latents) * DRED_NUM_FEATURES * sizeof(float),
                           h_features);
        h_state = fnv1a(dred->state, sizeof(dred->state), h_state);
        h_latents = fnv1a(dred->latents,
                          (size_t)dred->nb_latents * (DRED_LATENT_DIM + 1) * sizeof(float),
                          h_latents);
        printf("hash features %016llx\n", (unsigned long long)h_features);
        printf("hash state    %016llx\n", (unsigned long long)h_state);
        printf("hash latents  %016llx\n", (unsigned long long)h_latents);

        /* Decode the whole available history in 20 ms chunks, oldest first.
           A fresh decoder per chunk is primed with the packets preceding the
           DRED packet, so the PLC has real audio history; this keeps each
           hash independent of the PLC state left by the previous chunk. */
        {
            uint64_t h_audio_all = 0xcbf29ce484222325ULL;
            int nonzero = 0;
            int off;
            printf("dred audio chunks (primed decoder, oldest first):\n");
            for (off = (ret / FRAME_SIZE - 1) * FRAME_SIZE; off >= 0; off -= FRAME_SIZE) {
                uint64_t h_chunk = 0xcbf29ce484222325ULL;
                int nz = 0;
                dec = opus_decoder_create(FS, 1, &err);
                if (!dec || err != OPUS_OK) {
                    fprintf(stderr, "opus_decoder_create failed: %d\n", err);
                    return 1;
                }
                for (i = 0; i < dred_packet_index; i++) {
                    if (opus_decode(dec, packets[i], packet_len[i], pcm_out, FRAME_SIZE, 0) < 0) {
                        fprintf(stderr, "priming decode of packet %d failed\n", i);
                        return 1;
                    }
                }
                audio_samples = opus_decoder_dred_decode(dec, dred, off, pcm_out, FRAME_SIZE);
                opus_decoder_destroy(dec);
                if (audio_samples <= 0) {
                    printf("  offset %4d ret %d\n", off, audio_samples);
                    continue;
                }
                for (i = 0; i < audio_samples; i++) {
                    if (pcm_out[i] != 0) nz++;
                }
                h_chunk = fnv1a(pcm_out, (size_t)audio_samples * sizeof(opus_int16), h_chunk);
                h_audio_all = fnv1a(pcm_out, (size_t)audio_samples * sizeof(opus_int16), h_audio_all);
                nonzero += nz;
                printf("  offset %4d ret %4d nonzero %4d hash %016llx\n", off,
                       audio_samples, nz, (unsigned long long)h_chunk);
            }
            printf("hash audio all %016llx (nonzero samples %d)\n",
                   (unsigned long long)h_audio_all, nonzero);
        }
    }

    opus_dred_free(dred);
    opus_dred_decoder_destroy(dred_dec);
    opus_encoder_destroy(enc);
    return 0;
}

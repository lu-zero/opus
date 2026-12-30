/* Decode a stream of length-prefixed Opus packets with libopus and dump raw
 * PCM for comparison with the Rust decoder.
 *
 * Input (stdin): repeated [u32 LE length][payload].
 * Output: repeated [u32 LE samples][i16 interleaved PCM].
 *
 * Usage: opus_ref_pcm <channels> <output.pcm> [rate]
 *
 * `rate` is the decoder output rate (8000, 12000, 16000, 24000 or 48000) and
 * defaults to 48000.
 *
 * Build:
 *   cc -O2 -I ../libopus/include -o /tmp/opus_ref_pcm \
 *      tools/opus_ref_pcm.c ../libopus/libopus.a -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <opus.h>

int main(int argc, char **argv) {
    int channels = argc > 1 ? atoi(argv[1]) : 2;
    const char *path = argc > 2 ? argv[2] : "-";
    int rate = argc > 3 ? atoi(argv[3]) : 48000;
    FILE *out = strcmp(path, "-") == 0 ? stdout : fopen(path, "wb");
    OpusDecoder *dec;
    opus_int16 pcm[5760 * 2];
    unsigned char pkt[1500];
    uint32_t len;
    int err;

    if (!out) {
        perror(path);
        return 1;
    }
    dec = opus_decoder_create(rate, channels, &err);
    if (err != OPUS_OK) {
        fprintf(stderr, "opus_decoder_create: %s\n", opus_strerror(err));
        return 1;
    }

    while (fread(&len, 4, 1, stdin) == 1) {
        int n;
        uint32_t samples;
        if (len > sizeof(pkt) || fread(pkt, 1, len, stdin) != len) {
            fprintf(stderr, "bad packet\n");
            return 1;
        }
        n = opus_decode(dec, pkt, (opus_int32)len, pcm, 5760, 0);
        if (n < 0) {
            fprintf(stderr, "decode error %d\n", n);
            return 1;
        }
        samples = (uint32_t)n;
        fwrite(&samples, 4, 1, out);
        fwrite(pcm, sizeof(opus_int16), (size_t)n * channels, out);
    }
    opus_decoder_destroy(dec);
    if (out != stdout) fclose(out);
    return 0;
}

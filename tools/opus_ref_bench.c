/* Benchmark the reference libopus decoder on a length-prefixed packet stream.
 *
 * Input (stdin): repeated [u32 LE length][Opus packet], e.g. from
 *   target/debug/examples/dump_mka assets/testvector01.mka
 *
 * Usage: opus_ref_bench <label> [channels]
 *
 * Build:
 *   cc -O2 -I ../libopus/include -o /tmp/opus-core/opus_ref_bench \
 *      tools/opus_ref_bench.c ../libopus/libopus.a -lm
 *
 * The decode loop is timed; demuxing and packet loading happen before the
 * timer starts.  `opus_decode_float` is used to match the Rust benchmark's
 * `decode_float`.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <opus.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv) {
    const char *label = argc > 1 ? argv[1] : "stream";
    int channels = argc > 2 ? atoi(argv[2]) : 2;
    unsigned char **packets = NULL;
    uint32_t *lengths = NULL;
    size_t count = 0, capacity = 0;
    uint32_t len;
    int err;
    OpusDecoder *dec;
    float *pcm;
    long samples = 0;
    double start, elapsed;
    size_t i;

    while (fread(&len, 4, 1, stdin) == 1) {
        unsigned char *packet = malloc(len ? len : 1);
        if (!packet || fread(packet, 1, len, stdin) != len) {
            fprintf(stderr, "short read\n");
            return 1;
        }
        if (count == capacity) {
            capacity = capacity ? capacity * 2 : 1024;
            packets = realloc(packets, capacity * sizeof(*packets));
            lengths = realloc(lengths, capacity * sizeof(*lengths));
            if (!packets || !lengths) {
                fprintf(stderr, "out of memory\n");
                return 1;
            }
        }
        packets[count] = packet;
        lengths[count] = len;
        count++;
    }

    dec = opus_decoder_create(48000, channels, &err);
    if (!dec || err != OPUS_OK) {
        fprintf(stderr, "opus_decoder_create: %d\n", err);
        return 1;
    }
    pcm = malloc(sizeof(float) * 5760 * channels);
    if (!pcm) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    start = now();
    for (i = 0; i < count; i++) {
        int n = opus_decode_float(dec, packets[i], (opus_int32)lengths[i], pcm,
                                 5760, 0);
        if (n < 0) {
            fprintf(stderr, "decode error %d at packet %zu\n", n, i);
            return 1;
        }
        samples += n;
    }
    elapsed = now() - start;

    printf(
        "%-8s packets %5zu samples %8ld audio %7.3f s decode %6.3f s = %6.1fx realtime\n",
        label, count, samples, samples / 48000.0, elapsed,
        (samples / 48000.0) / elapsed);

    free(pcm);
    opus_decoder_destroy(dec);
    for (i = 0; i < count; i++) free(packets[i]);
    free(packets);
    free(lengths);
    return 0;
}

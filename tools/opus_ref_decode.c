/* Decode a stream of length-prefixed Opus packets with the reference
 * libopus decoder and print per-packet metadata and a PCM hash.
 *
 * Input (stdin): repeated [u32 LE length][payload], as produced by
 *   cargo run --example dump_mka -- file.mka
 *
 * Usage: opus_ref_decode <channels> [--fec]
 *
 * Output, one line per packet:
 *   pkt <i> size <n> frames <m> spf <s> bw <b> ch <c> samples <k> hash <h>
 * or
 *   pkt <i> size <n> error <e>
 * followed by
 *   total <samples>
 *
 * Build:
 *   cc -O2 -I ../libopus/include -o /tmp/opus_ref \
 *      tools/opus_ref_decode.c ../libopus/libopus.a -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <opus.h>

static uint64_t hash_pcm(const opus_int16 *pcm, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= (uint16_t)pcm[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    int channels = argc > 1 ? atoi(argv[1]) : 2;
    int fec = argc > 2 && strcmp(argv[2], "--fec") == 0;
    OpusDecoder *dec;
    int err;
    opus_int16 pcm[5760 * 2];
    unsigned char pkt[1500];
    long total = 0;
    int i = 0;

    dec = opus_decoder_create(48000, channels, &err);
    if (err != OPUS_OK) {
        fprintf(stderr, "opus_decoder_create: %s\n", opus_strerror(err));
        return 1;
    }

    uint32_t len;

    while (fread(&len, 4, 1, stdin) == 1) {
        if (len > sizeof(pkt)) {
            fprintf(stderr, "packet too large: %u\n", len);
            return 1;
        }
        if (fread(pkt, 1, len, stdin) != len) {
            fprintf(stderr, "short read\n");
            return 1;
        }
        {
            int frames = opus_packet_get_nb_frames(pkt, (opus_int32)len);
            int spf = opus_packet_get_samples_per_frame(pkt, 48000);
            int bw = opus_packet_get_bandwidth(pkt);
            int ch = opus_packet_get_nb_channels(pkt);
            int n = opus_decode(dec, pkt, (opus_int32)len, pcm, 5760, fec);
            opus_uint32 rng = 0;
            opus_decoder_ctl(dec, OPUS_GET_FINAL_RANGE(&rng));
            if (n < 0) {
                printf("pkt %d size %u error %d\n", i, len, n);
            } else {
                printf("pkt %d size %u frames %d spf %d bw %d ch %d samples %d range %08x hash %016llx\n",
                       i, len, frames, spf, bw, ch, n, rng,
                       (unsigned long long)hash_pcm(pcm, (size_t)n * channels));
                total += n;
            }
        }
        i++;
    }
    printf("total %ld\n", total);
    opus_decoder_destroy(dec);
    return 0;
}

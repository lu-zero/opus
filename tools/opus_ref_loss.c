/* Decode a stream of length-prefixed Opus packets with libopus, applying one
 * action per packet, for comparing loss/FEC/concealment behaviour with the
 * Rust decoder.
 *
 * Input (stdin): repeated [u32 LE length][payload] (see examples/dump_mka.rs).
 * Actions file: one byte per packet:
 *   0 = decode, 1 = drop (packet loss / PLC), 2 = decode in-band FEC with
 *   H = the packet's own duration, 3 = reset the decoder state,
 *   4 = decode in-band FEC with H = the last decoded duration,
 *   5 = decode in-band FEC with H = twice the packet duration (capped 120 ms),
 *   6 = decode in-band FEC with H = half the packet duration (rounded down to
 *       2.5 ms).
 * Output: repeated [u32 LE samples][i16 interleaved PCM].
 *
 * Usage: opus_ref_loss <channels> <rate> <output.pcm> <actions> [gain]
 *
 * Build:
 *   cc -O2 -I ../libopus/include -o /tmp/opus_ref_loss \
 *      tools/opus_ref_loss.c ../libopus/libopus.a -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <opus.h>

int main(int argc, char **argv) {
    int channels = argc > 1 ? atoi(argv[1]) : 2;
    int rate = argc > 2 ? atoi(argv[2]) : 48000;
    const char *path = argc > 3 ? argv[3] : "-";
    const char *actions_path = argc > 4 ? argv[4] : NULL;
    int gain = argc > 5 ? atoi(argv[5]) : 0;
    FILE *out = strcmp(path, "-") == 0 ? stdout : fopen(path, "wb");
    FILE *actions = actions_path ? fopen(actions_path, "rb") : stdin;
    OpusDecoder *dec;
    opus_int16 pcm[5760 * 2];
    unsigned char pkt[1500];
    int err;
    int last_samples = rate / 50; /* 20 ms */
    uint32_t len;
    int action;

    if (!out) {
        perror(path);
        return 1;
    }
    if (!actions) {
        perror(actions_path);
        return 1;
    }
    dec = opus_decoder_create(rate, channels, &err);
    if (err != OPUS_OK) {
        fprintf(stderr, "opus_decoder_create: %s\n", opus_strerror(err));
        return 1;
    }
    err = opus_decoder_ctl(dec, OPUS_SET_GAIN(gain));
    if (err != OPUS_OK) {
        fprintf(stderr, "opus_decoder_ctl(SET_GAIN): %s\n", opus_strerror(err));
        return 1;
    }

    while ((action = fgetc(actions)) != EOF) {
        int n = 0;
        if (action != 3) {
            if (fread(&len, 4, 1, stdin) != 1 ||
                len > sizeof(pkt) || fread(pkt, 1, len, stdin) != len) {
                fprintf(stderr, "bad packet\n");
                return 1;
            }
        }
        if (action == 1) {
            n = opus_decode(dec, NULL, 0, pcm, last_samples, 0);
        } else if (action == 2) {
            int fs = opus_packet_get_nb_samples(pkt, (opus_int32)len, rate);
            n = opus_decode(dec, pkt, (opus_int32)len, pcm, fs, 1);
        } else if (action == 4) {
            n = opus_decode(dec, pkt, (opus_int32)len, pcm, last_samples, 1);
        } else if (action == 5) {
            int fs = opus_packet_get_nb_samples(pkt, (opus_int32)len, rate);
            int h = fs * 2 > 5760 ? 5760 : fs * 2;
            n = opus_decode(dec, pkt, (opus_int32)len, pcm, h, 1);
        } else if (action == 6) {
            int fs = opus_packet_get_nb_samples(pkt, (opus_int32)len, rate);
            int u = rate / 400;
            int h = (fs / 2) / u * u;
            n = opus_decode(dec, pkt, (opus_int32)len, pcm, h, 1);
        } else if (action == 3) {
            opus_decoder_ctl(dec, OPUS_RESET_STATE);
        } else {
            n = opus_decode(dec, pkt, (opus_int32)len, pcm, 5760, 0);
        }
        if (n < 0) {
            fprintf(stderr, "decode error %d\n", n);
            return 1;
        }
        if (action == 0 || action == 2 || action == 4 || action == 5 || action == 6) {
            last_samples = n;
        }
        if (action != 3) {
            uint32_t samples = (uint32_t)n;
            fwrite(&samples, 4, 1, out);
            fwrite(pcm, sizeof(opus_int16), (size_t)n * channels, out);
        }
    }
    opus_decoder_destroy(dec);
    if (out != stdout) fclose(out);
    if (actions != stdin) fclose(actions);
    return 0;
}

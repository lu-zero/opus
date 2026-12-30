/* Smoke test for the opus_rs C API.
 *
 * Build and run with `just test-capi`, or manually:
 *   cargo cbuild --release --features capi
 *   cc -O2 -I target/<triple>/release/include/opus-rs \
 *      -o /tmp/opus_rs_smoke tools/capi_smoke.c \
 *      -L target/<triple>/release -lopus_rs \
 *      -Wl,-rpath,$PWD/target/<triple>/release
 */
#include <math.h>
#include <stdio.h>
#include <opus_rs.h>

/* First SILK packet of testvector02 (mono, 20 ms). */
static const unsigned char PACKET[] = {
    24, 0, 117, 35, 193, 30, 132, 212, 10, 126, 208, 7, 81, 52, 218, 159,
    252, 5, 41, 239, 159, 65, 1, 87, 181, 124, 31, 132, 62, 64,
};

int main(void) {
    int err = 0;
    float pcm[5760 * 2];
    double energy = 0;
    int nonzero = 0;
    int i;
    int n;
    OpusRsDecoder *dec = opus_rs_decoder_create(48000, 2, &err);
    if (!dec) {
        fprintf(stderr, "opus_rs_decoder_create failed: %d\n", err);
        return 1;
    }
    n = opus_rs_decode_float(dec, PACKET, sizeof(PACKET), pcm, 5760, 0);
    if (n <= 0) {
        fprintf(stderr, "opus_rs_decode_float failed: %d\n", n);
        opus_rs_decoder_destroy(dec);
        return 1;
    }
    for (i = 0; i < n * 2; i++) {
        energy += (double)pcm[i] * pcm[i];
        if (pcm[i] != 0) nonzero++;
    }
    printf("decoded %d samples/channel, %d nonzero, rms %.6f, range %08x\n",
           n, nonzero, sqrt(energy / (n * 2)), opus_rs_decoder_last_range(dec));
    opus_rs_decoder_destroy(dec);
    return nonzero > 0 ? 0 : 1;
}

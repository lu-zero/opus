/* Generate soft-clipping golden data with libopus.
 *
 * Build:
 *   cc -O2 -I ../libopus/include -o /tmp/gen_softclip \
 *      tools/gen_softclip_reference.c ../libopus/libopus.a -lm
 *
 * Output per block:
 *   c <channels> n <samples> mem <m0> <m1>
 *   <input floats>
 *   <output floats>
 */
#include <stdio.h>
#include <stdint.h>
#include <opus.h>

static unsigned int xs(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

int main(void) {
    unsigned int state = 0xc0ffee;
    float mem[2] = {0, 0};
    float x[64];
    int block;

    for (block = 0; block < 12; block++) {
        int channels = 1 + (int)(xs(&state) % 2);
        int n = 1 + (int)(xs(&state) % 20);
        int i;
        for (i = 0; i < n * channels; i++) {
            /* Mix of quiet and loud samples to exercise both branches. */
            x[i] = ((int)(xs(&state) % 7001) - 3500) / 1000.0f;
        }
        printf("c %d n %d mem %.9g %.9g\n", channels, n, mem[0], mem[1]);
        for (i = 0; i < n * channels; i++) printf("%.9g%c", x[i], i + 1 == n * channels ? '\n' : ' ');
        opus_pcm_soft_clip(x, n, channels, mem);
        for (i = 0; i < n * channels; i++) printf("%.9g%c", x[i], i + 1 == n * channels ? '\n' : ' ');
    }
    return 0;
}

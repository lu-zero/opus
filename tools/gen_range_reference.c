/* Generate a golden range-coder vector from the reference libopus sources.
 *
 * Build (from this repository):
 *   cc -O2 -I ../libopus/celt -I ../libopus/include -o /tmp/gen_range \
 *      tools/gen_range_reference.c
 *
 * The output is a text file consumed by src/range.rs tests:
 *   seed <n>
 *   u <ft> <val>
 *   b <bits> <val>
 *   i <sym>                 (icdf = {2,1,0}, ftb = 2)
 *   l <fs> <decay> <val>
 *   data <hex>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CELT_C
#include "entcode.h"
#include "entenc.h"
#include "entdec.h"

#include "entenc.c"
#include "entdec.c"
#include "entcode.c"

/* laplace.c is small; include it for the CELT energy distribution. */
#include "laplace.c"

static unsigned int xs(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

#define STORAGE 4096

int main(int argc, char **argv) {
    unsigned int seed = argc > 1 ? (unsigned int)atoi(argv[1]) : 1;
    unsigned int state = seed;
    ec_enc enc;
    unsigned char buf[STORAGE];
    int ops[2048][4];
    int nops = 0;
    int i;

    memset(buf, 0, sizeof(buf));
    ec_enc_init(&enc, buf, STORAGE);

    for (i = 0; i < 600; i++) {
        int kind = xs(&state) % 4;
        if (kind == 0) {
            unsigned int ft = 2 + xs(&state) % 1000;
            unsigned int val = xs(&state) % ft;
            ec_enc_uint(&enc, val, ft);
            ops[nops][0] = 0; ops[nops][1] = (int)ft; ops[nops][2] = (int)val; nops++;
        } else if (kind == 1) {
            unsigned int bits = 1 + xs(&state) % 16;
            unsigned int val = xs(&state) & ((1u << bits) - 1);
            ec_enc_bits(&enc, val, bits);
            ops[nops][0] = 1; ops[nops][1] = (int)bits; ops[nops][2] = (int)val; nops++;
        } else if (kind == 2) {
            unsigned int sym = xs(&state) % 3;
            static const unsigned char icdf[3] = {2, 1, 0};
            ec_enc_icdf(&enc, (int)sym, icdf, 2);
            ops[nops][0] = 2; ops[nops][1] = (int)sym; nops++;
        } else {
            int val = (int)(xs(&state) % 200) - 100;
            unsigned int fs = 100 + xs(&state) % 1000;
            int decay = 4000 + (int)(xs(&state) % 5000);
            int v = val;
            ec_laplace_encode(&enc, &v, fs, decay);
            ops[nops][0] = 3; ops[nops][1] = (int)fs; ops[nops][2] = decay; ops[nops][3] = v; nops++;
        }
    }
    ec_enc_done(&enc);

    printf("seed %u\n", seed);
    for (i = 0; i < nops; i++) {
        switch (ops[i][0]) {
        case 0: printf("u %d %d\n", ops[i][1], ops[i][2]); break;
        case 1: printf("b %d %d\n", ops[i][1], ops[i][2]); break;
        case 2: printf("i %d\n", ops[i][1]); break;
        default: printf("l %d %d %d\n", ops[i][1], ops[i][2], ops[i][3]); break;
        }
    }
    printf("data ");
    for (i = 0; i < STORAGE; i++) printf("%02x", buf[i]);
    printf("\n");
    return 0;
}

/* Generate projection-matrix golden data with libopus.
 *
 * Build:
 *   cc -O2 -ffp-contract=off -I ../libopus/include -I ../libopus/src \
 *      -I ../libopus/celt -o /tmp/gen_projection \
 *      tools/gen_projection_reference.c ../libopus/libopus.a -lm
 *
 * `-ffp-contract=off` keeps the float accumulation bit-identical to the
 * scalar Rust implementation (no FMA contraction).
 *
 * Output, one line per order/channel-count:
 *   order <o> channels <n> matrix <hash> output <hash>
 */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "opus_private.h"
#include "mapping_matrix.h"
#include "opus_projection.h"

#define SAMPLES 16

static unsigned int xs(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static uint64_t hash_i16(const int16_t *v, int n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    int i;
    for (i = 0; i < n; i++) {
        h ^= (uint16_t)v[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(void) {
    int order;
    for (order = 1; order <= 5; order++) {
        const MappingMatrix *table;
        const int16_t *data;
        int32_t data_size;
        int acn = (order + 1) * (order + 1);
        int variant;
        if (mapping_matrix_get_ambisonic(order, &table, &data, &data_size) != OPUS_OK)
            continue;
        for (variant = 0; variant < 2; variant++) {
            int channels = acn + 2 * variant;
            MappingMatrix *demix;
            int16_t *matrix_data;
            int32_t matrix_size = mapping_matrix_get_size(table->cols, table->rows);
            int ch, i;
            float input[64 * SAMPLES];
            float output[64 * SAMPLES];
            unsigned int state = 0x12345678;

            demix = (MappingMatrix *)malloc(matrix_size);
            mapping_matrix_init_transposed(demix, table->cols, table->rows,
                                           table->gain, data, data_size);
            matrix_data = mapping_matrix_get_data(demix);

            for (i = 0; i < channels * SAMPLES; i++) {
                input[i] = ((float)xs(&state) / 4294967296.0f) * 2.0f - 1.0f;
            }
            memset(output, 0, sizeof(output));
            for (ch = 0; ch < channels; ch++) {
                mapping_matrix_multiply_channel_out_float(
                    demix, input + ch, ch, channels, output, channels, SAMPLES);
            }
            printf("order %d channels %d matrix %016llx out", order, channels,
                   (unsigned long long)hash_i16(matrix_data,
                                               channels * table->rows));
            for (i = 0; i < channels * SAMPLES; i++) {
                uint32_t bits;
                memcpy(&bits, &output[i], 4);
                printf(" %08x", bits);
            }
            printf("\n");
            free(demix);
        }
    }
    return 0;
}

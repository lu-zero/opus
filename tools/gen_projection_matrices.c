/* Generate the family 3 demixing matrices written by the libopus
 * projection encoder, matching the orders and channel counts of
 * tests/data/projection_reference.txt.
 *
 * Build:
 *   cc -O2 -I ../libopus/include -o /tmp/gen_projection_matrices \
 *      tools/gen_projection_matrices.c ../libopus/libopus.a -lm
 *
 * Output, one line per order and channel count:
 *   order <o> channels <c> streams <n> coupled <m> matrix <hex bytes>
 *
 * The bytes are the column-major little-endian Q15 demixing matrix as
 * stored in an OpusHead of mapping family 3.
 */
#include <stdio.h>
#include <stdlib.h>
#include <opus.h>
#include <opus_projection.h>

int main(void) {
    int order;
    for (order = 1; order <= 5; order++) {
        int acn = (order + 1) * (order + 1);
        int variant;
        for (variant = 0; variant < 2; variant++) {
            int channels = acn + 2 * variant;
            int streams = (channels + 1) / 2;
            int coupled = channels / 2;
            int err = OPUS_OK;
            int size = 0;
            unsigned char *buf;
            int i;
            OpusProjectionEncoder *enc = opus_projection_ambisonics_encoder_create(
                48000, channels, 3, &streams, &coupled,
                OPUS_APPLICATION_RESTRICTED_LOWDELAY, &err);
            if (enc == NULL) {
                fprintf(stderr, "order %d channels %d: create failed %d\n", order, channels, err);
                return 1;
            }
            opus_projection_encoder_ctl(enc, OPUS_PROJECTION_GET_DEMIXING_MATRIX_SIZE(&size));
            buf = (unsigned char *)malloc((size_t)size);
            if (!buf) {
                fprintf(stderr, "out of memory\n");
                return 1;
            }
            opus_projection_encoder_ctl(enc, OPUS_PROJECTION_GET_DEMIXING_MATRIX(buf, size));
            printf("order %d channels %d streams %d coupled %d matrix ", order, channels,
                   streams, coupled);
            for (i = 0; i < size; i++) printf("%02x", buf[i]);
            printf("\n");
            free(buf);
            opus_projection_encoder_destroy(enc);
        }
    }
    return 0;
}

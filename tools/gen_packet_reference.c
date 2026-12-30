/* Generate a packet-parsing conformance corpus using libopus.
 *
 * Build (from this repository, after building libopus):
 *   cc -O2 -I ../libopus/include -I ../libopus/src -o /tmp/gen_packet \
 *      tools/gen_packet_reference.c ../libopus/libopus.a -lm
 *
 * Output: two lines per case, regular and self-delimited framing:
 *   p <hex packet> err
 *   p <hex packet> ok <toc> <payload_offset> <count> <size0> ...
 *   s <hex packet> err
 *   s <hex packet> ok <toc> <payload_offset> <count> <packet_offset> <padding> <size0> ...
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <opus.h>
#include "opus_private.h"

static unsigned int xs(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void print_hex(const unsigned char *data, int len) {
    int j;
    for (j = 0; j < len; j++) printf("%02x", data[j]);
}

int main(void) {
    unsigned int state = 0x5eed1234;
    unsigned char data[256];
    const unsigned char *frames[48];
    opus_int16 size[48];
    int i;

    for (i = 0; i < 4000; i++) {
        int len = (int)(xs(&state) % 96);
        int j;
        unsigned char toc;
        int offset = 0;
        int ret;

        for (j = 0; j < len; j++) data[j] = (unsigned char)xs(&state);

        /* Half the cases keep a random TOC, half use a valid-looking one so
         * that the deeper code paths are exercised. */
        if (len > 0 && (i & 1)) {
            data[0] = (unsigned char)((xs(&state) & 0xfc) | (data[0] & 0x03));
            if ((data[0] & 3) == 3 && len > 1) {
                data[1] &= 0x7f;
                if (xs(&state) & 1) data[1] &= 0x3f;
            }
        }

        /* Regular framing. */
        ret = opus_packet_parse(data, len, &toc, frames, size, &offset);
        printf("p ");
        print_hex(data, len);
        if (ret < 0) {
            printf(" err\n");
        } else {
            printf(" ok %u %d %d", toc, offset, ret);
            for (j = 0; j < ret; j++) printf(" %d", size[j]);
            printf("\n");
        }

        /* Self-delimiting framing. */
        {
            int packet_offset = 0;
            const unsigned char *padding = NULL;
            opus_int32 padding_len = 0;
            ret = opus_packet_parse_impl(data, len, 1, &toc, frames, size,
                                        &offset, &packet_offset, &padding,
                                        &padding_len);
            printf("s ");
            print_hex(data, len);
            if (ret < 0) {
                printf(" err\n");
            } else {
                printf(" ok %u %d %d %d %d", toc, offset, ret, packet_offset,
                       (int)padding_len);
                for (j = 0; j < ret; j++) printf(" %d", size[j]);
                printf("\n");
            }
        }
    }
    return 0;
}

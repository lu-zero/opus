/* Generate an extension-container conformance corpus with libopus.
 *
 * Build (from this repository, after building libopus):
 *   cc -O2 -I ../libopus/include -I ../libopus/src -I ../libopus/celt \
 *      -o /tmp/gen_ext tools/gen_extension_reference.c ../libopus/libopus.a -lm
 *
 * Output, one case per line:
 *   ok <nb_frames> <padding-hex> | <frame>:<id>:<data-hex>,...
 *   bad <nb_frames> <padding-hex> <ret> | <parsed-so-far>,...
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

static void print_exts(const opus_extension_data *ext, int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (i) printf(",");
        printf("%d:%d:", ext[i].frame, ext[i].id);
        {
            int j;
            for (j = 0; j < ext[i].len; j++) printf("%02x", ext[i].data[j]);
        }
    }
}

int main(void) {
    unsigned int state = 0x0badf00d;
    unsigned char data[4096];
    opus_extension_data exts[256];
    opus_extension_data parsed[256];
    int case_no;

    for (case_no = 0; case_no < 300; case_no++) {
        int nb_frames = 1 + (int)(xs(&state) % 4);
        int next = 0;
        int f;
        int i;
        int len;

        for (f = 0; f < nb_frames; f++) {
            int count = (int)(xs(&state) % 4);
            for (i = 0; i < count; i++) {
                int id = 3 + (int)(xs(&state) % 125);
                int ext_len;
                int j;
                /* Exercise the 0/1-byte short form and long lacing
                 * (including lengths above 255). */
                if (id < 32) {
                    ext_len = (int)(xs(&state) % 2);
                } else if (case_no % 50 == 0 && xs(&state) % 8 == 0) {
                    /* A few multi-byte lacing lengths. */
                    ext_len = 250 + (int)(xs(&state) % 60);
                } else {
                    ext_len = (int)(xs(&state) % 12);
                }
                exts[next].id = (opus_int16)id;
                exts[next].frame = (opus_int16)f;
                exts[next].len = ext_len;
                exts[next].data = NULL; /* assigned below */
                next++;
                (void)j;
            }
        }

        /* Assign payload pointers into a dedicated area. */
        {
            static unsigned char payload[1 << 16];
            int pos = 0;
            for (i = 0; i < next; i++) {
                int j;
                exts[i].data = &payload[pos];
                for (j = 0; j < exts[i].len; j++) payload[pos + j] = (unsigned char)xs(&state);
                pos += exts[i].len;
            }
        }

        len = opus_packet_extensions_generate(data, sizeof(data), exts, next,
                                             nb_frames, 0);
        if (len < 0) {
            printf("gen_err %d\n", len);
            continue;
        }

        {
            opus_int32 nb = 256;
            int ret = opus_packet_extensions_parse(data, len, parsed, &nb, nb_frames);
            if (ret < 0) {
                printf("bad %d ", nb_frames);
                for (i = 0; i < len; i++) printf("%02x", data[i]);
                printf(" %d | ", ret);
                print_exts(parsed, nb);
                printf("\n");
            } else {
                int count = opus_packet_extensions_count(data, len, nb_frames);
                printf("ok %d ", nb_frames);
                for (i = 0; i < len; i++) printf("%02x", data[i]);
                printf(" | ");
                print_exts(parsed, nb);
                printf(" ; count %d\n", count);
            }
        }

        /* Truncated variants. */
        if (len > 2) {
            int cut = 1 + (int)(xs(&state) % 3);
            int short_len = len - cut;
            opus_int32 nb = 256;
            int ret = opus_packet_extensions_parse(data, short_len, parsed, &nb, nb_frames);
            if (ret < 0) {
                printf("bad %d ", nb_frames);
                for (i = 0; i < short_len; i++) printf("%02x", data[i]);
                printf(" %d | ", ret);
                print_exts(parsed, nb);
                printf("\n");
            } else {
                printf("ok %d ", nb_frames);
                for (i = 0; i < short_len; i++) printf("%02x", data[i]);
                printf(" | ");
                print_exts(parsed, nb);
                printf(" ; count %d\n", opus_packet_extensions_count(data, short_len, nb_frames));
            }
        }
    }
    return 0;
}

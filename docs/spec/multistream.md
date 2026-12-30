# Multistream packets, channel mapping and projection

| | |
| --- | --- |
| Status | normative for families 0, 1 and 255 (RFC 7845) and 2 and 3 (RFC 8486) |
| RFC sections | 6716 Appendix B; 7845 sections 3, 5.1 and 5.1.1; 8486 sections 3 to 6 |
| Other documents | "Encapsulation of Opus in ISO Base Media File Format" 4.3.2 and 4.3.3 |
| Reference | libopus v1.6.1-139-g02ba31e1, `src/opus_multistream_decoder.c`, `src/opus_projection_decoder.c`, `src/mapping_matrix.c` |
| Wire format | OpusHead or dOps, and several Opus packets joined in one |
| Conformance data | `tests/data/projection_reference.txt` |

This spec describes behaviour only. It contains no reference source code.
`[reference]` marks behaviour of the reference that the RFCs do not state.

Symbols: C output channels, N streams, M coupled (stereo) streams,
K = N + M decoded channels.

## 1. OpusHead

All fields are little endian.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | "OpusHead" |
| 8 | 1 | version. Accept 0..15, reject 16 and above |
| 9 | 1 | C, not 0 |
| 10 | 2 | pre-skip, samples at 48 kHz |
| 12 | 4 | input sample rate, information only, 0 = unknown |
| 16 | 2 | output gain, signed, Q7.8 dB: multiply by 10^(gain / (20 * 256)) |
| 18 | 1 | mapping family |
| 19 | | mapping table, absent for family 0 |

| Family | Meaning | C allowed | Table |
| --- | --- | --- | --- |
| 0 | mono or stereo | 1, 2 | none: N = 1, M = C - 1, mapping 0, 1 |
| 1 | surround, Vorbis channel order | 1..8 | N, M, C mapping bytes |
| 2 | ambisonics | (n+1)^2 or (n+1)^2 + 2, n = 0..14 | N, M, C mapping bytes |
| 3 | ambisonics with a matrix | as family 2 | N, M, 2 * K * C matrix bytes |
| 240..254 | experimental | | unknown to this spec |
| 255 | no defined meaning | 1..255 | N, M, C mapping bytes |

* Invalid: N = 0, M > N, K > 255, a mapping byte that is >= K and not 255, or a
  header too short for its table.
* Ignore extra bytes after the table when the version is 15 or less.
* **Unknown family:** do not decode the packets. Use only the first 19 header
  bytes and the comment header. RFC 8486 section 5.2: a demuxer that meets a
  family it does not recognize "SHOULD NOT attempt to decode the packets". It
  replaces the RFC 7845 rule to act as if the family were 255.

Ambisonic channels are in ACN order with SN3D scaling: channel k has order
floor(sqrt(k)). With C = (n+1)^2 + 2, the last two are ordinary left and right.
A channel that is not coded has mapping byte 255 (family 2) or a zero matrix
row (family 3).

### 1.1 The dOps box (MP4)

MP4 files have the same information in the `dOps` box, with these differences:
no "OpusHead" magic, version 0 instead of 1, and **big endian** integers. The
offsets are from the start of the box content:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | version. Must be 0; do not read the rest for other values |
| 1 | 1 | C |
| 2 | 2 | pre-skip, samples at 48 kHz |
| 4 | 4 | input sample rate |
| 8 | 2 | output gain, signed, Q7.8 dB |
| 10 | 1 | mapping family |
| 11 | | if the family is not 0: N, M, C mapping bytes |

* All other rules for the fields are those of OpusHead. A family 2 table is the
  same bytes as there.
* **Family 3 is not defined** for this box: the document has only the table with
  mapping bytes, and it does not say in which byte order a matrix would be.
  Refuse it.
* The pre-skip here is only information. The edit list of the file says what to
  drop.
* A sample of the file is one packet as in section 2.

Matroska does not use this form. Its CodecPrivate is a complete OpusHead, little
endian.

## 2. Packet

One Opus packet per stream, in stream order. The first N - 1 use self-delimited
framing, the last one uses ordinary framing
([packet-framing.md](packet-framing.md)). Streams 0..M-1 are decoded with two
output channels and streams M..N-1 with one. The channel count in each TOC can
differ from that and can change from packet to packet.

Check the whole packet before decoding anything:

1. Length 0 means loss: every stream conceals.
2. The packet is invalid if its length is < 2 * N - 1. `[reference]`
3. Parse each stream. It is invalid if any stream is malformed, if bytes run
   out, or if the streams do not all have the same duration.
4. If the duration is more than the caller's buffer: "buffer too small". Buffers
   over 120 ms count as 120 ms.

These errors leave all decoder states unchanged. If one stream fails later,
return its error. Streams before it have already advanced. `[reference]`

Then decode each stream. A request for FEC goes to every stream. The final
range of the packet is the XOR of the final ranges of all streams.

## 3. Mapping (families 0, 1, 2, 255)

For output channel c with mapping byte v:

* v < 2 * M: stream v / 2, left if v is even, right if odd.
* 2 * M <= v < K: stream v - M, its only channel.
* v = 255: silence.

One decoded channel can feed several outputs, and some can be unused. Unused
streams must still be decoded, since the final range includes them.

**Family 2 has no matrix.** Its mapping table works exactly as in family 1 (RFC
8486 section 3.1), and the outputs of this section are already the ambisonic
channels. Do not apply section 4, and do not derive a matrix from the ambisonic
order. Only family 3 mixes channels, and it always carries its matrix in the
header. K need not equal C, since mapping bytes can be 255 or repeated.

The reference encoder codes each ambisonic channel of family 2 as a mono stream
and the two non-diegetic channels as one coupled stream. `[reference]` Coupled
streams come first in the packet but these channels come last in the output, so
the table is not the identity then:

| C | N | M | Mapping table |
| --- | --- | --- | --- |
| 4 | 4 | 0 | 0 1 2 3 |
| 6 | 5 | 1 | 2 3 4 5 0 1 |
| 11 | 10 | 1 | 2 3 4 5 6 7 8 9 10 0 1 |

A decoder must follow the table in the header, not assume these layouts.

## 4. Projection (family 3 only)

The matrix D has C rows and K columns of signed 16-bit little endian values,
stored column by column. The entry for output r and decoded channel k is at
byte 2 * (k * C + r) of the matrix. Its value is the integer / 32768.

Decoded channels are numbered as in section 3: 0..2M-1 are the left and right
channels of the coupled streams, 2M..K-1 the mono streams.

    out[r] = sum over k of D[r][k] * decoded[k]

**Float output.** The sum above, starting from 0. The reference adds k in
increasing order in single precision.

**16-bit output.** `[reference]` Convert each decoded channel to 16 bits first
([soft-clip.md](soft-clip.md), clipping included). Then
out[r] = sum of (d * s + 16384) >> 15, with d the stored integer and s the
sample. The sum wraps modulo 2^16. It is not clamped. An implementation can
clamp instead, but it then differs from the reference on overload.

**24-bit output.** The same with 24-bit samples and a 32-bit sum.

**C different from K.** RFC 8486 allows it. The reference does not fully
support it `[reference]`:

* C > K is refused when the decoder is created.
* C < K is accepted, but only decoded channels 0..C-1 are used. Columns C and
  above are ignored, which is not what the RFC says.

Implement the RFC rule for both: always use all K decoded channels and all K
columns, and produce C outputs, whether C is smaller or larger than K. Both rules
agree when C = K, which is what the reference encoder produces.

Refuse a matrix whose size is not 2 * K * C. The reference also refuses a
matrix over 65004 bytes, the limit for one Ogg page. `[reference]`

The output gain in OpusHead applies as usual, and for family 3 it can carry a
scale for the matrix. Apply it before 16-bit conversion.

## 5. Test expectations

`projection_reference.txt` has one line per order and channel count: a hash of
the demixing matrix, then 16 samples of C channels as float bit patterns,
interleaved. The matrices are those that the reference encoder writes in family 3
headers. A decoder gets its matrix from the header and needs no built-in
matrices, so they are test input and not part of this spec. The file can be
used only together with those headers or matrices.

Family 2 was checked with the reference encoder for C = 4, 6, 9, 11, 16 and 18:
with a tone in one input channel, the mapping of section 3 alone returns it in
the same output channel, with nothing in the others. The same test with family 3
and no matrix spreads the tone over other channels.

| M | K | Mapping byte | Source |
| --- | --- | --- | --- |
| 1 | 3 | 0 | stream 0, left |
| 1 | 3 | 1 | stream 0, right |
| 1 | 3 | 2 | stream 1 |
| 1 | 3 | 255 | silence |
| 1 | 3 | 3 | invalid header |
| 2 | 5 | 3 | stream 1, right |
| 2 | 5 | 4 | stream 2 |

16-bit projection of one term: d = 16384, s = 3 gives (49152 + 16384) >> 15 = 2.
d = -16384, s = 3 gives (-49152 + 16384) >> 15 = -1.

# DRED payload and features

| | |
| --- | --- |
| Status | experimental (not in RFC 6716). The format can change |
| Reference | libopus v1.6.1-139-g02ba31e1, `dnn/dred_decoder.c`, `dnn/dred_rdovae_dec.c`, `src/opus_decoder.c` |
| Wire format | extension id 126, prefix bytes `44 0c`, then a range-coded payload |
| Tables | [dred-tables.json](dred-tables.json) |
| Conformance data | section 8 |

This spec describes behaviour only. It contains no reference source code.

A packet can carry a low-rate description of the audio before it, up to 1.04 s.
A decoder that lost packets uses it to rebuild the gap. This spec covers the
payload up to the feature vectors, and which vector belongs to which output
time. [neural-plc.md](neural-plc.md) covers the audio.

The base audio never depends on DRED. An error in DRED data must not affect it.

## 1. Finding the payload

1. Parse the packet ([packet-framing.md](packet-framing.md)). If that fails,
   report an error.
2. Go through the extensions ([extensions.md](extensions.md)) in order. Take
   the first with id 126 that is longer than 2 bytes and starts with `44`
   ("D") and `0c` (version 12). Ignore other entries with id 126, and go on.
3. If the extension area turns out to be malformed before such an entry is
   found, report an error. Do not look at what follows the entry.
4. If there is none, the packet has no DRED. This is not an error.

The payload is what follows the 2 prefix bytes. Let P be its size in bytes.
Let f be the frame index of the extension times the frame duration, in units
of 2.5 ms.

## 2. Header

Start a range decoder ([range-coder.md](range-coder.md)) on the payload.
"uint(n)" is a uniform integer 0..n-1. Read in this order:

| Field | Coding |
| --- | --- |
| q0, first quantiser level | uint(16) |
| dq, level growth | uint(8) |
| extra | if uint(2) is 1: 32 * uint(256), otherwise 0 |
| position | uint(32) |
| qmax, highest level | see below |

    offset = 16 - position - extra + f

The offset is in units of 2.5 ms and can be negative. It is 16 + f at most.

**qmax** is coded only if q0 < 14 and dq > 0. Let n = 14 - q0. Decode one symbol k
from 0..n with the frequencies n, 1, 1, ..., 1, total 2n:

* k = 0, the interval from 0 to n: qmax is 15.
* k = 1..n, the interval from n + k - 1 to n + k: qmax = q0 + k, so q0 + 1 to 14.

This is not uint(2n). For k = 0 the decoder must be updated with the whole
interval of size n, or all later symbols are wrong.

If it is not coded, qmax is 15.

## 3. State and latent vectors

A coefficient with table entries `scale`, `decay` and `p0`:

1. If decay is 0 or p0 is 255, the value is 0 and nothing is read.
2. Otherwise read v with range-coder.md section 8.4, with p0 * 128 and
   decay * 128.
3. Limit v to -1024..1024.
4. The coefficient is v * 256 / scale. Use 1 for a scale of 0.

**State:** 50 coefficients, with the `state` tables at level q0.

**Latent vectors**, newest first. The caller asks for at most F feature frames
of 10 ms. The number of vectors to read is at most

    min(26, ceil(max(0, F + ceil(offset / 4)) / 4))

Before each vector, stop if 8 * P - (bits used) <= 7. For vector k = 0, 1, ...:

    level = min(qmax, q0 + floor((step[dq] * k + 8) / 16))
    step = 0, 2, 3, 4, 6, 8, 12, 16

Read 25 coefficients with the `latent` tables at that level. Append a 26th
value, level / 8 - 1. It is computed, not read.

Let L be the number of vectors read. L can be 0. There is no other check: a
damaged payload gives wrong values, not an error.

## 4. What to report

For a request of S samples at rate R, F = ceil(100 * S / R). Then:

    available = max(0, L * R / 25 - offset * R / 400)
    silent end = max(0, -offset * R / 400)

"Available" is the distance in samples from the start of the packet's audio
back to the start of the oldest vector. "Silent end" is the part of this, next
to the packet, that no vector covers. All divisions are exact for the Opus
rates. Limit S so that 100 * S does not overflow.

Without DRED both are 0. A packet can have DRED with L = 0.

## 5. Feature network

Layers are defined in [nn-layers.md](nn-layers.md). Array names start with
`dec_`, for example `dec_gru1_input_weights_int8`. All names and sizes are in
nn-layers.md section 6. `dense1` and `hidden_init` have float weights, all others
int8.

**Start.** From the 50 state coefficients:

    x = tanh(hidden_init(state))      50 -> 128
    h = tanh(gru_init(x))            128 -> 320

`gru_init` is a plain dense layer, not a recurrent unit. Only `gru1` to `gru5` are
recurrent. Split h into the start states of five recurrent units, 64 cells each, in
order. Clear the memories of the five convolutions (32 values each).

**Each latent vector**, newest first. B is a list that grows:

    B = tanh(dense1(vector))                                      26 -> 96
    for j = 1..5:
        run gruj on B, state hj                        size of B -> 64
        append gated unit gluj(hj) to B                       64 -> 64
        y = tanh(conv_densej(B))                       size of B -> 32
        append tanh(convj(previous y, y)) to B                64 -> 32
        keep y as the memory of convolution j
    output(B), linear                                        576 -> 80

The size of B is 96, 192, 288, 384 and 480 at the recurrent units. It is 64
more at `conv_dense`.

The 80 outputs are four feature vectors of 20 values, newest first. So vector
k gives feature vectors 4k to 4k + 3, and a higher index is older audio.

**Feature vector:** 18 cepstral coefficients, pitch, voicing. They are
described in neural-plc.md section 3. One vector stands for 10 ms.

## 6. From features to output time

The caller wants H samples at rate R that start D samples before the start of
the packet's audio. Let T = R / 100.

    base = floor((D + offset * T / 4) / T) - 2

offset * T / 4 is a whole number for all Opus rates. Output block n (10 ms,
n = 0 is the oldest in the request) uses feature vector base - n.

Before the call, clear the vector queue of the concealment. Then go through
n = 0, 1, ..., max(1, floor(H / T)) - 1. If "fresh" is
set (neural-plc.md section 4), start at n = -2 instead: the concealment needs
two more vectors to start.

| base - n | Action |
| --- | --- |
| 0 to 4L - 1 | add this vector to the queue |
| 4L or more | count one missing vector |
| negative | nothing |

A missing vector is older than the data. The concealment predicts it. Missing
vectors always come before the queued ones, because the index falls with n.
If the queue runs out, the concealment also predicts.

Then decode the request as a lost packet of H samples. H must be a positive
multiple of 2.5 ms. To fill a long gap, call this several times with falling D,
always with the same packet. After the last call decode the packet itself.

Refuse the call if the features were not computed yet.

## 7. Limits for hostile input

* The position can be as low as -8175 units. Check indexes before use.
* The limit of 1024 in section 3 bounds the network input.
* The magnitude code can go on for the whole payload. It always ends, because
  missing input reads as zero bits. Protect the sum against overflow.
* DRED has no checksum. A payload with the right prefix is accepted.

## 8. Test expectations

**Packet** (76 bytes, one 20 ms frame):

    6b41203f7b331ec63d61823ddbc2f9bb5cb09d878e8ac0741bd8e7984c7b
    bd45037ab0e9ec8b7746724296e8fc440c9a315f885cf714d61652de9295
    317187903723530f9428f7a29f211da8

At 48 kHz with S = 48000: L = 4, offset 10, available 6480, silent end 0. The
last level value is 0.375. Feature vector 0 is about 12.139, 0.324, 0.705,
-0.858, -0.296, 0.562, -0.655, -2.144, -1.428, -0.286, 0.695, 1.181, 0.337,
-0.079, -0.116, 0.258, 0.008, 0.179, 1.209, -0.074.

**Location.** With a 20 ms frame, S = 48000 at 48 kHz and the payload
`07 08 09 ... 2e` (40 bytes):

| Extension area | Result |
| --- | --- |
| `fc 44 0c` payload | L = 3, offset -241, available 34680, silent end 28920 |
| version `0b`, or first byte `45` | no DRED |
| prefix without payload | no DRED |
| entry with version `0b`, then a good one | the good one is used |
| good entry, then a malformed one | the good one is used |
| malformed entry first | error |
| good entry for frame index 1, two frames | offset -233 |
| good entry for frame index 3, four frames | offset -217 |
| the same with S = 0 | L = 0, available 28920, silent end 28920 |

**Precision.** An independent model of this spec was compared with the
reference on 141,000 packets with random payloads. The header, L, offset and
both sample counts were always equal. State and latent values differed by 6e-8
at most. Feature values, largest difference per packet, from a separate run
with about 1,600 to 1,800 packets per build:

| Reference build | Median | 99% | Maximum |
| --- | --- | --- | --- |
| portable C | 7e-7 | 0.08 | 0.22 |
| ARM NEON | 0.13 | 0.27 | 0.38 |

With the portable build, the large values come from inputs next to a rounding
step (nn-layers.md section 5). Packets without such an input stayed below 2e-6.

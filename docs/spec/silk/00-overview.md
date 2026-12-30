# SILK overview

| | |
| --- | --- |
| Status | normative (RFC 6716), updated by RFC 8251; concealment and the resampler are not normative |
| RFC sections | 6716 section 4.2 (decoder), 4.4 (concealment); 8251 sections 3 (stereo state reset), 5 (resampler), 6 and 7 (integer overflow) |
| Reference | libopus v1.6.1-139-g02ba31e1, without the neural speech enhancement |
| Conformance data | official test vectors 02 to 06, 08 to 10 and 12; section 5 |

These specs describe behaviour only. They contain no reference source code.

| Spec | Covers |
| --- | --- |
| [01-bitstream.md](01-bitstream.md), [tables.json](tables.json) | every symbol, in order, with its condition |
| [02-parameters.md](02-parameters.md) | gains, spectral envelope, pitch lags, long-term filter |
| [03-synthesis.md](03-synthesis.md) | excitation, filters, stereo, resampling |
| [04-plc.md](04-plc.md) | lost frames, comfort noise, forward error correction |

The Opus layer ([../opus-layer.md](../opus-layer.md)) calls SILK for one Opus
frame at a time.

## 1. Terms

SILK codes speech up to 8 kHz bandwidth. It works at an internal rate of fs kHz.

| | NB | MB | WB and hybrid |
| --- | --- | --- | --- |
| fs | 8 | 12 | 16 |
| filter order d | 10 | 10 | 16 |
| subframe of 5 ms, n samples | 40 | 60 | 80 |
| history of 20 ms, M samples | 160 | 240 | 320 |

An Opus frame of 10 ms holds one SILK frame of 10 ms, with S = 2 subframes. An
Opus frame of 20, 40 or 60 ms holds 1, 2 or 3 SILK frames of 20 ms, with S = 4.
N = S * n is the length of a SILK frame in samples.

A stereo stream has two channels, *mid* and *side*, each with its own state. A
mono stream has only mid.

## 2. Arithmetic

The reference uses integers everywhere, also for samples. These specs give the
exact integer steps, so that an implementation can be tested bit by bit.

* What is read from the bitstream, the filter coefficients and the excitation
  are normative and must be exact.
* From the long-term filter on, RFC 6716 allows small differences. `[exact]`
  marks details of rounding, limits and overflow that are needed only to equal
  the reference.

Other tags: `[reference]` is behaviour that the RFC does not state, or states
differently. `[quality]` affects only concealed frames and the frames after
them.

**Notation.** Values are signed 32-bit integers. A name such as "gain, Q16" means
that the value is scaled by 2^16. `>>` rounds down, also for negative numbers.
Products are 64-bit before a shift.

| Name | Meaning |
| --- | --- |
| rnd(x, s) | (x + 2^(s-1)) >> s |
| mul16(a, b) | (a * b) >> 16 |
| div(a, b) | a / b, rounded toward zero |
| lim16(x) | x limited to -32768 .. 32767 |
| lim32(x) | x limited to 32 bits |
| wrap16(x), wrap32(x) | the low bits of x as a signed number |
| bits(x) | number of bits of x > 0: 1 + floor(log2 x) |
| lead(x) | 32 - bits(x), and 32 for 0 |

Sums and products that leave 32 bits wrap, unless a step says otherwise. This
happens only in damaged or extreme streams. `[exact]`

**Approximate division.** Two quotients are approximated. b > 0.

Reciprocal, recip(b, q), near 2^q / b:

1. h = lead(b) - 1, m = b << h, i = div(2^29 - 1, m >> 16), r = i << 16.
2. e = wrap32((2^29 - mul16(m, wrap16(i))) << 3), r = r + mul16(e, i).
3. s = 61 - h - q. The result is r >> s, lim32(r << -s) if s < 0, and 0 if
   s >= 32.

The result can be slightly too small, and the shift rounds down. So
recip(2^30, 30) is 0, not 1. This is intended.

Ratio, ratio(a, b), near 2^16 * a / b:

1. h and m from b, and i, as above. k = lead(a) - 1, u = a << k.
2. r = mul16(u, wrap16(i)).
3. u = wrap32(u - wrap32(((m * r) >> 32) << 3)), r = r + mul16(u, wrap16(i)).
4. s = 13 + k - h. The result is r >> s, lim32(r << -s) if s < 0, and 0 if
   s >= 32.

**Square root**, root(x), near sqrt(x): 0 for x <= 0. Otherwise l = lead(x), f =
the 7 bits below the highest set bit of x (padded with zeros), y = 32768 if l is
odd, else 46214, shifted right by l >> 1. The result is
y + mul16(y, wrap16(213 * f)).

**Pseudo-random numbers.** next(s) = wrap32(907633515 + s * 196314165).

## 3. State

Per channel:

| State | At the start and after a reset |
| --- | --- |
| rate, output rate | none |
| output history, the last M samples | 0 |
| short-term filter memory, 16 values, Q14 | 0 |
| last gain, Q16 | 65536 |
| gain index | 10 |
| last LSF vector | 0 |
| "first" flag | set |
| last lag | 100 |
| last signal type | inactive |
| last coded signal type and lag index (01, section 5) | inactive, 0 |
| excitation store, 320 values, Q14 | 0 |
| resampler memory | 0 |
| concealment and comfort noise state | [04-plc.md](04-plc.md) |

For the stream:

| State | At the start and after a reset |
| --- | --- |
| stereo weights of the last frame | 0, 0 |
| last two samples of mid and of side | 0 |
| mid-only flag of the last frame | 0 |
| number of stream and output channels of the last call | none |

The Opus layer resets SILK before a SILK or hybrid frame that follows a CELT
frame. Everything above goes back to the start values.

### 3.1 Changes at the start of an Opus frame

Do this before anything is read, for good, lost and FEC frames, in this order.

1. **From mono to stereo:** the side channel gets the start values. This is also
   done for the first stereo frame after the start.
2. **For each channel of this frame:** set S, N and the rate.
   * If the internal or the output rate changed, reset the resampler of the
     channel.
   * If the internal rate changed: set the output history and the filter memory
     to 0, last lag 100, gain index 10, last signal type inactive, and the
     "first" flag. The last gain, the excitation and the last LSF vector stay.
3. **If output and stream are both stereo, and one of them was mono in the last
   call:** set the stereo weights and the last two side samples to 0. Copy the
   resampler memory of mid to side.

With stereo output, a mono frame is resampled once and copied to both outputs.
`[reference]` One exception: a mono frame follows a stereo frame, with the same
internal rate. Then in its first SILK frame the second output comes from the
resampler memory of the side channel, fed with the same input.

### 3.2 Side channel after mid-only frames

If a stereo frame has the side channel and the last one did not (mid-only flag),
do this for the side channel, before decoding it: set the output history and the
filter memory to 0, last lag 100, gain index 10, last signal type inactive, and
the "first" flag.

`[reference]` This also happens for each lost frame after a mid-only frame.

## 4. Order of work

For each SILK frame of an Opus frame:

1. In the first one, read the header, and the redundant frames
   ([01](01-bitstream.md)).
2. Stereo: read the stereo weights and the mid-only flag.
3. For mid, then side: read the frame, compute its parameters
   ([02](02-parameters.md)), synthesise N samples ([03](03-synthesis.md)).
   Then comfort noise and fade-in ([04](04-plc.md)).
4. Convert mid and side to left and right, and resample.

A mono output of a stereo stream uses mid only. The side channel must still be
read. It need not be synthesised, but its state has to be kept if the output can
change to stereo later.

## 5. Test expectations

An independent model of these specs, using only `tables.json`, was compared with
the reference. All samples and the range decoder state were equal:

| Test | Amount | Different |
| --- | --- | --- |
| SILK alone, streams of random bytes: all internal rates, frame sizes, output rates, mono and stereo, changes between them, resets, losses, FEC | 3,981,324 packets | 0 |
| constant byte runs, which give excitation values with up to 10 extra bits | 41,252 packets | 0 |
| with the CELT model and the Opus layer: official vectors 01 to 12, 48 kHz stereo | 20,075 packets | 0 range values; audio within 4e-8 |
| the same, random streams from the reference encoder, damaged packets and random bytes | 39,541 streams of up to 30 calls | 0 range values; audio within 1e-5 of the peak |

In vectors 02, 03 and 04, which use only SILK, all samples are exactly equal.

The difference in the last two rows is CELT rounding. The last row was run
before the last correction to the model, the overflow in 04 section 5.

Not tested: output at 96 kHz, and neural concealment (04, section 6).

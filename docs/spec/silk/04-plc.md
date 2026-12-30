# SILK lost frames

| | |
| --- | --- |
| Status | not normative, except the use of redundant copies in section 7 |
| RFC sections | 6716 section 4.4 (idea only) |

This spec describes behaviour only. It contains no reference source code. All of
it is `[reference]` or `[quality]`: another method can be used. To compare
concealed audio with the reference, follow it exactly.

Terms and functions: [00-overview.md](00-overview.md).

## 1. State

Per channel:

| State | At the start |
| --- | --- |
| loss count | 0 |
| lag estimate, Q8 | see below |
| long-term gain g, Q14 | 0 |
| filter, d values | 0 |
| last two gains, Q16 | 65536 each |
| their subframe length and count | 20 and 2 |
| random seed 1; noise level, Q14; last LTP scale | 0 |
| "was lost" flag, energy of the last concealed frame | 0 |
| noise LSF vector | see below |
| noise gain, Q16 | 0 |
| random seed 2 | 3176576 |
| noise excitation, 320 values, Q14 | 0 |
| noise filter memory, 16 values, Q14 | 0 |

**New rate.** When a channel decodes or conceals a SILK frame, and the internal
rate differs from that of the last frame *it* decoded or concealed, first set:

* lag estimate = N << 7, last two gains 65536, their subframe length and count 20
  and 2;
* noise LSF vector: value k is (k + 1) * (32767 / (d + 1)), rounded down in the
  division; noise gain 0; random seed 2 to 3176576.

The other values stay. A side channel that is not coded for some time does this
only when it is coded again.

## 2. After a good frame

1. If the frame is voiced:
   * Look at the subframes from the last one back, for j = 0, 1, ... while
     j < S and j * n < lag of the last subframe. The sum of the five LTP
     coefficients of a subframe is its gain. Take the largest one above 0, the
     first if equal, as g. The lag estimate is the lag of that subframe << 8. If
     none is above 0, g = 0 and the lag estimate stays.
   * If g < 11469: g = (g * div(11469 << 10, max(g, 1))) >> 10. If g > 15565:
     g = (g * div(15565 << 14, g)) >> 14.

     `[exact]` In the first case both factors are wrapped to 16 bits.
2. Otherwise: g = 0, lag estimate = (18 * fs) << 8.
3. Store the filter A1 and the LTP scale (0 if not voiced). Store the last two
   gains, n and S.
4. Loss count = 0.

## 3. Concealing a frame

The Opus layer asks for 10 or 20 ms at a time, so N is one SILK frame. E is the
store of excitation ([03](03-synthesis.md) section 1).

**Noise source.** Use n and S of *this* frame.

1. For the last two subframes in E, that is from sample (S - 2) * n on, and the
   two stored gains K0 and K1:
   u[i] = lim16(wrap32(mul16(E[i], K >> 6)) >> 8).
2. Compute the energies (e0, s0) and (e1, s1) (section 5). If
   (e0 >> s1) < (e1 >> s0), the source starts at (S' - 1) * n' - 128, otherwise at
   S' * n' - 128, but at 0 at least. n' and S' are the *stored* subframe length
   and count.

**Attenuation**, Q15:

| | first lost frame | later |
| --- | --- | --- |
| long-term, ah | 32440 | 31130 |
| noise, last signal type voiced, an | 31130 | 26214 |
| noise, other types, an | 32440 | 29491 |

**Filter.** If the "first" flag is set, the stored filter is 0. Then
shrink16(filter, 64881), and store the result.

**Noise level q in the first lost frame.** q = 16384. Then:

* voiced: q = max(3277, 16384 - g), then q = (q * LTP scale) >> 14;
* otherwise: z = gain_ok(filter), limited to 2^22 .. 2^27, times 8. Then
  an = mul16(z, an) >> 14.

In later frames q continues.

**Long-term part.** lag = rnd(lag estimate, 8). The last lag + 2 values of R are
computed from the output history as in [03](03-synthesis.md) step 3, but with the
stored filter and v = min(recip(K1, 46), 2^30 - 1). R is Q14 here. For each
subframe:

1. For each sample, with s = random seed 1:
   * p = 2 + mul16(R[i - lag], g)
   * s = next(s)
   * x[i] = (p + mul16(E[start + ((s >> 25) & 127)], q)) << 2
   * R[i] = x[i]
2. g = (ah * g) >> 15, q = (q * an) >> 15.
3. Add mul16(lag estimate, 655) to the lag estimate, at most (18 * fs) << 8.
   lag = rnd(lag estimate, 8).

**Short-term part.** Step 5 of [03](03-synthesis.md), with the stored filter, the
input x and the gain K1. The filter memory is not scaled.

Afterwards: the output goes to the output history. The last lag is the lag after
the last subframe. Add 1 to the loss count.

After a lost frame, in all channels of the stream, the gain index is 10.

Side channel: conceal it only if the last frame had one (mid-only flag clear).
Otherwise its output is 0 and none of this is done.

## 4. Comfort noise

This follows section 2 or 3.

**After a good frame of type inactive**, learn the noise:

1. Each value c of the noise LSF vector: c = c + mul16(L[k] - c, 16348).
2. Find the subframe with the largest gain, the first if equal. Put its n values
   of excitation in front of the noise excitation. The first (S - 1) * n old values
   move back by n. Values from S * n on do not change.
3. For each subframe with gain K: noise gain = noise gain +
   mul16(K - noise gain, 4634). If then mul16(noise gain, 46396) > K, noise
   gain = K.

**After every good frame:** set the first d of the 16 values of the noise filter
memory to 0. These are the oldest ones. `[exact]` For d = 10 the six newest ones
stay.

**After a concealed frame**, add noise:

1. a = mul16(q, K1), q after this frame. c = noise gain.
2. If a >= 2^21 or c > 2^23: level = root((c >> 16)^2 - ((a >> 16)^2 << 5)) << 16.
   Otherwise: level = root(mul16(c, c) - (mul16(a, a) << 5)) << 8.
3. mask = 255, halved (rounding down) while it is larger than N.
4. Make a filter from the noise LSF vector ([02](02-parameters.md) section 5).
5. For each sample, with s = random seed 2: s = next(s),
   x = noise excitation[(s >> 24) & mask]. Filter as in 03 step 5, with the noise
   filter memory, up to Z.
6. output = lim16(output + lim16(rnd(mul16(Z, level >> 6), 8))).

The output history does not get this noise.

## 5. Fade-in after a loss

**Energy** of a block of N samples, as a pair (e, s), about sum / 2^s:

1. s = 31 - lead(N). e = N + the sum over pairs of samples of
   (x[i]^2 + x[i + 1]^2) >> s. A single last sample counts alone.
2. s = max(0, s + 3 - lead(e)). e = the same sum with this s, starting from 0.

**After a concealed frame:** store (c, k) = energy of the output with noise. Set
"was lost".

**After a good frame with "was lost" set:** clear it. Compute (e, s) of the output.
Shift the energy with the smaller shift right by the difference. If e > c:

1. l = lead(c) - 1, c = c << l, e = e >> max(24 - l, 0).
2. gain = root(div(c, max(e, 1))) << 4, Q16.
3. slope = div(65536 - gain, N) << 2.
4. For each sample: x = mul16(gain, x), then gain = gain + slope. Stop when gain is
   above 65536.

The first gain can be slightly above 1, because root is not exact. The reference
wraps a full-scale sample to 16 bits then. Limit it instead. `[exact]`

The output history does not get the fade.

`[reference]` A build of the reference with neural concealment does not apply
step 4 at 16 kHz.

## 6. Neural concealment

[../neural-plc.md](../neural-plc.md) section 8 describes where it replaces section
3. Not tested with SILK.

## 7. Forward error correction

The Opus layer passes a packet that has copies of the frames before it
([../opus-layer.md](../opus-layer.md) section 8). Read the header. Then, for each
SILK frame i:

1. Stereo, and mid has copy i: read the stereo weights, and the mid-only flag if
   side has no copy i. Otherwise the weights are those of the last frame, and the
   mid-only flag is 0.
2. For mid, then side: if the channel has copy i, read it and decode it like a
   normal frame. Otherwise conceal the frame. The coding is as in 01, section 2.
3. The side channel is left out if it has no copy i and the mid-only flag of the
   *last* frame is set.

Do not skip the copies as in a normal packet, and do not read the normal frames.
The mid-only flag of step 1 is stored. The gain index is not set to 10 here, also
if a frame was concealed.

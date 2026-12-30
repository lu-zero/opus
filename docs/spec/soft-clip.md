# Soft clipping and sample output

| | |
| --- | --- |
| Status | not normative. RFC 6716 does not describe it |
| Reference | libopus v1.6.1-139-g02ba31e1, float build, `src/opus.c`, `src/opus_decoder.c` |
| Wire format | none |
| Conformance data | `tests/data/softclip_reference.txt` |

This spec describes behaviour only. It contains no reference source code.
Everything here is `[reference]` `[quality]`.

Decoded audio is real-valued with full scale 1.0 and can exceed that range.
Soft clipping bends loud peaks back inside -1..1 before conversion to 16 bits.

## 1. Where it is applied

| Output | Good packet | Concealed or FEC output |
| --- | --- | --- |
| 16-bit | soft clip the whole packet once, all frames together | not applied, memory unchanged |
| 24-bit, float | not applied, memory set to 0 | not applied, memory unchanged |

It comes after the output gain. With several streams, each stream is clipped by
its own decoder before the channels are mapped or mixed. A decoder reset sets
the memory to 0.

Conversion, after any clipping:

* 16-bit: x * 32768, clamp to -32768..32767, round to nearest, ties to even.
* 24-bit: x * 8388608, clamp to -16777216..16777216, round the same way. The
  range is twice full scale, so the result can need 26 bits.
* float: unchanged.

## 2. Procedure

Input: n samples for each channel, and one memory value `a` per channel,
initially 0. The curve is f(x) = x + a * x * x. The sign of `a` is opposite to
the sign of the samples it is used on.

Clamp every sample to -2..2 first. Then for each channel, on its own samples
x[0..n-1]:

**Continue the previous curve.** For i = 0, 1, ...: stop at the first i where
x[i] * a >= 0. Before that, x[i] = f(x[i]). With a = 0 this stops at once.

**Clip.** Let x0 = x[0] now, and curr = 0. Repeat:

1. Find the first i >= curr with x[i] > 1 or x[i] < -1. If there is none, set
   a = 0 and stop.
2. start: go back from i while the sample before has x[i] * x[start - 1] >= 0.
3. end: go forward from i while end < n and x[i] * x[end] >= 0. `end` is the
   first sample not included.
4. m = the largest magnitude in i..end-1, and p = the first position that has
   it.
5. a = (m - 1) / (m * m), times (1 + 2.4e-7). If x[i] > 0, negate a.
6. x[k] = f(x[k]) for k = start..end-1.
7. If start = 0 and p >= 2, add a ramp. d = x0 - x[0], using the new x[0]. For
   k = 0..p-1: x[k] += d * (p - 1 - k) / p, then clamp x[k] to -1..1.
8. curr = end. If curr = n, stop and keep a.

Store `a` as the memory for the next call.

Notes:

* A sample of exactly 0 does not end a run in steps 2 and 3.
* The factor in step 5 makes the peak land just inside 1 despite rounding.
* The ramp brings the start of the packet back close to its value before
  clipping, so the jump from the previous packet is small. The first sample
  gets (p - 1) / p of the difference, not all of it. The peak gets nothing.
* If the run reaches the end of the packet, `a` stays set, and the next packet
  continues the same curve until the signal changes sign.

## 3. Errors

If n < 1, there are no channels, or a pointer is missing, nothing is done.
The result for NaN input is unspecified.

## 4. Test expectations

Each block of the conformance file has a header line with the channel count, n
and the memory before the call, then a line of interleaved input, then a line
of output. Use a tolerance of 2e-6. Exact bits depend on whether the compiler
fuses multiply and add.

| Input, one channel | a before | Output (rounded) | a after |
| --- | --- | --- | --- |
| 0.5, 1.5, 0.5, -0.5 | 0 | 0.444444, 1.000000, 0.444444, -0.500000 | 0.000000 |
| 0.5, 1, 1.5, -0.5 | 0 | 0.472222, 0.777778, 1.000000, -0.500000 | 0.000000 |
| -0.5, -2 | 0 | -0.437500, -1.000000 | 0.250000 |
| -0.5, 0.5 | 0.25 | -0.437500, 0.500000 | 0.000000 |

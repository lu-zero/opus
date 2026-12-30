# Quality extension (QEXT) and 96 kHz decoding

| | |
| --- | --- |
| Status | experimental. Not in any RFC, and the format may change |
| Reference | libopus v1.6.1-139-g02ba31e1 built with QEXT, `celt/celt_decoder.c`, `celt/bands.c`, `celt/rate.c`, `celt/vq.c`, `celt/modes.c` |
| Wire format | extension id 124, one payload for each CELT frame |
| Conformance data | `tests/data/qext_short.packets`, `tests/data/qext_short_ref.pcm` (48 kHz mono, 2.5 ms frames) |

This spec describes behaviour only. It contains no reference source code.
All of it is `[reference]`. It adds to 00 to 08 and uses their symbols. Integer
division truncates toward zero, and >> is an arithmetic shift.

The payload has finer angles, finer pulse vectors and finer energies for the
normal bands, and up to 14 more bands above 20 kHz. A decoder without QEXT
ignores it and decodes the base frame.

## 1. Payload

The payload of frame f is the first extension with id 124 for that frame
([extensions.md](../extensions.md)). There is none if:

* the frame is not decoded by CELT, is concealed, or is decoded from FEC;
* the frame is a redundant frame;
* the payload is empty, or longer than 12000 bytes (then it is ignored);
* the application turned extensions off.

Hybrid frames can have a payload. Then start = 17 as usual.

A second range decoder, called X here, runs on the payload. Let XB be its size
in bytes, and x_total = 64 * XB its size in e8. The base frame still uses its
own decoder.

**Always, in a QEXT build.** The gains of a split (06 section 7) are
mid = cos(pi/2 * t) and side = cos(pi/2 * (1 - t)) with t = theta30 / 2^30, not
the integer C(x) / 32768. This holds for frames without a payload too, where
theta30 = itheta * 65536. The integer C(x) is still used for delta. The
difference is small and does not affect the final range.

## 2. Frame order

Base frame steps are from 02. New steps are in bold.

1. Everything up to and including the allocation and the fine energy.
2. **Extension header (section 3).**
3. **Depths (section 4).**
4. **Extra fine energy for the normal bands (section 5).**
5. Normal bands, with refinement **(section 6)**.
6. **Fine energy of the extra bands, then the extra bands (section 7).**
7. Anti-collapse bit and final energy bits, both from the base decoder. **With a payload, the final energy
   bits are read but not applied.**
8. Anti-collapse, then synthesis **(section 8)**.
9. The noise seed and final range are the base `rng` **XOR the `rng` of X**.

The noise generator runs on from step 5 to step 6 to step 8.

If tell of X > 8 * XB at the end, the frame is an internal error.

## 3. Extension header

Only if end = 21. Otherwise there are no extra bands (XE = 0) and nothing is
read here. All symbols are from X.

1. XE = 14 if Bit(1) is 1, else 2.
2. If C = 2: x_intensity = uint(XE + 1). If it is not 0, x_dual = Bit(1),
   otherwise x_dual = 0.
3. x_intra = Bit(3) if tell + 3 <= 8 * XB, else 0.
4. Coarse energy for extra bands 0..XE-1 as in 03, with the same model tables,
   prediction and fallbacks, band index from 0, and its own state XEn (14 values
   for each of 2 channels).

XEn is 0 after a reset. Unlike E, it is not merged or copied between channels
when C = 1, and losses and frames without a payload leave it unchanged.

**Extra bands.** Band k covers bins 100 + 10k to 110 + 10k, times M. So each is
10 * M wide, and there are 14, up to 240 * M. log_width is 27 for all.

Pulse costs for the extra bands, by partition level L (the same meaning as in
01 section 3). The entries are cost(1) to cost(Q). The largest pulse index Q is
40, 19, 10, 7 and 5 for L = -1, 0, 1, 2 and 3:

| L | N | Costs |
| --- | --- | --- |
| -1 | 5 | 27, 46, 60, 71, 80, 88, 95, 101, 106, 111, 115, 119, 123, 126, 129, 132, 137, 142, 147, 151, 154, 158, 161, 164, 169, 174, 179, 183, 186, 190, 193, 196, 201, 206, 211, 215, 218, 222, 225, 228 |
| 0 | 10 | 35, 62, 84, 102, 119, 133, 146, 158, 168, 178, 187, 195, 203, 210, 217, 223, 235, 246, 255 |
| 1 | 20 | 43, 78, 108, 134, 158, 180, 201, 220, 237, 254 |
| 2 | 40 | 51, 94, 132, 166, 198, 228, 256 |
| 3 | 80 | 59, 110, 156, 198, 238 |

## 4. Depths

One depth for each normal band start..end-1, then for each extra band 0..XE-1.
The unit is 1/4 bit per coefficient, 0 to 56.

budget = x_total - tell_frac(X) - 1. If budget <= 0, all depths are 0 and
nothing is read.

Start with last = 0. For each band: if tell_frac(X) + 80 >= x_total, the depth
is 0 and `last` stays. Otherwise read a symbol with ftb 7. The table depends
on `last`:

| last | iCDF | Symbols in order |
| --- | --- | --- |
| 0 | {64, 50, 0} | zero, cap, new |
| 56 | {110, 60, 0} | zero, cap, new |
| other | {120, 112, 70, 0} | zero, cap, same, new |

zero gives 0, cap gives 56, same gives `last`, new gives 1 + uint(56). Then
last = depth.

For each band of n = width * M coefficients:

    x_fine = (depth + 3) >> 2
    x_bits = ((n - 1) * C * depth * 8 + 2) >> 2

## 5. Extra fine energy

For the normal bands in order, with f = x_fine > 0: skip the band if
tell(X) + C * f > 8 * XB. Otherwise for each channel read q = bits(f) from X and

    E += ((q + 0.5) / 2^f - 0.5) / 2^fine

where `fine` is the band's fine bit count from 04.

## 6. Refinement of the normal bands

Each band has an extra budget xb in e8. Keep x_balance, starting at 0. At the
start of band i let xt = tell_frac(X). For i > start first add
x_bits[i - 1] - (xt - xt of the previous band) to x_balance. Then

    xb = clamp(min(x_total - xt, x_bits[i] + x_balance / min(3, coded - i)), 0, 16383)

for i < coded, else xb = 0.

**Passing it down.** Dual stereo gives each channel xb / 2. A mono split gives
each half xb / 2, after the angle has taken its part. A stereo band with N = 2
gives all of it to the coded vector. A stereo band with N > 2: let
big = max(mbits, sbits), before rebalancing, and `cap` from 04. If xb is not 0,
move = max(0, min(xb / 2, big - cap / 2)), otherwise 0. The larger of mid and
side (mid if equal) gets xb / 2 + move and the other xb / 2 - move.

**Angle.** When qn > 1, right after itheta is computed:

1. xb = min(xb, x_total - tell_frac(X)).
2. If xb >= 16 * N and x_total - tell_frac(X) - 1 > 16:
   * r = clamp(xb / (8 * (2N - 1)), 2, 14). N is the size of one half in a mono
     split, and the band size in a stereo split.
   * q = uint(2^r - 1) from X, minus (2^(r-1) - 1).
   * theta30 = itheta * 65536 + q * 2^30 / (qn * (2^r - 1)), limited to 0..2^30.
   * xb -= the increase in tell_frac(X).
3. Otherwise theta30 = itheta * 65536.

theta30 only sets the gains. Everything else uses itheta. When qn = 1,
theta30 = 0 and xb does not change.

**Bits per coefficient.** For a partition of N that is not split further:

    r = (xb / (N - 1)) >> 3
    left = x_total - tell_frac(X)
    if left < 8 * ((r + 1) * (N - 1) + N):
        r = max(0, (((left - 8N) / (N - 1)) >> 3) - 1)
    r = min(r, 14)

**Pulses, K > 0.** Read the vector y from the base decoder. If r < 2, go on as
in 05. Otherwise refine it. Let up = 2^r - 1 and multiply y by up.

*N = 2.* d = uint(up) - (up - 1) / 2 from X. Using the multiplied values:

* y1 = 0: y1 = -d if y0 > 0, else d. Then move y0 toward 0 by |d|, except that
  d = 0 changes nothing.
* y1 > 0: y0 += d. Then y1 -= d if the new y0 > 0, else y1 += d.
* y1 < 0: y0 -= d. Then y1 -= d if the new y0 > 0, else y1 += d.

*N > 2.* p = 3 if 8 * XB - tell(X) > (N - 1) * (r + 3) + 1, else p = 1.

1. For each of the first N - 1 positions read d from X:
   * Bit(p) = 0: d = bits(r) - (2^(r-1) - 1).
   * Bit(p) = 1: s = bits(1), d = bits(r - 1) + 2^(r-1). Negate d if s = 1.
2. The last position's sign is that of its y before the refinement. If that is
   0, read bits(1) from X: 1 is negative.
3. Add each d to its y. The magnitude of the last is up * K minus the sum of
   the magnitudes of the others. Apply the sign.

Then scale to the gain as in 05, with the refined y. The rotation uses K. The
collapse mask uses the refined y.

**No pulses, K = 0.** If xb > 16 * N, decode a cube vector (section 7.2) from X
with resolution r. Otherwise fill as in 06.

## 7. Extra bands

First the fine energy: as in section 5, for the extra bands, with x_fine of the
extra bands, `fine` = 0, and state XEn. Before that, compute

    balance = x_total - tell_frac(X) - sum over extra bands (x_bits + 8 * C * x_fine)

Then decode the bands with the loop in 06, with these changes:

* All symbols come from X. The total is x_total. start = 0, end = coded = XE.
* The allocation is x_bits, and there is no refinement (xb = 0).
* tf is 0 for all bands. spread, transient and B are those of the frame.
* intensity and dual are x_intensity and x_dual.
* Folding uses only the extra bands. The collapse masks are not used later.
* In a stereo band with N > 2, the second of mid and side to be coded gets at
  most `remaining` bits.
* After the reordering step of a channel, use section 7.1 instead of a normal
  partition if b > 24 * N + 27 + 8 + 8 * LM, with LM that of the frame.

At 48 kHz and below, only extra bands 0 and 1 are output, but all XE bands must
be decoded, because the final range and the noise generator depend on them.

### 7.1 Cube partition

Input: N, b, B, level L (LM at first) and gain.

1. remaining = x_total - tell_frac(X), and b = min(b, remaining).
2. If L = 0 or b <= 16 * N:
   * b = min(b + (8 * (N - 1)) / 2, remaining)
   * r = clamp(((b - 8 - 27 - 8 * L - 1) / (N - 1)) >> 3, 0, 14)
   * decode a cube vector with resolution r. Then
     remaining = x_total - tell_frac(X). Done.
3. Otherwise split. Let N0 = N, then N = N / 2, L = L - 1, B = (B + 1) >> 1.
   * a = min(16, (b >> 3) / (N0 - 1) + 1)
   * theta30 = uint(2^a + 1) * 2^(30 - a), and b -= 8 * a
   * delta = ((N0 - 1) * 23 * ((theta30 >> 16) - 8192)) >> 14
   * theta30 = 0: b1 = b. theta30 = 2^30: b1 = 0. Otherwise
     b1 = clamp((b - delta) / 2, 0, b). b2 = b - b1.
   * Decode the first half with b1 and gain * cos(pi/2 * t), then the second
     with b2 and gain * cos(pi/2 * (1 - t)). There is no rebalancing.
   * The collapse mask is the OR of both, with no shift.

### 7.2 Cube vector

Input: N, r, B, gain and the decoder to read from.

1. K = 2^r. If B > 1, K = max(1, K - 1).
2. If K = 1: the vector is 0, the mask is 0, and nothing is read.
3. face = uint(N), then s = bits(1).
4. For each position except face, in order: x = 1 + 2 * bits(r) - K.
5. x[face] = K, or -K if s = 1.
6. Scale so that the length is `gain`. The mask is (1 << B) - 1. There is no
   rotation.

## 8. Synthesis

Scale extra band k by 2^min(32, XEn[k] + energy_mean[k] / 16). It uses the
means of normal bands 0 to 13. Put it at its bins, above the normal bands. If
silence is 1, the spectrum is all zero.

### 8.1 Output at 48 kHz and below

As in 07, with extra bands 0 and 1 in bins 100 * M to 120 * M - 1.

### 8.2 Output at 96 kHz

96 kHz output is optional. A decoder can support QEXT and offer only the usual
rates. The stream is the same. A decoder with 96 kHz output differs from 07 in
this:

* The frame has 240 * M samples and each short block 240. Bins 0 to 240 * M - 1
  hold the normal bands at their usual positions and then the extra bands.
  The transform formula is the same, with H twice as large.
* The overlap is 240 samples, w(n) = sin(pi/2 * sin(pi * (n + 0.5) / 480)^2).
* **Post-filter:** the period and the tap spacing double. With period T the
  taps are at n - 2T, n - 2T +- 2 and n - 2T +- 4. The change-over takes 240
  samples and uses the longer window. Transmitted values and the limit of 15
  for T are as in 07.
* **De-emphasis** for each channel, state m, 0 at reset:

      v = x + m
      m = 0.92300415 * v - 0.22000122 * x
      y = 0.66101074 * v

  The output is y / 32768.

Without a payload the output is the same signal with nothing above 20 kHz.

### 8.3 Concealment at 96 kHz

As in 08, with these changes. All sample counts double: history 4096, the 1024
sample analysis span, the overlap and the periods. The noise method fills the
normal bands only. For the period search, make the 1024 low-pass samples with

    p[n] = x[4n - 2] / 4 + x[4n] / 2 + x[4n + 2] / 4,  p[0] = x[2] / 4 + x[0] / 2

and double the period found. The LPC recursion stops at 3e-5 instead of 0.001.

SILK and hybrid at 96 kHz are not covered here.

## 9. Test expectations

* The conformance stream has 201 packets, one frame each, all with a payload.
  A decoder that follows this spec is within 1 of the 16-bit reference samples.
  Without the payload the difference is up to 924, so the test does check that
  the payload is used.
* The base decoder must read the same symbols with and without a payload.
* After a frame with a payload, the final range includes the XOR. It must be
  exact: `tests/data/qext_short.ref` lists it for each of the 201 packets. With
  extensions off, none of them matches.
* A 1-byte payload is legal. Most of its fields then use their fallbacks.

**Known defect in the reference.** At 48 kHz and below, with XE = 14, x_dual = 1,
x_intensity > 1 and a transient frame with M > 1, the reference overwrites extra
band 1 (22 to 24 kHz) of channel 0 with folding data while it decodes channel 1.
Do not copy this. Allow a difference in that band when comparing audio. The
final range is not affected, and 96 kHz output does not have the defect.

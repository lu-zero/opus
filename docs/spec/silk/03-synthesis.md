# SILK synthesis

| | |
| --- | --- |
| Status | normative; the resampler filter is not |
| RFC sections | 6716 sections 4.2.7.8.6, 4.2.7.9, 4.2.8, 4.2.9; 8251 section 5 |

This spec describes behaviour only. It contains no reference source code.
Terms and functions: [00-overview.md](00-overview.md). Names in `code` are in
[tables.json](tables.json).

## 1. Excitation

For each of the N samples, with q[i] from [01](01-bitstream.md) section 6,
offset = `excitation_offset[signal type][offset type]`, and s = the seed at the
start:

1. s = next(s).
2. e = q << 14, less 1280 if q > 0, plus 1280 if q < 0. Then add offset << 4.
3. If s < 0 (as a signed 32-bit number), e = -e.
4. s = wrap32(s + q).

e is the excitation, Q14. RFC 6716 has the same values divided by 64.

Keep it in a store of 320 values, from position 0: concealment uses it. A frame
with N < 320 leaves the values from N on unchanged. `[quality]`

## 2. Filters

Work on one subframe at a time. K is the gain of the subframe (Q16), A is A0 or
A1 (Q12), lag and b as in [02](02-parameters.md).

State during the frame:

* `Z`: outputs of the short-term filter, Q14. At first the filter memory.
* `Y`: output samples. Before the frame: the output history of M samples.
* `R`: residuals, Q15. Only voiced subframes use it.

**Step 1, change of gain.** If K differs from the last gain K':
adj = ratio(K', K), and all of the last 16 values of Z become mul16(adj, Z).
Otherwise adj = 65536. K becomes the last gain.

**Step 2, transition.** `[quality]` If the last frame of this channel was
concealed, the last signal type is voiced, this frame is not voiced, and the
subframe is 0 or 1: treat the subframe as voiced, with the lag "last lag" and
b = {0, 0, 4096, 0, 0}. Step 3 then uses the scale 0.

**Step 3, long-term history.** Only if the subframe is voiced. H = lag + 2
values are needed.

* In subframe 0, and in subframe 2 if A0 is interpolated (w < 4 and the "first"
  flag clear): compute the last H values of R again from Y, with the filter A of
  this subframe:

      x = wrap32((Y[i] << 12) - sum of A[k] * Y[i - 1 - k])     k = 0 .. d-1
      R[i] = mul16(v, lim16(rnd(x, 12)))

  Y includes the samples of this frame that are already done. v = recip(K, 47).
  In subframe 0 only, v is then replaced by mul16(v, scale) << 2, with the LTP
  scale of the frame.
* In other subframes: if adj is not 65536, each of the last H values of R becomes
  mul16(adj, R).

**Step 4, long-term filter.** For each sample i of a voiced subframe:

    p = 2 + sum of mul16(R[i - lag + 2 - j], b[j])            j = 0 .. 4
    x[i] = e[i] + (p << 1)
    R[i] = x[i] << 1

mul16 is applied to each product. In other subframes x[i] = e[i], and R is not
changed.

**Step 5, short-term filter.** For each sample:

    p = d / 2 + sum of mul16(Z[i - 1 - k], A[k])              k = 0 .. d-1
    Z[i] = lim32(x[i] + (p limited to -2^27 .. 2^27 - 1) * 16)
    Y[i] = lim16(rnd(mul16(Z[i], K >> 6), 8))

`[exact]` The product Z * (K >> 6), after the shift by 16, wraps to 32 bits. The
start values 2 and d / 2 in the sums compensate for the rounding down.

After the frame: the last 16 values of Z are the filter memory. The last M
samples of Y are the output history. The history gets Y as it is here, before
comfort noise, fade-in and stereo.

Then set the last lag to the lag of the last subframe (0 if not voiced; after step
2 in a 10 ms frame it is the lag used there), the last signal type, and clear the
"first" flag. This is after the work of [04](04-plc.md).

## 3. Stereo to left and right

For stereo streams with stereo output. mid and side are the N samples of this
frame. If side was not coded, it is 0. Two samples of the last frame come before
index 0.

Weights: W0 and W1 of this frame, V0 and V1 of the last one, Q13. J = 8 * fs
samples, D = 65536 / J.

* In the first J samples the weight grows linearly. For each of the two:
  step = rnd(wrap16(W - V) * D, 16). In sample i the weight is
  V + (i + 1) * step.
* From sample J on, it is W.

`[reference]` wrap16 matters. W - V can exceed 16 bits; then the ramp goes the
wrong way for 8 ms. The weight used in the products below is also wrapped to 16
bits. This is rare: the RFC formula has no such effect.

    t = (mid[i - 2] + 2 * mid[i - 1] + mid[i]) << 9
    s = (side[i - 1] << 8) + mul16(t, w0) + mul16(mid[i - 1] << 11, w1)
    s = lim16(rnd(s, 8))
    left[i]  = lim16(mid[i - 1] + s)
    right[i] = lim16(mid[i - 1] - s)

Keep the last two samples of mid and side, and the weights of this frame.

With a mono stream or mono output, the output is mid[i - 1]: the same delay of one
sample. The last two samples of mid are kept in this case too.

In a lost frame the weights are those of the last frame. The same holds for a
frame of an FEC packet whose mid channel has no redundant copy.

## 4. Resampling

The RFC sets only the delay: 0.538 ms for NB, 0.692 for MB and 0.706 for WB. Any
filter with this delay is conformant. This section is the filter of the reference.
`[reference]`

Its output is a 16-bit sample. Divide by 32768 to add it to CELT output.

**Delay.** First delay the input by this number of samples at the rate fs.

| fs | output 8 kHz | 12 | 16 | 24 | 48 | 96 |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 4 | 0 | 2 | 0 | 0 | 0 |
| 12 | 0 | 9 | 4 | 7 | 4 | 4 |
| 16 | 0 | 3 | 12 | 7 | 7 | 7 |

Then, with a memory that continues from frame to frame:

**Same rate:** nothing more.

**Twice the rate.** Each input x gives two outputs, g = 0 and g = 1. Each has its
own three states m[0..2] and factors c = `resampler_up[g]`:

1. y = x << 10.
2. For j = 0, 1, 2: u = y - m[j]. X = mul16(u, c[j]), for j = 2 plus u. Then
   new y = m[j] + X, and m[j] = old y + X.
3. The output is lim16(rnd(y, 10)).

**Other higher rates.** First double the rate as above. Let h be that signal, and
Fo the output rate in kHz. Output n of the frame is at position
P = 2 * n * fs / Fo in h, from the start of the frame. With j = floor(P) and
f = floor(12 * (P - j)):

    v = sum of F[f][k] * h[j - 8 + k] + F[11 - f][k] * h[j - 1 - k]    k = 0 .. 3

F = `resampler_fraction`. The output is lim16(rnd(v, 15)).

**Lower rates:** 16 to 12, 16 to 8 and 12 to 8. Table `resampler_down`, with
factors c = `recursive` and rows F = `fir`.

1. Recursive filter with two states: y = m[0] + (x << 8), z = y << 2,
   new m[0] = m[1] + mul16(z, c[0]), m[1] = mul16(z, c[1]).
2. Output n is at position P = n * fs / Fo in y. j = floor(P). Q is the number of
   rows and f = Q * (P - j). E is the length of a row, 9 or 12.

       v = sum of mul16(y[j - 2E + k], F[f][k])
               + mul16(y[j - 1 - k], F[Q - 1 - f][k])                 k = 0 .. E-1

   With one row (16 to 8), first add the two values of y, then multiply once.
3. The output is lim16(rnd(v, 6)).

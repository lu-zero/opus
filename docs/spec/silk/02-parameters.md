# SILK parameters

| | |
| --- | --- |
| Status | normative, must be exact |
| RFC sections | 6716 sections 4.2.7.4 to 4.2.7.6; 8251 sections 6 and 7 |

This spec describes behaviour only. It contains no reference source code.
Terms and functions: [00-overview.md](00-overview.md). Names in `code` are in
[tables.json](tables.json).

Do this only for frames that are synthesised. Redundant frames that are dropped
change no state here.

## 1. Gains

G is the gain index of the channel. For each subframe, with the coded value x:

* Subframe 0, not conditional: G = max(x, G - 16).
* All others: y = x - 4 and T = 8 + G. If y > T, add 2 * y - T to G. Otherwise
  add y.

Then limit G to 0..63. The gain, Q16, is

    expo(min(mul16(1907825, G) + 2090, 3967))

**expo(x)**, about 2^(x / 128): 0 for x < 0, 2^31 - 1 for x >= 3967. Otherwise,
with o = 1 << (x >> 7), f = x & 127 and g = f + mul16(f * (128 - f), -174):

* x < 2048: o + ((o * g) >> 7)
* otherwise: o + (o >> 7) * g

The multiplier 1907825 does not fit 16 bits; the product needs 64.

## 2. LSF vector

L is the vector of d line spectral frequencies, Q15.

1. **Residual.** From k = d - 1 down to 0, with o = 0 at the start:
   * p = 0 for k = d - 1, else p = (o * `predictor[predictor_select[I][k]][k]`) >> 8.
   * x = 1024 * r[k], less 102 if r[k] > 0, plus 102 if r[k] < 0.
   * o = p + mul16(x, `step`). This is residual k, Q10.
2. **Weights** from the codebook vector C = `vectors[I]`, with C[-1] = 0 and
   C[d] = 256:
   * z = (1024 / (C[k] - C[k - 1]) + 1024 / (C[k + 1] - C[k])) << 16
   * b = bits(z), f = (z >> (b - 8)) & 127
   * y = (32768 if b is odd, else 46214) >> ((32 - b) >> 1)
   * weight[k] = y + ((213 * f * y) >> 16)

   They can be computed once and stored.
3. L[k] = (C[k] << 7) + div(residual[k] << 14, weight[k]), limited to 0..32767.
4. Stabilise L (section 3).

## 3. Stabilisation

D = `min_distance`, d + 1 values. The distances are

* z[0] = L[0] - D[0]
* z[k] = L[k] - L[k - 1] - D[k] for k = 1 to d - 1
* z[d] = 32768 - L[d - 1] - D[d]

Repeat up to 20 times: find the smallest z[i], the first one if several are equal.
If it is not negative, stop: L is done. Otherwise:

* i = 0: L[0] = D[0].
* i = d: L[d - 1] = 32768 - D[d].
* otherwise, with half = D[i] >> 1:
  * lowest = D[0] + ... + D[i - 1] + half
  * highest = 32768 - (D[i + 1] + ... + D[d]) - half
  * centre = rnd(L[i - 1] + L[i], 1), limited to lowest .. highest
  * L[i - 1] = centre - half, L[i] = L[i - 1] + D[i]

If 20 rounds were not enough:

1. Sort L in increasing order.
2. L[0] = max(L[0], D[0]).
3. For k = 1 up to d - 1: L[k] = max(L[k], lim16(L[k - 1] + D[k])).
4. L[d - 1] = min(L[d - 1], 32768 - D[d]).
5. For k = d - 2 down to 0: L[k] = min(L[k], L[k + 1] - D[k + 1]).

## 4. Interpolation

There are two filters: A0 for subframes 0 and 1, A1 for subframes 2 and 3. A1 is
made from L (section 5).

If w < 4 and the "first" flag is clear, A0 is made from

    L0[k] = P[k] + ((w * (L[k] - P[k])) >> 2)

where P is the last LSF vector of the channel. L0 is not stabilised. Otherwise
A0 = A1. In a 10 ms frame both subframes use A0 = A1.

Then L becomes the last LSF vector.

`[quality]` If the last frame of this channel was concealed, shrink both filters
with shrink16(A, 63570) (section 5).

## 5. LSF to filter

**Cosines.** For k = 0 to d - 1, with i = L[k] >> 8, f = L[k] & 255 and
T = `cosine`:

    c[order[k]] = rnd((T[i] << 8) + (T[i + 1] - T[i]) * f, 4)

order for d = 16: 0 15 8 7 4 11 12 3 2 13 10 5 6 9 14 1.
order for d = 10: 0 9 6 3 4 5 8 1 2 7.

The order changes the rounding, so it is required.

**Polynomials.** P is made from c[0], c[2], ..., and Q from c[1], c[3], ... Let h
= d / 2 and x[0..h-1] the values used. Start with p[0] = 65536, p[1] = -x[0]. For
k = 1 to h - 1, using only old values of p on the right:

* new p[k + 1] = 2 * p[k - 1] - rnd(x[k] * p[k], 16)
* new p[n] = p[n] + p[n - 2] - rnd(x[k] * p[n - 1], 16) for n = 2 to k
* new p[1] = p[1] - x[k]

**Coefficients**, Q17, for k = 0 to h - 1, with u = P[k + 1] + P[k] and
v = Q[k + 1] - Q[k]:

* a[k] = -v - u
* a[d - 1 - k] = v - u

**Limit to 16 bits.** Repeat up to 10 times:

1. m = largest |a[k]|, at position k (the first one). m = rnd(m, 5).
2. If m <= 32767: A[k] = rnd(a[k], 5), Q12, and go to "stable".
3. m = min(m, 163838). shrink32(a, 65470 - div((m - 32767) << 14, (m * (k + 1)) >> 2)).

If 10 rounds were not enough: A[k] = lim16(rnd(a[k], 5)) and a[k] = A[k] << 5.

**Stable.** For i = 0 to 15: if gain_ok(A) (section 6) is not 0, stop. Otherwise
shrink32(a, 65536 - (2 << i)) and A[k] = rnd(a[k], 5). After round 15 the filter is
all zeros, because then the factor is 0.

**shrink32(a, g)**, g in Q16. For k = 0 to d - 1:

* a[k] = (g * a[k]) >> 16
* then g = g + rnd(g * (g0 - 65536), 16), where g0 is the first g.

**shrink16(A, g)** is the same for 16-bit coefficients, except that
A[k] = rnd(g * A[k], 16).

## 6. Stability test

gain_ok(A) returns the inverse prediction gain, Q30, or 0 for "not stable".

1. If the sum of all A[k] is 4096 or more: 0.
2. a[k] = A[k] << 12, G = 2^30.
3. For k = d - 1 down to 0:
   1. If |a[k]| > 16773022: 0.
   2. r = -(a[k] << 7), m = 2^30 - ((r * r) >> 32).
   3. G = ((G * m) >> 32) << 2. If G < 107374: 0.
   4. If k = 0, stop.
   5. q = bits(m), z = recip(m, q + 30).
   6. For n = 0 while n < (k + 1) >> 1, with x = a[n] and y = a[k - n - 1], both
      taken before the change:
      * a[n] = rnd(lim32(x - rnd(y * r, 31)) * z, q)
      * a[k - n - 1] = rnd(lim32(y - rnd(x * r, 31)) * z, q)
      * If one of these does not fit 32 bits: 0.
4. The result is G.

RFC 8251 changed step 6: older decoders let the values overflow.

## 7. Pitch lags

For voiced frames, with the contour c = `contour[table][index]`:

    lag[s] = 2 * fs + lag index + c[s], limited to 2 * fs .. 18 * fs

Other frames have lag 0.

## 8. Long-term filter

For voiced frames, five coefficients for each subframe s, Q14:
b[s][j] = `ltp_filter[P][index of s][j]` << 7. The scale, Q14, is
`ltp_scale[value]`.

Other frames have no long-term filter, and scale 0.

# CELT pulse vectors

| | |
| --- | --- |
| Status | normative (RFC 6716) |
| RFC sections | 6716 sections 4.3.4.1, 4.3.4.2, 4.3.4.3 |
| Reference | libopus v1.6.1-139-g02ba31e1 |

A shape of size N is coded as an integer vector y whose absolute values add up
to K, then scaled to unit energy.

## 1. From bits to pulses

Given a budget b in e8 for a partition with level L in band i, use its cost
list (01 section 3) to choose a pulse index q:

1. hi = the lowest index from 1 to Q with cost(hi) >= b, or Q if there is
   none. lo = hi - 1.
2. q = lo if b - cost(lo) <= cost(hi) - b, otherwise q = hi.

K = pulses(q). This is the index with the nearest cost, and the lower one when
b is halfway. "Nearest cost" alone is not a complete rule, because neighbouring
entries can have equal costs: for N = 2, 120 and 128 pulses both cost 72. A
budget of exactly 72 gives 120 pulses, and any larger budget gives 128.

[06-bands.md](06-bands.md) section 4 then lowers q if the frame budget would
be exceeded.

## 2. Codebook size

V(N, K) is the number of integer vectors of size N whose absolute values add
up to K:

    V(N, 0) = 1
    V(0, K) = 0                                          for K > 0
    V(N, K) = V(N-1, K) + V(N, K-1) + V(N-1, K-1)

Every V needed for decoding fits in an unsigned 32-bit integer. Entries just
outside the usable range may not fit, so take care when building a table.

## 3. Decoding the vector

Read the index I = uint(V(N, K)). Let k = K. For positions j = 0 to N - 1,
with r = N - 1 - j positions remaining after this one:

1. Vectors are ordered by the value at position j. First come the
   non-negative values, then the negative ones. half = (V(r, k) + V(r+1, k)) / 2
   is the count of vectors with a non-negative value here.
2. If I >= half, the sign is negative and I -= half.
3. Within one sign, larger magnitudes come first. Let below(m) be the count of
   vectors with the same sign and a magnitude above m:

       below(m) = V(r, 0) + V(r, 1) + ... + V(r, k - m - 1)

   The magnitude is the one m for which below(m) <= I < below(m) + V(r, k - m).
   For a negative value m is at least 1.
4. y[j] = m with the sign from step 2. I -= below(m), and k -= m.

When r = 0 the last value takes all remaining pulses. V(0, 0) = 1.

V(r, k) + V(r+1, k) is always even. Compute the sum without overflow.

The index is always in range. If the range decoder reports a corrupt value it
returns the largest valid index.

## 4. Scaling

x[j] = y[j] * gain / sqrt(sum of y[j]^2).

`gain` comes from the split angles above this partition (06).

## 5. Spreading rotation

Applied after scaling. Skip it if spread = 0 or 2 * K >= N.

    factor = 15, 10 or 5     for spread = 1, 2 or 3
    g      = N / (N + factor * K)
    c      = cos(pi/4 * g^2)
    s      = sin(pi/4 * g^2)

The vector is divided into B consecutive runs of size R = N / B. Rotate each
run separately.

**Second stride.** If N >= 8 * B, let S be the smallest integer >= 1 with
(S * S + S) * B + (B >> 2) >= N. This is sqrt(N / B) rounded. If N < 8 * B
there is no second stride.

**One rotation pass** with stride D and coefficients (a, b) on a run x:

    step(i):  u = x[i], v = x[i + D]
              x[i + D] = a * v + b * u
              x[i]     = a * u - b * v

1. step(i) for i = 0, 1, ..., R - D - 1.
2. step(i) for i = R - 2D - 1 down to 0.

For each run: first, if there is a second stride, do a pass with stride S and
(a, b) = (s, c). Then do a pass with stride 1 and (a, b) = (c, s). This is the
decoder's order. An encoder applies the inverse, so it uses the opposite order.

## 6. Collapse mask of a coded vector

If B = 1 the mask is 1. Otherwise bit k is set if any y[j] in run k is
non-zero, using the integer values from before the rotation.

## 7. Worked cases

All 8 vectors for N = 2, K = 2, in index order:

| I | y | I | y |
| --- | --- | --- | --- |
| 0 | 2, 0 | 4 | 0, -2 |
| 1 | 1, 1 | 5 | -2, 0 |
| 2 | 1, -1 | 6 | -1, 1 |
| 3 | 0, 2 | 7 | -1, -1 |

Useful values: V(2, 2) = 8, V(3, 2) = 18, V(4, 3) = 88, V(8, 4) = 2816.

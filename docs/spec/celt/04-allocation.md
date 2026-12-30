# CELT bit allocation

| | |
| --- | --- |
| Status | normative (RFC 6716) |
| RFC sections | 6716 section 4.3.3 |
| Reference | libopus v1.6.1-139-g02ba31e1 |

All values are exact signed 32-bit integers in e8 unless noted.

For band i, w[i] is the width at LM = 0, and n[i] = w[i] * M is the size of
one channel. `W(a, b)` is `band_edges[b] - band_edges[a]`.

Results: `pulse_bits[i]` for shapes, `fine[i]` in bits per channel,
`priority[i]` (0 or 1), `coded` (one past the last band with shape bits),
`intensity`, `dual` and `balance`.

## 1. Boosts and trim

    cap[i] = ((caps[LM][C-1][i] + 64) * C * n[i]) >> 2

Set room = 64 * len, first = 6 and t = tell_frac. For each band from start to
end - 1:

1. step = min(8 * C * n[i], max(48, C * n[i])).
2. boost = 0, cost = first.
3. While t + 8 * cost < room and boost < cap[i]: read Bit(cost) and set
   t = tell_frac. If the bit is 0, stop. Otherwise boost += step,
   room -= step, cost = 1.
4. If boost > 0, first = max(2, first - 1).

Then, if t + 48 <= room, read the trim with its table. Otherwise trim = 5.

`bits` comes from 02 section 5.

## 2. Reservations

Set T = max(0, bits). Then, in order:

1. skip_rsv = 8 if T >= 8, else 0. Subtract it from T.
2. If C = 2: int_rsv = `intensity_cost[end - start]`. If int_rsv > T, set it
   to 0 and make no dual stereo reservation. Otherwise subtract it from T, set
   dual_rsv = 8 if T >= 8, else 0, and subtract that too.

For C = 1 both are 0.

## 3. Choosing the quality

For each band from start to end - 1:

    thresh[i] = max(8 * C, (24 * n[i]) >> 4)
    tilt[i]   = (C * w[i] * (trim - 5 - LM) * (end - i - 1) * 2^(LM+3)) >> 6

If n[i] = 1, subtract 8 * C from tilt[i].

For quality row r, base(r, i) = (C * w[i] * alloc[r][i] * M) >> 2. If that is
positive, replace it by max(0, base + tilt[i]).

**Usage sum.** Given a tentative amount a[i] for each band, go from band
end - 1 down to start:

* until a band with a[i] >= thresh[i] is met, a band counts 8 * C if
  a[i] >= 8 * C, else 0;
* that band and all bands below it count min(a[i], cap[i]).

**Row search.** lo = 1, hi = 10. While lo <= hi: mid = (lo + hi) >> 1, and take
the usage sum of base(mid, i) + boost[i]. If it is more than T, hi = mid - 1;
otherwise lo = mid + 1. At the end the lower row is lo - 1 and the upper row
is lo.

**Two vectors.** For each band:

* a1 = base(lower, i), plus boost[i] if the lower row is above 0;
* a2 = base(upper, i) + boost[i]. If the upper row is 11, use cap[i] as
  the starting value in place of base, then apply the same tilt rule and add
  the boost;
* d = max(0, a2 - a1).

skip_start is the highest band with boost[i] > 0, or start if there is none.

**Interpolation.** f = 0, g = 64. Six times: mid = (f + g) >> 1, and take the
usage sum of a1 + ((mid * d) >> 6). If it is more than T, g = mid; otherwise
f = mid.

With the final f, set bits[i] = a1 + ((f * d) >> 6), changed by the same rule
as the usage sum: above the first band that reaches its threshold (counting
down), the value becomes 8 * C or 0; then limit every value to cap[i]. Let
used be the sum of bits[i].

## 4. Skipping bands

Start with coded = end. Repeat with j = coded - 1:

1. If j <= skip_start: add skip_rsv to T and stop.
2. left = T - used. per = left / W(start, coded), and
   rem = max(0, left - per * W(start, coded) - W(start, j)).
3. have = bits[j] + per * w[j] + rem. Band j is always the last band still
   in use, so w[j] is the whole width from band j to `coded`.
4. If have >= max(thresh[j], 8 * C + 8): read Bit(1). If it is 1, stop.
   Otherwise used += 8 and have -= 8.
5. Drop the band: used -= bits[j] + int_rsv. If int_rsv > 0, set
   int_rsv = `intensity_cost[j - start]`. Then used += int_rsv.
6. If have >= 8 * C: bits[j] = 8 * C and used += 8 * C. Otherwise bits[j] = 0.
7. coded = coded - 1.

In step 1, T is increased because the reserved bit was not needed. When step 4
reads a 1, the reserved bit pays for it.

## 5. Stereo parameters

1. If int_rsv > 0: intensity = start + uint(coded + 1 - start). Otherwise 0.
2. If intensity <= start: add dual_rsv to T and set dual_rsv = 0.
3. If dual_rsv > 0: dual = Bit(1). Otherwise 0.

## 6. Spreading what is left

left = T - used, per = left / W(start, coded), and left -= per * W(start, coded).
Then for each band from start to coded - 1, in order:

    bits[j] += per * w[j]

and after that, in a second pass, give each band min(left, w[j]) and subtract
it from left.

## 7. Fine energy and shape bits

carry = 0. For each band j from start to coded - 1, let n = n[j] and
b = bits[j] + carry.

**If n > 1:**

1. excess = max(0, b - cap[j]), and b -= excess.
2. den = C * n, plus 1 if C = 2, n > 2, dual = 0 and j < intensity.
3. g = den * (`log_width[j]` + 8 * LM).
4. off = (g >> 1) - 21 * den. If n = 2, add (8 * den) >> 2.
5. If b + off < 16 * den, add g >> 2 to off. Otherwise, if
   b + off < 24 * den, add g >> 3.
6. f = (max(0, b + off + 4 * den) / den) >> 3.
7. If C * f > b >> 3, set f = b >> (C - 1) >> 3.
8. f = min(f, 8).
9. priority[j] = 1 if f * 8 * den >= b + off, else 0.
10. b -= 8 * C * f.

**If n = 1:** excess = max(0, b - 8 * C), b -= excess, f = 0, priority[j] = 1.

**Then, if excess > 0:**

    x = min(excess >> (C + 2), 8 - f)
    f += x
    priority[j] = 1 if 8 * C * x >= excess - carry, else 0
    excess -= 8 * C * x

`carry` in the priority test is the value from before this band. Finish with
carry = excess, pulse_bits[j] = b and fine[j] = f.

After the last band, balance = carry.

**Skipped bands**, from coded to end - 1: fine[j] = bits[j] >> (C - 1) >> 3,
pulse_bits[j] = 0, and priority[j] = 1 if fine[j] = 0, else 0.

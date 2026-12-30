# CELT band decoding

| | |
| --- | --- |
| Status | normative (RFC 6716, RFC 8251) |
| RFC sections | 6716 sections 4.3.4, 4.3.4.4, 4.3.4.5; 8251 section 9 |
| Reference | libopus v1.6.1-139-g02ba31e1 |

Bit counts, angles, masks and the noise generator are exact. Sample values and
gains are real.

## 1. Values shared by all bands

| Name | Meaning |
| --- | --- |
| total8 | 64 * len minus the anti-collapse reservation (02 section 5) |
| balance | starts with the value from 04 |
| remaining | budget left in the frame, set for each band |
| seed | noise generator state (03 section 6), starts with the stored seed |
| fold[c] | folding source, one array per channel. Index 0 is the first coefficient of band start |
| mask[i][c] | collapse mask for each band and channel |
| source | band from which folding may read; 0 means none yet |
| may_move | whether `source` may move; starts true |

P(i) = M * (band_edges[i] - band_edges[start]) is the position of band i in
the folding source.

## 2. Loop over the bands

For each band i from start to end - 1, with N = n[i]:

1. t = tell_frac. If i > start, balance -= t.
   remaining = total8 - t - 1.
2. If i < coded: b = pulse_bits[i] + balance / min(3, coded - i), then limit b
   to the range 0 to min(16383, remaining + 1). If i >= coded, b = 0.
   The division truncates toward zero.
3. **Folding source position.** If (P(i) >= N or i = start + 1) and
   (may_move or source = 0), set source = i.
4. **Hybrid second band** (RFC 8251). If i = start + 1, let n1 and n2 be the
   sizes of bands start and start + 1. Copy fold[c][2 * n1 - n2 .. n1 - 1] to
   fold[c][n1 .. n2 - 1]. This does nothing when n1 = n2, as in CELT-only
   frames. Do channel 1 only if dual = 1.
5. **Folding range.** If source > 0 and (spread != 3 or B > 1 or
   tf_change[i] < 0):
   * from = max(0, P(source) - N);
   * first = the highest band below source with P(first) <= from;
   * last = the lowest band >= source with last = i or P(last) >= from + N;
   * for each channel, fill = OR of mask[first .. last - 1].

   Otherwise there is no folding range, and fill = 2^B - 1 for each channel.
6. If dual = 1 and i = intensity: set dual = 0, and replace fold[0] by the
   average of fold[0] and fold[1] for all positions below P(i).
7. Decode the band:

   | Case | Action |
   | --- | --- |
   | dual = 1 | section 3 for each channel, with b / 2, its own fill, its own folding source and gain 1 |
   | C = 2, dual = 0 | section 6 with b and the OR of both fills |
   | C = 1 | section 3 with b, its fill and gain 1 |

   Unless i = end - 1, the band writes its result to the folding source at
   P(i). With dual = 0 only fold[0] is used.
8. Store the resulting mask in mask[i][c]. If the channels were not coded
   separately, both get the same mask.
9. balance += pulse_bits[i] + t.
10. may_move = (b > 8 * N).

The final seed is used by anti-collapse.

## 3. One channel of a band

Inputs: N, b, B, tf_change, folding data (N values, or none), gain, fill.
Output: N coefficients and a mask.

**N = 1.** If remaining >= 8, read a sign with bits(1) and subtract 8 from
remaining; otherwise the sign is 0. The coefficient is +1 for 0, -1 for 1.
The gain is not applied. The mask is 1. The folding output is the coefficient.

**N > 1.** Work on a copy of the folding data, so the source is unchanged. Let
up = max(0, tf_change), and B' = B.

*Haar step* H(x, size, stride): for each offset o below stride and each
j < size / 2, let u = x[stride * 2j + o] and v = x[stride * (2j + 1) + o].
Replace them by (u + v) / sqrt(2) and (u - v) / sqrt(2).

Prepare:

1. For k = 0 to up - 1: apply H(folding, N >> k, 2^k), and replace fill by
   merging its bit pairs: bit m of the new fill is the OR of bits 2m and
   2m + 1.
2. B' = B >> up. blk = (N / B) << up.
3. While tf_change < 0 and blk is even: apply H(folding, blk, B');
   fill |= fill << B'; double B'; halve blk; add 1 to tf_change. Count the
   repetitions as down.
4. If B' > 1, reorder the folding data (section 5) from frequency order to
   time order with stride B' << up and run size blk >> up.

Decode the partition (section 4) with level LM and B' blocks.

Undo, on the decoded coefficients:

5. If B' > 1, reorder back from time order to frequency order.
6. down times: halve B', double blk, mask |= mask >> B', then
   H(coefficients, blk, B').
7. For k = 0 to up - 1, in this same increasing order: spread the mask, so
   that bits 2m and 2m + 1 of the new mask equal bit m of the old one; then
   H(coefficients, N >> k, 2^k).
8. Keep only the lowest B bits of the mask, with B the original value.
9. Folding output: coefficients * sqrt(N).

The initial copy of the folding data is needed because later bands may read
the same source.

## 4. Partitions

Inputs: N, b, B, folding data or none, level L, gain, fill.

**Split** if L >= 0, N > 2 and b > cost(Q) + 11, where Q and cost belong to
(L, band):

1. B0 = B. N = N / 2, L = L - 1. If B = 1, fill = (fill & 1) | (fill << 1).
   Then B = (B + 1) >> 1.
2. Decode the angle (section 7) with these new values, stereo = no. It may
   reduce b and change fill, and gives itheta, mid, side, delta and used.
3. If B0 > 1 and itheta is neither 0 nor 16384:
   * itheta > 8192: delta -= delta >> (4 - L);
   * otherwise: delta = min(0, delta + ((8 * N) >> (5 - L))).
4. mb = max(0, min(b, (b - delta) / 2)), sb = b - mb.
   remaining -= used.
5. The first half gets mb, the first N folding values, gain * mid and fill.
   The second half gets sb, the next N folding values, gain * side and
   fill >> B.
   * If mb >= sb, decode the first half, then the second. Otherwise the
     second, then the first.
   * After the half decoded first: extra = its budget - (the decrease of
     remaining while decoding it). If extra > 24, add extra - 24 to the budget
     of the other half. Do not do this if the half decoded first was the first
     half and itheta = 0, or the second half and itheta = 16384.
6. The mask is the first half's mask OR (the second half's mask << (B0 >> 1)).

**No split:**

1. Choose q for b (05 section 1). remaining -= cost(q). While remaining < 0
   and q > 0: add cost(q) back, lower q by 1, and subtract the new cost(q).
2. If q > 0, decode the pulse vector (05).
3. If q = 0, nothing is read. Keep only the lowest B bits of fill.
   * fill = 0: all coefficients are 0 and the mask is 0.
   * No folding data: for each coefficient, advance the seed and use its value
     as a signed 32-bit integer, shifted right by 20. The mask is 2^B - 1.
   * Folding data: each coefficient is the folding value, plus 1/256 if bit 15
     of the advanced seed (0x8000) is set, minus 1/256 otherwise. The mask is
     fill.

   In the last two cases, scale the coefficients to energy gain^2.

## 5. Reordering

With stride S and run size R, S * R = N. Let o[] be the interleave order for
stride S (01 section 8) if the original B of the band was 1, and otherwise
o[s] = s.

* Frequency to time: new[o[s] * R + j] = old[j * S + s].
* Time to frequency: new[j * S + s] = old[o[s] * R + j].

for s below S and j below R.

## 6. Stereo bands

Inputs: N, b, B, folding data, fill. Outputs: coefficients X (left) and Y
(right), and one mask for both.

**N = 1.** Apply the N = 1 rule of section 3 to X, then to Y, each with its own
sign. The mask is 1. The folding output is X.

Otherwise decode the angle (section 7) with stereo = yes, level LM, and
B0 = B. Keep the original fill for the N = 2 case. All mid data goes in X and
all side data in Y until the last step.

**N = 2.**

1. sb = 8 if itheta is neither 0 nor 16384, else 0. mb = b - sb.
   remaining -= used + sb.
2. If sb > 0, read a sign with bits(1). Let sg = +1 for 0 and -1 for 1. If
   sb = 0, sg = +1.
3. If itheta > 8192 the main channel is Y, otherwise X. Decode the main
   channel z as in section 3 with budget mb, gain 1, the folding data and the
   *original* fill. It writes the folding output. Its mask is the band's mask.
4. The other channel is (-sg * z[1], sg * z[0]).
5. Scale: X by mid, Y by side. Then left = X - Y and right = X + Y.

**N > 2.**

1. mb = max(0, min(b, (b - delta) / 2)), sb = b - mb. remaining -= used.
2. Mid: section 3 with mb, the folding data, gain 1 and fill. It writes the
   folding output. Side: section 3 with sb, no folding data, gain = side and
   fill >> B. It writes no folding output.
3. The order and the transfer of unused bits are the same as in section 4
   step 5, with mid as the first half. The mask is the OR of both masks.
4. Merge. Let xy be the inner product of X and Y, and yy the energy of Y:

       el = mid^2 + yy - 2 * mid * xy
       er = mid^2 + yy + 2 * mid * xy

   If el or er is below 0.0006, left and right are both X, without the factor
   mid. Otherwise
   left = (mid * X - Y) / sqrt(el), right = (mid * X + Y) / sqrt(er).

**Inversion.** For any N > 1, if the angle returned inv = 1, negate Y (the
right channel) after the steps above.

fill >> B is normally 0 here, so a side without pulses becomes 0.

## 7. Split angle

Inputs: N, b, B, B0, L, stereo, fill. For a partition split, N, B and L are the
values after halving.

**Resolution.**

    pc  = log_width[band] + 8 * L
    off = (pc >> 1) - 4            (16 instead of 4 if stereo and N = 2)
    d   = 2 * N - 1                (one less if stereo and N = 2)
    qb  = min(64, b - pc - 32, (b + d * off) / d)

If qb < 4, qn = 1. Otherwise take the value for qb mod 8 from

    16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048

shift it right by 14 - (qb >> 3), and round up to an even number:
qn = ((value + 1) >> 1) * 2.

If stereo and band >= intensity, qn = 1.

**Reading.** Note tell_frac before reading.

* qn > 1: read k with
  * the step distribution (range-coder section 8.3), if stereo and N > 2;
  * uint(qn + 1), if B0 > 1, or if stereo and N = 2;
  * the triangular distribution (range-coder section 8.2) otherwise.

  Then itheta = (k * 16384) / qn, and inv = 0.
* qn = 1 and stereo: itheta = 0. If b > 16 and remaining > 16, read inv as
  Bit(2); otherwise inv = 0. If phase inversion is disabled, set inv = 0 after
  reading. The bit is always read, so the final range does not depend on this
  setting. It is disabled by default in a decoder with one output channel and
  enabled by default with two. The application can change it. `[reference]`
* qn = 1 and not stereo: itheta = 0, nothing is read.

used = the increase in tell_frac. b -= used.

**Results.**

| itheta | im | is | delta | fill |
| --- | --- | --- | --- | --- |
| 0 | 32767 | 0 | -16384 | keep bits 0 to B - 1 |
| 16384 | 0 | 32767 | 16384 | keep bits B to 2B - 1 |
| other | C(itheta) | C(16384 - itheta) | mulr((N - 1) * 128, T(is, im)) | unchanged |

mid = im / 32768 and side = is / 32768.

**Integer cosine C(x):**

    z = (4096 + x * x) >> 13
    C = 1 + (32767 - z) + mulr(z, -7651 + mulr(z, 8277 + mulr(-626, z)))

**Integer log ratio T(s, c):** let ls = ilog(s), lc = ilog(c), s' = s * 2^(15 - ls)
and c' = c * 2^(15 - lc). With p(v) = mulr(v, mulr(v, -2597) + 7932):

    T = (ls - lc) * 2048 + p(s') - p(c')

Check values: C(8192) = 23171. T(s, s) = 0.

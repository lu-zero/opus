# CELT frame decoding

| | |
| --- | --- |
| Status | normative (RFC 6716), except sections 4 and 7 |
| RFC sections | 6716 sections 4.3, 4.3.1, 4.3.3, 4.3.4.5, 4.3.5 |
| Reference | libopus v1.6.1-139-g02ba31e1 |

Read [00-overview.md](00-overview.md) first for terms and tags.

## 1. Entry

Inputs: the frame bytes (`len` of them, after removing any redundant frame),
LM, C, start, end, and possibly a range decoder already used by SILK.

* `len` of 0 or 1, or no data: conceal the frame (08) instead. `[reference]`
* `len` above 1275: error.

`total` = 8 * `len` is the frame size in bits. `tell` and `tell_frac` are the
range decoder queries. Each condition below uses the value at that moment.

If C = 1, first set E[0][i] to the larger of E[0][i] and E[1][i] for all 21
bands. `[reference]`

## 2. Symbols in order

"Bit(p)" is one bit with logp = p.

| # | Symbol | Condition | Coding | Otherwise |
| --- | --- | --- | --- | --- |
| 1 | silence | tell = 1 | Bit(15) | 1 if tell >= total, else 0 |
| 2 | post-filter on | start = 0 and tell + 16 <= total | Bit(1) | 0 |
| 3 | octave | post-filter on | uint(6) | |
| 4 | fine period | post-filter on | bits(4 + octave) | |
| 5 | gain index | post-filter on | bits(3) | |
| 6 | tapset | post-filter on and tell + 2 <= total | tapset table | 0 |
| 7 | transient | LM > 0 and tell + 3 <= total | Bit(3) | 0 |
| 8 | intra | tell + 3 <= total | Bit(3) | 0 |
| 9 | coarse energy | | 03 section 2 | |
| 10 | time-frequency | | section 3 | |
| 11 | spread | tell + 4 <= total | spread table | 2 |
| 12 | boosts | | 04 section 1 | |
| 13 | trim | | 04 section 1 | 5 |
| 14 | skip, intensity, dual stereo | | 04 section 5 | |
| 15 | fine energy | | 03 section 3 | |
| 16 | band shapes | | 06 | |
| 17 | anti-collapse on | a bit was reserved (section 5) | bits(1) | 0 |
| 18 | final energy bits | | 03 section 4 | |

**Silence.** If silence is 1, skip to the end of the frame as defined in
range-coder section 9, so tell = total. Every later condition then fails and
decoding continues normally with the default values. Section 6 gives the other
effects.

**Post-filter values.** period = 16 * 2^octave + fine - 1 (15 to 1022).
gain = 3 * (index + 1) / 32. Without a post-filter all three values are 0.

**Blocks.** B = M if transient, otherwise 1.

## 3. Time-frequency flags

Let p = 2 if transient, else 4.

1. If LM > 0 and tell + p + 1 <= total, reserve one bit for tf_select. The
   limit for the flags is then total - 1, otherwise total.
2. Set cur = 0 and any = 0. For each band from start to end - 1:
   * if tell + p <= limit, read Bit(p), XOR it into cur, and OR cur into any;
   * flag[band] = cur;
   * after the first band, p = 4 if transient, else 5, whether or not a bit
     was read.
3. If a bit was reserved, compare `tf_adjust` for tf_select 0 and 1, both with
   flag = any. If they differ, read tf_select as Bit(1). Otherwise it is 0.
4. The change for each band is
   `tf_adjust[LM][4 * transient + 2 * tf_select + flag]`.

## 4. Energy safety after a loss

`[reference]` `[quality]` for the audio, but it changes E, so follow it to
match the reference after a loss.

Apply this just before coarse energy, only if intra is 0 and the previous
frame was concealed. Let `lost` be the loss duration from 08, and
missing = min(10, lost >> LM). Let safety be 1.5 for LM = 0, 0.5 for LM = 1,
and 0 otherwise.

For both channels, whatever C is, and each band from start to end - 1:

* If E < max(E1, E2): slope = min(2, max(E1 - E, (E2 - E) / 2)), then
  E = max(-20, E - max(0, (1 + missing) * slope)).
* Otherwise E = min(E, E1, E2).
* Then subtract safety from E.

## 5. Budget for the allocation

After the trim, in e8:

    bits = 64 * len - tell_frac - 1

If the frame is transient, LM >= 2 and bits >= 8 * (LM + 2), reserve 8 for the
anti-collapse bit and subtract them from bits. The allocation gets the result.

The total given to band decoding (06) is 64 * len minus this reservation.

## 6. After the symbols

1. Apply anti-collapse if its bit is 1 (03 section 6). It uses E as it is
   after the final energy bits.
2. If silence is 1, set E to -28 for all 21 bands of the C coded channels.
   Synthesis then uses an all-zero spectrum.
3. If "rebuild tail" is set (08 section 2), build the overlap tail from the
   concealed output (08 section 6), using the post-filter set that is current
   before this frame's update. Clear the flag. Then synthesis and post-filter
   (07).
4. If C = 1, copy E of channel 0 to channel 1.
5. If not transient: E2 = E1, then E1 = E. If transient: E1 = min(E1, E) and
   E2 stays. All bands, both channels.
6. Ebg = min(Ebg + 0.001 * min(160, lost + M), E), for all bands and both
   channels. `lost` is the loss duration before this frame, 0 normally.
   `[reference]`
7. For bands below start and bands from end up, both channels: E = 0 and
   E1 = E2 = -28. `[reference]`
8. The noise seed becomes the range decoder's `rng`. This value is also the
   final range of the frame.
9. De-emphasis (07). Clear the loss state (08).

## 7. Errors

* tell > total at the end of the frame is an internal error. It cannot occur
  if all conditions are followed.
* The range decoder's error flag means the frame was corrupt. The reference
  still outputs the audio and records the error. `[reference]`

## 8. Test expectations

The final range after each frame checks sections 2, 3 and 5 and all of 04, 05
and 06. The official vectors 01, 07 and 11 are mostly CELT-only. The files
`tests/data/testvector*.ref` hold the expected final range of the last frame
of each packet.

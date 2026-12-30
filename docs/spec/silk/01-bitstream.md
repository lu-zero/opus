# SILK bitstream

| | |
| --- | --- |
| Status | normative |
| RFC sections | 6716 sections 4.2.2 to 4.2.7 (order and symbols) |

This spec describes behaviour only. It contains no reference source code.
Terms: [00-overview.md](00-overview.md).

"Read *table*" means: decode one symbol with the frequencies *table* of
[tables.json](tables.json), which sum to 256 ([range-coder.md](../range-coder.md)
section 4). The value is the position in the list, from 0. Symbols with
frequency 0 cannot occur. "Read a bit" means a symbol with frequencies {1, 1}/2.

## 1. Header

At the start of a good or FEC frame. F is the number of SILK frames, 1 to 3.

1. For mid, then for side if the stream is stereo:
   * F activity bits, one for each SILK frame;
   * one bit: this channel has redundant frames.
2. For mid, then side, if the channel has redundant frames:
   * F = 1: its redundant flag is 1, nothing is read;
   * F = 2 or 3: read `lbrr_flags_pdf[F]` and add 1. Bit i of the result, from
     the lowest, is the redundant flag of SILK frame i.

   Without redundant frames all flags are 0.

## 2. Redundant frames

They follow the header, before all normal frames. They hold a copy of the audio
before this packet, at a lower rate, for FEC.

For each SILK frame i, for mid, then side, if the redundant flag is set:

1. For mid in a stereo stream: read the stereo weights (section 4). Then, if the
   side channel has no redundant frame i, read the mid-only flag.
2. Read a frame (section 5) as *active*. It is coded *conditionally* if i > 0 and
   this channel has a redundant frame i - 1. Otherwise it is *independent*.

In a good frame these symbols are read and dropped. Only one thing remains: the
last coded signal type and lag index. It has no effect, because the first normal
frame is independent.

Nothing is read for the stereo weights if mid has no redundant frame i, even if
side has one.

In an FEC frame ([04](04-plc.md) section 7) they are decoded, and nothing after
them is read.

## 3. Normal frames

For each SILK frame i:

1. Stereo: read the stereo weights. Then read the mid-only flag if the activity
   bit i of side is 0. Otherwise the flag is 0.
2. Read the frame of mid.
3. If stereo and the mid-only flag is 0: read the frame of side.

A frame is active if its activity bit is set. Its coding depends on its
position:

| Case | Coding |
| --- | --- |
| i = 0 | independent |
| i > 0, side, and side was not coded in frame i - 1 | independent, without LTP scale |
| i > 0, otherwise | conditional |

## 4. Stereo weights

1. n = read `stereo_joint_pdf`.
2. a0 = read `uniform_pdf["3"]`, b0 = read `uniform_pdf["5"]`.
3. a1 = read `uniform_pdf["3"]`, b1 = read `uniform_pdf["5"]`.

With W = `stereo_weight`, i0 = a0 + 3 * (n / 5) and i1 = a1 + 3 * (n mod 5):

    v0 = W[i0] + mul16(W[i0 + 1] - W[i0], 6554) * (2 * b0 + 1)
    v1 = W[i1] + mul16(W[i1 + 1] - W[i1], 6554) * (2 * b1 + 1)

The weights, Q13, are w0 = v0 - v1 and w1 = v1.

The **mid-only flag** is read with `mid_only_pdf`.

## 5. One SILK frame

Read in this order.

| | Symbol | Table | When |
| --- | --- | --- | --- |
| 1 | frame type t | `frame_type_pdf.active`, plus 2, or `.inactive` | always |
| 2 | gain of subframe 0 | see below | always |
| 3 | gains of subframes 1 to S - 1 | `gain_delta_pdf` | always |
| 4 | LSF index I | `index_pdf[v]` of the LSF tables | always |
| 5 | LSF residuals r[0] to r[d - 1] | see below | always |
| 6 | LSF interpolation w | `lsf_interpolation_pdf` | S = 4, else w = 4 |
| 7 | lag | see below | voiced |
| 8 | lag contour | `contour_pdf` | voiced |
| 9 | LTP class P | `ltp_class_pdf` | voiced |
| 10 | LTP filter, for each subframe | `ltp_index_pdf[P]` | voiced |
| 11 | LTP scale | `ltp_scale_pdf` | voiced and independent, else 0 |
| 12 | seed | `uniform_pdf["4"]` | always |
| 13 | excitation | section 6 | always |

* **Type.** Signal type = t >> 1: 0 inactive, 1 unvoiced, 2 voiced. Offset type
  = t & 1. An active frame is never of type 0. v is 1 for voiced, else 0.
* **Gain of subframe 0.** Conditional: read `gain_delta_pdf`. Otherwise: 8 * read
  `gain_high_pdf[signal type]` + read `uniform_pdf["8"]`.
* **LSF tables:** `lsf_narrow` for NB and MB, `lsf_wide` for WB and hybrid.
* **LSF residual k:** read `residual_pdf[residual_select[I][k]]`. If the value is
  0, subtract read `lsf_extension_pdf`. If it is 8, add read
  `lsf_extension_pdf`. Then subtract 4. So r[k] is from -10 to 10.
* **Lag.** If the frame is conditional and the last coded signal type of this
  channel is voiced: read `lag_delta_pdf`. If the value D is not 0, the lag index
  is the last coded lag index + D - 9, without a limit. In all other cases,
  also for D = 0: lag index = read `lag_high_pdf` * (fs / 2) + read
  `uniform_pdf[fs / 2]`.
* **Contour:** the table `nb_10`, `nb_20`, `wide_10` or `wide_20`: `nb` for fs = 8,
  `wide` for 12 and 16; 10 for S = 2, 20 for S = 4.
* **LTP scale** is read for the coding "independent" only. For "independent,
  without LTP scale" and "conditional" it is 0.

"Side was not coded in frame i - 1" means that the mid-only flag of frame i - 1
was 1. A side frame with activity bit 0 and mid-only flag 0 is coded, as an
inactive frame, and the next one is then conditional.

"Last coded" means the last SILK frame that was read for this channel, also a
redundant one. The lag index is that of the last voiced one.

## 6. Excitation

The frame is divided into B = (N + 15) / 16 blocks of 16 samples. For 10 ms MB
frames, N = 120 and B = 8. The last 8 values are read and then dropped.

1. **Rate level:** R = read `rate_level_pdf[v]`.
2. **Pulse count of each block:** c = read `pulse_count_pdf[R]`. While c is 17:
   add 1 to the number of extra bits e of the block, and read c again, from
   `pulse_count_pdf[9]`, or from `pulse_count_pdf[10]` once e is 10. Table 10 has
   no 17. Read this for all blocks before going on.
3. **Pulse positions, block by block.** Divide the c pulses of 16 samples into a
   left and a right half, and so on down to single samples. For a part with p
   pulses at depth D (0 for 16 samples, 1 for 8, 2 for 4, 3 for 2):
   * p = 0: read nothing, both halves have 0.
   * p > 0: left = read `split_pdf[D][p - 1]`, right = p - left.

   Finish the whole left half before the right half.
4. **Extra bits, block by block,** for blocks with e > 0: for each of the 16
   samples, e times: q = 2 * q + read `lsb_pdf`. The highest bit comes first. All
   e bits of a sample are read before the next sample.
5. **Signs, block by block:** for each sample with q > 0: read
   `sign_pdf[t][min(c, 6)]`, where t is the frame type 0..5 from item 1 of section
   5. 0 means negative. c is the pulse count from step 2,
   without the extra bits.

In step 5, c can be 0 while samples are not 0, because of the extra bits.

The largest magnitude is 16 * 1024 + 1023.

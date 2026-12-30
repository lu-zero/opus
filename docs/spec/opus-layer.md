# Opus layer

| | |
| --- | --- |
| Status | normative (RFC 6716, updated by RFC 8251); concealment and gain are not normative |
| RFC sections | 6716 sections 3, 4.4, 4.5; 8251 section 11 (test vectors); 7845 section 5.1 (gain) |
| Reference | libopus v1.6.1-139-g02ba31e1, `src/opus_decoder.c` |
| Conformance data | official test vectors 01 to 12, section 11 |

This spec describes behaviour only. It contains no reference source code.

This layer turns packets into audio with a SILK and a CELT decoder: mode
switches, redundant frames, losses, forward error correction (FEC) and gain.
Items marked `[reference]` are not stated in the RFC. `[quality]` marks behaviour
that a conformant decoder can do differently.

Related: [packet-framing.md](packet-framing.md), [range-coder.md](range-coder.md),
[silk/](silk/00-overview.md), [celt/](celt/00-overview.md),
[soft-clip.md](soft-clip.md).

## 1. Setup

Output rate R is 8000, 12000, 16000, 24000 or 48000 Hz; output channels 1 or 2.
Refuse anything else. Let U = R / 400 (2.5 ms). All lengths below are in samples
per channel.

| Mode | Configurations | SILK internal rate | CELT start band |
| --- | --- | --- | --- |
| SILK | 0 to 11 | NB 8, MB 12, WB 16 kHz | none |
| hybrid | 12 to 15 | 16 kHz | 17 |
| CELT | 16 to 31 | none | 0 |

CELT end band: NB 13, MB and WB 17, SWB 19, FB 21.

CELT phase inversion is off by default for one output channel, on for two.

## 2. State

| State | Start and reset |
| --- | --- |
| SILK decoder, CELT decoder | reset |
| mode, bandwidth, stream channels, frame size F of the last packet | none, none, output channels, U |
| previous mode: mode of the last decoded or concealed frame | none |
| redundancy flag: the last frame ended with a redundant CELT frame | clear |
| final range, duration of the last call | 0 |
| soft clip memory | 0 |

A reset keeps the settings: gain, phase inversion, complexity, "ignore
extensions".

"Reset CELT" below clears its signal state. It keeps start band, end band and
settings.

## 3. Decoding a packet

The caller gives the packet and the space H in the output.

1. Parse the packet. If it is invalid, report an error and change nothing.
2. If the frames together are longer than H, report "buffer too small" and
   change nothing.
3. Store mode, bandwidth, stream channels and F of this packet.
4. Decode each frame (section 4) in order. A frame of 0 or 1 bytes is a lost
   frame of length F (section 7). A packet with only the TOC byte is valid and
   gives one such frame.
5. The duration of the call is the sum.

The final range is that of the last frame.

## 4. Decoding a frame

Let N = F and L = size of the frame in bytes. The frame has one range decoder,
which SILK, this layer and CELT use one after the other. "prev" is the previous
mode.

A **transition** is a frame where

* the mode is CELT, prev is SILK or hybrid, and the redundancy flag is clear; or
* the mode is SILK or hybrid, and prev is CELT.

With no previous mode there is no transition.

Steps:

1. **CELT mode with a transition:** conceal min(2U, N) samples now, with the
   rules of section 7. Keep them as T. This uses the old decoder state.
2. **SILK or hybrid:**
   * If prev is CELT, reset SILK.
   * Set SILK's channels to the stream channels, and its internal rate as in
     section 1.
   * Decode SILK for N samples, 10, 20, 40 or 60 ms, at rate R into the output.
3. **CELT mode:** the output starts as zeros.
4. **Redundancy** (section 5), only for SILK and hybrid. If there is a redundant
   frame, this frame is no longer a transition.
5. **SILK or hybrid with a transition:** conceal min(2U, N) samples now, keep
   them as T. The previous mode is still CELT, so CELT makes them.
6. Set the CELT end band and the CELT stream channels.
7. If there is a redundant frame of the kind CELT to SILK, decode it now
   (section 5).
8. **CELT or hybrid:** if there is a previous mode, it differs from the mode of
   this frame, and the redundancy flag is clear, reset CELT. Decode CELT with
   the start band of section 1 and the L bytes that are left, from the same
   range decoder. *Add* the result to the output.
9. **SILK, and prev is hybrid:** fade out CELT. Decode the two bytes `ff ff` as a
   CELT frame of U samples with start band 0, and add it to the first U output
   samples. Do not do this if this frame has a CELT to SILK redundant frame and
   the redundancy flag is set.
10. If there is a redundant frame of the kind SILK to CELT, handle it now
    (section 5). Then mix in one of the kind CELT to SILK.
11. If this is still a transition, mix in T (section 6).
12. Apply the gain (section 8).
13. Final range (section 9). Set prev to the mode of this frame. Set the
    redundancy flag if there was a SILK to CELT redundant frame, otherwise clear
    it.

**Notes.**

* `[reference]` In step 8, "L bytes left" can be 0 or 1. CELT then conceals.
* In steps 1 and 5 concealment ends with prev as it was and the redundancy flag
  clear.
* After the redundant frame in step 10 CELT is *not* reset by the next CELT
  frame. It continues from the redundant frame.

## 5. Redundant frames

A redundant frame is a CELT frame of 5 ms (2U) at the end of a SILK or hybrid
frame. It covers a switch to or from CELT mode.

**Is there one?** Let t be the bits used (range-coder.md section 7), after SILK.

* Hybrid: only if t + 37 <= 8L. Read one bit with probability 1/4096 of being 1.
  1 means yes.
* SILK: yes if t + 17 <= 8L, without reading anything.
* Otherwise no.

**If yes:**

1. Read one bit with probability 1/2. 0: SILK to CELT. 1: CELT to SILK.
2. Size B in bytes. Hybrid: 2 + uint(256). SILK: L - ceil(t / 8), with t taken
   after step 1.
3. L = L - B. If now 8L < bits used, the packet is damaged. `[reference]` Then
   L = 0 and there is no redundant frame. The RFC leaves this case open.
4. The redundant frame is the B bytes after the first L bytes. It has its own
   range decoder. Shorten the shared range decoder to L bytes: raw bits are now
   read back from the new end.

The redundant frame uses start band 0, the end band and the channels of this
packet.

**CELT to SILK.** Decode it before the CELT part of the frame, without a reset.
Let A be the audio. Always decode it, for the final range. Use the audio only if
prev is not SILK, or the redundancy flag is set:

    out[n]     = A[n]                                       n = 0..U-1
    out[U + n] = (1 - g[n]) * A[U + n] + g[n] * out[U + n]

**SILK to CELT.** Reset CELT after the CELT part of the frame. Then decode it
to A. Only the second half is used, at the end of the frame:

    out[N - U + n] = (1 - g[n]) * out[N - U + n] + g[n] * A[U + n]

**Cross-fade.** g[n] = w[n * 48000 / R]^2, with w the CELT window of 120 values
(celt/01-mode-tables.md). The same g for both channels.

## 6. Transitions without redundancy

T is the concealed audio of steps 1 or 5.

* N >= 2U: out[n] = T[n] for n < U, then
  out[U + n] = (1 - g[n]) * T[U + n] + g[n] * out[U + n] for n < U.
* N = U: out[n] = (1 - g[n]) * T[n] + g[n] * out[n].

`[quality]` The RFC specifies a switch exactly only if it has a redundant frame.
Without one it recommends concealment, but leaves the method open. This is the
method of the reference. The test vectors have no such switch. The RFC forbids
concealment in switches between WB SILK and hybrid, between hybrid frames and
between CELT frames; these are not transitions here.

## 7. Lost packets

The caller asks for H samples. H must be a positive multiple of U. Any length is
allowed.

Fill H in steps until it is full. In each step:

1. G = min(what is left, F). F is the frame size of the last packet, U at the
   start.
2. The mode m is CELT if the redundancy flag is set, otherwise the previous
   mode.
3. If there is no previous mode, give G zeros. No state changes.
4. Reduce G to a length that the decoders support:
   * above 8U: do the rest of this list in pieces of at most 8U, each with these
     length rules;
   * more than 4U and less than 8U: 4U;
   * more than 2U and less than 4U: 2U, but not for SILK mode, where it stays;
   * otherwise as it is. So exactly 8U, 4U and 2U stay.
5. SILK and hybrid: conceal with SILK, with the channels and internal rate it had
   last. SILK conceals at least 10 ms. If G is shorter, use the first G samples
   and drop the rest; its state has moved on by 10 ms.
6. CELT and hybrid: conceal with CELT, start band 17 for hybrid, 0 for CELT, and
   add ([celt/08-plc.md](celt/08-plc.md)). The end band stays as it was.
7. Apply the gain. The final range is 0. prev = m. Clear the redundancy flag.

A loss does not change the mode, bandwidth and F of the last packet. The
duration of the call is H.

`[reference]` If concealment in SILK fails, use zeros instead of an error.

## 8. Forward error correction and gain

**FEC.** A SILK or hybrid packet can carry a second, low-rate copy of the frame
before it. The caller lost packets that cover H samples and has the packet after
them. H must be a multiple of U.

1. Parse the packet. If it is invalid, report an error.
2. If H < F of this packet, or this packet is in CELT mode, or the last packet
   was in CELT mode: conceal H samples (section 7). The packet has no effect.
3. If H > F: conceal the first H - F samples.
4. Store mode, bandwidth, channels and F of this packet. Decode its *first* frame
   as in section 4 for the last F samples, with these differences:
   * SILK decodes the copy instead of the frame. If a SILK frame has no copy,
     SILK conceals it.
   * There is no redundancy.
   * In hybrid mode, CELT conceals.
5. The duration of the call is H.

After this, decode the same packet again as a normal packet. The final range has
no meaning after FEC.

The test in step 2 is on the last packet, not on the previous mode.

`[reference]` A first frame of 0 or 1 bytes is concealed.

**Gain.** g is an integer from -32768 to 32767, in 1/256 dB. If it is not 0,
multiply the output by 2^(6.48814081e-4 * g). This is 10^(g / 5120), rounded.
It applies to good and concealed frames. In transitions T already has the gain
when it is mixed in, and then gets it again. `[reference]`

## 9. Final range

Used in tests to compare decoders.

* If L, after removing a redundant frame, is 0 or 1: 0.
* Otherwise: the range of the CELT decoder at the end of the frame, or in SILK
  mode the range of the shared decoder after step 4. XOR it with the final range
  of the redundant frame, if there is one.

With QEXT there is one more XOR ([celt/09-qext.md](celt/09-qext.md)).

## 10. Calls and errors

| Situation | Result |
| --- | --- |
| H is 0 or negative | bad argument |
| loss or FEC with H not a multiple of U | bad argument |
| negative packet length | bad argument |
| packet missing or empty | treated as lost |
| invalid packet, also in FEC | invalid packet, state unchanged |
| frames longer than H | buffer too small, state unchanged |
| gain out of range | bad argument, gain unchanged |

**Output format.** Inside, full scale is 1.0. The float output is not clipped.
For 16-bit output, apply the soft clip to the whole call's output, multiply by
32768, limit and round to the nearest integer, even on a tie. `[reference]` The
soft clip is used only for good packets. Losses and FEC skip it and do not touch
its memory. A good packet with float output clears its memory.

**FEC check.** A packet has a FEC copy if it is not in CELT mode and its first
frame is not empty and a flag is set in the first byte of that frame. Let k be
the number of 20 ms units in the frame, at least 1. The flag is bit 7 - k,
counted from the lowest bit as 0. For stereo also bit 6 - 2k. `[reference]`

## 11. Test expectations

An independent model of this spec, with the CELT model of `celt/` and the
reference's own SILK decoder as a black box, was compared with a double
precision build of the reference.

* **Official vectors 01 to 12** (RFC 8251 version), all 20,075 packets, 48 kHz
  stereo: every final range equals the stored one. Audio differs by 4e-8 at
  most. Vectors 08, 09, 10 and 12 have redundant frames.
* **Random streams:** 37,695 streams of up to 30 calls at all output rates, mono
  and stereo, with and without gain. They came from the reference encoder with
  forced mode changes, from the same with damaged packets, and from random bytes.
  Losses and FEC with H from 2.5 to 90 ms. All durations were equal, and all final
  ranges except after FEC, where they were not compared. In two streams the
  audio differed by more than 1e-5 of the peak, by up to 0.005. Both times this
  started in periodic CELT concealment, which is sensitive to rounding.

The random streams covered every kind of redundant frame and transition above.
A damaged redundancy size came up only 5 times.

Checked separately: the FEC check of section 10 on 200,000 random packets, and
973 lost frames with 16-bit output, all equal to plain rounding of the float
output.

The same tests were later run with an independent SILK model in place of the
reference's: [silk/00-overview.md](silk/00-overview.md) section 5.

Not tested: the soft clip memory rules, and QEXT or DRED together with SILK or
hybrid.

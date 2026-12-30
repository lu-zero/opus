# Opus decoder audit

## Summary

The Rust decoder is a partially complete port of libopus. The entropy coder and the
packet parser have recently been rewritten and now match the reference closely
(`src/range.rs` vs `celt/entdec.c`, `src/packet.rs` vs `src/opus.c`). The CELT path
is the weakest part: `Celt::decode` only consumes the bitstream up to the band
coefficients and never synthesizes audio, the stereo/split band path ends in
`todo!()`, and several entropy helpers differ from the reference by one bit or one
table step. The SILK path decodes LSF/pitch/excitation/LPC for normal frames but
cannot handle LBRR frames, packet loss, CNG or resampling. The top-level API
(`src/decoder.rs`) currently drops all but the first Opus frame, ignores the
requested sample rate, and does not decode the CELT layer of hybrid packets.

## Snapshot and method

Audited against libopus 1.6.1-139 (`/home/lu_zero/Sources/libopus`) and the RFC
6716 / RFC 8251 drafts. The working tree is under active rewrite by another
agent; this report covers the on-disk snapshot at 2026-12-20 01:27 CET, git HEAD
`152f131` plus uncommitted changes. `src/entropy.rs` was deleted during the audit
and replaced by `src/range.rs`; category 2 is therefore assessed on `range.rs`.
Line numbers refer to that snapshot and may move.

## Prioritized findings

| # | Sev. | Area | Location | Issue | Reference |
|---|------|------|----------|-------|-----------|
| 1 | Critical | CELT | `src/celt/decoder.rs:2222-2323` | No synthesis: output buffer ignored; no denormalization, IMDCT, overlap-add, postfilter or deemphasis | `celt/celt_decoder.c:1640-1704` |
| 2 | Critical | CELT | `src/celt/decoder.rs:1978` | `todo!("split")` is reached by every stereo band and by every mono band with N>1 (see #3) | `celt/bands.c:1001-1081` |
| 3 | Critical | CELT | `src/celt/decoder.rs:2195-2210` | Mono stream is passed `Some(y)`, so `decode_band` treats every band as stereo (`dualstereo = side_buf.is_some()`, line 1683) | `celt/bands.c:1798-1806` |
| 4 | Critical | IMDCT | `src/celt/imdct15.rs:171-177` | `Vec::from_raw_parts` over a borrowed slice: the `Vec` drop frees the caller's buffer (double free); wrong layout for odd lengths | no equivalent |
| 5 | High | CELT | `src/celt/decoder.rs:1503,1530-1532` | `compute_qn` ported with `usize`: `b - pulse_cap - 32` underflows where C gets a negative `qb` and selects `qn = 1` | `celt/bands.c:649-655` |
| 6 | High | CELT | `src/celt/decoder.rs:738-764` | `bits2pulses` missing `bits--`; `pulses2bits` missing `+1` | `celt/rate.h:64,86` |
| 7 | High | CELT | `src/celt/decoder.rs:694-721` | `exp_rotation` forgets `len = len/stride` before slicing; `_l` is computed and unused | `celt/vq.c:133-146` |
| 8 | High | CELT | `src/celt/decoder.rs:686-691` | `exp_rotation1` second loop excludes index `len-2*stride-1`; underflows if `len < 2*stride+1` | `celt/vq.c:91-99` |
| 9 | High | CELT | `src/celt/decoder.rs:1138` | `thresh` is 8x too small (`>>4` instead of `>>1`) and the stereo floor is 256 instead of `C*8` | `celt/rate.c:578` |
| 10 | High | CELT | `src/celt/decoder.rs:1301-1304` | Skip decision uses `thresh.max(alloc_floor)` instead of `max(thresh, alloc_floor+8)`; `band_bits` uses `bits*eBands[j]` instead of `percoeff*(eBands[codedBands]-eBands[j]) + rem` | `celt/rate.c:336-345` |
| 11 | High | CELT | `src/celt/decoder.rs:1195-1216` | When the largest allocation vector fits, `high = low = 11` and `STATIC_ALLOC[11]` panics; C guards `hi>=nbAllocVectors ? cap[j]` | `celt/rate.c:626-627` |
| 12 | High | CELT | `src/celt/decoder.rs:1043-1047` | `spread` is decoded into `_spread` and discarded; `self.spread` is never updated | `celt/celt_decoder.c:1505-1507` |
| 13 | High | CELT | `src/celt/decoder.rs:2237-2241` | Silence bit decoded whenever `available > 0`; reference decodes it only when `tell == 1` (desyncs hybrid after SILK) | `celt/celt_decoder.c:1417-1425` |
| 14 | High | CELT | `src/celt/decoder.rs:1092-1098,2066` | Anti-collapse bit is reserved but never read or applied | `celt/celt_decoder.c:1622-1630` |
| 15 | High | SILK | `src/silk/decoder.rs:2066-2075` | LBRR flag returns `Unsupported` instead of decoding/skipping LBRR frames | `silk/dec_API.c:245-295` |
| 16 | High | SILK | `src/silk/decoder.rs` (`decode`) | No PLC, CNG, output-buffer update or resampler; output stays at 8/12/16 kHz | `silk/decode_frame.c:104-160`, `silk/dec_API.c:437+` |
| 17 | High | API | `src/decoder.rs:88-132` (line 131) | `offset` advances by the whole packet duration for every frame, so frames 2.. are dropped and a 3-frame packet indexes past `pcm` | `src/opus_decoder.c:859-883` |
| 18 | High | API | `src/decoder.rs:108-129` | Hybrid packets never run the CELT layer; SILK output is copied without resampling | `src/opus_decoder.c:474-496,616-621` |
| 19 | Medium | API | `src/decoder.rs:37-53,134` | `sample_rate` is validated but never used (always 48 kHz staging) | `src/opus_decoder.c:178` |
| 20 | Medium | CELT | `src/celt/decoder.rs:1827,1858,1809` | N=2 stereo: condition is `itheta != 0 \|\| itheta != 16384` (always true), the second side sample is never written, `inv` is discarded | `celt/bands.c:1454-1504,1560-1570` |
| 21 | Medium | CELT | `src/celt/decoder.rs:929-942` | Coarse energy has no `available>=2` small-ICDF case and no `available>=1` single-bit case | `celt/quant_bands.c:465-482` |
| 22 | Medium | CELT | `src/celt/decoder.rs:2070` | `curr_balance` divides by a constant `min(3, codedband-1)`; reference uses `min(3, codedBands-i)` | `celt/bands.c:1731` |
| 23 | Medium | CELT | `src/celt/decoder.rs:2081-2115` | Low-band update misses the `i==start+1` case and `special_hybrid_folding`; fold end is not bounded by `i` | `celt/bands.c:1738-1741,1773` |
| 24 | Medium | CELT | `src/celt/decoder.rs:2266-2274` | Mono energy is folded into channel 1 with `max`; reference copies ch0 to ch1 after decoding and maintains `oldLogE`/`backgroundLogE` | `celt/celt_decoder.c:1668-1698` |
| 25 | Medium | SILK | `src/silk/decoder.rs:1423` | NLSF clamped to `1<<15` then cast to `i16` wraps to -32768; reference clamps to 32767 | `silk/NLSF_decode.c:88` |
| 26 | Medium | SILK | `src/silk/decoder.rs:96-101` | `log2lin` misses the `inLog<2048` branch and the saturation at 3967 | `silk/log2lin.c:42-57` |
| 27 | Medium | SILK | `src/silk/decoder.rs:1717,1752` | Conditional coding and LTP-scale use `first`, ignoring `FrameIndex = nFramesDecoded - n` for the side channel | `silk/dec_API.c:350-362`, `silk/decode_indices.c:107,139` |
| 28 | Medium | SILK | `src/silk/decoder.rs:2097-2099` | Mid-only frame flushes the side decoder state; reference preserves it and only resets on a mid-only→side transition | `silk/dec_API.c:319-341` |
| 29 | Medium | Range | `src/range.rs:143,295` | Division by zero if `ft > range`; `window >>= 32` panics for `decode_bits(32)`; `error` is set but never checked by callers | `celt/entdec.c:142,260` |
| 30 | Medium | CELT | `src/celt/decoder.rs:1091,2066` | `available_frac()` is unsigned; when it is 0, `-1-anticollapse_bit` underflows where C's signed `bits` goes negative (reachable after a silence flag + `to_end()`) | `celt/celt_decoder.c:1550` |
| 31 | Low | CELT | `src/celt/decoder.rs:1449-1463` | Fine-energy lacks the `tell + C*extra > storage*8` guard | `celt/quant_bands.c:506` |
| 32 | Low | CELT | `src/celt/decoder.rs:1008` | TF bit condition is one bit stricter than `tell+logp<=budget` | `celt/celt_decoder.c:552` |
| 33 | Low | CELT | `src/celt/decoder.rs:904` | Intra-energy flag availability off by one (`>3` vs `>=3`) | `celt/celt_decoder.c:1465` |
| 34 | Low | Safety | `src/celt/decoder.rs:775,1036` | `mem::uninitialized()` (deprecated, UB by contract) | n/a |
| 35 | Low | Perf | `src/celt/decoder.rs` (90 prints), `src/silk/decoder.rs` (63 prints) | `println!` throughout hot decode paths | n/a |
| 36 | Low | IMDCT | `src/celt/imdct15.rs:137-145` | `fft15` writes `out[i]` three times and never writes `out[i+5]`/`out[i+10]` | `celt/mdct_pfa.c:341` |
| 37 | Low | IMDCT | `src/celt/imdct15.rs:181-184` | `start - 2*stride*i` underflows for most `i`; module is dead code (`celt/mod.rs:3`) | n/a |

## 1. Framing / packet parsing

`src/packet.rs` was rewritten during the audit and has no objective deviation
from `opus_packet_parse_impl` (`src/opus.c:224-390`) that I could find:
all four frame codes, padding (255 = 254 semantics, `src/packet.rs:308-327` vs
`src/opus.c:296-312`), VBR length chains with bounds checks, CBR divisibility,
code-3 duration limit (`packet.rs:304` vs `opus.c:293`), the 1275-byte frame
limit (`packet.rs:390` vs `opus.c:363`), and the self-delimited variant of
Appendix B (`packet.rs:363-387` vs `opus.c:342-357`). Empty and truncated inputs
return `InvalidPacket`; an exhaustive 1- and 2-byte test exists
(`packet.rs:866-885`). Earlier revisions of this file had several panics and a
code-1 bug; they are fixed in this snapshot.

## 2. Range coder

`src/range.rs` is a faithful port of `celt/entdec.c`: init, normalization,
`decode`/`decode_bin`/`update`, `decode_bit_logp`, `decode_icdf`,
`decode_uint`, raw bits from the tail, `tell` and `tell_frac` all match
(`range.rs:79-321` vs `entdec.c:91-266`; `tell` uses an `EC_ILOG`-style
`ilog`, matching `ec_tell`). The Laplace decoder matches `celt/laplace.c:94-134`,
and `decode_triangular` / `decode_step` match `celt/bands.c:817-838,786-798`.
Residual issues:

- `decode_bits(32)` shifts `u32` by 32 at `range.rs:295` (panic in debug,
  target-dependent in release); the C reference has the same UB but never
  calls it with 32 (`entdec.c:260`).
- `decode()` divides by `self.ext` (`range.rs:143`); if `ft > range`, `ext == 0`
  and this panics. Valid Opus streams keep `ft <= range`, malformed ones may not.
- `decode_icdf` (`range.rs:225-245`) has no bounds check on `dist`; a table not
  ending in `total` panics instead of terminating.
- `error` (`range.rs:350`) is set by `decode_uint` but no caller checks it; the
  reference checks `ec_get_error` at the end of CELT decoding
  (`celt_decoder.c:1716-1717`).

## 3. CELT decode pipeline

`Celt::decode` (`src/celt/decoder.rs:2222-2323`) implements only the header and
band-coefficient half of `celt_decode_with_ec`. Missing stages, in reference
order:

1. Anti-collapse bit + `anti_collapse()` (`celt_decoder.c:1622-1630`).
2. `unquant_energy_finalise()` (`quant_bands.c:525-551`).
3. `celt_synthesis`: `denormalise_bands()` (`bands.c:188`) and
   `clt_mdct_backward()` (`celt_decoder.c:435-533`).
4. Postfilter application (`comb_filter`, `celt_decoder.c:1643-1666`);
   `parse_postfilter` only stores `gains_new`/`period_new` and they are never
   rotated or used (`celt/decoder.rs:876-901`).
5. Deemphasis and PCM output (`celt_decoder.c:1704`, `334-430`);
   `_out_buf` is unused (`celt/decoder.rs:2225`), and `coeff0/coeff1`
   (`celt/decoder.rs:2310-2311`) are local and discarded.
6. Energy state update `oldBandE`/`oldLogE`/`oldLogE2`/`backgroundLogE`
   (`celt_decoder.c:1668-1698`) and postfilter history (`1655-1666`).
7. Stereo resynthesis: `stereo_merge` (`bands.c:418`) is only called from a
   unit test (`celt/decoder.rs:2331`); intensity/dual-stereo post-processing is
   absent (`bands.c:1560-1572`).
8. PLC (`celt_decode_lost`, `celt_decoder.c:697`) and the final
   `ec_tell(dec) > 8*len` error check (`celt_decoder.c:1710`).

Band decoding bugs beyond the missing tail:

- The stereo/split branch always ends in `todo!("split")`
  (`src/celt/decoder.rs:1978`), and mono packets enter it because
  `decode_bands` passes `Some(y)` (`2195-2210`), making `dualstereo` true
  (`1683`).
- `bits2pulses`/`pulses2bits` are off by one against `rate.h:64,86`
  (`738-764`), which shifts the pulse count for every band.
- `exp_rotation` slices with the undivided length (`714-720`) and
  `exp_rotation1`'s second loop is off by one (`686-691`), against
  `vq.c:91-99,133-146`.
- `compute_qn` uses unsigned arithmetic (`1503,1530-1532`) against
  `bands.c:649-655`, panicking or wrapping for low-bit bands.
- `thresh` (`1138`), the skip test (`1304`) and the leftover-bit split
  (`1301-1302`) differ from `rate.c:578,336-345`.
- `spread` is discarded (`1043-1047`) against `celt_decoder.c:1505-1507`.
- The silence flag is decoded unconditionally when bits remain
  (`2237-2241`) against `celt_decoder.c:1417-1425`; in hybrid frames the SILK
  layer has already advanced the range decoder, so this consumes a bit the
  reference does not.
- Anti-collapse is reserved but never consumed (`1092-1098,2066`), so the
  bitstream position after the bands is wrong whenever it is signalled.
- `decode_band_1` matches the float reference (`bands.c:934-967`), but mono
  packets still pass a side buffer to it, so it decodes one sign bit too many.
- PVQ table indexing (`pvq_u_row`, `celt/decoder.rs:412-414`) has no bounds
  handling; a corrupt stream can index `PVQ_U_ROW` past its 15 entries.

## 4. SILK decode pipeline

`SilkFrame::parse` (`src/silk/decoder.rs:1664-1903`) covers the normal-frame
chain: frame type, gains, NLSF stage 1/2, stabilization, LSF→LPC, pitch lag,
LTP taps, excitation (pulse counts, shell codes, LSBs, signs), and LTP/LPC
synthesis. Missing or different versus `silk/dec_API.c` and
`silk/decode_frame.c`:

- LBRR frames are rejected (`2066-2075`) instead of being decoded/skipped
  (`dec_API.c:245-295`); the multi-frame LBRR flag ICDF is never read.
- No packet-loss concealment (`decode_frame.c:132-150`, `PLC.c`) and no CNG
  (`decode_frame.c:155`); `OpusDecoder::decode_loss` returns `Unsupported`
  (`decoder.rs:151-156`).
- No resampler and no API sample-rate handling (`dec_API.c:437+`,
  `silk/resampler*.c`); `left_outbuf`/`right_outbuf` stay at the internal rate.
- No `outBuf`/LTP-history update (`decode_frame.c:104-107`).
- Side-channel state is flushed on mid-only frames (`2097-2099`) instead of
  being preserved (`dec_API.c:319-341`).
- `condCoding` ignores the per-channel `FrameIndex` (`1717,1752` vs
  `dec_API.c:350-362`).
- `NLSF`→`i16` wrap (`1423`) and the reduced-precision `log2lin`
  (`96-101` vs `log2lin.c:42-57`).
- Stereo unmixing runs, but there is no delay compensation or stereo→mono
  path, and the SILK output is not consumed by the top-level decoder.

## 5. Safety, panics and platform dependence

- `src/celt/imdct15.rs:171-177`: `Vec::from_raw_parts` over a borrowed `out`
  slice; dropping `dst` deallocates memory owned by the caller. For odd
  `out.len()` the layout used for deallocation does not match the allocation.
  The module is currently unused (`celt/mod.rs:3`), so this is latent UB.
- `src/celt/imdct15.rs:137-145`: three writes to `out[i]`; a 15-point FFT must
  produce 15 distinct outputs.
- `src/celt/decoder.rs:775,1036`: `mem::uninitialized()`; use `MaybeUninit`
  or zeroed arrays.
- `src/celt/decoder.rs:862`: `mem::zeroed()` for `[f32; 176]` is sound but can
  be `[0.0; 22*8]`.
- Panics reachable from malformed data: `STATIC_ALLOC[11]` (`1195-1216`),
  `compute_qn` underflow (`1530`), `available_frac()-1-...` underflow
  (`1091,2066`, e.g. after a silence flag), `exp_rotation1` range underflow
  (`686`), PVQ row indexing (`412-414,560`), and `decode_icdf` table overrun
  (`range.rs:236-243`).
- `todo!("split")` (`1978`) and `unreachable!()` in `silk/decoder.rs:1960`
  are reachable panics for valid-looking input.
- Platform-dependent arithmetic: `usize`/`isize` are used for bit counts and
  Q-format values that the reference keeps in `int32` (`celt/decoder.rs:1503`,
  `silk/decoder.rs:1341`, `range.rs` mixes `u32` state with `usize` sizes).
  On 32-bit targets the `log2lin` and gain multiplications can overflow, and
  `u32 >> 32` (`range.rs:295`) is only well-defined by masking on some
  architectures.
- Debug output: 90 `println!` in `celt/decoder.rs` and 63 in
  `silk/decoder.rs`, many inside per-band/per-sample loops (e.g.
  `celt/decoder.rs:495-498,512-535,547,557,1689-1698`).

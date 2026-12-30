# Spec review (oc-1)

Review of the clean-room specification drafts written by cc-1 under
`docs/spec/`, checked against libopus 1.6.1-139 and this crate's
conformance-tested implementation.

## Foundation specs (packet-framing, range-coder, extensions)

Verdict: format and level of detail are good, no factual errors found in the
properties checked. Spot checks: TOC table, length coding, padding 255=254
rule, R1-R7, self-delimited ordering, range decoder init/decode/update/uint/
tell/tell_frac/Laplace/triangular, step distribution (matches `bands.c`
`compute_theta`), storage shrink and skip-to-end, extension container rules
and worked cases.

Suggestions sent to the author: add a spec-to-RFC section map, use a
consistent `[reference]` tag, state exact arithmetic types/rounding per
algorithm, add a worked range-coder trace, include CELT tables as data
appendices, add a glossary, and use a Status/Reference/Wire format/Conformance
header for experimental features.

## CELT specs (00..08 + tables.json)

Verdict: excellent; `tables.json` matches the extracted CELT tables exactly.
Issues found:

1. **04-allocation.md section 4 step 3 - WITHDRAWN, not an error.** I first
   read `per * w[j]` as wrong; the author correctly pointed out that the loop
   always has `j = coded - 1`, so `W(j, coded) = band_edges[coded] -
   band_edges[j] = w[j]`. Verified in libopus `celt/rate.c` (`j = codedBands-1;`
   then `band_width = eBands[codedBands]-eBands[j]`). The spec now states this
   explicitly.
2. **06-bands.md section 7**: state that phase inversion is disabled when the
   decoder was created with 1 channel (`disable_inv = channels == 1`, unless
   `DISABLE_UPDATE_DRAFT`); the bit is read and then discarded.
3. **08-plc.md sections 2, 3, 5.1**: libopus has two counters, `loss_duration`
   and `plc_duration`. They are identical without DRED, but the reference uses
   `plc_duration` for the noise decision (`>= 40`) and the fade test, and
   `loss_duration` for noise energy decay and background-noise increase. The
   spec should say they coincide in its stated scope or name both.
4. **02-decoder-frame.md section 6 step 3**: mention `prefilter_and_fold`
   (rebuild the tail with the current post-filter parameters just before
   synthesis when the flag is set, then clear it) - 08 section 6 already
   references this step.
5. **05-pvq.md section 5**: note that the decoder runs the `dir = -1` rotation
   order (stride2 pass first with `(s, c)`, then stride 1 with `(c, s)`), while
   the encoder uses the opposite order.

Uncovered cases suggested by the author: hybrid/shared range decoder and
redundant frames are covered by official vectors 05/06/10/12
(`tests/mka_conformance.rs`); disabled phase inversion is exercised by
1-channel decoders (CELT tests on vectors 01/07).

## Soft-clip and multistream specs

Verdict: both accurate. Verified against libopus 1.6.1:

* Soft clip: applied once per 16-bit packet over all frames, not on PLC/FEC
  (early returns), not for float/24-bit (memory zeroed); per-stream clipping
  in multistream; conversion/clamp/rounding rules; every step of the procedure
  matches `opus_pcm_soft_clip_impl`; the four worked examples check out by
  hand.
* Multistream: OpusHead field table and version 0..15 rule; family table;
  layout validation (`N >= 1`, `M <= N`, `K <= 255`, mapping `< K` or 255);
  packet validation order (`len < 2*N-1`, duration agreement, <= 120 ms),
  state-unchanged guarantee before decoding and partial advancement on later
  failure; mapping formulas for `v < 2M`, `2M <= v < K`, 255; projection math
  (`out[r] = sum_k D[r][k] * decoded[k]`, column-wise Q15, /32768). Both
  reference behaviours reported by the author were confirmed:
  - 16-bit projection **wraps** on overflow (`output[...] += (tmp + 16384) >> 15`
    into an `opus_int16`), it does not clamp.
  - Family 3 with `C < K`: the reference builds the multistream layout with
    identity mapping `mapping[i] = i` for `i < C`, so only decoded channels
    `0..C-1` are used and columns `C..K-1` are ignored; `C > K` is refused by
    `validate_layout` (because `mapping[K] = K >= K`).

Minor suggestions sent: quote the exact RFC 8486 section 5.2 sentence for the
unknown-family rule (RFC 8486 text is not in the local libopus/doc checkout;
RFC 7845 section 5.1.1 says reserved families 2..254 SHOULD act as 255);
spell out the concrete RFC rule for C != K in section 4; note that the
reference's built-in ambisonic matrices default to order 5 (build option can
raise it to 12) though RFC 8486 allows up to order 14.

## QEXT spec (docs/spec/celt/09-qext.md)

Verdict: accurate and complete.  Verified against libopus 1.6.1-139 built with
`ENABLE_QEXT` and against our `qext`-feature port:

* Payload discovery/conditions (first ID 124 for the frame, empty or > 12000
  bytes ignored, none for FEC/DTX/redundant frames) match
  `opus_decode_native()` and `celt_decode_with_ec_dred()`.
* "Always in a QEXT build" gains: `mid = cos_norm2(theta30 / 2^30)` and
  `side = cos_norm2(1 - t)` in both mono splits and stereo bands, with
  `theta30 = itheta * 65536` when there is no refinement; integer `C(x)` is
  still used for `delta`.  Matches `celt/bands.c` under `ENABLE_QEXT`.
* Frame order, the QEXT header (`qext_end`, stereo params, intra, coarse
  energy with its own `qext_oldBandE` state), the 14-band QEXT mode
  (`eBands` 100..240, `logN` 27, `effEBands` 2 at 48 kHz), the pulse-cost
  table (matched against the extracted `QEXT_CACHE_BITS`), depths and depth
  iCDFs, extra fine energy, refinement of normal bands (budget, distribution,
  angle refinement, bits per coefficient, pulse and cube refinements),
  extra-band loop, cube partition/vector, synthesis and final range XOR all
  match the reference.
* 96 kHz output/concealment sections were checked against the 96 kHz mode
  constants (`mode96000_1920_240`, overlap 240, pre-emphasis
  `0.92300415 / 0.22000122 / 0.66101074`) but are spec-only for us: our
  decoder only supports 8-48 kHz output.
* Known libopus defect: **confirmed** and **not present in our port**.
  In libopus `quant_all_bands()` (`celt/bands.c:1653`) sets
  `lowband_scratch = X_ + M*eBands[m->effEBands-1]`.  For the QEXT mode at
  48 kHz, `compute_qext_mode()` (`celt/modes.c:517-519`) yields `effEBands = 2`,
  so `lowband_scratch = X + M*eBands[1] = X + 110*M`, which is channel 0's
  extra band 1 (22-24 kHz).  During dual-stereo decoding of band 1, channel 0
  decodes into `X1`; then channel 1's `quant_band` copies its lowband into the
  same `lowband_scratch` (`X1`), overwriting channel 0's band-1 output.  The
  final range is unaffected.  Our port allocates a separate
  `lowband_scratch = vec![0f32; 176]` in `src/celt/bands.rs:1112`, so it does
  not alias the spectrum and does not have the defect.
* Author's corrections to 08-plc.md verified: libopus uses `ac[0] *= 1.0001f`
  (`celt/celt_decoder.c`), and periodic concealment can diverge substantially
  on rare frames.

## DRED specs (docs/spec/dred.md, nn-layers.md, neural-plc.md) and 08-plc correction

### 08-plc section 1 correction (concealment limited to the last packet's frame duration)

Verified: our port does limit each concealment step to the last packet's frame size.

* CELT: `Celt::conceal_samples_with_dred` in `src/celt/decoder.rs` sets
  `let last = self.last_duration.samples_48k();` and caps each step with
  `remaining.min(960).min(last)` (plus the 10/5 ms rounding).
* SILK: `Silk::conceal_with_dred` in `src/silk/decoder.rs` uses
  `let max_chunk = self.payload_ms * self.api_hz / 1000;` and
  `remaining.min(f20).min(max_chunk)`.
* So a 20 ms gap after 2.5 ms CELT frames is eight 2.5 ms steps.

### dred.md / nn-layers.md / neural-plc.md

All checked against libopus 1.6.1-139 (`dred_decoder.c`, `dred_coding.c`,
`nnet.c`, `nnet_arch.h`, `vec.h`, `vec_neon.h`, `parse_lpcnet_weights.c`,
`write_lpcnet_weights.c`, `freq.c`, `lpcnet_enc.c`, `lpcnet_plc.c`,
`fargan.c`, `pitchdnn.c`, `opus_decoder.c`).

Confirmed:
* Header order and the qmax symbol, state/latent decoding, clamp and
  `v*256/scale`, latency-count formula and stop condition match `dred_ec_decode`.
  All worked examples of section 8 were reproduced with our Rust decoder:
  sample packet -> L=4 offset=10 available=6480 silent=0; `fc 44 0c` payload ->
  L=3 offset=-241 available=34680 silent=28920; wrong version followed by good
  -> good used; good then malformed -> good used; malformed first -> error;
  prefix without payload -> no DRED; frame index 1 of 2 (20 ms frames) ->
  offset -233; frame index 3 of 4 -> offset -217.
  (`dred::parse` defaults to frame offset 0; callers must use
  `parse_with_limits(data, max, f)` with `f = ext.frame * frame_size / 120`,
  which is what the core does.)
* RDOVAE network shapes and its float/int8 split match `dred_rdovae_dec.c`.
* Wall-clock feature mapping `base = floor((D + offset*T/4)/T) - 2` and the
  `n = -2` start when the concealment is fresh match `opus_decoder.c:749-773`.
* nn-layers: int8 8x4 block layout, `floor(0.5 + 127*x)` rounding, activation
  coefficients, sigmoid = 0.5 + 0.5*tanh(x/2), GRU equations (g scales the
  recurrent term), `DNNw` record format, header checks (head/version not
  checked), sparse index validation, `subias`/`diag` notes all match.
* neural-plc: window, cosine, band edges and corrections, cepstrum, Burg,
  feature vector, pitch network shapes, concealment state model
  (blend/analysis_pos/predict_pos/loss_count), vocoder shapes and constants,
  and the CELT integration (sinc filter taps, history pre-emphasis, 640-sample
  resampling, cross-fade) match.
* Re-ran our reference tests with the model blob:
  `reference_analysis_frontend` features max deviation 3.5762787e-7 (1 value),
  `reference_fargan` max 0, `reference_plc` 1600/1600 samples identical.

Minor suggestions:
* nn-layers.md section 4 describes the reference `DNNw` file format; this crate
  uses its own runtime blob (`DREDAUD1`, documented in `src/dred/audio_model.rs`
  and `docs/DRED.md`). Worth a sentence that section 4 is the reference model
  loading format, not a bitstream requirement.
* neural-plc.md section 7.1 mentions decoder complexity >= 5 for neural PLC;
  note that libopus's default complexity is 0 and that this crate exposes a
  boolean `set_deep_plc()` instead of a complexity control.
* dred.md section 2: could state explicitly that a coded qmax ranges q0+1..=14
  and 15 is only the "not coded"/low symbol case (matches
  `nvals = 14 - q0`).

## Opus layer spec (docs/spec/opus-layer.md)

Verdict: accurate; no factual errors found against libopus 1.6.1-139
(`src/opus_decoder.c`).  The four "easy to miss" checks were run against our
port and three real port bugs were found and fixed:

| Check | Result |
| --- | --- |
| 1. Transition concealment gets gain twice | Implemented with the new output gain; verified by the mixed-stream reference test (transition call matches libopus within 1 LSB) |
| 2. Soft clip only for good 16-bit packets; loss/FEC skip and keep memory | **Was wrong**: FEC applied soft clip and float decodes never cleared the memory. Fixed: `decode` skips soft clip when `fec`, `decode_float`/`decode_self_delimited` clear `softclip_mem` on a good packet, losses/FEC leave it unchanged. Test `decoder::tests::softclip_memory_rules` |
| 3. FEC falls back to concealment if the LAST PACKET was CELT | **Was wrong**: FEC ignored H/last mode and looped all frames. Implemented `OpusDecoder::decode_fec_float`: H = `out.len()/channels`; fallback if H < packet F, packet is CELT-only, or last packet mode was CELT; conceal prefix if H > F; decode first frame only; gain applied. Tests `fec_falls_back_to_concealment`, `fec_longer_than_the_packet_conceals_the_prefix`, and libopus reference stream |
| 4. SILK -> CELT with redundancy: CELT is not reset at the next CELT frame | Already correct (`!self.prev.redundancy` guard) |

Other port bugs found while checking the spec and fixed:

* Missing `silk.flush()` when the previous frame was CELT-only (spec section 4
  step 2).  Effect on vector 10: max PCM error 66 -> 9 LSB, RMS 1.293 ->
  0.067, `opus_compare` 95.6% -> 98.2%.
* Transition concealment for hybrid-after-CELT ran after the main CELT decode
  (state already modified).  Moved before the main CELT decode, and the CELT
  PLC now uses the previous frame's band (0..end for CELT, 17..end for hybrid)
  and hybrid transitions run CELT concealment instead of the silence
  fade-out.  Mixed-stream reference test: worst error dropped from 10473 to 3
  LSB.
* SILK concealment rounded 5..10 ms requests to 5 ms.  SILK-only keeps the
  request (runs a whole 10 ms frame and writes the prefix); hybrid rounds to
  5 ms at the Opus layer like the reference.  Test
  `silk_conceal_shorter_than_10ms_uses_a_10ms_frame`.
* DTX (0/1-byte) frames inside a good packet now conceal in the previous mode
  (including both SILK and CELT layers for hybrid) and no longer mark CELT as
  started before decoding.
* Loss clears the final range, updates `prev`, and `reset()` clears
  `prev`/`last_range`/`last_frame_samples` while keeping gain and
  `ignore_extensions`.  Loss length must be a positive multiple of 2.5 ms;
  lengths above 120 ms are supported.

Reference data added: `tests/data/loss_fec_gain.{packets,actions}` and
`tests/data/loss_fec_gain_ref.pcm` (generated with `tools/opus_ref_loss.c`
from libopus, gain 512), checked by `tests/decoder_reference.rs` through the
public i16 API (worst error 3 LSB over the whole stream).

## SILK specs (docs/spec/silk/00-overview .. 04-plc, tables.json)

Verdict: accurate and complete.  Checked against libopus 1.6.1-139
(`silk/dec_API.c`, `decode_indices.c`, `decode_pulses.c`, `code_signs.c`,
`decode_parameters.c`, `NLSF_decode.c`, `NLSF2A.c`, `LPC_fit.c`,
`LPC_inv_pred_gain.c`, `gain_quant.c`, `stereo_decode_pred.c`,
`stereo_MS_to_LR.c`, `decode_core.c`, `PLC.c`, `CNG.c`,
`resampler*.c`).

### The six port checks

| # | Check | Port result |
| --- | --- | --- |
| 1 | Stereo weight ramp wraps W-V and the ramped weight to 16 bits | OK: `smulbb` truncates the difference to i16; `smlawb` truncates the running weight to i16 on each product (`src/silk/decoder.rs::stereo_ms_to_lr`). New test `spec_tests::stereo_mix_wraps_weights_to_16_bits` |
| 2 | PLC/CNG state resets when the channel itself next decodes/conceals at a new rate, not when the packet changes rate | OK: `ChannelState::plc` and `ChannelState::cng` compare `self.fs_khz` with their own `fs_khz`; `set_fs` does not reset them. New test `spec_tests::plc_and_cng_reset_when_the_channel_next_uses_a_new_rate` |
| 3 | Short-term prediction limited to 28 bits before shift by 4 (max 2147483632) | OK: `decode_core` uses `add_sat32(res, lshift_sat32(lpc_pred_q10, 4))`, `lshift_sat32` clamps to [-2^27, 2^27-1] before shifting. New test `spec_tests::lpc_prediction_is_limited_to_28_bits_before_the_shift` |
| 4 | Same limit in concealment and comfort noise | OK: `plc_conceal` and `cng` both use `lshift_sat32(lpc_pred_q10, 4)` |
| 5 | Fade-in after a loss: first gain can be slightly above 1; limit instead of wrap | **Was different**: the port wrapped like libopus (`as i16`). Changed to `sat16(smulwb(...))` in `plc_glue_frames`. New test `spec_tests::fade_in_limits_instead_of_wrapping` |
| 6 | Good-frame noise filter memory clears only the first d of 16 values (six newest stay for NB/MB) | OK: `cng` clears `synth_state[..self.lpc_order]`. New test `spec_tests::cng_clears_only_the_oldest_lpc_order_values_of_its_filter_memory` |

### Other findings

* `INV_SCALE_Q16` in `src/silk/decoder.rs` was 1907817 instead of 1907825
  (`65536 * (((88-2)*128)/6) / 63`).  The two values give the same result for
  every gain index 0..63, but the constant was corrected to match the spec.
* 08-plc section 1 correction: confirmed; our CELT (`last_duration`) and SILK
  (`payload_ms`) concealment already cap each step to the last packet's frame
  duration.
* Multi-frame stereo-to-mono transitions: the spec says the side resampler is
  used only for the first SILK frame of the transition.  Our port used it for
  all SILK frames of the Opus frame; fixed (`stereo_to_mono && i == 0`).  The
  output was already identical in the tested vectors, but the code now follows
  the spec exactly.
* Added `dred::find_extension`, `dred::parse_packet` and `parse_packet_with_limits`
  implementing DRED payload discovery per `docs/spec/dred.md` section 1
  (first ID 126 entry with `'D'` + version 12, frame offset added to the
  offset); the CLI `dred` command uses it.

### Ambiguities / prose suggestions sent to the author

* 01-bitstream.md section 3: "side was not coded in frame i - 1" could mean
  VAD 0; it means the mid-only flag was set (side was skipped).
* 01-bitstream.md section 6 step 5: `sign_pdf[t]` reuses `t` from section 5
  (the frame type symbol, 0..5); worth stating explicitly.
* 00-overview.md section 3.1 vs 04-plc.md section 1: add a cross-reference that
  PLC/CNG state resets are deferred until the channel next runs at the new
  rate.
* 03-synthesis.md section 2 step 3: clarify that Y includes the channel history
  before the frame and the samples of this frame already decoded.
* 03-synthesis.md section 3: say the running weight accumulates in 32 bits and
  each product uses wrap16(weight); the stored previous weights are i16.
* 03-synthesis.md section 4: note h has 8 samples of history before the frame
  start (`RESAMPLER_ORDER_FIR_12`).
* 04-plc.md section 5: clarify `(x[i]^2 + x[i+1]^2) >> s` is applied per pair
  before summing.
* dred.md / neural-plc.md:
  - nn-layers.md section 2: `tanh`/`sigmoid` table is correct; the note that
    ARM uses a coarse reciprocal is accurate (vec_neon.h uses `vrecpeq_f32`).
  - neural-plc.md section 2 step 3: the residual-energy prose says "sum of
    f[n]^2 for n = 16..78, plus 1e-9 * sum of a[k]^2"; the exact identity in
    the reference is `residual_energy + 1e-9 * (1 + sum a[k]^2)` (the missing
    `+1e-9` is negligible at this scale).  The early-stop formula matches.
  - nn-layers.md section 4 describes the reference `DNNw` model-blob format,
    while this crate uses its own `DREDAUD1` runtime blob
    (`src/dred/audio_model.rs`); the reference format is still the right
    target for a clean-room library-compatible implementation.
* Verified DRED specs section 8 worked examples with the Rust decoder
  (L, offset, available, silent end) and the sample-feature hashes; the DRED
  audio reference tests pass with the model blob (features max 3.6e-7,
  FARGAN exact, PLC 1600/1600 samples identical).

## Clean-room implementation run (findings)

A clean-room Rust implementation was written from `docs/spec/` only (no
libopus, no parent `src/`); it now lives in the git worktree
`/home/lu_zero/Sources/opus-cleanroom` on the orphan branch `cleanroom`
(tag `cleanroom-v0.1.0`).  It has 68 tests passing (69 with
`OPUS_NEURAL_WEIGHTS`), including the packet/range/extension corpora, all 12
test vectors (all 20,075 final ranges), exact SILK PCM hashes and the QEXT
stream (all 201 QEXT final ranges with `qext_short.ref`).  It exposed these
issues:

### 1. Family 2 has NO matrix (correction to my earlier report)

I initially reported that `multistream.md` was missing the built-in ambisonic
matrices for family 2.  **That was wrong**, as the spec author demonstrated:

* RFC 8486 section 3.1: family 2 uses the same mapping table format as family
  1 and its output channels are already the ambisonic components.  Section 3.2:
  only family 3 multiplies by a matrix, and that matrix MUST be in the header.
* In libopus, `mapping_matrix_get_ambisonic()` is only called by
  `opus_projection_encoder.c`, which accepts mapping family 3 only.  Family 2
  goes through the ordinary multistream encoder.  A matrix applied to family 2
  would scramble correct audio.
* The clean-room implementation treated family 2 as plain mapping, which is
  correct.  `multistream.md` section 3 now states "Family 2 has no matrix"
  explicitly and gives the non-diegetic-channel mapping example.

**Our port was wrong** and was fixed:

* `src/mapping.rs`: family 2 now uses the plain mapping path with only the
  RFC ambisonic channel-count validation (`C = (n+1)^2` or `(n+1)^2 + 2`,
  `n = 0..14`).  It no longer requires `K == C` or restricts the order to
  1..5 (mapping bytes may be 255 and order 0/above 5 are valid).  Family 3
  uses the trivial identity mapping instead of interpreting the first C matrix
  bytes as a channel mapping, and allows `C != K`.
* `src/multistream.rs`: only family 3 applies `ProjectionMatrix`; family 2 is a
  plain multistream decoder.  The projection path now feeds all `K` decoded
  channels (planar) to the matrix, supporting `C != K`.
* `src/opus_head.rs`: family 3's `2 * K * C` matrix bytes are parsed into a new
  `OpusHead::demixing_matrix` field and written back by `write`/`write_dops`,
  instead of being truncated into `channel_mapping`.  `MultistreamDecoder::new`
  uses that matrix when no explicit one is passed.
* Tests: `mapping::tests::family2_is_plain_mapping`,
  `family3_uses_trivial_mapping_and_allows_c_different_from_k`,
  `multistream::tests::family2_is_plain_multistream_mapping`,
  `family3_needs_a_matrix`, and `opus_head::tests::family3_matrix_roundtrip`.

**Family 3 test matrices:** `tests/data/projection_matrices.txt` now stores
the demixing matrices the libopus projection encoder puts in the OpusHead for
every order/channel count of `projection_reference.txt` (generated by
`tools/gen_projection_matrices.c`).  `projection::tests::header_matrices_match_projection_reference`
checks the matrix values and output samples against the reference.
(`cleanroom/README.md` item 7 was corrected to say family 3 only.)

### 1b. `dOps` is big-endian (port fix)

The clean-room implementer reported that `docs/spec/multistream.md` only
describes `OpusHead` (little-endian).  `dOps` (the ISO-BMFF form, also used
by Matroska tooling) is big-endian per the Opus-in-ISOBMFF specification.  Our
port's `OpusHead::parse_dops` / `write_dops` used little-endian; fixed and
tested (`opus_head::tests::dops_is_big_endian`).  Asked the spec author to add
a short `dOps` subsection.

### 2. QEXT final range

* **Port fix (this repository):** `OpusDecoder::last_range()` did not include
  the QEXT stream range XOR (`st->rng = dec->rng ^ ext_dec.rng`,
  `09-qext.md` section 2 step 9) when the `qext` feature decoded a payload.
  `Celt::rng()` was added and used for CELT/hybrid frames (captured before any
  SILK->CELT redundant decode overwrites it).  Verified on all 201 packets of
  `qext_short` against `tests/data/qext_short.ref` (new file, generated from
  QEXT-enabled libopus): final range exact on every packet.
* The base-vector conformance tests now call `set_ignore_extensions(true)`,
  because the official vectors' random padding can parse as extension ID 124
  (vector 01 packets 1826, 2082) and a QEXT-enabled build decodes it just like
  QEXT-enabled libopus.  The spec now documents the extension setting
  (recommended off for the official vectors, reference default on).

### 2b. Neural weight names and `recip` shift guard

The clean-room implementation was then run against the real pinned DNN weight
archive (`weights_blob.bin`, 8,785,408 bytes, 419 records; generated with
libopus's weight writer, never committed).  Two spec ambiguities surfaced:

* `dred.md` section 5 wrote `h = tanh(gru_init(x)) 128 -> 320`, which reads
  like a GRU.  It is a single sparse int8 dense layer named `dec_gru_init`
  (inputs 128, outputs 320, tanh); only `gru1..gru5` are recurrent.  The
  `nn-layers.md` section 6 layer table now lists every layer and array name.
* FARGAN's condition network uses the `cond_net_` prefix, but the whole
  signal network uses `sig_net_` (including `sig_net_cond_gain_dense`,
  `sig_net_gain_dense_out`, `sig_net_sig_dense_out`, ...).
* `cond_net_pembed` is a lookup table; its bias must not be added.
* `silk/00-overview.md` section 2: `recip` returns 0 for a final shift >= 32
  (the main port already did; the clean-room code was updated).

After fixing those in the clean-room tree, `NeuralPlc::with_weights` loads the
real archive and the DRED sample packet's feature vector 0 matches the
documented values within 4.8e-4 (`DRED feature 0 max diff: 0.00048160553`).

The spec author also answered twelve wording questions (dOps layout, strict
endpoints for the 5/10/20 ms loss rounding, loss-duration ordering, PLC
analysis window, coarse-search criterion, per-channel LPC/decay, rebuild-tail
flag, stereo-merge fallback, SILK conditional coding wording, sign table
index, `recip` shift guard, DRED qmax symbol).  All are in `docs/spec` and the
clean-room tree's copy was re-synced.

`dOps` (big-endian) is now documented in `multistream.md` section 1.1: family
3 is not defined for `dOps` and must be refused; Matroska's `CodecPrivate` is a
normal little-endian `OpusHead` (verified: `cli/src/mka.rs` uses
`OpusHead::parse`).  The main port's `parse_dops` was updated to refuse family
3 as well.

### 3. Other clean-room findings

* `OpusDecoder` gain, loss/FEC/transition handling: the clean-room stream
  `loss_fec_gain` test matches the libopus reference with SILK records
  bit-exact, normal CELT within 1 LSB, and CELT concealment/transition
  records within 57 LSB (float sensitivity documented by
  `celt/08-plc.md`).
* Ambiguities reported by the clean-room author were sent to the spec author:
  `dOps` is not described in `docs/spec` (only OpusHead); frame-size reduction
  endpoint inclusivity in `opus-layer.md` section 7; `loss duration >= 40`
  ordering in `celt/08-plc.md`; stereo merge fallback meaning in
  `celt/06-bands.md` section 6; `qmax` symbol wording in `dred.md` section 2;
  `LTP scale` selector 0 vs numeric 0; exact weight-file array names in
  `dred.md` section 5; deeper notes in the clean-room session report.

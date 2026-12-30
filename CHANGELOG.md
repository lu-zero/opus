# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-30

First release of the pure-Rust Opus decoder.

### Added

- Complete Opus decoder: SILK, CELT and hybrid modes, all frame sizes
  (2.5/5/10/20/40/60 ms) and all bandwidths (NB/MB/WB/SWB/FB), mono and
  stereo.
- Output at all five Opus sample rates: 8, 12, 16, 24 and 48 kHz.
- Packet framing per RFC 6716 section 3, including code 0/1/2/3 packets,
  CBR/VBR, padding, self-delimited framing and validation of rules R1-R7.
- RFC 6716 section 4 range decoder, ported from libopus `entdec.c`.
- Packet loss concealment for SILK and CELT, SILK LBRR/FEC decoding and DTX.
- Output gain (`OpusDecoder::set_gain` / `OPUS_SET_GAIN`, `opus_rs_decoder_set_gain`),
  applied to decoded, concealed and FEC output.
- Frame redundancy and mode-transition cross-fades, soft clipping of overloud
  output.
- `OpusHead` and `dOps` parsing/writing, multistream channel mapping
  (families 0, 1, 2 and 255) and family 3 projection decoding with the
  demixing matrix carried in the OpusHead.
- Opus extension container parser (padding-area TLV records) with frame
  separators, increments and repetition.
- QEXT (extension ID 124) decoding behind the `qext` feature.
- DRED (extension ID 126) support in `src/dred.rs`: entropy payload decoding,
  RDOVAE feature inference and LPCNet/FARGAN audio recovery, with neural
  weights loaded at runtime from a user-provided blob.
- C API (`include/opus_rs.h`, feature `capi`) buildable and installable with
  cargo-c; library named `opus_rs` so it can coexist with libopus.
- rust-av adapter behind the `rustav` feature.
- `opus-tool` analysis CLI (`cli/`): `info`, `packets`, `inspect`, `decode`,
  `compare`, `extensions` and `dred`.
- Architecture-specific kernels behind scalar fallbacks: aarch64 NEON and
  RISC-V Vector (RVV 1.0, runtime dispatch).
- Conformance tests against libopus 1.6.1-139: all twelve official test
  vectors pass `opus_compare`; packet metadata, range-coder state and SILK PCM
  are checked against reference output; additionally 8000 packet-framing cases,
  571 extension-container cases and golden range-coder vectors generated with
  libopus.

### Correctness notes

- Decoder behaviour follows the Opus layer specification
  (`docs/spec/opus-layer.md`): FEC mode takes H from the output slice
  length, falls back to concealment when the last packet was CELT or when H is
  shorter than a frame, conceals a prefix when H is longer, and skips soft
  clipping; soft-clipping memory is cleared by good float decodes and left
  untouched by losses and FEC; SILK is reset when the previous frame was
  CELT; transition concealment runs before the main CELT decode with the
  previous frame's band and gets the gain twice, like the reference.
- SILK concealment of requests shorter than 10 ms runs a whole 10 ms frame
  and returns the requested prefix.
- All twelve official test vectors pass `opus_compare`; vector 10 now scores
  98.2% (was 95.6%).

### Licensing

- Original code is MIT; the decoder is a port of libopus (3-clause BSD) and
  includes derived tables and model data, so the combined work is
  `MIT AND BSD-3-Clause` (see `NOTICE` and `COPYING.libopus`).

[0.1.0]: https://github.com/rust-av/opus/releases/tag/v0.1.0

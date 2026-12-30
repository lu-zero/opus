# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-30

First release of the clean-room pure-Rust Opus decoder, implemented from the
behavioural specifications in `docs/spec/`.

### Added

- Opus packet framing (regular and self-delimited) with all validity rules.
- Range decoder with every special distribution (Laplace, triangular, step,
  ICDF, uniform integers, raw bits), usage queries and storage shrinking.
- SILK decoder: NB/MB/WB, 10/20/40/60 ms frames, mono and stereo, all
  resamplers, LBRR/FEC, packet loss concealment, comfort noise, fade-in.
- CELT decoder: all frame sizes and bandwidths, mono/stereo, energy,
  allocation, PVQ, band splitting/folding, inverse MDCT, overlap-add,
  post-filter, de-emphasis, PLC.
- Opus layer: mode switching, hybrid packets, redundant frames, transitions,
  losses, FEC, output gain, soft clipping, final range.
- Output at 8000, 12000, 16000, 24000 and 48000 Hz; `f32` and `i16` output.
- `OpusHead` / `dOps`, multistream channel mapping (families 0, 1, 2 and 255)
  and family 3 projection with the demixing matrix carried in the header.
- Opus extension container parsing, QEXT decoding
  (`docs/spec/celt/09-qext.md`).
- DRED payload decoding, RDOVAE feature network, pitch network, FARGAN vocoder
  and neural PLC with runtime-loaded external weights.
- Conformance tests driven by `tests/data/`: packet framing, extension
  container, range coder, all twelve official Opus test vectors (final ranges
  of every packet and exact SILK PCM hashes), soft clipping, family 3
  projection, QEXT PCM and final ranges, and a mixed loss/FEC/gain stream.

### Known limitations

- 96 kHz output for QEXT is optional in the specification and is not offered.
- The neural PLC/FARGAN path requires the external reference weight file.
- Experimental extensions are ignored by default so the official test vectors
  match their stored final ranges; enable QEXT with
  `set_ignore_extensions(false)`.

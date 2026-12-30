# Changelog

## [0.1.1] - 2026-12-30

- Documentation cleanup: tightened README.md, CONTRIBUTING.md, AGENTS.md and
  NOTICE.
- Performance (same decoded output): cached FFT/MDCT/window/PVQ tables,
  in-place mixed-radix FFT, pre/post-rotation inverse MDCT, table-based PVQ
  unranking, fewer per-frame allocations, SILK resampler cleanup. Added
  `examples/bench_packets.rs` and `examples/simd_verify.rs`.
- Added aarch64 NEON kernels and RISC-V RVV 1.0 kernels (runtime AT_HWCAP
  detection, scalar fallback) for PVQ scaling/rotation and NEON radix-2/4 FFT
  combines, with bit-exactness tests.
- Added `docs/EXPLICITIZE.md`.

## [0.1.0] - 2026-12-30

First release of `av-opus`, a pure-Rust Opus decoder implemented from the
specifications in `docs/spec/`.

### Features

- Opus packet framing, regular and self-delimited, with all validity rules.
- Range decoder with every special form, `tell`/`tell_frac`, storage shrink.
- SILK: NB/MB/WB, 10/20/40/60 ms, mono/stereo, all resamplers, LBRR/FEC,
  PLC, comfort noise, fade-in.
- CELT: all frame sizes and bandwidths, mono/stereo, PLC, QEXT.
- Opus layer: mode switching, hybrid, redundancy, transitions, losses, FEC,
  output gain, soft clipping, final range.
- Output at 8000, 12000, 16000, 24000 and 48000 Hz, mono/stereo, `f32` and
  `i16`.
- `OpusHead`/`dOps`, multistream mapping families 0, 1, 2, 255, family 3
  projection.
- Extension container, QEXT, DRED payload, RDOVAE features, neural PLC and
  FARGAN vocoder with external weight loading.
- Conformance tests for the above.

### Known limitations

- 96 kHz QEXT output (optional in the spec) is not implemented.
- Neural PLC/FARGAN requires an external weight file; the neural stack is
  exposed through `neural_plc::NeuralPlc` and `dred::DredModel`, not wired
  into `OpusDecoder`.
- Extensions are ignored by default (`set_ignore_extensions(false)` enables
  QEXT).

### License

MIT for the code (`LICENSE`); IETF Trust and libopus notices for specification
data in `NOTICE` and `COPYING.libopus`.

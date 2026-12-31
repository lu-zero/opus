# Changelog

## [0.1.1] - 2026-12-31

- Documentation cleanup: tightened README.md, CONTRIBUTING.md, AGENTS.md and
  NOTICE.
- Performance (same decoded output): cached FFT/MDCT/window/PVQ tables,
  iterative in-place mixed-radix FFT for 60/120/240/480, post/pre-rotation
  inverse MDCT, table-based PVQ unranking, allocation-free CELT band decoding,
  SILK resampler and range-decoder fast paths. Added
  `examples/bench_packets.rs` and `examples/simd_verify.rs`.
- Added aarch64 NEON kernels (FFT radix 2-5 combines, MDCT pre/post rotation,
  PVQ scaling/rotation, 8-tap FIR dot) and RISC-V RVV 1.0 kernels (AT_HWCAP
  detection, scalar fallback), with bit-exactness tests.
- Added POWER9 SIMD kernels behind the nightly-only `power9` Cargo feature
  (stdarch VSX intrinsics, runtime `is_powerpc_feature_detected!("power9")`,
  scalar fallback on stable).
- Fixed RVV accumulator tail policy (`tu`) and validated the safe SIMD wrapper
  preconditions.
- Optimized shared scalar hot paths: PVQ table-based unranking for saturated
  V(n,k), cached band/angle tables, compile-time SILK ICDF tables, SILK
  synthesis/resampler buffer reuse, and two-output interleaving in the RVV
  SILK upsampler.
- Further CELT/SILK performance work: persistent spectrum/fold buffers in the
  CELT decoder, in-place stereo recombination (RVV kernel), u64::isqrt,
  extended magic-division tables, RVV scale_f32/i16_to_f32_scale kernels,
  four-output RVV SILK upsampler, and unchecked inner loops in synthesis.
- Fixed POWER9/NEON kernel edge cases found in audit: i16 FIR pair-sum
  overflow with -32768 coefficients, post-filter vector dispatch for periods
  below 6, VSX FFT zero-twiddle handling for non-finite/signed-zero inputs,
  and small-stride PVQ rotation fallbacks. Added VSX MDCT pre/post rotation.
- Guarded `inverse_mdct`/`inverse_mdct_into` for inputs longer than the
  largest CELT frame (falls back to the direct formula instead of overflowing
  the fixed FFT buffers).
- Added `docs/EXPLICITIZE.md`.
- Added the generated performance figure `docs/performance.svg`
  (`scripts/performance.py`) and documented the measured results in
  README.md.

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

# Pending

## Known limitations

- 96 kHz QEXT output (`docs/spec/celt/09-qext.md` section 8.2 says it is
  optional). Supported rates: 8, 12, 16, 24 and 48 kHz.
- Neural PLC/FARGAN weights are external (reference model archive). Without
  them the regular SILK/CELT concealment is used.

## Follow-ups

- Wire `neural_plc::NeuralPlc` and DRED audio recovery into `OpusDecoder`
  (`OpusDecoder::dred_info` only parses the DRED payload today).
- 96 kHz QEXT mode tables and concealment.
- C API (cargo-c).
- SIMD/performance work.

## License

Code: MIT (`LICENSE`). Tables and conformance data: Opus
specification/reference data; see `NOTICE` and `COPYING.libopus`.

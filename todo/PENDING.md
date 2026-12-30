# Pending items

Status of the clean-room Opus decoder (`av-opus` 0.1.0).

## Known limitations

These are documented in README.md and are optional or external by the
specification:

- [ ] **96 kHz output for QEXT** (`docs/spec/celt/09-qext.md` section 8.2 says
      it is optional).  The decoder supports 8000, 12000, 16000, 24000 and
      48000 Hz.
- [ ] **Neural PLC / FARGAN weights are not embedded.**  The neural stack
      (`neural_plc::NeuralPlc`, `dred::DredModel`, `nn::WeightFile`) loads
      the reference weight archive at runtime.  Without it, the regular
      SILK/CELT concealment is used.

## Possible follow-ups

- [ ] Wire `neural_plc::NeuralPlc` and DRED audio recovery into
      `OpusDecoder` (today `OpusDecoder::dred_info` parses the DRED payload,
      and `dred::decode_packet` + `neural_plc::NeuralPlc` drive the neural
      stack separately).
- [ ] 96 kHz QEXT mode tables and concealment.
- [ ] C API (cargo-c) around the Rust API.
- [ ] Performance work: the implementation favours clarity and has no SIMD
      kernels yet.

## Licensing

The implementation is MIT (see `LICENSE`).  The numeric constant tables and
the conformance data come from the Opus specification/reference data
(BSD-3-Clause); see `NOTICE` and `COPYING.libopus`.

# AGENTS.md

Rules for coding agents in `av-opus`, a clean-room pure-Rust Opus decoder.
Read `CONTRIBUTING.md` and `README.md` first.

## Clean-room rules (hard)

- Implement only from `docs/spec/` (RFC 6716, RFC 8251, RFC 7845, RFC 8486
  and the QEXT, DRED and neural PLC extensions).
- Never read, grep, copy or fetch libopus, the reference C implementation,
  WebRTC's Opus copy or any other Opus decoder source. If the spec is
  ambiguous, record it and choose the most faithful reading.
- Do not hand-edit generated tables: `src/silk/tables.rs`,
  `src/celt/tables.rs`, `src/dred_tables.rs` come from `docs/spec/*/tables.json`.

## Commands

```sh
cargo test
cargo fmt --all -- --check
cargo clippy --all-targets
```

Optional neural test (weights are model data, never commit them):

```sh
OPUS_NEURAL_WEIGHTS=/path/to/weights_blob.bin cargo test --test dred real_weights -- --nocapture
```

No external crates: `std` only.

## Map

| Path | Responsibility |
| --- | --- |
| `src/packet.rs` | TOC, codes 0-3, CBR/VBR, padding, self-delimited framing, rules R1-R7 |
| `src/range.rs` | Range decoder, ICDF tables, uniform ints, raw bits, Laplace/triangular/step/DRED, tell/tell_frac, shrink, skip |
| `src/extensions.rs` | Padding-area extension container |
| `src/silk/` | SILK decoder |
| `src/celt/` | CELT decoder and QEXT |
| `src/opus_layer.rs` | Modes, hybrid, redundancy, transitions, losses, FEC, gain, soft clip, final range |
| `src/multistream.rs` | OpusHead/dOps, multistream mapping, family 3 projection |
| `src/softclip.rs` | Soft clipping, 16-bit conversion |
| `src/dred.rs`, `src/dred_tables.rs`, `src/nn.rs`, `src/neural_plc.rs` | DRED, NN layers, FARGAN, neural PLC |
| `docs/spec/` | Specifications and JSON tables |
| `tests/data/` | Reference conformance data |

## Rules to keep

- **Never panic on input.** Invalid packets/headers/weight files return
  `Error`/`NnError`/`DredError`. No `unwrap()` on bitstream data.
- **Exactness.** Range decoding, packet parsing, SILK and CELT integer logic
  must match the spec's wrapping, saturation, shifts and rounding (64-bit
  intermediates for products before shifts).
- **Final range is exact on every official vector** (`tests/conformance.rs`).
  PCM hashes are exact for SILK-only vectors (02/03/04) and tolerance-based
  for float paths (CELT/hybrid, soft clip, QEXT, neural).
- **Do not weaken tests** or edit `tests/data/` to make a test pass.
- **Extensions default off:** `OpusDecoder` ignores experimental extensions by
  default so the official no-QEXT vectors match their stored ranges;
  `set_ignore_extensions(false)` enables QEXT.
- Public items need docs (`#![warn(missing_docs)]`); no debug prints in
  library code.

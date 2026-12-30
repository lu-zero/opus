# AGENTS.md

Instructions for coding agents working in this repository (`av-opus`, a
clean-room pure-Rust Opus decoder).  Read `CONTRIBUTING.md` and `README.md`
first; this file lists the rules an agent must not break.

## Clean-room rule (hard constraint)

* This decoder is implemented **only** from the behavioural specifications in
  `docs/spec/` (RFC 6716, RFC 8251, RFC 7845, RFC 8486 and the experimental
  QEXT, DRED and neural PLC extensions).
* Do **not** read, grep, copy or fetch `libopus`, the reference C
  implementation, WebRTC's Opus copy or any other Opus decoder source code to
  resolve a question.  If something is ambiguous, record the ambiguity in your
  report and pick the most faithful reading of the spec.
* Do not paste specification prose verbatim from the RFC into the repository.
  The files in `docs/spec/` are the project's own description of the format.
* The numeric tables in `src/silk/tables.rs`, `src/celt/tables.rs` and
  `src/dred_tables.rs` are generated from `docs/spec/{silk,celt}/tables.json`
  and `docs/spec/dred-tables.json`.  Do not edit them by hand and do not add
  values from another implementation.

## Build and test

```sh
cargo test
cargo fmt --all -- --check
cargo clippy --all-targets
```

* `cargo test` must pass before you finish.
* The optional real-weights test runs only when `OPUS_NEURAL_WEIGHTS` points
  to a reference `DNNw` weight file:
  `OPUS_NEURAL_WEIGHTS=/path/to/weights_blob.bin cargo test --test dred real_weights -- --nocapture`.
  The weights are model data and must never be committed.
* No external crate dependencies: `Cargo.lock` contains only `av-opus` and the
  decoder uses only `std`.  Do not add dependencies without explicit
  agreement.

## Project map

| Path | Responsibility |
| --- | --- |
| `src/packet.rs` | Opus packet framing: TOC, codes 0-3, CBR/VBR, padding, self-delimited framing, validity rules R1-R7 |
| `src/range.rs` | Range decoder: general interval decoder, ICDF tables, uniform integers, raw bits, Laplace / triangular / step / DRED forms, tell/tell_frac, shrink, skip |
| `src/extensions.rs` | Extension container in the padding area (ID/lacing/groups/repeats) |
| `src/silk/` | SILK decoder: header, gains, NLSF, pitch/LTP, excitation, synthesis, resampler, PLC/CNG/FEC |
| `src/celt/` | CELT decoder: energy, allocation, PVQ, bands, synthesis, post-filter, de-emphasis, PLC, QEXT |
| `src/opus_layer.rs` | Opus layer: mode switching, hybrid, redundant frames, transitions, losses, FEC, gain, soft clipping, final range |
| `src/multistream.rs` | OpusHead / dOps, multistream channel mapping (families 0, 1, 2, 255), family 3 projection |
| `src/softclip.rs` | Soft clipping and 16-bit conversion |
| `src/dred.rs`, `src/dred_tables.rs`, `src/nn.rs`, `src/neural_plc.rs` | DRED payload, RDOVAE feature network, neural weight loader, FARGAN vocoder and neural PLC |
| `docs/spec/` | Normative behavioural specifications and JSON tables |
| `tests/data/` | Conformance data generated from the reference decoder |

## Behaviour rules to keep in mind

* **Never panic on input.**  Invalid packets, extension areas, OpusHead data or
  truncated weight files must return `Error` / `NnError` / `DredError`, not
  panic.  Do not use `unwrap()` on data read from the bitstream.
* **Exact arithmetic is bit-exact.**  Range decoder, packet parsing, SILK and
  the integer parts of CELT must match the spec's wrapping, saturation,
  shifts and rounding exactly (32-bit wrapping unless the spec says otherwise,
  64-bit intermediates for products before shifts).
* **Final range must be exact on every official vector** (`tests/conformance.rs`).
  PCM hashes are compared exactly for SILK-only vectors (02/03/04) and with a
  tolerance for floating point paths (CELT/hybrid, soft clip, QEXT, neural).
* **Keep the conformance data intact.**  Never regenerate or edit `tests/data/`
  to make a test pass.
* **Extensions default.**  `OpusDecoder` ignores experimental extensions by
  default so the official no-QEXT vectors match their stored final ranges;
  `set_ignore_extensions(false)` enables QEXT decoding (`set_qext_enabled`
  also exists).

## Style

* `cargo fmt` with default settings, no custom `rustfmt.toml`.
* Public items must be documented (`#![warn(missing_docs)]`).
* Keep functions focused; prefer descriptive names matching the spec terms.
* Do not leave `println!`/`dbg!` debug output in library code.
* Do not weaken tests, drop assertions, or mark conformance tests as `#[ignore]`
  to hide a failure.

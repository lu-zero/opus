# Contributing to av-opus

Thanks for your interest in `av-opus`!  It is a pure-Rust Opus **decoder**
implemented independently from the Opus specifications, with no external
dependencies.

## Getting started

You need a recent stable Rust toolchain (edition 2021).

```sh
git clone https://github.com/rust-av/opus
cd opus
cargo build
cargo test
```

The crate has no dependencies beyond the Rust standard library.  Please keep
it that way unless there is a strong reason; a new dependency needs to be
justified in the pull request.

## Running the tests

`cargo test` runs the unit tests and the conformance suites:

| Test file | Covers |
| --- | --- |
| `tests/foundation.rs` | Packet framing corpus (8,000 cases), extension container corpus (571 cases), range decoder golden traces and special forms |
| `tests/silk.rs` | SILK-only official vectors 02/03/04, exact PCM hashes, all rates and channel modes, PLC/CNG/fade-in, losses and FEC |
| `tests/celt.rs` | CELT-only vectors, PVQ worked cases, range-coded special forms, PLC, QEXT stream |
| `tests/conformance.rs` | All 12 official test vectors (every packet's final range), SILK exact hashes, loss/FEC/gain stream, API error handling, output rates/formats, QEXT |
| `tests/multistream.rs` | OpusHead/dOps, multistream mappings, projection and family 3 matrix reference |
| `tests/softclip.rs` | Soft clipping golden data and 16-bit rounding |
| `tests/dred.rs` | DRED payload, RDOVAE features, neural network layers and vocoder |

The neural PLC/FARGAN path needs the reference DNN weights, which are not part
of the repository (model data, not code).  The optional test is skipped unless
`OPUS_NEURAL_WEIGHTS` points to a `DNNw` weight file:

```sh
# The pinned Opus model archive is published at media.xiph.org; see
# docs/spec/nn-layers.md.
OPUS_NEURAL_WEIGHTS=/path/to/weights_blob.bin cargo test --test dred real_weights -- --nocapture
```

## Code layout

| Path | Contents |
| --- | --- |
| `src/packet.rs` | RFC 6716 section 3 packet framing (regular and self-delimited) |
| `src/range.rs` | RFC 6716 section 4 range decoder |
| `src/extensions.rs` | Extension container in the padding area |
| `src/silk/` | SILK layer |
| `src/celt/` | CELT layer and QEXT |
| `src/opus_layer.rs` | Opus layer: modes, hybrid, redundancy, transitions, loss, FEC, gain |
| `src/multistream.rs` | OpusHead/dOps, multistream channel mapping, family 3 projection |
| `src/softclip.rs` | Soft clipping and 16-bit conversion |
| `src/dred.rs`, `src/dred_tables.rs`, `src/nn.rs`, `src/neural_plc.rs` | DRED and neural PLC/FARGAN |
| `docs/spec/` | Behavioural specifications and JSON tables |

## Guidelines

* **The specification is the authority.**  This is a clean-room implementation:
  behaviour comes from `docs/spec/` (derived from RFC 6716, RFC 8251,
  RFC 7845, RFC 8486 and the experimental Opus extensions).  Do not copy code
  or tables from the libopus reference implementation or any other Opus
  decoder; cite the relevant `docs/spec` section in comments when a detail is
  not obvious.
* **Exactness matters.**  The bitstream parsing, range decoder, SILK and the
  CELT integer logic must be exact, including wrapping, saturation, shift
  direction and rounding.  When in doubt follow the spec's exact formula.
* **Errors, not panics.**  Malformed input must return `Result<_, Error>`, never
  panic.  Prefer checked indexing/arithmetic in parsing code.
* **Tests with every change.**  Add unit tests for new helpers and conformance
  tests for decoder behaviour.  Never weaken or delete an existing assertion or
  conformance check to make a change pass.  Final range comparisons must stay
  exact; PCM hash comparisons are exact for SILK-only vectors and tolerance
  based for floating point paths (CELT/hybrid, soft clip, neural).
* **Style.**  Use `cargo fmt` (default rustfmt settings), keep
  `#![warn(missing_docs)]` clean, and run `cargo clippy --all-targets` without
  introducing errors.
* **Dependencies.**  `std` only.  Do not add a crate dependency in a pull
  request without prior agreement.

## Submitting changes

1. Fork the repository and create a topic branch.
2. Make small, focused commits; each commit should build and pass `cargo test`.
3. In the pull request, describe what changed, why, and include the test
   output (exact commands and results).
4. Update `CHANGELOG.md` for user-visible changes and, when using the neural
   path, any relevant notes.

## Releasing (maintainers)

1. Update `version` in `Cargo.toml` and add the entry to `CHANGELOG.md`.
2. Run `cargo fmt --all -- --check`, `cargo clippy --all-targets` and
   `cargo test` (plus the neural test with `OPUS_NEURAL_WEIGHTS` if available).
3. Tag the commit `vX.Y.Z` and publish with `cargo publish`.

## License and provenance

The code in this repository is licensed under the MIT license (see
[`LICENSE`](LICENSE)).  The numeric constant tables in `src/*/tables.rs` are
taken from the JSON tables in `docs/spec/`, and the conformance data under
`tests/data/` was generated from the Opus reference decoder; see
[`NOTICE`](NOTICE) and [`COPYING.libopus`](COPYING.libopus) for the
corresponding IETF Trust and libopus notices.  By contributing you agree that
your contribution is licensed under the MIT license.

# Contributing

`av-opus` is a pure-Rust Opus decoder implemented from the specifications in
`docs/spec/`. It has no dependencies beyond `std` (stable Rust, edition 2021).

## Build and test

```sh
cargo build
cargo test
cargo fmt --all -- --check
cargo clippy --all-targets
```

For performance measurements, an opt-in profile with LTO and one codegen unit
is available (default `release` is left untouched):

```sh
cargo build --profile release-opt --example bench_packets
```

The POWER9 SIMD path is nightly-only and enabled with the `power9` Cargo
feature:

```sh
cargo test --features power9
cargo build --profile release-opt --example bench_packets --features power9
```

Stable builds and non-PowerPC targets continue to use the scalar fallback
where no baseline SIMD is available.

Tests that need the external neural weights are skipped unless the environment
variable is set:

```sh
OPUS_NEURAL_WEIGHTS=/path/to/weights_blob.bin cargo test --test dred real_weights
```

## Tests

| File | Covers |
| --- | --- |
| `tests/foundation.rs` | Packet framing corpus, extension container corpus, range decoder golden traces and special forms |
| `tests/silk.rs` | Official SILK vectors 02/03/04 (exact PCM hashes), all rates and channel modes, PLC/CNG/fade-in, loss and FEC |
| `tests/celt.rs` | CELT-only vectors, PVQ worked cases, range-coded special forms, PLC, QEXT stream |
| `tests/conformance.rs` | All 12 official vectors (final range of every packet), SILK exact hashes, loss/FEC/gain stream, API errors, output rates/formats, QEXT |
| `tests/multistream.rs` | OpusHead/dOps, multistream mappings, family 3 projection reference |
| `tests/softclip.rs` | Soft clipping golden data and 16-bit rounding |
| `tests/dred.rs` | DRED payload, RDOVAE features, NN layers, vocoder, optional real weights |

### Conformance data formats

All files under `tests/data/` are generated from libopus 1.6.1-139.

- **Packet stream** (`packets/tvNN.bin`, `qext_short.packets`,
  `loss_fec_gain.packets`): records `[u32 LE length][Opus packet]`.
- **`testvectorNN.ref`**: one line per packet
  `pkt <i> size <n> frames <m> spf <samples> bw <bw> ch <ch> samples <k> range <hex> hash <hex>`,
  then `total <samples>`. `bw`: 1101 NB, 1102 MB, 1103 WB, 1104 SWB,
  1105 FB. `range` is the final range state (`OPUS_GET_FINAL_RANGE`). `hash`
  is FNV-1a 64-bit (basis `0xcbf29ce484222325`, prime `0x100000001b3`) over
  the interleaved `i16` output (`h ^= sample as u16; h *= prime`).
- **`packet_reference.txt`**: two lines per input, `p` (regular) and `s`
  (self-delimited):
  `p <hex> ok <toc> <payload offset> <frames> <size>...` or `p <hex> err`;
  `s <hex> ok <toc> <payload offset> <frames> <packet size> <padding> <size>...`.
  An empty packet prints an empty hex token (split on single spaces).
- **`extension_reference.txt`**:
  `ok <frames> <padding hex> | <frame>:<id>:<data hex>,... ; count <n>` or
  `bad <frames> <padding hex> <code> | <extensions before the error>`.
- **`range_seed1.txt`, `range_seed7.txt`**: operation lines followed by
  `data <4096-byte hex>`: `u <ft> <v>`, `b <bits> <v>`, `i <v>` (ICDF
  `{2,1,0}`, ftb 2), `l <fs> <decay> <v>` (Laplace).
- **`projection_reference.txt`** / **`projection_matrices.txt`**: per order and
  channel count, the matrix hash and 16 float samples per channel as 32-bit
  hex; `projection_matrices.txt` has the family 3 demixing matrices
  (column-major Q15 i16 little-endian hex).
- **`softclip_reference.txt`**: blocks of `c <channels> n <samples> mem <m0> <m1>`,
  then input floats, then expected output floats.
- **`qext_short.packets`, `qext_short_ref.pcm`, `qext_short.ref`**: QEXT
  stream (48 kHz mono, 2.5 ms), reference PCM as `[u32 samples][i16]` and
  per-packet reference lines with final ranges.
- **`loss_fec_gain.*`**: mixed SILK/CELT/hybrid stream decoded at 48 kHz stereo
  with gain 512. Action bytes: `0` decode, `1` loss, `2` FEC H=packet
  duration, `3` reset (no packet), `4` FEC H=last duration, `5` FEC H=2x
  duration (cap 120 ms), `6` FEC H=half duration rounded down to 2.5 ms.

## Guidelines

- **Clean-room.** Behaviour comes from `docs/spec/`. Do not read or copy
  libopus or any other Opus decoder source. Record spec ambiguities instead of
  resolving them from reference code.
- **Exactness.** Range decoding, packet parsing, SILK and CELT integer logic
  must match the spec exactly (wrapping, saturation, shifts, rounding).
- **Errors, not panics.** Malformed input returns `Result<_, Error>`.
- **Tests with every change.** Never weaken an assertion or conformance check
  to make a change pass. Final ranges must match exactly; PCM hashes are exact
  for SILK-only vectors and tolerance-based for float paths.
- **Style.** Default `cargo fmt`; `#![warn(missing_docs)]`; no new crates
  without agreement.
- **Tables.** `src/silk/tables.rs`, `src/celt/tables.rs` and
  `src/dred_tables.rs` come from `docs/spec/*/tables.json`; do not hand-edit.

## Submitting changes

1. Fork and create a topic branch.
2. Keep commits small; each should pass `cargo test`.
3. Include exact test commands and results in the pull request.
4. Update `CHANGELOG.md` for user-visible changes.

## Releasing (maintainers)

1. Bump `version` in `Cargo.toml` and add a `CHANGELOG.md` entry.
2. Run `cargo fmt --all -- --check`, `cargo clippy --all-targets` and
   `cargo test` (plus the optional weights test).
3. Tag `vX.Y.Z` and run `cargo publish`.

## License

MIT ([`LICENSE`](LICENSE)). Numeric tables and conformance data derive from
the Opus specification/reference data; see [`NOTICE`](NOTICE) and
[`COPYING.libopus`](COPYING.libopus). Contributions are licensed under MIT.

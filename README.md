# av-opus

Pure-Rust Opus decoder implemented from the specifications in
[`docs/spec/`](docs/spec/) (RFC 6716, RFC 8251, RFC 7845, RFC 8486, plus the
QEXT, DRED and neural PLC extensions). No external dependencies.

## Features

- Opus packet framing (regular and self-delimited).
- Range decoder with all special forms, `tell`/`tell_frac`, storage shrink.
- SILK: NB/MB/WB, 10/20/40/60 ms, mono/stereo, all resamplers, LBRR/FEC,
  PLC, comfort noise, fade-in.
- CELT: all frame sizes and bandwidths, mono/stereo, PLC, QEXT.
- Opus layer: mode switching, hybrid, redundant frames, transitions, losses,
  FEC, output gain, soft clipping, final range.
- Output: 8, 12, 16, 24, 48 kHz; mono/stereo; `f32` and `i16`.
- `OpusHead`/`dOps`; multistream mapping families 0, 1, 2, 255; family 3
  projection.
- Extension container; DRED payload, RDOVAE features, neural PLC and FARGAN
  vocoder (weights loaded externally).

## Limits

- 96 kHz QEXT output (optional in the spec) is not implemented.
- Neural PLC/FARGAN needs an external weight file. The neural stack is
  exposed via `neural_plc::NeuralPlc` and `dred::DredModel`; `OpusDecoder`
  only exposes `dred_info` for DRED metadata.
- Extensions are ignored by default so the official test vectors match their
  stored ranges. Use `set_ignore_extensions(false)` to decode QEXT.

## Usage

```rust
use av_opus::OpusDecoder;

let mut dec = OpusDecoder::new(48000, 2)?;
let mut pcm = vec![0f32; 5760 * 2];
let n = dec.decode_float(&packet, &mut pcm, false)?;
println!("{n} samples per channel, range {:08x}", dec.last_range());
```

Main types: `OpusDecoder`, `MultistreamDecoder`, `ProjectionDecoder`,
`OpusHead`, `packet::parse_packet`, `extensions::parse_extensions`,
`range::RangeDecoder`, `silk::SilkDecoder`, `celt::CeltDecoder`,
`dred::DredModel`, `nn::WeightFile`, `neural_plc::NeuralPlc`,
`softclip::soft_clip`.

## Layout

| Path | Contents |
| --- | --- |
| `docs/spec/` | Specifications and JSON tables |
| `src/packet.rs`, `src/range.rs`, `src/extensions.rs` | Bitstream foundation |
| `src/silk/`, `src/celt/` | SILK and CELT layers |
| `src/opus_layer.rs` | Opus layer |
| `src/multistream.rs` | OpusHead/dOps, multistream mapping, projection |
| `src/softclip.rs` | Soft clipping and 16-bit conversion |
| `src/dred.rs`, `src/dred_tables.rs`, `src/nn.rs`, `src/neural_plc.rs` | DRED and neural PLC |
| `tests/` | Unit and conformance tests |

## Testing

```sh
cargo test
```

For performance measurements, build the benchmark with the opt-in
`release-opt` profile:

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

The optional real-weight neural test runs when `OPUS_NEURAL_WEIGHTS` points
to a reference `DNNw` weight file:

```sh
OPUS_NEURAL_WEIGHTS=/path/to/weights_blob.bin cargo test --test dred real_weights
```

Test file coverage and the conformance data formats are described in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

Code: MIT ([`LICENSE`](LICENSE)). The numeric tables and conformance data
come from the Opus specification/reference data; see [`NOTICE`](NOTICE) and
[`COPYING.libopus`](COPYING.libopus).

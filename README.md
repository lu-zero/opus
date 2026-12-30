# av-opus

A pure-Rust Opus decoder implemented from the behavioural specifications in
[`docs/spec/`](docs/spec/), which describe RFC 6716, RFC 8251, RFC 7845,
RFC 8486 and the experimental Opus extensions (QEXT, DRED, neural PLC).

The crate is named `av-opus` (library `av_opus`) and has no
external dependencies: it only uses the Rust standard library.

## Features

1. Opus packet framing (regular and self-delimited, all validity rules).
2. Range decoder, including every special form (Laplace, triangular, step,
   ICDF, uniform integers, raw bits, tell / tell_frac, storage shrink).
3. SILK decoder: NB/MB/WB internal rates, 10/20/40/60 ms, mono and stereo,
   resampler to all API rates, LBRR/FEC, PLC, comfort noise, fade-in.
4. CELT decoder: all frame sizes and bandwidths, mono/stereo, energy,
   allocation, PVQ, band splitting/folding, inverse MDCT synthesis,
   post-filter, de-emphasis, PLC, QEXT payload decoding.
5. Opus layer: mode switching, hybrid packets, redundant frames, transitions,
   losses, FEC, output gain, final range.
6. Output rates 8000, 12000, 16000, 24000 and 48000 Hz; mono and stereo;
   floating point (`f32`) and 16-bit (`i16`) output; soft clipping.
7. `OpusHead` / `dOps`, multistream channel mapping (families 0, 1, 2 and
   255) and family 3 projection (the demixing matrix comes from the header).
8. Extension container parsing and the QEXT decode path
   (`docs/spec/celt/09-qext.md`).
9. DRED entropy payload, RDOVAE feature network, pitch network, FARGAN vocoder
   and neural PLC (`docs/spec/dred.md`, `nn-layers.md`, `neural-plc.md`).  The
   neural weights are not included; they are loaded at runtime from a weight
   file and the neural path is optional.

### Known limitations

* 96 kHz output for QEXT is optional in the specification and is not offered;
  the five standard rates above are supported.
* The neural PLC/FARGAN path needs an external weight file (the reference model
  data); without it, the neural code is not loaded and the regular SILK/CELT
  concealment is used.  The neural stack is exposed through
  `neural_plc::NeuralPlc` and `dred::DredModel`; `OpusDecoder` exposes
  `dred_info` for DRED metadata but does not automatically run neural
  concealment.  See `todo/PENDING.md`.
* `OpusDecoder` ignores experimental extensions (QEXT) by default so that the
  official Opus test vectors decode with their base audio and stored final
  range.  Use `set_ignore_extensions(false)` to decode QEXT payloads.

## Usage

```rust
use av_opus::OpusDecoder;

let mut dec = OpusDecoder::new(48000, 2)?;
dec.set_gain(0)?;
let mut pcm = vec![0f32; 5760 * 2];
let n = dec.decode_float(&packet, &mut pcm, false)?;
println!("decoded {n} samples per channel, final range {:08x}", dec.last_range());
```

Key API items:

* `OpusDecoder`: `new(sample_rate, channels)`, `decode_float`, `decode`,
  `decode_loss_float`, `decode_loss`, `set_gain`, `gain`,
  `set_phase_inversion_disabled`, `set_ignore_extensions`,
  `set_qext_enabled`, `last_range`, `last_duration`, `dred_info`, `has_fec`,
  `reset`, `sample_rate`, `channels`.
* `MultistreamDecoder` and `ProjectionDecoder` (module `multistream`):
  `from_head`, `new`, `new_projection`, `decode_float`, `decode`, `set_gain`,
  `reset`, `last_range`, `last_duration`.
* `OpusHead` (module `multistream`): `parse`, `parse_dops`,
  `decoded_channels`, `gain_factor` and public header fields.
* Packet framing: `packet::{parse_packet, PacketInfo, packet_get_nb_frames,
  samples_per_frame_48k, frame_duration_2_5ms, MAX_FRAME_BYTES}`.
* Extensions: `extensions::{parse_extensions, Extension, ExtensionParse}`.
* Range decoder: `range::RangeDecoder`.
* Layers: `silk::SilkDecoder`, `celt::CeltDecoder`, `dred::DredModel`,
  `nn::WeightFile`, `neural_plc::NeuralPlc`, `softclip::soft_clip`.

## Layout

| Path | Contents |
| --- | --- |
| `docs/spec/` | Behavioural specifications (packet framing, range coder, extensions, soft clip, multistream, CELT, QEXT, DRED, neural PLC, Opus layer, SILK) |
| `src/packet.rs`, `src/range.rs`, `src/extensions.rs` | Bitstream foundation |
| `src/silk/` | SILK layer |
| `src/celt/` | CELT layer and QEXT |
| `src/opus_layer.rs` | Mode switching, redundancy, transitions, loss, FEC, gain |
| `src/multistream.rs` | `OpusHead`/`dOps`, multistream mapping and projection |
| `src/dred.rs`, `src/dred_tables.rs`, `src/nn.rs`, `src/neural_plc.rs` | DRED and neural concealment |
| `src/softclip.rs` | Soft clipping and 16-bit conversion |
| `tests/` | Unit and conformance tests |
| `tests/data/` | Conformance data generated from the reference decoder |
| `todo/PENDING.md` | Known limitations and follow-up items |
| `CONTRIBUTING.md`, `AGENTS.md` | Contributor guide and coding-agent rules |

## Testing

```sh
cargo test
```

For 16-bit output tests, note that the reference applies soft clipping to good
packets only (see `docs/spec/soft-clip.md` and `docs/spec/opus-layer.md`) and
rounds ties to even.

### Conformance data

The files under `tests/data/` are generated from the reference decoder and
are the ground truth for the tests:

* **Packet stream files** (`tests/data/packets/tvNN.bin`,
  `tests/data/qext_short.packets`, `tests/data/loss_fec_gain.packets`):
  records of `u32` little-endian length followed by one Opus packet.
* **`tests/data/testvectorNN.ref`**: per packet
  `pkt <index> size .. frames .. spf .. bw .. ch .. samples .. range .. hash ..`
  plus `total <samples>`. `range` is the final range coder state after the
  packet; `hash` is FNV-1a 64-bit over the interleaved 16-bit output.
* **`tests/data/packet_reference.txt`**: 8,000 packet framing cases (`p` for
  regular and `s` for self-delimited).
* **`tests/data/extension_reference.txt`**: 571 extension container cases.
* **`tests/data/range_seed1.txt`, `range_seed7.txt`**: golden range decoder
  operation traces.
* **`tests/data/projection_reference.txt`** and
  **`tests/data/projection_matrices.txt`**: family 3 projection matrix hashes,
  outputs, and the demixing matrices that produce them.
* **`tests/data/softclip_reference.txt`**: soft clipping golden blocks.
* **`tests/data/qext_short.packets`, `qext_short_ref.pcm`,
  `qext_short.ref`**: QEXT stream, reference PCM and per-packet final ranges.
* **`tests/data/loss_fec_gain.*`**: a mixed SILK/CELT/hybrid stream with an
  action script (decode, loss, FEC variants, reset) and gain 512, plus the
  reference PCM.

## Provenance and license

The implementation code in this repository is released under the MIT license
(see [`LICENSE`](LICENSE)).
It was written independently from the specifications in `docs/spec/`, without
reading the Opus reference C implementation.

The specifications describe the Opus codec, whose reference implementation is
libopus.
The numeric tables used by the decoder (`src/silk/tables.rs`,
`src/celt/tables.rs`, `src/dred_tables.rs`) come from the specification's
JSON tables, which were transcribed from the Opus specification/reference data.
The conformance data under `tests/data/` was generated with libopus.
The libopus copyright notice and license, and the RFC 6716 IETF Trust
copyright notice, are reproduced in [`NOTICE`](NOTICE) and
[`COPYING.libopus`](COPYING.libopus).

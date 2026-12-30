# Opus extensions in libopus

Reference: libopus 1.6.1-139 (`../libopus`). This document records what the
reference implementation currently carries as "extensions" before we
implement any of it. Nothing here is required to decode the base Opus audio:
RFC 6716 decoders already accept and skip the padding area these extensions
live in.

## Two different things are called "extensions"

1. **The extension container** - a generic, per-frame TLV format stored in the
   Opus *padding* area of a code 3 packet (`src/extensions.c`). Since padding
   is opaque by RFC 6716, old decoders skip it safely.
2. **Codec/decoder enhancements** that are *not* carried as extension
   payloads: OSCE (including LACE/NOLACE and blind bandwidth extension), deep
   PLC and PFA. They are selected by build options and decoder complexity, not
   by bits in the packet.

QEXT and DRED are the two extensions in this tree that ride in the container.

## 1. The extension container

Implemented by `src/extensions.c` (847 lines) and exposed internally through
`opus_extension_data` / `OpusExtensionIterator` (`src/opus_private.h:74-96`).

* Extensions are appended after the compressed frames, inside the Opus
  padding of a code 3 packet. `opus_packet_parse_impl()` returns the padding
  pointer/length (`src/opus.c:224`).
* Each entry starts with one **ID byte**:
  `id = byte >> 1`, `L = byte & 1`.
* Entries are associated with a **frame index**, starting at frame 0. They are
  decoded in bitstream order, which - because of repetition - is not
  necessarily frame order.

### ID semantics

| ID | Meaning | `L = 0` | `L = 1` |
| --- | --- | --- | --- |
| 0 | padding | rest of the extension area is padding | one padding byte |
| 1 | frame separator | advance one frame | next byte is the frame increment (0 is a no-op) |
| 2 | repeat | repeat the extensions since the last separator, last long payload not length-prefixed | same, last long payload length-prefixed |
| 3..31 | short extension | no payload | one payload byte |
| 32..127 | long extension | last long extension: payload runs to the end of the extension area | payload length is a lacing value: sum of 255 bytes plus a final byte < 255 |

A repeated extension keeps the same ID for each following frame until the
next frame separator. Duplicate zero-length short extensions for one frame are
ignored. The exact edge cases (trailing short length, `L` forced to 0 for the
last repeated long extension, etc.) are in `src/extensions.c` and must be
ported together with the iterator, not reinvented.

### libopus helpers

| Function | Purpose |
| --- | --- |
| `opus_packet_extensions_parse` / `_parse_ext` | extract extensions into an array |
| `opus_packet_extensions_count` / `_count_ext` | count them (per frame) |
| `opus_packet_extensions_generate` / `_from_iterators` | build the padding area |
| `opus_packet_pad_impl` | add padding/extensions, used by the encoder and repacketizer |
| `opus_extension_iterator_*` | streaming iterator used by the decoder |

## 2. Extension payloads in this tree

| ID | Name | Carried in | Build switch | Controls | Decoder use |
| --- | --- | --- | --- | --- | --- |
| 124 | QEXT | padding area | `--enable-qext` (`configure.ac:158`) | `OPUS_SET_QEXT` / `OPUS_GET_QEXT` | CELT reads a separate range-coded stream (`celt/celt_decoder.c:1295`, `:1566-1613`), payload capped at 12000 bytes (`celt/modes.h:85`, ID in `celt/celt.h:61`) |
| 126 | DRED | padding area | `--enable-dred` (`meson_options.txt`) | `OPUS_SET_DRED_DURATION` / `OPUS_GET_DRED_DURATION` | `opus_dred_parse()` (`src/opus_decoder.c:1571`, ID in `dnn/dred_config.h:32`) |

Notes:

* **QEXT** is a quality *refinement* of the CELT layer. The header warns it
  "will hurt audio quality unless operating at a very high bitrate". The
  payload is its own range-coded stream, not extra Opus frames.
* **DRED** is deep redundancy: past-audio features used to recover lost
  packets beyond the in-band LBRR/FEC. Its ID is explicitly marked
  experimental (`dnn/dred_config.h:31`: "Change this once DRED gets an
  extension number assigned"). In this tree the payload starts with `'D'` and
  a version byte (`src/opus_decoder.c:1518`).
* No other ID has an assigned meaning in this tree (125 and 127 are unused).
* `OPUS_SET_IGNORE_EXTENSIONS` makes the decoder ignore the container;
  DRED is explicitly decoded separately and is not affected
  (`include/opus_defines.h:831-837`).
* Default setting: like libopus, the decoder decodes extensions by default
  (`set_ignore_extensions(false)`).  The official RFC test vectors contain
  random padding that can look like extension ID 124 (vector 01 packets 1826
  and 2082); a QEXT-enabled build should call `set_ignore_extensions(true)`
  when decoding those vectors to reproduce the stored references.  The spec
  recommends running the official vectors with extensions off.

## 3. Enhancements that are not extension payloads

| Feature | Where | Build switch | Signalled by |
| --- | --- | --- | --- |
| OSCE speech enhancement | `dnn/osce.c` | `--enable-osce` | decoder complexity, not the bitstream |
| Blind bandwidth extension | OSCE | same | `OPUS_SET_OSCE_BWE` / `OPUS_GET_OSCE_BWE` CTLs |
| LACE / NOLACE models | `dnn/` | same | model choice inside OSCE |
| Deep PLC | `dnn/` | `--enable-deep-plc` | decoder complexity / loss state |
| PFA FFT/MDCT | `dnn/`, CELT | `--enable-pfa` | build configuration only |

These matter for output quality and PLC but do not change how a packet is
parsed. They also need DNN weight data that is not present in this checkout.

## 4. What this decoder does today

* `Packet` validates and exposes the padding area: `padding()` and
  `padding_data()` (`src/packet.rs`). Extensions are therefore reachable but
  not interpreted.
* We ignore extension payloads, which is RFC-conformant: QEXT is an
  enhancement and DRED only matters for loss recovery, so base audio still
  decodes.
* No DNN models (OSCE, deep PLC, DRED) and no QEXT decoding.

## 5. Implementation plan

### Phase 1 - extension container parser (pure Rust, no DNN)

* New `src/extensions.rs` with:
  ```rust
  pub struct Extension<'a> {
      pub id: u8,
      pub frame: usize,
      pub data: &'a [u8],
  }
  pub struct Extensions<'a> { /* iterator state */ }
  impl Packet<'_> {
      pub fn extensions(&self) -> Result<Extensions<'_>>;
  }
  ```
* Port `skip_extension` / `skip_extension_payload` / the repeat logic exactly
  from `src/extensions.c`, using `Result` instead of sentinel negatives.
* Tests: malformed areas (truncated lacing, frame increment past the frame
  count, repeat past the end) return `Error::InvalidPacket`; no panics.
* Conformance: use libopus's `opus_packet_extensions_generate()` to build a
  corpus of padding areas from deterministic extension sets, then compare
  `opus_packet_extensions_parse()` output with ours (a new `tools/` generator
  and `tests/extensions_conformance.rs`, same pattern as the packet corpus).

### Phase 2 - analysis surface

* `opus-tool extensions <file.mka>`: list `frame id length data` per
  extension, with a per-ID summary.
* `opus-tool info` aggregates extension counts and IDs.
* `opus-tool packets` appends `extensions=N(ids)` to each packet line.
* `opus-tool inspect` prints extensions and flags malformed areas.
* `opus-tool dred` decodes ID 126 payloads into the RDOVAE state/latents
  (`src/dred.rs`).
* Keep `OPUS_SET_IGNORE_EXTENSIONS` semantics as a decoder option
  (`ignore_extensions`, default false).

### Phase 3 - payload support

* DRED: the payload is located and decoded in `src/dred.rs` (entropy stage,
  RDOVAE features and LPCNet/FARGAN recovery in `src/dred/audio.rs`). The
  neural weights are loaded at runtime from a user-provided blob, never
  embedded. `OpusDecoder::set_dred_model()` enables it and
  `decode_dred()` performs loss recovery. Five of six reference chunks are
  bit-exact; see `docs/DRED.md`.
* QEXT: decoding is implemented in `src/celt/` behind the `qext` Cargo
  feature (a port of the 432 `ENABLE_QEXT` sites in the reference). It is
  experimental and off by default. Verified against a QEXT-enabled libopus:
  final range exact, PCM within 1-2 LSB.

## Phase status

| Phase | Status |
| --- | --- |
| 0. Padding access | done (`Packet::padding_data`) |
| 1. Container parser + conformance | done (`src/extensions.rs`, `tests/extensions_conformance.rs`, 571 generated cases) |
| 2. CLI analysis surface | done (`extensions`, `info`, `packets`, `inspect`) |
| 3. QEXT/DRED payload decoding | done: QEXT (feature `qext`), DRED entropy, RDOVAE features and LPCNet/FARGAN recovery (runtime weights) |

## 6. rust-av implications

* Extensions are per-frame side data, but `av-codec` has no typed extension
  side data; at best they fit `TimeInfo::user_private` (opaque `Any`).
* DRED is redundant *past* audio delivered with a later packet: it does not fit
  a `send_packet`/`receive_frame` model without an explicit recovery API.
* `ignore_extensions`, QEXT and OSCE-BWE are decoder options, and the current
  `Decoder` trait has no options API (see `docs/RUSTAV-NOTES.md`).
* Recommended split: the Opus crate parses and exposes extensions and owns
  DRED/QEXT policy; rust-av only carries them as side data if a container or a
  user asks for them.

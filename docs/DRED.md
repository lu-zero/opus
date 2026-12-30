# DRED (Deep REDundancy)

Status: the entropy payload and the RDOVAE feature decoder are implemented
in `src/dred.rs` and match the C reference bit-exactly. Audio recovery
(LPCNet deep PLC + FARGAN) is not implemented; see the status section at the
end. This document records the bitstream format, the reference behaviour and
what a port would cost.

DRED sends a compressed description of *past* audio alongside a normal Opus
packet. If packets are lost, the receiver can use the DRED data in a later
packet to reconstruct up to about 1 s of missing audio, beyond what in-band
LBRR/FEC covers. It is an Opus *extension* payload (ID 126), not a change to the core
codec: decoders that do not know it skip it as padding.

## Signalling

* Encoder: `OPUS_SET_DRED_DURATION(x)` (`include/opus_defines.h:650`), where `x`
  is a maximum number of 10 ms redundant frames, `0..DRED_MAX_FRAMES` (104).
  `0` disables it (default). `OPUS_GET_DRED_DURATION` reads it back.
* Decoder: DRED is decoded separately from the audio packet. `OPUS_SET_IGNORE_EXTENSIONS`
  does **not** disable it (`include/opus_defines.h:832`); the DRED API searches
  the packet padding itself.
* Bitstream: extension ID **126** (`DRED_EXTENSION_ID`, `dnn/dred_config.h:32`),
  inside the padding area of a code 3 packet. The ID is explicitly temporary:
  the comment says "Change this once DRED gets an extension number assigned".
* Experimental prefix: while unassigned, the extension payload starts with
  `'D'` (`0x44`) and a version byte, currently **12**
  (`DRED_EXPERIMENTAL_VERSION`, `DRED_EXPERIMENTAL_BYTES = 2`). A decoder must
  check both before parsing. This prefix is expected to disappear upstream.

### Outer framing

The padding area is the generic extension container (`src/extensions.c`).
DRED is a *long* extension (ID >= 32), so its ID byte is
`(126 << 1) | L = 0xfc | L`:

* `L = 0` (`0xfc`): last extension, payload runs to the end of the extension area.
* `L = 1` (`0xfd`): payload length follows as a lacing value (255-bytes + final byte).

The DRED encoder normally emits `0xfc` (DRED is the only extension), directly
followed by `'D'`, the version and the range-coded payload.

Real example, packet 49 of the reference stream (76 bytes, hybrid SWB,
one frame, padding length 32):

```text
6b 41 20                          TOC (code 3), frame-count byte (CBR, padding, 1 frame),
                                  padding length (0x20 = 32)
3f 7b ... 72 42 96 e8              Opus frame (41 bytes)
fc                                extension ID byte: long, ID 126, L=0 (last)
44 0c                             'D' + experimental version 12
9a 31 ... 21 1d a8                 range-coded DRED payload (29 bytes)
```

The tool prints `padding fc440c...` for every packet, which is exactly
`0xfc || 'D' || 0x0c || payload`.

## Payload contents

After `'D'` and the version byte, the payload is a CELT/RFC 6716 range-coded
stream (`ec_dec`, `dnn/dred_decoder.c:dred_ec_decode`). It contains:

1. `q0 = ec_dec_uint(16)` - index of the initial-state quantizer.
2. `dQ = ec_dec_uint(8)` - quantizer step.
3. One bit (`ec_dec_uint(2)`): if set, an extra offset
   `32 * ec_dec_uint(256)` follows.
4. `dred_offset = 16 - ec_dec_uint(32) - extra_offset + frame_offset`, in 2.5 ms
   units (`frame_offset` accounts for the frame position in a multi-frame
   packet). It can be negative; `dred_end` reports trailing silence.
5. Optional `qmax` symbol when `q0 < 14 && dQ > 0`.
6. The RDOVAE **state**: `DRED_STATE_DIM = 50` floats, Laplace-decoded with
   per-dimension `p0`, decay and scale tables from `dred_rdovae_stats_data`.
7. Up to `DRED_MAX_LATENTS = 26` **latent vectors** of `DRED_LATENT_DIM = 25`
   floats plus one quantizer side value. Each vector describes 40 ms of
   features (25 per second, 1.04 s maximum). Decoding stops at the requested
   duration or when fewer than 8 bits remain. Values are clamped to
   `[-1024, 1024]` before entering the network (hardening).

The state and latents are fed to a small **RDOVAE** decoder
(`dnn/dred_rdovae_dec.c`), a convolutional/GRU auto-decoder that produces
LPCNet features: 20 floats per 10 ms, four feature frames per latent vector.
Those features are what `OpusDRED` exposes; audio is synthesized from them by
LPCNet-based PLC and FARGAN (the "deep PLC" path).

`OpusDRED` (`dnn/dred_decoder.h:37`) holds:

| Field | Meaning |
| --- | --- |
| `fec_features[2*52*20]` | decoded 10 ms LPCNet feature frames |
| `state[50]` | RDOVAE initial state |
| `latents[26*26]` | 26 latent vectors (25 floats + quantizer) |
| `nb_latents` | number of decoded vectors (max 26) |
| `process_stage` | -1 no payload, 1 entropy-decoded, 2 RDOVAE done |
| `dred_offset` | position of the redundancy, 2.5 ms units |

## Models

The weights are not in the libopus checkout; `dnn/download_model.sh` fetches
`opus_data-<sha256>.tar.gz` from `https://media.xiph.org/opus/models/`. The
pinned archive used here:

```text
sha256  a5177ec6fb7d15058e99e57029746100121f68e4890b1467d4094aa336b6013e
file    opus_data-a5177ec6...6013e.tar.gz   129 MiB
```

It contains weights for all DNN features (OSCE, deep PLC, DRED, ...), not only
DRED. After extraction (in the /tmp copy) the DRED-relevant files are:

| File | Source size | Compiled weight bytes |
| --- | --- | --- |
| `dnn/dred_rdovae_dec_data.{c,h}` | 6,500,386 B | 321,124 B |
| `dnn/dred_rdovae_enc_data.{c,h}` | 5,173,559 B | 238,532 B |
| `dnn/dred_rdovae_stats_data.{c,h}` | 24,285 B | 4,800 B |
| `dnn/dred_rdovae_constants.h` | 560 B | - |
| `dnn/models/rdovae_aug3b26d_d4096.pth` | 3.7 MiB | training checkpoint, not built |

The encoder model is only needed to produce DRED; a decoder port needs the
decoder weights plus the stats tables (~314 KiB + ~4.7 KiB compiled). The
source `.c` files are huge only because every float is printed as text;
`nnet` stores int8 weights with float scales.

Compute: the RDOVAE decoder is about 20 small layers (dense 96, five GRU-64,
five GLU-64, five conv1d-32, output 80). Measured on this machine with the
reference build, `opus_dred_parse` + `opus_dred_process` for a 4-vector packet
(160 ms of redundancy) takes about **48 us**; the cost is roughly linear in
the number of vectors, so the 1.04 s maximum is a few hundred microseconds.
The expensive part of full DRED recovery is the LPCNet PLC + FARGAN synthesis,
not RDOVAE.

## Decoder API flow

```c
OpusDREDDecoder *dred_dec = opus_dred_decoder_create(&err); /* loads model */
OpusDRED *dred = opus_dred_alloc(&err);

/* For each received packet (whole Opus packet, not just the extension): */
int dred_end = 0;
int samples = opus_dred_parse(dred_dec, dred, packet, len,
                              max_dred_samples, sampling_rate,
                              &dred_end, defer_processing);
/* defer_processing=1 -> only stage 1; finish with: */
opus_dred_process(dred_dec, dred, dred);

/* When a packet is lost, synthesize a window before the current packet: */
opus_decoder_dred_decode(dec, dred, dred_offset, pcm16, frame_size);
/* or opus_decoder_dred_decode_float / _dred_decode24 */
```

* `opus_dred_parse` locates ID 126 in the padding, checks `'D'` + version,
  entropy-decodes the payload and (unless deferred) runs RDOVAE.
  It returns the number of samples of redundancy available, or 0 if the
  packet has no DRED, or a negative error.
* `max_dred_samples`/`sampling_rate` cap how much redundancy is decoded; the
  same payload yields fewer latents when a shorter duration is requested.
* `dred_offset` for `opus_decoder_dred_decode` is "position of the redundancy
  to decode (in samples before the beginning of the real audio data in the
  packet)" (`include/opus.h:666`); `dred_end` is the number of non-encoded
  (silence) samples between the DRED timestamp and the last DRED sample.
* A DRED decoder must be primed by decoding preceding packets for the PLC
  synthesis to produce meaningful audio; on a fresh decoder the output is
  silence. The reference tool primes a fresh decoder before each chunk so the
  hashes are independent.

## Reference tool

`tools/gen_dred_reference.c` encodes 1 s of deterministic PCM with DRED,
finds the extension in every packet, parses the last packet and prints the
payload, metadata, feature/state/latent hashes and per-chunk audio hashes.

Build (the /tmp copy is a libopus tree with the weights extracted; see below):

```sh
# in /tmp/dred/libopus
meson setup build-dred-static -Ddred=enabled -Dtests=disabled -Ddocs=disabled \
    -Dextra-programs=disabled -Ddefault_library=static
ninja -C build-dred-static

cc -O2 -I include -I src -I celt -I dnn \
    -o /tmp/dred/gen_dred \
    /home/lu_zero/Sources/opus/tools/gen_dred_reference.c \
    build-dred-static/src/libopus.a -lm -lpthread
```

(The weights were fetched with
`dnn/download_model.sh a5177ec6...6013e` from the libopus root and extracted
into `dnn/`.)

Output for the last DRED packet (full output is 12 KiB for 50 packets; the
run is deterministic):

```text
# last DRED packet: index 49, 76 bytes
# packet hex 6b41203f7b331ec63d61823ddbc2f9bb5cb09d878e8ac0741bd8e7984c7bbd45037ab0e9ec8b7746724296e8fc440c9a315f885cf714d61652de9295317187903723530f9428f7a29f211da8
dred_parse ret 6480 (available samples), dred_end 0
dred_offset 10 (2.5 ms units) nb_latents 4 process_stage 2
hash features f186d986093a7a8f
hash state    17b064781d73e322
hash latents  d9ab94c30f342e69
dred audio chunks (primed decoder, oldest first):
  offset 4800 ret  960 nonzero  960 hash ffb7e6d840d32b4b
  offset 3840 ret  960 nonzero  960 hash 0f630b00417b1db1
  offset 2880 ret  960 nonzero  960 hash 4804b52c87bb6465
  offset 1920 ret  960 nonzero  960 hash e4ea8ae254e3c68e
  offset  960 ret  960 nonzero  960 hash 53e3f69241bce6c8
  offset    0 ret  960 nonzero  960 hash fcd2abee666e5134
hash audio all 1492b9d57bdd5558 (nonzero samples 5760)
```

The hashes are FNV-1a over the raw bytes of the floats (features: the first
`2*nb_latents*20` values; state: all 50; latents: `nb_latents*26`) and over
int16 PCM. They are bit-exact references for the C build; a Rust DNN port
should be compared with a small tolerance, not by bit-exact hash, unless it
also matches float operation order.

## Porting to Rust

What already exists here: the extension-container parser (`src/extensions.rs`)
can locate ID 126, and the range decoder (`src/range.rs`) is a tested port of
`entdec`.

Work needed:

1. **Payload decode (small).** Port `dred_ec_decode`: `ec_dec_uint` (already
   available as `decode_uint`), `ec_laplace_decode_p0` (new, ~30 lines plus the
   CELT laplace math), the header fields, and the latent loop with its
   bounds/clamps. Expose `dred_offset`, `nb_latents` and the quantized
   state/latents. This alone lets a caller inspect DRED without any DNN.
2. **RDOVAE decoder (medium).** A tiny inference runtime: quantized dense,
   GRU, GLU, conv1d and tanh/sigmoid, matching `dnn/nnet*.c` layout and
   `init_rdovaedec` loading. The weights are ~314 KiB (decoder) + ~5 KiB
   (stats); they would have to be embedded as a binary blob or generated Rust
   arrays, behind a feature flag, with the model-data licensing/distribution
   question settled.
3. **Synthesis (large).** `opus_decoder_dred_decode` needs LPCNet PLC and
   FARGAN (deep PLC), i.e. another several hundred KiB of weights and a much
   bigger network, and this crate currently has no DNN or deep-PLC path at all.
   Without it, DRED can only produce features, not recovered audio.

Main risks:

* The bitstream is experimental (ID 126, version 12) and may change upstream.
* Float reproducibility: int8 dot products with float accumulation differ with
  architecture/SIMD/compiler; plan tolerance-based tests.
* Weight size and licensing: the weights come from a separate download, not
  the source tree.
* Malicious payloads: the C code has explicit clamps and bounds; the Rust port
  must keep them (`nb_latents` range, feature indices, latent count).
* The useful output depends on decoder history; a DRED API needs a clear
  loss-recovery contract, not just a packet decoder.

Recommendation: a staged port is feasible: (1) payload/metadata decode is
cheap and low risk, (2) RDOVAE features are a self-contained ~1k-line project
plus weights, (3) DRED audio recovery should wait for a deep-PLC/LPCNet plan.
For the immediate goal of robustness to loss, the existing SILK LBRR/FEC and a
simple redundant-frame scheme are far cheaper; DRED is worth it only if
long-window (up to 1 s) high-quality recovery is a product requirement.

## Implementation status

| Stage | Status |
| --- | --- |
| Extension location (ID 126) | done (`src/extensions.rs`) |
| Entropy payload -> state/latents | done (`src/dred.rs`, hashes match the C reference) |
| RDVAE decoder -> LPCNet features | done (`src/dred.rs::synthesize_features`, 320/320 feature values bit-identical) |
| Audio recovery from features | done (`src/dred/audio.rs`, wired into `OpusDecoder`; external weights) |

The audio stage feeds the features into LPCNet deep PLC and synthesizes with
FARGAN. The reference model data for that stack is tens of megabytes
(`fargan_data.c` 22 MB, `plc_data.c` 11 MB, plus LACE/NOLACE/BWE models), so
the weights are **loaded at runtime** from a user-provided blob instead of
being embedded in the crate. The inference lives in `src/dred/audio.rs`;
`DredAudioModel::load()` documents the blob format and
`examples/gen_dred_audio_weights.rs` generates it from the reference model
data.

Public surface in `OpusDecoder`:

* `set_dred_model(Arc<DredAudioModel>)` enables deep PLC; without a model the
  decoder behaves exactly as before;
* `decode_dred(&mut self, payload, offset, out, samples)` recovers a gap from
  redundancy carried by a later packet, mirroring
  `opus_decoder_dred_decode()`;
* the LPCNet PLC state is updated on good frames and used by both the SILK
  and CELT loss paths.

Reference result on the DRED packet from `tools/gen_dred_reference.c`
(per 20 ms chunk, oldest first): five of six chunks are **bit-exact**; the
oldest chunk (offset 0) ends in a *predicted* LPCNet frame and deviates by at
most 384 LSB (RMS 94), because the prediction carries the documented
last-ULP difference of the port. The aggregate hash is therefore
`6fc5f70e653c5d64` instead of `1492b9d57bdd5558`. Every FEC-driven frame
matches the reference exactly.

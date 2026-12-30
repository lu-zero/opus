# Assessment: clean slate or repair?

Date: 2026-12-20. Reference: libopus 1.6.1-139 (`../libopus`), RFC 6716 +
RFC 8251. The detailed line-by-line audit is in [AUDIT.md](AUDIT.md).

The pre-existing WIP state is preserved as the git tag
`archive/wip-2026-12-20`.

## Evidence

* `cargo test` did not compile: the dev-dependencies pulled `av-format` 0.7
  for the Matroska demuxer while the test used the 0.3 API.
* Running the old decoder on `assets/testvector01.mka` panics in
  `celt/decoder.rs` at `todo!("split")`.
* The CELT path never reaches synthesis: no denormalization, inverse MDCT,
  overlap-add, post-filter or de-emphasis, and the output buffer is never
  written. It cannot produce a single PCM sample.
* SILK parses and reconstructs some frames (three unit tests with hard-coded
  expected output pass), but has no resampler to 48 kHz, no PLC/CNG, and
  rejects LBRR frames.
* The range coder was built on `av-bitstream` and `usize`, printed in hot
  paths, and the packet parser had several RFC violations (code 1 frame
  splitting, VBR last frame, missing self-delimited support, no duration
  limit).
- Real undefined behaviour: `Vec::from_raw_parts` over a borrowed buffer in
  `imdct15.rs` (double free), `mem::uninitialized`, and 150+ debug prints in
  the decoder.

## What is worth keeping

* The SILK tables and the ported parsing/reconstruction routines, which
  already match libopus structure closely.
* CELT tables, PVQ helpers, bit allocation skeleton and the bitexact helpers.
* The twelve Matroska test vectors in `assets/`.

## What cannot be repaired in place

* The container/API coupling (`av-codec` types inside the codec core).
* The framing and range coder (now replaced, see below).
* The CELT synthesis chain, which is simply absent rather than buggy.

## Decision

**Hybrid, not a blind rewrite.** Replace the foundation outright and repair
the DSP against the reference, with conformance tests as the gate:

1. **New foundation (done in this session)**
   * `src/packet.rs`: complete RFC 6716 section 3 parser, regular and
     self-delimiting, allocation free, no panics on arbitrary input.
   * `src/range.rs`: faithful 32-bit port of `entdec.c`.
   * `src/error.rs`, `src/opus_head.rs`: container-independent types.
   * `src/decoder.rs`: public API with no rust-av dependency.
2. **Keep SILK/CELT as DSP modules under repair**, not as the architecture.
   Each must decode a frame into 48 kHz PCM (contract in
   [DECODER-CONTRACT.md](DECODER-CONTRACT.md)).
3. **Conformance-first.** Every stage is checked against libopus:
   * packet parser: 8000 generated cases (regular + self-delimited) pass;
   * range decoder: golden vectors from the C encoder pass;
   * test vectors: packet metadata (mode, bandwidth, duration, frame count,
     channels) matches the reference on all twelve vectors;
   * PCM: compared against libopus with [MAX error/RMS](../examples/compare_pcm.rs)
     while the DSP is completed.

A from-scratch rewrite of SILK+CELT would discard thousands of lines of
already-correct table-driven code and take much longer to reach first sound.
Repairing the old architecture, on the other hand, was already tried and
left a decoder that cannot output audio.

## Why this is also the right base for optimization

The new core is `u32`-based with no I/O abstraction layer, so the hot loops
are plain slices and indices. CELT/SILK can be optimized independently
(SIMD, FFT selection) behind unchanged module boundaries, and every
optimization can be checked against the same conformance corpus.

## Roadmap

1. SILK: resampler, stereo output, LBRR, PLC/CNG; PCM match on SILK-heavy
   vectors. **Done** - bit-exact on vectors 02/03/04, PLC/FEC verified.
2. CELT: complete band decoding and synthesis chain; PCM match on
   CELT-heavy vectors. **Done** - 1-2 LSB on vectors 01/07/11, range exact.
3. Hybrid: sum the layers, handle redundancy/side information, FEC and PLC.
   **Done** - range exact on all vectors, all twelve pass `opus_compare`.
4. Encapsulation: OpusHead/dOps, pre-skip, gain, multistream.
   **Partly done** - OpusHead/dOps and mapping parsing exist; multistream
   decoding and projection are not wired in.
5. Output rates other than 48 kHz, then optimization: profile, then
   SIMD/FFT work per module (see [SIMD-PLAN.md](SIMD-PLAN.md)).

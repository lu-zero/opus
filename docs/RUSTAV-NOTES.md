# Opus × rust-av integration notes

Scope: `src/decoder.rs` against `av-codec 0.2.2` / `av-data 0.3.0` from the
local registry, with `av-data 0.4.4` and `av-format 0.7.1` as the newer
baseline. Read-only study, no builds. `av-codec 0.2.2` has no `DecoderOptions`;
only the encoder side has options/params.

## 1. Minimal core API for the Opus crate (rust-av independent)

The core speaks Opus, not av-data: own error type, PCM into caller slices, no
`Box<dyn ...>` in the hot path.

```rust
pub const SAMPLE_RATE: u32 = 48_000;
pub const MAX_PACKET_SAMPLES: usize = 5_760; // 120 ms, RFC 6716 §2.1.4

#[derive(Clone, Debug)] pub struct Mapping { pub streams: u8, pub coupled: u8, pub map: Vec<u8> }

#[derive(Clone, Debug)]
pub struct OpusHead {
    pub version: u8, pub channels: u8,
    pub pre_skip: u16,          // 48 kHz samples, OpusHead bytes 10..12
    pub input_sample_rate: u32, // informational only
    pub output_gain_q8: i16,    // Q7.8 dB
    pub mapping: Mapping,
}
impl OpusHead {
    pub fn parse(buf: &[u8]) -> Result<Self, Error>;      // Ogg/Matroska
    pub fn parse_dops(buf: &[u8]) -> Result<Self, Error>; // ISO-BMFF
}

#[non_exhaustive]
pub enum Error { InvalidPacket, InvalidConfig, Unsupported(&'static str),
                 BufferTooSmall { needed: usize, got: usize } }
impl Error { pub fn is_recoverable(&self) -> bool { matches!(self, Error::InvalidPacket) } }

pub struct Decoder { /* Silk, Celt, mapping, gain, PLC state */ }
impl Decoder {
    pub fn new(head: &OpusHead, output_rate: Option<u32>) -> Result<Self, Error>;
    pub fn channels(&self) -> usize;
    pub fn decode(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize, Error>;
    pub fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<usize, Error>;
    pub fn decode_fec(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize, Error>;
    pub fn conceal(&mut self, out: &mut [f32], samples: usize) -> usize;
    pub fn last_packet_samples(&self) -> usize;
    pub fn pre_skip(&self) -> u32; // reported, never applied here
    pub fn set_gain(&mut self, gain_q8: i16);
    pub fn reset(&mut self);
}
```

Output is interleaved `f32` at 48 kHz; `i16` rounds and saturates the same
samples, and `out` holds `samples * channels`. `decode` handles all frames,
padding and self-delimited multistream framing in one packet, so callers never
see `MAX_FRAMES = 48` (`src/packet.rs:114`). PLC and FEC are explicit methods,
not hidden flags. Mapping families 0/1 are supported; 2/3 (ambisonics) return
`Unsupported`. `reset()` clears SILK/CELT/PLC state; no queue lives in the
core, and `src/packet.rs` should stop importing `av_codec::error::Error`
(line 3). The core can be `no_std + alloc`; the adapter is a feature.

## 2. Mapping onto av-codec

`trait Decoder: Send` has five methods: `set_extradata(&[u8])`,
`send_packet(&Packet)`, `receive_frame() -> Result<ArcFrame>`, `configure()`,
`flush()` (`av-codec-0.2.2/src/decoder.rs:10-23`). `Descriptor::create() ->
Box<dyn Decoder>` (85-90); `Context` wraps that box (43-46). `Packet`,
`ArcFrame`, `TimeInfo`, `ChannelMap`, `Soniton`, `CodecParams` are av-data.

The adapter must: turn extradata into `OpusHead` → core config in `configure`;
keep one core decoder; queue frames because one packet yields several; hold a
`120 ms * channels` PCM buffer; map core errors to `av_codec::Error`; fill
`AudioInfo` (samples per channel, 48 kHz, `ChannelMap`, `Soniton`) and
`TimeInfo` per frame; and conceal when `Packet::is_corrupted`
(av-data packet.rs:23) or a timestamp gap is seen.

```rust
use std::{collections::VecDeque, sync::Arc};
use av_codec::{decoder::{Decoder, Descr}, error::{Error, Result}};
use av_data::{audiosample::formats, frame::{new_default_frame, ArcFrame, AudioInfo, MediaKind}, packet::Packet};

struct OpusDecoder { core: Option<opus::Decoder>, head: Vec<u8>,
                     queued: VecDeque<ArcFrame>, pcm: Vec<f32> }

impl Decoder for OpusDecoder {
    fn set_extradata(&mut self, extra: &[u8]) { self.head = extra.to_vec() }
    fn configure(&mut self) -> Result<()> {
        let head = opus::OpusHead::parse(&self.head).map_err(|_| Error::ConfigurationInvalid)?;
        let core = opus::Decoder::new(&head, None).map_err(|_| Error::ConfigurationInvalid)?;
        self.pcm.resize(core.max_packet_samples() * core.channels(), 0.0);
        self.core = Some(core);
        Ok(())
    }
    fn send_packet(&mut self, pkt: &Packet) -> Result<()> {
        let core = self.core.as_mut().ok_or(Error::ConfigurationIncomplete)?;
        let out = &mut self.pcm[..core.max_packet_samples() * core.channels()];
        let samples = match core.decode(&pkt.data, out) {
            Ok(s) => s,
            Err(e) if e.is_recoverable() => core.conceal(out, core.last_packet_samples()),
            Err(_) => return Err(Error::InvalidData),
        };
        let info = AudioInfo::new(samples, 48_000, channel_map(core.channels()),
                                 Arc::new(formats::F32), None);
        let mut frame = new_default_frame(MediaKind::Audio(info), Some(pkt.t.clone()));
        frame.buf.as_mut_slice::<f32>(0).unwrap()[..samples * core.channels()]
            .copy_from_slice(&out[..samples * core.channels()]);
        self.queued.push_back(Arc::new(frame));
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<ArcFrame> { self.queued.pop_front().ok_or_else(|| Error::MoreDataNeeded.into()) }
    fn flush(&mut self) -> Result<()> { self.queued.clear(); if let Some(c) = self.core.as_mut() { c.reset() } Ok(()) }
}
```

The `core` borrow must be split from `self.pcm`/`self.queued` in real code.
av-data 0.4.4 uses `Frame::new_default_frame`; `as_mut_slice::<f32>` returns the
32-byte-aligned plane, longer than `samples * channels`, so always slice it.

Current adapter audit: `send_packet` unwraps `silk`/`celt` (decoder.rs:49-50)
instead of returning `ConfigurationIncomplete`; `receive_frame` (128-132) and
`flush` (184-187) are `unimplemented!()`; `configure` ignores the OpusHead
version, pre-skip (bytes 10..12), input rate and the gain it parses (148),
rejects `channels > 2` (170-171), and checks `streams + coupled_streams !=
channels` (154) where RFC 7845 only requires `<=`; `println!` remains (53, 92, 109).

## 3. av-codec / av-data shortcomings for Opus

**3.1 `dyn Descriptor`/`dyn Decoder`, no config.** `create()` takes nothing and `Descr` has no capabilities (`av-codec` decoder.rs:29-39, 85-90); `Codecs::by_name` returns `descs[0]` (107-113).
Hurts: no format/rate/layout/option negotiation.
Improve: `create(&CodecParams) -> Result<Box<dyn Decoder>>` plus capability fields.

**3.2 Decoder has fewer knobs than Encoder.** `Encoder` has `set_option`, `set_params`, `get_params` (`av-codec` encoder.rs:25-31); `Decoder` has none.
Hurts: no f32/i16, gain, FEC or `CodecParams` (rate, map, format, delay, extradata) selection.
Improve: mirror the encoder API with typed options.

**3.3 send/receive contract.** `send_packet(&Packet)` / `receive_frame() -> Result<ArcFrame>` (decoder.rs:16-18), `MoreDataNeeded` is also a decoder error (error.rs:10-11), and `Context` says "TODO: Queue up packets/frames" (45).
Hurts: eager decode in `send_packet`, one frame per call while a packet holds 48, no EAGAIN/EOF.
Improve: specify push/pull, return `Option<ArcFrame>`, accept `ArcPacket` by value.

**3.4 Extradata.** `set_extradata(&[u8])` is infallible and separate from `configure()` (decoder.rs:14, 20).
Hurts: Opus extradata is OpusHead in Ogg/Matroska but `dOps` in MP4, and no-extradata streams are rejected even when `CodecParams.kind` has rate/channels (av-data params.rs:17-25).
Improve: pass `CodecParams` at open and validate extradata there with a typed error.

**3.5 No loss/FEC/discard signalling.** `Packet` has only `is_corrupted` (packet.rs:23); the only side-data hook is `TimeInfo.user_private: Option<Arc<dyn Any + Send + Sync>>` (timeinfo.rs:17).
Hurts: cannot request FEC from the next packet, state lost samples, mark preroll for discard or signal a discontinuity.
Improve: typed side data (`Fec`, `Conceal { samples }`, `Discard`, `Preroll`) or `decode_fec`/`conceal` on the trait.

**3.6 Sample format.** `Soniton { bits, be, packed, planar, float, signed }` plus `formats::{U8,S16,S32,F32,F64}` (audiosample.rs:6-21, 272-324); `FrameBufferConv` supports only `u8`, `i16`, `f32` (frame.rs:300-322).
Hurts: no enum to match, no conversion/clipping helpers, no 24-bit typed access, and the decoder cannot be told what the pipeline wants.
Improve: a `SampleFormat` enum with `From<Soniton>`, converters and `DecoderOptions::sample_format`.

**3.7 Channel mapping.** `ChannelMap` is `Vec<ChannelType>` (audiosample.rs:200-269); `default_map(2)` returns `[R, L]` (259-268), `get_channel` panics out of range (234-236), no ambisonic types.
Hurts: Opus family 1 needs streams/coupled counts plus an output→decoded table (255 = silence); `ChannelMap` only labels output order, reversed versus Opus.
Improve: layout mask plus mapping table, `Option` from `get_channel`, fixed default order, ACN variants.

**3.8 Pre-skip, delay, timestamps.** `CodecParams` has `delay` and `convergence_window` (params.rs:47-53), `TimeInfo` has pts/dts/duration/timebase (timeinfo.rs:7-18), but `Frame` has no delay and `Decoder` never sees `CodecParams`; `Packet.t` and `Frame.t` are independent.
Hurts: pre-skip and Matroska CodecDelay/DiscardPadding are ad hoc (the adapter drops pre-skip), output pts is not shifted, multi-frame packets need per-frame offsets while `duration` is in timebase units.
Improve: pass `CodecParams`, expose `Decoder::delay()`, add `TimeInfo::advance(samples, rate)`.

**3.9 Error granularity.** `Error` is `InvalidData`, `MoreDataNeeded`, `ConfigurationIncomplete`, `ConfigurationInvalid`, `Unsupported(String)` (error.rs:5-23), with a TODO for codec-specific errors.
Hurts: a corrupt but concealable packet and a fatal config error look alike; no source chain, no sample count.
Improve: `#[non_exhaustive]`, a `Codec { name, source }` variant, explicit recoverable/fatal split.

**3.10 Flush semantics.** `flush()` means "clear its internal state" (decoder.rs:21-22).
Hurts: conflates reset-after-seek with drain-at-EOS, and it is unclear whether queued frames are dropped or PLC history kept.
Improve: separate `reset()` and `drain()`/`end_of_stream()`, document queue behaviour.

**3.11 Multi-frame packets.** One `ArcFrame` per `receive_frame`, while Opus allows 1..48 frames and 2.5..120 ms (`MAX_FRAME_SIZE = 1275`, `MAX_FRAMES = 48`, `MAX_PACKET_DUR = 5760`, packet.rs:113-115).
Improve: document repeated `receive_frame` until empty, or add packet-level `nb_samples`/`duration`.

**3.12 Duplicate av-data versions.** `Cargo.lock` has av-data 0.3.0 (av-codec 0.2.2) and 0.4.4 (av-format 0.7.1, matroska).
Hurts: the demuxer `Packet` is not the decoder `Packet`; the test copies `p.data` field by field (decoder.rs:227-229).
Improve: av-codec on av-data 0.4.x, re-export av-data.

**3.13 Frame allocation, AudioInfo duplication.** `ArcFrame = Arc<Frame>`, `Frame { kind, buf: Box<dyn FrameBuffer>, t }` (frame.rs:330-335); a `Box`, `BytesMut` and `Arc` are allocated per frame and the `Arc` cannot be filled later. `AudioInfo` exists twice: frame.rs:153-167 (`samples`, `sample_rate`, `map`, `format`, `block_len`) and params.rs:17-25 (`rate`, `map`, `format`).
Improve: frame pool or `receive_frame_into(&mut Frame)`, one unified `AudioInfo` with documented `samples` and `channels()`.

**3.14 no_std.** av-data uses `std` (`std::sync::Arc`, `std::io`, `bytes`) and av-codec uses `std::collections::HashMap` (decoder.rs:1).
Hurts: a pure-Rust Opus decoder could target embedded/no_std, but the adapter cannot.
Improve: keep the Opus core `no_std + alloc`, gate the adapter, allow an alloc-only registry (slice instead of HashMap).

## 4. What belongs where

Opus crate: TOC/packet parsing (own error type), OpusHead and dOps parsing,
SILK/CELT, stereo and multistream mapping, PLC, FEC/LBRR, gain, pre-skip
*reporting*, f32/i16 output, reset. No av-codec/av-data types in the public API.

rust-av: container glue (av-format `Stream { params, timebase, start, duration }`
and `Event::{NewStream, NewPacket, ...}`), pre-skip/CodecDelay/DiscardPadding
application, timestamp rebasing, resampling and format conversion, channel
layout labels, frame buffers/pools, registry, options, and typed side data for
loss/FEC/discard.

Keep the adapter thin and feature-gated (`rustav` module here, or a separate
`opus-rustav` crate). rust-av should first align av-codec on av-data 0.4.x and
give `Decoder` the `CodecParams`/options API the `Encoder` already has.

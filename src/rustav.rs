//! rust-av integration (feature `rustav`).
//!
//! This adapter is intentionally thin: all Opus logic lives in the core
//! [`OpusDecoder`].  It exists to keep the codec crate independent of
//! av-codec while still providing a `Descriptor`/`Decoder` implementation.

use std::collections::VecDeque;
use std::sync::Arc;

use av_codec::decoder::*;
use av_codec::error::*;
use av_data::audiosample::formats;
use av_data::frame::{new_default_frame, ArcFrame, AudioInfo, FrameBufferConv, MediaKind};
use av_data::packet::Packet;

use crate::decoder::{OpusDecoder, MAX_FRAME_SAMPLES};
use crate::opus_head::OpusHead;

struct Des {
    descr: Descr,
}

#[derive(Default)]
struct OpusAvDecoder {
    extradata: Option<Vec<u8>>,
    core: Option<OpusDecoder>,
    queue: VecDeque<ArcFrame>,
    pcm: Vec<f32>,
}

impl Descriptor for Des {
    fn create(&self) -> Box<dyn Decoder> {
        Box::new(OpusAvDecoder::default())
    }

    fn describe(&self) -> &Descr {
        &self.descr
    }
}

impl Decoder for OpusAvDecoder {
    fn set_extradata(&mut self, extra: &[u8]) {
        self.extradata = Some(extra.to_vec());
    }

    fn configure(&mut self) -> Result<()> {
        let extradata = self
            .extradata
            .as_ref()
            .ok_or(Error::ConfigurationIncomplete)?;
        let head = OpusHead::parse(extradata).map_err(|_| Error::ConfigurationInvalid)?;
        let core = OpusDecoder::new(48000, head.channels as usize)
            .map_err(|_| Error::ConfigurationInvalid)?;
        self.pcm
            .resize(MAX_FRAME_SAMPLES * head.channels as usize, 0.0);
        self.core = Some(core);
        Ok(())
    }

    fn send_packet(&mut self, pkt: &Packet) -> Result<()> {
        let core = self.core.as_mut().ok_or(Error::ConfigurationIncomplete)?;
        if pkt.is_corrupted {
            return Err(Error::InvalidData);
        }
        let channels = core.channels();
        let samples = core
            .decode_float(&pkt.data, &mut self.pcm, false)
            .map_err(|_| Error::InvalidData)?;

        let info = AudioInfo::new(
            samples,
            48000,
            av_data::audiosample::ChannelMap::default_map(channels),
            Arc::new(formats::F32),
            None,
        );
        let mut frame = new_default_frame(MediaKind::Audio(info), Some(pkt.t.clone()));
        let plane: &mut [f32] = frame.buf.as_mut_slice(0).map_err(|_| Error::InvalidData)?;
        plane[..samples * channels].copy_from_slice(&self.pcm[..samples * channels]);
        self.queue.push_back(Arc::new(frame));
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<ArcFrame> {
        self.queue.pop_front().ok_or(Error::MoreDataNeeded.into())
    }

    fn flush(&mut self) -> Result<()> {
        self.queue.clear();
        if let Some(core) = self.core.as_mut() {
            core.reset();
        }
        Ok(())
    }
}

/// The Opus decoder descriptor for the rust-av codec registry.
pub const OPUS_DESCR: &dyn Descriptor = &Des {
    descr: Descr {
        codec: "opus",
        name: "opus",
        desc: "pure-rust opus decoder",
        mime: "audio/OPUS",
    },
};

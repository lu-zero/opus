//! Minimal Matroska/Opus demuxing shared by the CLI commands.

use std::fs::File;
use std::path::Path;

use av_format::{buffer::AccReader, demuxer};
use matroska::demuxer::MkvDemuxer;

/// The `OpusHead` fields of the stream being read (RFC 7845 section 5.1).
#[derive(Debug, Clone)]
pub struct StreamInfo {
    pub channels: u8,
    pub pre_skip: u16,
    pub input_rate: u32,
    pub gain: i16,
    pub mapping_family: u8,
    pub stream_count: u8,
    pub coupled_count: u8,
    /// The full parsed identification header, for multistream decoders.
    pub head: opus::OpusHead,
}

impl StreamInfo {
    fn parse(extra: &[u8]) -> Option<Self> {
        let head = opus::OpusHead::parse(extra).ok()?;
        Some(Self {
            channels: head.channels,
            pre_skip: head.pre_skip,
            input_rate: head.input_sample_rate,
            gain: head.output_gain,
            mapping_family: head.mapping_family,
            stream_count: head.stream_count,
            coupled_count: head.coupled_count,
            head,
        })
    }
}

/// A Matroska file opened for Opus packet demuxing.
pub struct MkaReader {
    ctx: demuxer::Context<MkvDemuxer, AccReader<File>>,
    info: StreamInfo,
}

impl MkaReader {
    /// Open `path`, read its headers and find the Opus stream.
    pub fn open(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let mut ctx = demuxer::Context::new(MkvDemuxer::new(), AccReader::new(file));
        ctx.read_headers()?;

        let info = ctx
            .info
            .streams
            .iter()
            .find_map(|stream| StreamInfo::parse(stream.get_extradata().unwrap_or(&[])))
            .ok_or("no Opus stream (OpusHead extradata) in this file")?;
        Ok(Self { ctx, info })
    }

    /// The Opus stream information read from the headers.
    pub fn info(&self) -> &StreamInfo {
        &self.info
    }

    /// Demux the next Opus packet, or `None` at the end of the file.
    pub fn next_packet(&mut self) -> Result<Option<Vec<u8>>, av_format::error::Error> {
        loop {
            match self.ctx.read_event()? {
                demuxer::Event::NewPacket(packet) => return Ok(Some(packet.data)),
                demuxer::Event::Eof => return Ok(None),
                _ => {}
            }
        }
    }
}

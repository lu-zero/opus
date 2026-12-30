//! A tiny RIFF/WAVE PCM16 writer, so the CLI needs no extra dependency.

use std::io::{self, Seek, SeekFrom, Write};

/// Writes a RIFF/WAVE file with 16-bit PCM samples.
pub struct WavWriter<W: Write + Seek> {
    inner: W,
    sample_rate: u32,
    channels: u16,
    data_len: u32,
}

impl<W: Write + Seek> WavWriter<W> {
    /// Start a file: a placeholder header first, filled in by [`finish`](Self::finish).
    pub fn new(inner: W, sample_rate: u32, channels: u16) -> io::Result<Self> {
        let mut writer = Self {
            inner,
            sample_rate,
            channels,
            data_len: 0,
        };
        writer.write_header()?;
        Ok(writer)
    }

    /// Append interleaved samples.
    pub fn write_samples(&mut self, samples: &[i16]) -> io::Result<()> {
        let bytes = samples.len() * 2;
        self.data_len = self
            .data_len
            .checked_add(bytes as u32)
            .ok_or_else(|| io::Error::new(io::ErrorKind::Other, "WAV file exceeds 4 GiB"))?;

        let mut buffer = Vec::with_capacity(bytes);
        for sample in samples {
            buffer.extend_from_slice(&sample.to_le_bytes());
        }
        self.inner.write_all(&buffer)
    }

    /// Rewrite the header with the real sizes and return the underlying file.
    pub fn finish(mut self) -> io::Result<W> {
        self.write_header()?;
        self.inner.seek(SeekFrom::End(0))?;
        Ok(self.inner)
    }

    fn write_header(&mut self) -> io::Result<()> {
        let block_align = self.channels * 2;
        let byte_rate = self.sample_rate * block_align as u32;

        self.inner.seek(SeekFrom::Start(0))?;
        self.inner.write_all(b"RIFF")?;
        self.inner.write_all(&(36 + self.data_len).to_le_bytes())?;
        self.inner.write_all(b"WAVE")?;
        self.inner.write_all(b"fmt ")?;
        self.inner.write_all(&16u32.to_le_bytes())?;
        self.inner.write_all(&1u16.to_le_bytes())?; // PCM
        self.inner.write_all(&self.channels.to_le_bytes())?;
        self.inner.write_all(&self.sample_rate.to_le_bytes())?;
        self.inner.write_all(&byte_rate.to_le_bytes())?;
        self.inner.write_all(&block_align.to_le_bytes())?;
        self.inner.write_all(&16u16.to_le_bytes())?;
        self.inner.write_all(b"data")?;
        self.inner.write_all(&self.data_len.to_le_bytes())
    }
}

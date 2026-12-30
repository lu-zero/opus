//! Compare this decoder's PCM output with a reference dump from libopus.
//!
//! Usage:
//!   cargo run --example compare_pcm -- file.mka reference.pcm [channels] [rate]
//!
//! The reference file is produced by `tools/opus_ref_pcm.c`:
//!   cargo run --example dump_mka -- file.mka | /tmp/opus_ref_pcm 2 reference.pcm 48000
//!
//! Exit status is non-zero when the maximum absolute error exceeds the
//! threshold (in 16-bit units).

use av_format::{buffer::AccReader, demuxer};
use matroska::demuxer::MkvDemuxer;
use opus::OpusDecoder;
use std::fs::File;
use std::io::Read;

fn read_u32(data: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let input = args
        .next()
        .ok_or("usage: compare_pcm <file.mka> <reference.pcm> [channels] [rate]")?;
    let reference = args.next().ok_or("missing reference PCM file")?;
    let channels: usize = args.next().map(|v| v.parse()).transpose()?.unwrap_or(2);
    let rate: u32 = args.next().map(|v| v.parse()).transpose()?.unwrap_or(48000);

    let file = File::open(&input)?;
    let mut ctx = demuxer::Context::new(MkvDemuxer::new(), AccReader::new(file));
    ctx.read_headers()?;

    let mut reference_data = Vec::new();
    File::open(&reference)?.read_to_end(&mut reference_data)?;

    let mut dec = OpusDecoder::new(rate, channels)?;
    let mut pcm = vec![0f32; 5760 * channels];
    let mut rpos = 0usize;
    let mut packet = 0usize;
    let mut worst_packet = 0usize;
    let mut worst_max = 0i32;
    let mut total_sq = 0f64;
    let mut total_n = 0usize;

    loop {
        match ctx.read_event()? {
            demuxer::Event::NewPacket(p) => {
                if rpos + 4 > reference_data.len() {
                    eprintln!("reference ended after {packet} packets");
                    break;
                }
                let ref_samples = read_u32(&reference_data, &mut rpos) as usize;
                let ref_len = ref_samples * channels;
                let ref_pcm: Vec<i16> = (0..ref_len)
                    .map(|i| {
                        let off = rpos + 2 * i;
                        i16::from_le_bytes([reference_data[off], reference_data[off + 1]])
                    })
                    .collect();
                rpos += ref_len * 2;

                let samples = dec.decode_float(&p.data, &mut pcm, false)?;
                if samples != ref_samples {
                    return Err(format!(
                        "packet {packet}: decoded {samples} samples, reference has {ref_samples}"
                    )
                    .into());
                }

                let mut max_err = 0i32;
                for (i, &r) in ref_pcm.iter().enumerate() {
                    let q = (pcm[i].clamp(-1.0, 1.0) * 32768.0).round() as i32;
                    let err = (q - r as i32).abs();
                    max_err = max_err.max(err);
                    total_sq += (err * err) as f64;
                    total_n += 1;
                }
                if std::env::var_os("PER_PACKET").is_some() {
                    println!("{packet} {max_err}");
                }
                if max_err > worst_max {
                    worst_max = max_err;
                    worst_packet = packet;
                }
                packet += 1;
            }
            demuxer::Event::Eof => break,
            _ => {}
        }
    }

    let rms = (total_sq / total_n.max(1) as f64).sqrt();
    println!(
        "packets {packet} samples {total_n} max_abs_error {worst_max} (packet {worst_packet}) rms {rms:.4}"
    );

    if worst_max > 64 {
        std::process::exit(1);
    }
    Ok(())
}

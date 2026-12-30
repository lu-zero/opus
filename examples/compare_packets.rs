//! Compare decoder output against a reference PCM dump for a packet file.
//!
//! Usage:
//!   cargo run --features qext --example compare_packets -- \
//!       packets.bin reference.pcm channels
//!
//! `packets.bin` is a sequence of `[u32 LE length][Opus packet]` records;
//! `reference.pcm` is a sequence of `[u32 LE samples][i16 interleaved PCM]`
//! records (the format of tools/opus_ref_pcm.c).

use opus::OpusDecoder;
use std::fs;

fn read_u32(data: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let packets_path = args
        .next()
        .ok_or("usage: compare_packets <packets> <reference.pcm> <channels>")?;
    let reference_path = args.next().ok_or("missing reference PCM")?;
    let channels: usize = args.next().map(|v| v.parse()).transpose()?.unwrap_or(2);

    let packets = fs::read(packets_path)?;
    let reference = fs::read(reference_path)?;

    let mut dec = OpusDecoder::new(48000, channels)?;
    let mut pcm = vec![0f32; 5760 * channels];
    let mut ppos = 0usize;
    let mut rpos = 0usize;
    let mut packet = 0usize;
    let mut worst = 0i32;
    let mut worst_packet = 0usize;
    let mut total_sq = 0f64;
    let mut total_n = 0usize;

    while ppos + 4 <= packets.len() {
        let len = read_u32(&packets, &mut ppos) as usize;
        let data = &packets[ppos..ppos + len];
        ppos += len;

        let ref_samples = read_u32(&reference, &mut rpos) as usize;
        let ref_pcm: Vec<i16> = (0..ref_samples * channels)
            .map(|i| {
                let off = rpos + 2 * i;
                i16::from_le_bytes([reference[off], reference[off + 1]])
            })
            .collect();
        rpos += ref_samples * channels * 2;

        let samples = dec.decode_float(data, &mut pcm, false)?;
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
        if max_err > worst {
            worst = max_err;
            worst_packet = packet;
        }
        packet += 1;
    }

    let rms = (total_sq / total_n.max(1) as f64).sqrt();
    println!(
        "packets {packet} samples {total_n} max_abs_error {worst} (packet {worst_packet}) rms {rms:.4}"
    );
    if worst > 64 {
        std::process::exit(1);
    }
    Ok(())
}

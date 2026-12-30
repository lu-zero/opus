//! QEXT (quality extension) conformance, only built with the `qext` feature.
//!
//! `tests/data/qext_short.packets`, `qext_short_ref.pcm` and
//! `qext_short.ref` were produced by a QEXT-enabled libopus 1.6.1-139 (mono,
//! 2.5 ms frames, ~500 kb/s).  The reference PCM uses the
//! `[u32 samples][i16 interleaved]` record format of `tools/opus_ref_pcm.c`;
//! `qext_short.ref` is the per-packet output of `tools/opus_ref_decode.c`
//! with the final range of each packet.

#![cfg(feature = "qext")]

use opus::OpusDecoder;
use std::path::PathBuf;

fn read_u32(data: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

fn reference_ranges() -> Vec<u32> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(dir.join("tests/data/qext_short.ref")).unwrap();
    text.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.first() == Some(&"pkt") {
                let pos = f.iter().position(|&v| v == "range")?;
                Some(u32::from_str_radix(f[pos + 1], 16).unwrap())
            } else {
                None
            }
        })
        .collect()
}

fn compare(ignore_extensions: bool) -> (usize, usize, i32) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let packets = std::fs::read(dir.join("tests/data/qext_short.packets")).unwrap();
    let reference = std::fs::read(dir.join("tests/data/qext_short_ref.pcm")).unwrap();
    let ranges = reference_ranges();

    let channels = 1;
    let mut dec = OpusDecoder::new(48000, channels).unwrap();
    dec.set_ignore_extensions(ignore_extensions);
    let mut pcm = vec![0f32; 5760 * channels];
    let mut ppos = 0;
    let mut rpos = 0;
    let mut worst = 0i32;
    let mut count = 0;

    while ppos + 4 <= packets.len() {
        let len = read_u32(&packets, &mut ppos) as usize;
        let data = &packets[ppos..ppos + len];
        ppos += len;

        let ref_samples = read_u32(&reference, &mut rpos) as usize;
        let samples = dec.decode_float(data, &mut pcm, false).unwrap();
        assert_eq!(samples, ref_samples, "packet {count}: sample count");
        if !ignore_extensions {
            // The final range includes the QEXT stream range XOR.
            assert_eq!(
                dec.last_range(),
                ranges[count],
                "packet {count}: final range"
            );
        }

        for i in 0..ref_samples * channels {
            let off = rpos + 2 * i;
            let r = i16::from_le_bytes([reference[off], reference[off + 1]]) as i32;
            let q = (pcm[i].clamp(-1.0, 1.0) * 32768.0).round() as i32;
            worst = worst.max((q - r).abs());
        }
        rpos += ref_samples * channels * 2;
        count += 1;
    }

    assert_eq!(rpos, reference.len(), "all reference data consumed");
    assert!(count > 100, "only {count} packets");
    (count, rpos, worst)
}

#[test]
fn qext_stream_matches_libopus() {
    let (_, _, worst) = compare(false);
    // The base CELT port is already within 1-2 LSB of libopus.
    assert!(worst <= 2, "max error {worst} LSB");
}

#[test]
fn ignoring_extensions_falls_back_to_base_quality() {
    let (_, _, with_qext) = compare(false);
    let (count, _, without_qext) = compare(true);
    assert!(count > 100);
    // The QEXT stream cannot be decoded at base quality without a larger
    // error; this proves the flag reaches the CELT extension path.
    assert!(
        without_qext > with_qext,
        "ignore_extensions had no effect ({without_qext} vs {with_qext})"
    );
}

//! Conformance of the decoder against the reference implementation on the
//! twelve Opus test vectors shipped in `assets/`.
//!
//! The reference files in `tests/data/` are generated with libopus by:
//!
//! ```sh
//! cargo run --example dump_mka -- assets/testvector01.mka > packets.bin
//! ./opus_ref_decode 2 < packets.bin > tests/data/testvector01.ref
//! ```
//!
//! (`tools/opus_ref_decode.c`).

use av_format::{buffer::AccReader, demuxer};
use matroska::demuxer::MkvDemuxer;
use opus::packet::{Bandwidth, Packet};
use std::fs::File;
use std::path::PathBuf;

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Demux all Opus packets from a Matroska file.
fn demux(path: &PathBuf) -> Vec<Vec<u8>> {
    let file = File::open(path).unwrap();
    let mut ctx = demuxer::Context::new(MkvDemuxer::new(), AccReader::new(file));
    ctx.read_headers().unwrap();
    let mut packets = Vec::new();
    loop {
        match ctx.read_event().unwrap() {
            demuxer::Event::NewPacket(p) => packets.push(p.data),
            demuxer::Event::Eof => break,
            _ => {}
        }
    }
    packets
}

#[derive(Debug)]
struct Reference {
    frames: usize,
    samples_per_frame: usize,
    bandwidth: i32,
    channels: usize,
    samples: usize,
    range: Option<u32>,
    pcm_hash: u64,
}

fn parse_reference(text: &str) -> Vec<Reference> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if it.next() != Some("pkt") {
            continue;
        }
        let _index = it.next();
        let mut fields = std::collections::HashMap::new();
        while let Some(key) = it.next() {
            if let Some(value) = it.next() {
                fields.insert(key, value);
            }
        }
        out.push(Reference {
            frames: fields["frames"].parse().unwrap(),
            samples_per_frame: fields["spf"].parse().unwrap(),
            bandwidth: fields["bw"].parse().unwrap(),
            channels: fields["ch"].parse().unwrap(),
            samples: fields["samples"].parse().unwrap(),
            range: fields
                .get("range")
                .map(|r| u32::from_str_radix(r, 16).unwrap()),
            pcm_hash: u64::from_str_radix(fields["hash"], 16).unwrap(),
        });
    }
    out
}

fn bandwidth_from_opus(value: i32) -> Bandwidth {
    // Values from opus_defines.h.
    match value {
        1101 => Bandwidth::Narrow,
        1102 => Bandwidth::Medium,
        1103 => Bandwidth::Wide,
        1104 => Bandwidth::SuperWide,
        1105 => Bandwidth::Full,
        other => panic!("unknown libopus bandwidth {other}"),
    }
}

fn vector(index: u8) -> (Vec<Vec<u8>>, Vec<Reference>) {
    let dir = manifest_dir();
    let mka = dir.join(format!("assets/testvector{index:02}.mka"));
    let reference = dir.join(format!("tests/data/testvector{index:02}.ref"));
    let packets = demux(&mka);
    let reference = parse_reference(&std::fs::read_to_string(reference).unwrap());
    (packets, reference)
}

#[test]
fn packet_metadata_matches_reference() {
    for index in 1..=12u8 {
        let (packets, reference) = vector(index);
        assert_eq!(
            packets.len(),
            reference.len(),
            "vector {index}: packet count"
        );

        for (n, (data, reference)) in packets.iter().zip(reference.iter()).enumerate() {
            let packet =
                Packet::parse(data).unwrap_or_else(|e| panic!("vector {index} packet {n}: {e}"));
            let ctx = format!("vector {index} packet {n}");
            assert_eq!(packet.len(), reference.frames, "{ctx}: frame count");
            assert_eq!(
                packet.frame_duration().samples_48k(),
                reference.samples_per_frame,
                "{ctx}: samples per frame"
            );
            assert_eq!(
                packet.bandwidth(),
                bandwidth_from_opus(reference.bandwidth),
                "{ctx}: bandwidth"
            );
            assert_eq!(
                if packet.stereo() { 2 } else { 1 },
                reference.channels,
                "{ctx}: channels"
            );
            assert_eq!(packet.duration_48k(), reference.samples, "{ctx}: samples");
        }
    }
}

#[test]
fn range_state_matches_reference() {
    // The final range coder state pins down the exact bitstream parse,
    // independently of floating point synthesis.
    use opus::OpusDecoder;

    for index in 1..=12u8 {
        let (packets, reference) = vector(index);
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        // The official vectors were produced without extensions, and their
        // random padding can look like a QEXT extension (ID 124).  When the
        // `qext` feature is compiled in, test the base decoder here; QEXT
        // conformance is covered by tests/qext_conformance.rs.
        dec.set_ignore_extensions(true);
        let mut pcm = vec![0f32; 5760 * 2];
        for (n, (data, reference)) in packets.iter().zip(reference.iter()).enumerate() {
            dec.decode_float(data, &mut pcm, false)
                .unwrap_or_else(|e| panic!("vector {index} packet {n}: {e}"));
            if let Some(range) = reference.range {
                assert_eq!(dec.last_range(), range, "vector {index} packet {n}: range");
            }
        }
    }
}

#[test]
fn loss_and_fec_are_usable() {
    use opus::OpusDecoder;

    let (packets, _) = vector(2);
    let mut dec = OpusDecoder::new(48000, 2).unwrap();
    let mut pcm = vec![0f32; 5760 * 2];

    let first = Packet::parse(&packets[0]).unwrap();
    let n = dec.decode_float(&packets[0], &mut pcm, false).unwrap();
    assert_eq!(n, first.duration_48k());

    let concealed = dec.decode_loss_float(&mut pcm, n).unwrap();
    assert_eq!(concealed, n);

    // In FEC mode the output slice length selects the number of samples to
    // reconstruct (H), like the frame_size argument of opus_decode().
    let second = Packet::parse(&packets[1]).unwrap();
    let h = second.duration_48k();
    let fec = dec
        .decode_float(&packets[1], &mut pcm[..h * 2], true)
        .unwrap();
    assert_eq!(fec, h);
    assert!(pcm[..h * 2].iter().all(|v| v.is_finite()));
}

#[test]
fn celt_loss_is_usable() {
    use opus::OpusDecoder;

    // Vector 11 is CELT-only.
    let (packets, _) = vector(11);
    let mut dec = OpusDecoder::new(48000, 2).unwrap();
    let mut pcm = vec![0f32; 5760 * 2];

    let packet = Packet::parse(&packets[0]).unwrap();
    let n = dec.decode_float(&packets[0], &mut pcm, false).unwrap();
    assert_eq!(n, packet.duration_48k());

    // Concealing a CELT loss must produce the requested samples and finite PCM.
    let concealed = dec.decode_loss_float(&mut pcm, n).unwrap();
    assert_eq!(concealed, n);
    assert!(pcm[..n * 2].iter().all(|v| v.is_finite()));

    // And the decoder must recover on the next real packet.
    let recovered = dec.decode_float(&packets[1], &mut pcm, false).unwrap();
    assert!(recovered > 0);
}

#[test]
fn silk_vectors_match_reference() {
    // Vectors 02, 03 and 04 are SILK-only (NB, MB and WB).
    use opus::OpusDecoder;

    for index in [2u8, 3, 4] {
        let (packets, reference) = vector(index);
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let mut pcm = vec![0f32; 5760 * 2];

        for (n, (data, reference)) in packets.iter().zip(reference.iter()).enumerate() {
            let samples = dec.decode_float(data, &mut pcm, false).unwrap();
            assert_eq!(
                samples, reference.samples,
                "vector {index} packet {n}: samples"
            );
            if let Some(range) = reference.range {
                assert_eq!(dec.last_range(), range, "vector {index} packet {n}: range");
            }
            let mut hash = 0xcbf29ce484222325u64;
            for &v in &pcm[..samples * 2] {
                let q = (v.clamp(-1.0, 1.0) * 32768.0).round() as i16 as u16;
                hash ^= q as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            assert_eq!(hash, reference.pcm_hash, "vector {index} packet {n}: pcm");
        }
    }
}

#[test]
#[ignore = "the decoder is not bit-exact yet"]
fn pcm_matches_reference() {
    use opus::OpusDecoder;

    for index in 1..=12u8 {
        let (packets, reference) = vector(index);
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        dec.set_ignore_extensions(true);
        let mut pcm = vec![0f32; 5760 * 2];

        for (n, (data, reference)) in packets.iter().zip(reference.iter()).enumerate() {
            let samples = dec.decode_float(data, &mut pcm, false).unwrap();
            assert_eq!(
                samples, reference.samples,
                "vector {index} packet {n}: samples"
            );
            if let Some(range) = reference.range {
                assert_eq!(dec.last_range(), range, "vector {index} packet {n}: range");
            }
            let mut hash = 0xcbf29ce484222325u64;
            for &v in &pcm[..samples * 2] {
                let q = (v.clamp(-1.0, 1.0) * 32768.0).round() as i16 as u16;
                hash ^= q as u64;
                hash = hash.wrapping_mul(0x100000001b3);
            }
            assert_eq!(hash, reference.pcm_hash, "vector {index} packet {n}: pcm");
        }
    }
}

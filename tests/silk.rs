use av_opus::packet::{parse_packet, samples_per_frame_48k};
use av_opus::range::RangeDecoder;
use av_opus::silk::SilkDecoder;
use std::fs;

#[derive(Debug)]
struct RefLine {
    index: usize,
    size: usize,
    frames: usize,
    spf: usize,
    bw: u32,
    ch: usize,
    samples: usize,
    range: u32,
    hash: u64,
}

fn packets(path: &str) -> Vec<Vec<u8>> {
    let data = fs::read(path).unwrap();
    let mut pos = 0;
    let mut out = Vec::new();
    while pos < data.len() {
        let n = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        out.push(data[pos..pos + n].to_vec());
        pos += n;
    }
    assert_eq!(pos, data.len());
    out
}

fn references(path: &str) -> (Vec<RefLine>, usize) {
    let text = fs::read_to_string(path).unwrap();
    let mut lines = Vec::new();
    let mut total = None;
    for line in text.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.first() == Some(&"total") {
            total = Some(fields[1].parse().unwrap());
            continue;
        }
        assert_eq!(fields[0], "pkt");
        let mut value = RefLine {
            index: fields[1].parse().unwrap(),
            size: 0,
            frames: 0,
            spf: 0,
            bw: 0,
            ch: 0,
            samples: 0,
            range: 0,
            hash: 0,
        };
        let mut i = 2;
        while i < fields.len() {
            let key = fields[i];
            let val = fields[i + 1];
            match key {
                "size" => value.size = val.parse().unwrap(),
                "frames" => value.frames = val.parse().unwrap(),
                "spf" => value.spf = val.parse().unwrap(),
                "bw" => value.bw = val.parse().unwrap(),
                "ch" => value.ch = val.parse().unwrap(),
                "samples" => value.samples = val.parse().unwrap(),
                "range" => value.range = u32::from_str_radix(val, 16).unwrap(),
                "hash" => value.hash = u64::from_str_radix(val, 16).unwrap(),
                _ => panic!("unknown reference field {key}"),
            }
            i += 2;
        }
        lines.push(value);
    }
    (lines, total.unwrap())
}

fn hash_samples(samples: &[i16]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &sample in samples {
        h ^= sample as u16 as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn internal_for_config(config: u8) -> u32 {
    match config {
        0..=3 => 8000,
        4..=7 => 12000,
        8..=11 => 16000,
        _ => panic!("not SILK"),
    }
}

fn run_vector(number: u32) {
    let packets = packets(&format!("tests/data/packets/tv{number:02}.bin"));
    let (references, expected_total) = references(&format!("tests/data/testvector{number:02}.ref"));
    assert_eq!(packets.len(), references.len());
    let mut decoder = SilkDecoder::new();
    let mut total = 0usize;
    for (packet, reference) in packets.iter().zip(references.iter()) {
        assert_eq!(
            packet.len(),
            reference.size,
            "packet {} size",
            reference.index
        );
        let info = parse_packet(packet, false).unwrap();
        assert_eq!(
            info.frame_count, reference.frames,
            "packet {} frames",
            reference.index
        );
        let spf = samples_per_frame_48k(info.config);
        assert_eq!(spf, reference.spf, "packet {} spf", reference.index);
        assert_eq!(
            if info.stereo { 2 } else { 1 },
            reference.ch,
            "packet {} channels",
            reference.index
        );
        let internal = internal_for_config(info.config);
        let stream_channels = if info.stereo { 2 } else { 1 };
        let mut pcm = Vec::new();
        let mut last_range = 0u32;
        for frame in info.frames(packet) {
            let mut out = vec![0i16; spf * 2];
            if frame.len() <= 1 {
                let written = decoder
                    .conceal(48000, 2, stream_channels, internal, spf, &mut out)
                    .unwrap();
                assert_eq!(written, spf);
                last_range = 0;
            } else {
                let mut rd = RangeDecoder::new(frame);
                let written = decoder
                    .decode(&mut rd, 48000, 2, stream_channels, internal, spf, &mut out)
                    .unwrap();
                assert_eq!(written, spf);
                last_range = rd.final_range();
            }
            pcm.extend_from_slice(&out[..spf * 2]);
        }
        assert_eq!(
            pcm.len() / 2,
            reference.samples,
            "packet {} samples",
            reference.index
        );
        assert_eq!(
            last_range, reference.range,
            "packet {} range",
            reference.index
        );
        let actual_hash = hash_samples(&pcm);
        assert_eq!(
            actual_hash, reference.hash,
            "packet {} hash actual={:016x} expected={:016x}",
            reference.index, actual_hash, reference.hash
        );
        total += reference.samples;
    }
    assert_eq!(total, expected_total, "vector {number} total");
    println!(
        "vector {number:02}: {} packets, {} samples per channel",
        references.len(),
        total
    );
}

#[test]
fn silk_vector02() {
    run_vector(2);
}

#[test]
fn silk_vector03() {
    run_vector(3);
}

#[test]
fn silk_vector04() {
    run_vector(4);
}

fn decode_packet(
    decoder: &mut SilkDecoder,
    packet: &[u8],
    output_rate: u32,
    channels: usize,
    stream_channels: usize,
    internal: u32,
) -> (Vec<i16>, usize) {
    let info = parse_packet(packet, false).unwrap();
    let spf = samples_per_frame_48k(info.config);
    let samples = spf * output_rate as usize / 48000;
    let mut pcm = Vec::new();
    let mut written_total = 0;
    for frame in info.frames(packet) {
        let mut out = vec![0i16; samples * channels];
        let written = if frame.len() <= 1 {
            decoder
                .conceal(
                    output_rate,
                    channels,
                    stream_channels,
                    internal,
                    spf,
                    &mut out,
                )
                .unwrap()
        } else {
            let mut rd = RangeDecoder::new(frame);
            decoder
                .decode(
                    &mut rd,
                    output_rate,
                    channels,
                    stream_channels,
                    internal,
                    spf,
                    &mut out,
                )
                .unwrap()
        };
        assert_eq!(written, samples);
        written_total += written;
        pcm.extend_from_slice(&out);
    }
    (pcm, written_total)
}

#[test]
fn rates_and_channel_modes() {
    for number in [2, 3, 4] {
        let packets = packets(&format!("tests/data/packets/tv{number:02}.bin"));
        let packet = &packets[0];
        let info = parse_packet(packet, false).unwrap();
        let internal = internal_for_config(info.config);
        let spf = samples_per_frame_48k(info.config);
        let stream_channels = if info.stereo { 2 } else { 1 };
        for output_rate in [8000, 12000, 16000, 24000, 48000] {
            for channels in [1, 2] {
                let mut decoder = SilkDecoder::new();
                let (pcm, written) = decode_packet(
                    &mut decoder,
                    packet,
                    output_rate,
                    channels,
                    stream_channels,
                    internal,
                );
                let expected = info.frame_count * spf * output_rate as usize / 48000;
                assert_eq!(
                    written, expected,
                    "vector {number} rate {output_rate} channels {channels}"
                );
                assert_eq!(pcm.len(), expected * channels);
            }
        }
    }

    let packets = packets("tests/data/packets/tv02.bin");
    let (packet, info) = packets
        .iter()
        .find_map(|packet| {
            let info = parse_packet(packet, false).ok()?;
            info.stereo.then_some((packet, info))
        })
        .unwrap();
    for channels in [1, 2] {
        let mut decoder = SilkDecoder::new();
        let (pcm, written) = decode_packet(
            &mut decoder,
            packet,
            48000,
            channels,
            2,
            internal_for_config(info.config),
        );
        let spf = samples_per_frame_48k(info.config);
        assert_eq!(written, info.frame_count * spf);
        assert_eq!(pcm.len(), written * channels);
    }
}

#[test]
fn plc_cng_and_fade_in_sanity() {
    for number in [2, 3, 4] {
        let packets = packets(&format!("tests/data/packets/tv{number:02}.bin"));
        let info = parse_packet(&packets[0], false).unwrap();
        let internal = internal_for_config(info.config);
        let stream_channels = if info.stereo { 2 } else { 1 };
        let mut decoder = SilkDecoder::new();
        decode_packet(
            &mut decoder,
            &packets[0],
            48000,
            2,
            stream_channels,
            internal,
        );
        for _ in 0..2 {
            let info = parse_packet(&packets[1], false).unwrap();
            let spf = samples_per_frame_48k(info.config);
            let mut out = vec![0i16; spf * 2];
            let written = decoder
                .conceal(48000, 2, stream_channels, internal, spf, &mut out)
                .unwrap();
            assert_eq!(written, spf);
        }
        // This good frame follows losses and exercises fade-in.
        decode_packet(
            &mut decoder,
            &packets[1],
            48000,
            2,
            stream_channels,
            internal,
        );
    }
}

#[test]
fn fec_and_loss_sanity() {
    for number in [2, 3, 4] {
        let packets = packets(&format!("tests/data/packets/tv{number:02}.bin"));
        for packet in &packets {
            let info = parse_packet(packet, false).unwrap();
            let internal = internal_for_config(info.config);
            let spf = samples_per_frame_48k(info.config);
            let stream_channels = if info.stereo { 2 } else { 1 };
            let mut decoder = SilkDecoder::new();
            for frame in info.frames(packet) {
                let mut out = vec![0i16; spf * 2];
                if frame.len() <= 1 {
                    let written = decoder
                        .conceal(48000, 2, stream_channels, internal, spf, &mut out)
                        .unwrap();
                    assert_eq!(written, spf);
                } else {
                    let mut rd = RangeDecoder::new(frame);
                    let written = decoder
                        .decode_fec(&mut rd, 48000, 2, stream_channels, internal, spf, &mut out)
                        .unwrap();
                    assert_eq!(written, spf);
                }
            }
        }
    }
}

#[test]
fn randomized_decode_sanity() {
    let mut decoder = SilkDecoder::new();
    let mut seed = 0x12345678u32;
    for case in 0..200 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let len = 2 + seed as usize % 62;
        let mut data = vec![0u8; len];
        for byte in &mut data {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *byte = (seed >> 24) as u8;
        }
        let internal = [8000, 12000, 16000][case % 3];
        let frame_size = [480, 960, 1920, 2880][case % 4];
        let output_rate = [8000, 12000, 16000, 24000, 48000][case % 5];
        let channels = 1 + case % 2;
        let stream_channels = 1 + (case / 2) % 2;
        let samples = frame_size * output_rate as usize / 48000;
        let mut out = vec![0i16; samples * channels];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if case % 3 == 0 {
                let _ = decoder.conceal(
                    output_rate,
                    channels,
                    stream_channels,
                    internal,
                    frame_size,
                    &mut out,
                );
            } else {
                let mut rd = RangeDecoder::new(&data);
                let _ = decoder.decode(
                    &mut rd,
                    output_rate,
                    channels,
                    stream_channels,
                    internal,
                    frame_size,
                    &mut out,
                );
            }
        }));
        assert!(result.is_ok(), "randomized case {case} panicked");
    }
}

#[test]
fn same_rate_resampler_delays() {
    for (number, delay) in [(2, 4), (3, 9), (4, 12)] {
        let packets = packets(&format!("tests/data/packets/tv{number:02}.bin"));
        let packet = &packets[0];
        let info = parse_packet(packet, false).unwrap();
        let internal = internal_for_config(info.config);
        let mut decoder = SilkDecoder::new();
        let (pcm, _) = decode_packet(&mut decoder, packet, internal, 1, 1, internal);
        assert!(
            pcm[..delay + 1].iter().all(|&x| x == 0),
            "vector {number} delay {delay}"
        );
    }
}

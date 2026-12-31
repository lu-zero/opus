use av_opus::{parse_packet, Error, OpusDecoder};

fn read_packets(path: &str) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap();
    let mut out = Vec::new();
    let mut p = 0usize;
    while p + 4 <= data.len() {
        let len = u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]) as usize;
        p += 4;
        out.push(data[p..p + len].to_vec());
        p += len;
    }
    out
}

fn fnv1a16(samples: &[i16]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &s in samples {
        h ^= (s as u16) as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Debug, Clone)]
struct RefLine {
    pkt: usize,
    size: usize,
    frames: usize,
    spf: usize,
    bw: u32,
    ch: usize,
    samples: usize,
    range: u32,
    hash: u64,
}

fn parse_ref(path: &str) -> (Vec<RefLine>, usize) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = Vec::new();
    let mut total = 0usize;
    for line in text.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.is_empty() {
            continue;
        }
        if p[0] == "pkt" {
            let mut r = RefLine {
                pkt: p[1].parse().unwrap(),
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
            while i < p.len() {
                match p[i] {
                    "size" => {
                        r.size = p[i + 1].parse().unwrap();
                        i += 2;
                    }
                    "frames" => {
                        r.frames = p[i + 1].parse().unwrap();
                        i += 2;
                    }
                    "spf" => {
                        r.spf = p[i + 1].parse().unwrap();
                        i += 2;
                    }
                    "bw" => {
                        r.bw = p[i + 1].parse().unwrap();
                        i += 2;
                    }
                    "ch" => {
                        r.ch = p[i + 1].parse().unwrap();
                        i += 2;
                    }
                    "samples" => {
                        r.samples = p[i + 1].parse().unwrap();
                        i += 2;
                    }
                    "range" => {
                        r.range = u32::from_str_radix(p[i + 1], 16).unwrap();
                        i += 2;
                    }
                    "hash" => {
                        r.hash = u64::from_str_radix(p[i + 1], 16).unwrap();
                        i += 2;
                    }
                    other => panic!("unexpected {other}"),
                }
            }
            lines.push(r);
        } else if p[0] == "total" {
            total = p[1].parse().unwrap();
        }
    }
    (lines, total)
}

#[test]
fn official_test_vectors_all_12() {
    let mut total_packets = 0usize;
    let mut exact_hashes: Vec<usize> = Vec::new();
    for v in 1..=12 {
        let packets = read_packets(&format!("tests/data/packets/tv{:02}.bin", v));
        let (refs, total) = parse_ref(&format!("tests/data/testvector{:02}.ref", v));
        assert_eq!(packets.len(), refs.len(), "tv{v:02} packet count");
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let mut out = vec![0i16; 5760 * 2];
        let mut sum_samples = 0usize;
        let mut all_hash = true;
        for (i, (pkt, r)) in packets.iter().zip(refs.iter()).enumerate() {
            assert_eq!(r.pkt, i, "tv{v:02} ref index");
            assert_eq!(r.size, pkt.len(), "tv{v:02} pkt {i} size");
            let n = dec
                .decode(pkt, &mut out, false)
                .unwrap_or_else(|e| panic!("tv{v:02} pkt {i}: decode error {e:?}"));
            assert_eq!(n, r.samples, "tv{v:02} pkt {i} samples");
            assert_eq!(
                dec.last_range(),
                r.range,
                "tv{v:02} pkt {i} final range (size {})",
                pkt.len()
            );
            let hash = fnv1a16(&out[..n * 2]);
            if hash != r.hash {
                all_hash = false;
            }
            sum_samples += n;
            total_packets += 1;
        }
        assert_eq!(sum_samples, total, "tv{v:02} total samples");
        if all_hash {
            exact_hashes.push(v);
        }
        if matches!(v, 2 | 3 | 4) {
            // SILK-only vectors must be bit-exact.
            assert!(all_hash, "tv{v:02} must have exact PCM hash");
        }
    }
    assert_eq!(total_packets, 20075, "total official packets");
    // Vectors 02/03/04 are SILK-only and must match exactly.
    for v in [2usize, 3, 4] {
        assert!(exact_hashes.contains(&v));
    }
    println!("exact hash vectors: {:?}", exact_hashes);
}

#[test]
fn loss_fec_gain_stream() {
    let packets = read_packets("tests/data/loss_fec_gain.packets");
    let actions = std::fs::read("tests/data/loss_fec_gain.actions").unwrap();
    let ref_data = std::fs::read("tests/data/loss_fec_gain_ref.pcm").unwrap();
    let mut ref_records: Vec<Vec<i16>> = Vec::new();
    {
        let mut p = 0usize;
        while p + 4 <= ref_data.len() {
            let samples = u32::from_le_bytes([
                ref_data[p],
                ref_data[p + 1],
                ref_data[p + 2],
                ref_data[p + 3],
            ]) as usize;
            p += 4;
            let nbytes = samples * 2 * 2; // stereo i16, samples per channel
            let mut rec = Vec::with_capacity(samples * 2);
            for k in 0..samples * 2 {
                let off = p + 2 * k;
                rec.push(i16::from_le_bytes([ref_data[off], ref_data[off + 1]]));
            }
            p += nbytes;
            ref_records.push(rec);
        }
    }
    assert_eq!(ref_records.len(), 24);

    let mut dec = OpusDecoder::new(48000, 2).unwrap();
    dec.set_gain(512).unwrap();
    let mut pkt_idx = 0usize;
    let mut rec_idx = 0usize;
    let mut last_duration = 0usize;
    let mut max_diff = 0i32;
    for (ai, &action) in actions.iter().enumerate() {
        if action == 3 {
            dec.reset();
            last_duration = 0;
            continue;
        }
        let pkt = &packets[pkt_idx];
        pkt_idx += 1;
        let parsed = parse_packet(pkt, false).unwrap();
        let pkt_duration = parsed.total_samples_48k();
        let out: Vec<i16> = match action {
            0 => {
                let mut out = vec![0i16; 5760 * 2];
                let n = dec
                    .decode(pkt, &mut out, false)
                    .unwrap_or_else(|e| panic!("action {ai} decode error {e:?}"));
                out.truncate(n * 2);
                out
            }
            1 => {
                let h = last_duration;
                let mut out = vec![0i16; h * 2];
                let n = dec.decode_loss(&mut out, h).unwrap();
                assert_eq!(n, h);
                out
            }
            2 => {
                let h = pkt_duration;
                let mut out = vec![0i16; h * 2];
                let n = dec.decode(pkt, &mut out, true).unwrap();
                assert_eq!(n, h);
                out
            }
            4 => {
                let h = last_duration;
                let mut out = vec![0i16; h * 2];
                let n = dec.decode(pkt, &mut out, true).unwrap();
                assert_eq!(n, h);
                out
            }
            5 => {
                let h = (2 * pkt_duration).min(5760);
                let mut out = vec![0i16; h * 2];
                let n = dec.decode(pkt, &mut out, true).unwrap();
                assert_eq!(n, h);
                out
            }
            6 => {
                let u = 120usize; // 2.5ms at 48k
                let h = ((pkt_duration / 2) / u) * u;
                let mut out = vec![0i16; h * 2];
                let n = dec.decode(pkt, &mut out, true).unwrap();
                assert_eq!(n, h);
                out
            }
            other => panic!("unknown action {other}"),
        };
        let nframes = out.len() / 2;
        last_duration = nframes;
        let expected = &ref_records[rec_idx];
        assert_eq!(
            nframes,
            expected.len() / 2,
            "action {ai} record {rec_idx} length mismatch"
        );
        let mut rec_max_diff = 0i32;
        for (k, (&a, &b)) in out.iter().zip(expected.iter()).enumerate() {
            let diff = (a as i32 - b as i32).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if diff > rec_max_diff {
                rec_max_diff = diff;
            }
            assert!(
                diff <= 64,
                "action {ai} rec {rec_idx} sample {k}: got {a} expected {b} (diff {diff})"
            );
        }
        // SILK-only and plain SILK outputs are bit-exact; CELT normal decode
        // is within 1; CELT concealment/transition output is within a few
        // LSBs (floating point LPC sensitivity).
        if matches!(
            rec_idx,
            0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 13 | 14 | 15 | 16 | 18 | 19 | 20 | 23
        ) {
            assert_eq!(rec_max_diff, 0, "rec {rec_idx} should be bit-exact");
        } else if matches!(rec_idx, 9 | 10 | 17 | 21) {
            assert!(
                rec_max_diff <= 1,
                "rec {rec_idx} CELT decode diff {rec_max_diff}"
            );
        }
        rec_idx += 1;
    }
    assert_eq!(pkt_idx, packets.len());
    assert_eq!(rec_idx, ref_records.len());
    println!("loss_fec_gain max sample diff: {max_diff}");
}

#[test]
fn public_api_error_handling() {
    assert!(matches!(OpusDecoder::new(44100, 2), Err(Error::BadArg)));
    assert!(matches!(OpusDecoder::new(48000, 3), Err(Error::BadArg)));
    assert!(matches!(OpusDecoder::new(48000, 0), Err(Error::BadArg)));
    let mut dec = OpusDecoder::new(48000, 2).unwrap();
    assert_eq!(dec.set_gain(-32769), Err(Error::BadArg));
    assert_eq!(dec.set_gain(32768), Err(Error::BadArg));
    assert_eq!(dec.gain(), 0);
    assert_eq!(dec.set_gain(-32768), Ok(()));
    assert_eq!(dec.set_gain(32767), Ok(()));
    // Buffer too small.
    let packets = read_packets("tests/data/packets/tv01.bin");
    let mut small = vec![0i16; 2];
    assert_eq!(
        dec.decode(&packets[0], &mut small, false),
        Err(Error::BufferTooSmall)
    );
    // Invalid packet leaves state unchanged (code 2 with a missing length
    // field).
    let bad = [0x0au8];
    let mut out = vec![0i16; 5760 * 2];
    assert_eq!(dec.decode(&bad, &mut out, false), Err(Error::InvalidPacket));
}

#[test]
fn output_rates_channels_and_formats() {
    // Use a handful of SILK-only packets (tv02) and CELT packets (tv01).
    // Final range is independent of output rate and channel count.
    for (v, count) in [(2usize, 6usize), (1usize, 6usize)] {
        let packets = read_packets(&format!("tests/data/packets/tv{:02}.bin", v));
        let (refs, _) = parse_ref(&format!("tests/data/testvector{:02}.ref", v));
        for &rate in &[8000u32, 12000, 16000, 24000, 48000] {
            for &ch in &[1usize, 2] {
                for format in 0..2 {
                    let mut dec = OpusDecoder::new(rate, ch).unwrap();
                    let max_frames = (rate as usize * 120) / 1000;
                    for i in 0..count {
                        let pkt = &packets[i];
                        let parsed = parse_packet(pkt, false).unwrap();
                        let expected_frames = parsed.total_samples_48k() * rate as usize / 48000;
                        if format == 0 {
                            let mut out = vec![0f32; max_frames * ch];
                            let n = dec.decode_float(pkt, &mut out, false).unwrap();
                            assert_eq!(n, expected_frames, "tv{v:02} rate {rate} ch {ch} pkt {i}");
                        } else {
                            let mut out = vec![0i16; max_frames * ch];
                            let n = dec.decode(pkt, &mut out, false).unwrap();
                            assert_eq!(n, expected_frames, "tv{v:02} rate {rate} ch {ch} pkt {i}");
                        }
                        assert_eq!(
                            dec.last_range(),
                            refs[i].range,
                            "tv{v:02} rate {rate} ch {ch} pkt {i} range"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn packet_has_fec_check() {
    use av_opus::packet_has_fec;
    // CELT packet: never has FEC.
    let packets = read_packets("tests/data/packets/tv01.bin");
    assert_eq!(packet_has_fec(&packets[0], 2).unwrap(), false);
    // 20 ms SILK frame: k = 1 -> flags 0x40 (bit 6) mono, 0x10 (bit 4) stereo.
    // Build a code 0 SILK 20ms packet: TOC config 1 => 0x08.
    let pkt = [0x08u8, 0x40, 0, 0, 0];
    assert_eq!(packet_has_fec(&pkt, 1).unwrap(), true);
    assert_eq!(packet_has_fec(&pkt, 2).unwrap(), false);
    let pkt = [0x08u8, 0x50, 0, 0, 0];
    assert_eq!(packet_has_fec(&pkt, 1).unwrap(), true);
    assert_eq!(packet_has_fec(&pkt, 2).unwrap(), true);
    let pkt = [0x08u8, 0x10, 0, 0, 0];
    assert_eq!(packet_has_fec(&pkt, 1).unwrap(), false);
    assert_eq!(packet_has_fec(&pkt, 2).unwrap(), false);
}

#[test]
fn silk_vectors_through_opus_decoder_exact() {
    for v in [2usize, 3, 4] {
        let packets = read_packets(&format!("tests/data/packets/tv{:02}.bin", v));
        let (refs, total) = parse_ref(&format!("tests/data/testvector{:02}.ref", v));
        let mut dec = OpusDecoder::new(48000, 2).unwrap();
        let mut out = vec![0i16; 5760 * 2];
        let mut sum = 0usize;
        for (i, (pkt, r)) in packets.iter().zip(refs.iter()).enumerate() {
            let n = dec.decode(pkt, &mut out, false).unwrap();
            assert_eq!(n, r.samples, "tv{v:02} pkt {i}");
            assert_eq!(dec.last_range(), r.range, "tv{v:02} pkt {i} range");
            assert_eq!(fnv1a16(&out[..n * 2]), r.hash, "tv{v:02} pkt {i} hash");
            sum += n;
        }
        assert_eq!(sum, total);
    }
}

#[test]
fn qext_short_through_opus_decoder() {
    let packets = read_packets("tests/data/qext_short.packets");
    let pcm = std::fs::read("tests/data/qext_short_ref.pcm").unwrap();
    let mut refs: Vec<Vec<i16>> = Vec::new();
    let mut at = 0usize;
    while at < pcm.len() {
        let n = u32::from_le_bytes([pcm[at], pcm[at + 1], pcm[at + 2], pcm[at + 3]]) as usize;
        at += 4;
        let mut rec = Vec::with_capacity(n);
        for _ in 0..n {
            rec.push(i16::from_le_bytes([pcm[at], pcm[at + 1]]));
            at += 2;
        }
        refs.push(rec);
    }
    assert_eq!(packets.len(), refs.len());
    assert_eq!(packets.len(), 201);

    // Per-packet reference ranges from QEXT-enabled libopus.
    let ref_text = std::fs::read_to_string("tests/data/qext_short.ref").unwrap();
    let mut ref_ranges: Vec<u32> = Vec::new();
    let mut ref_total = 0usize;
    for line in ref_text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        if parts[0] == "pkt" {
            let range_pos = parts.iter().position(|&p| p == "range").unwrap();
            ref_ranges.push(u32::from_str_radix(parts[range_pos + 1], 16).unwrap());
        } else if parts[0] == "total" {
            ref_total = parts[1].parse().unwrap();
        }
    }
    assert_eq!(ref_ranges.len(), 201);

    let mut dec = OpusDecoder::new(48000, 1).unwrap();
    dec.set_ignore_extensions(false);
    let mut out = vec![0i16; 120];
    let mut sum_samples = 0usize;
    for (i, (pkt, expected)) in packets.iter().zip(refs.iter()).enumerate() {
        let n = dec.decode(pkt, &mut out, false).unwrap();
        assert_eq!(n, 120, "qext packet {i}");
        assert_eq!(
            dec.last_range(),
            ref_ranges[i],
            "qext packet {i} final range (got {:08x}, want {:08x})",
            dec.last_range(),
            ref_ranges[i]
        );
        for (k, (&got, &want)) in out.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got as i32 - want as i32).abs() <= 1,
                "qext packet {i} sample {k}: got {got} want {want}"
            );
        }
        sum_samples += n;
    }
    assert_eq!(sum_samples, ref_total);
    println!(
        "qext_short: {} packets decoded, {} final ranges matched",
        packets.len(),
        ref_ranges.len()
    );

    // With extensions ignored (the default), the same packets decode as base
    // CELT audio only.
    let mut base = OpusDecoder::new(48000, 1).unwrap();
    let n = base.decode(&packets[0], &mut out, false).unwrap();
    assert_eq!(n, 120);
}

#[test]
fn public_decode_overflow_guards() {
    let mut dec = OpusDecoder::new(48000, 2).unwrap();
    let huge_samples = (usize::MAX / 2 / 120 + 1) * 120;
    let mut out_f = [0.0f32; 2];
    let mut out_i = [0i16; 2];
    assert_eq!(
        dec.decode_loss_float(&mut out_f, huge_samples),
        Err(Error::BufferTooSmall)
    );
    assert_eq!(
        dec.decode_loss(&mut out_i, huge_samples),
        Err(Error::BufferTooSmall)
    );
    assert!(dec.decode(&[], &mut out_i, false).is_err());
}

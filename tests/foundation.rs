use av_opus::{parse_extensions, parse_packet, Error, Extension, RangeDecoder};

fn hex_decode(s: &str) -> Vec<u8> {
    if s.is_empty() {
        return Vec::new();
    }
    assert!(s.len() % 2 == 0, "odd hex: {s}");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn packet_reference_corpus() {
    let text = std::fs::read_to_string("tests/data/packet_reference.txt").unwrap();
    let mut checked = 0;
    for (lineno, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(' ').collect();
        let self_delimited = match parts[0] {
            "p" => false,
            "s" => true,
            other => panic!("bad prefix {other} at line {lineno}"),
        };
        let bytes = hex_decode(parts[1]);
        let result = parse_packet(&bytes, self_delimited);
        if parts[2] == "err" {
            assert!(
                result.is_err(),
                "expected error at line {}: {}",
                lineno + 1,
                line
            );
            assert_eq!(result.unwrap_err(), Error::InvalidPacket);
        } else {
            assert_eq!(parts[2], "ok");
            let info = result.unwrap_or_else(|e| {
                panic!("unexpected err {:?} at line {}: {}", e, lineno + 1, line)
            });
            let toc: u8 = parts[3].parse().unwrap();
            let payload_offset: usize = parts[4].parse().unwrap();
            let frame_count: usize = parts[5].parse().unwrap();
            assert_eq!(info.toc, toc, "toc line {}", lineno + 1);
            assert_eq!(
                info.payload_offset,
                payload_offset,
                "payload offset line {}",
                lineno + 1
            );
            assert_eq!(info.frame_count, frame_count, "count line {}", lineno + 1);
            let sizes_start = if self_delimited {
                let packet_size: usize = parts[6].parse().unwrap();
                let padding_size: usize = parts[7].parse().unwrap();
                assert_eq!(
                    info.packet_size,
                    packet_size,
                    "packet size line {}",
                    lineno + 1
                );
                assert_eq!(
                    info.padding_size,
                    padding_size,
                    "padding size line {}",
                    lineno + 1
                );
                8
            } else {
                assert_eq!(
                    info.packet_size,
                    bytes.len(),
                    "regular packet size line {}",
                    lineno + 1
                );
                6
            };
            let sizes: Vec<usize> = parts[sizes_start..]
                .iter()
                .map(|s| s.parse().unwrap())
                .collect();
            assert_eq!(info.frame_sizes, sizes, "sizes line {}", lineno + 1);
            let sum: usize = sizes.iter().sum();
            assert_eq!(
                info.padding_offset,
                payload_offset + sum,
                "padding offset line {}",
                lineno + 1
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 8000);
}

#[test]
fn packet_worked_cases_and_extra_cases() {
    assert!(parse_packet(&[], false).is_err());
    assert!(parse_packet(&[], true).is_err());
    {
        let p = parse_packet(&[0x08], false).unwrap();
        assert_eq!(p.frame_sizes, vec![0]);
    }
    assert!(parse_packet(&[0x08], true).is_err());
    {
        let p = parse_packet(&[0x08, 0x00, 0xAA], true).unwrap();
        assert_eq!(p.frame_sizes, vec![0]);
        assert_eq!(p.packet_size, 2);
    }
    assert!(parse_packet(&[0x09, 0xAA], false).is_err());
    {
        let p = parse_packet(&[0x09, 0x01, 0xAA, 0xAA, 0xAA], true).unwrap();
        assert_eq!(p.frame_sizes, vec![1, 1]);
        assert_eq!(p.packet_size, 4);
    }
    assert!(parse_packet(&[0x0a], false).is_err());
    {
        let p = parse_packet(&[0x0a, 0x00], false).unwrap();
        assert_eq!(p.frame_sizes, vec![0, 0]);
    }
    assert!(parse_packet(&[0x0a, 0x01], false).is_err());
    assert!(parse_packet(&[0x0a, 0xfc], false).is_err());
    assert!(parse_packet(&[0x0b], false).is_err());
    assert!(parse_packet(&[0x0b, 0x00], false).is_err());
    assert!(parse_packet(&[0x0b, 0x07], false).is_err());
    assert!(parse_packet(&[0x0b, 0x02, 1, 2, 3], false).is_err());
    {
        let p = parse_packet(&[0x0b, 0x41, 0x01, 0xAA, 0x00], false).unwrap();
        assert_eq!(p.frame_sizes, vec![1]);
        assert_eq!(p.payload_offset, 3);
        assert_eq!(p.padding_size, 1);
    }
    assert!(parse_packet(&[0x0b, 0x41, 0xff], false).is_err());
    {
        let p = parse_packet(&[0x0b, 0x82, 0x01, 0xAA, 0xAA, 0xAA], false).unwrap();
        assert_eq!(p.frame_sizes, vec![1, 2]);
        assert_eq!(p.payload_offset, 3);
    }

    let mut p = vec![0x08u8];
    p.resize(1276, 0);
    assert!(parse_packet(&p, false).is_ok());
    p.resize(1277, 0);
    assert!(parse_packet(&p, false).is_err());

    let mut p = vec![0x09u8];
    p.resize(2551, 0);
    assert!(parse_packet(&p, false).is_ok());
    p.resize(2553, 0);
    assert!(parse_packet(&p, false).is_err());

    let mut p = vec![0x0b, 0x41, 0xff, 0x00];
    p.resize(4 + 254, 0xAA);
    let info = parse_packet(&p, false).unwrap();
    assert_eq!(info.padding_size, 254);
    assert_eq!(info.frame_sizes, vec![0]);
    let mut p = vec![0x0b, 0x41, 0xff, 0x01];
    p.resize(4 + 255, 0xBB);
    let info = parse_packet(&p, false).unwrap();
    assert_eq!(info.padding_size, 255);
    assert_eq!(info.frame_sizes, vec![0]);

    let p = vec![(16u8 << 3) | 3, 48];
    let info = parse_packet(&p, false).unwrap();
    assert_eq!(info.frame_count, 48);
    let p = vec![(16u8 << 3) | 3, 49];
    assert!(parse_packet(&p, false).is_err());
}

#[test]
fn range_seed_golden_files() {
    for path in ["tests/data/range_seed1.txt", "tests/data/range_seed7.txt"] {
        let text = std::fs::read_to_string(path).unwrap();
        let mut ops: Vec<Vec<String>> = Vec::new();
        let mut data: Vec<u8> = Vec::new();
        for line in text.lines() {
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split(' ').collect();
            if parts[0] == "data" {
                data = hex_decode(parts[1]);
            } else if parts[0] != "seed" {
                ops.push(parts.iter().map(|s| s.to_string()).collect());
            }
        }
        assert_eq!(data.len(), 4096, "{path}");
        let mut rd = RangeDecoder::new(&data);
        for op in &ops {
            match op[0].as_str() {
                "u" => {
                    let ft: u32 = op[1].parse().unwrap();
                    let expected: u32 = op[2].parse().unwrap();
                    assert_eq!(rd.decode_uint(ft), expected, "{path} op {:?}", op);
                }
                "b" => {
                    let n: u32 = op[1].parse().unwrap();
                    let expected: u32 = op[2].parse().unwrap();
                    assert_eq!(rd.bits(n), expected, "{path} op {:?}", op);
                }
                "i" => {
                    let expected: u32 = op[1].parse().unwrap();
                    let got = rd.decode_icdf(&[2, 1, 0], 2);
                    assert_eq!(got, expected, "{path} op {:?}", op);
                }
                "l" => {
                    let f0: u32 = op[1].parse().unwrap();
                    let decay: u32 = op[2].parse().unwrap();
                    let expected: i32 = op[3].parse().unwrap();
                    assert_eq!(rd.decode_laplace(f0, decay), expected, "{path} op {:?}", op);
                }
                other => panic!("unknown op {other}"),
            }
        }
        assert!(!rd.error(), "{path}: range decoder error flag set");
    }
}

#[test]
fn range_worked_trace() {
    // range-coder.md section 11.
    let data = [0x5au8, 0xc3, 0x91, 0xe6, 0x78, 0x02];
    let mut rd = RangeDecoder::new(&data);
    assert_eq!(rd.range(), 2147483648);
    assert_eq!(rd.value(), 1386100492);
    assert_eq!(rd.tell(), 1);
    assert_eq!(rd.tell_frac(), 8);

    assert_eq!(rd.decode_bit(1), 0);
    assert_eq!(rd.range(), 1073741824);
    assert_eq!(rd.value(), 312358668);
    assert_eq!(rd.tell(), 2);
    assert_eq!(rd.tell_frac(), 16);

    assert_eq!(rd.decode_icdf(&[25, 23, 2, 0], 5), 2);
    assert_eq!(rd.range(), 704643072);
    assert_eq!(rd.value(), 245249804);
    assert_eq!(rd.tell(), 3);
    assert_eq!(rd.tell_frac(), 21);

    assert_eq!(rd.decode_uint(6), 3);
    assert_eq!(rd.range(), 117440512);
    assert_eq!(rd.value(), 10368780);
    assert_eq!(rd.tell(), 6);
    assert_eq!(rd.tell_frac(), 42);

    assert_eq!(rd.bits(3), 2);
    assert_eq!(rd.range(), 117440512);
    assert_eq!(rd.value(), 10368780);
    assert_eq!(rd.tell(), 9);
    assert_eq!(rd.tell_frac(), 66);

    assert_eq!(rd.decode_laplace(9216, 8128), -4);
    assert_eq!(rd.range(), 664272896);
    assert_eq!(rd.value(), 656084163);
    assert_eq!(rd.tell(), 14);
    assert_eq!(rd.tell_frac(), 110);

    assert_eq!(rd.decode_uint(1000), 12);
    assert_eq!(rd.range(), 680215296);
    assert_eq!(rd.value(), 624583166);
    assert_eq!(rd.tell(), 24);
    assert_eq!(rd.tell_frac(), 190);

    assert_eq!(rd.decode_bit(3), 0);
    assert_eq!(rd.range(), 595188384);
    assert_eq!(rd.value(), 539556254);
    assert_eq!(rd.tell(), 24);
    assert_eq!(rd.tell_frac(), 191);
}

#[test]
fn range_empty_frame_and_tell_invariant() {
    let mut rd = RangeDecoder::new(&[]);
    assert_eq!(rd.range(), 1u32 << 31);
    assert_eq!(rd.value(), (1u32 << 31) - 1);
    assert_eq!(rd.tell(), 1);
    assert_eq!(rd.tell_frac(), 8);
    assert_eq!(rd.decode_bit(1), 0);
    assert_eq!(rd.tell(), (rd.tell_frac() + 7) / 8);

    let data: Vec<u8> = (0..64).map(|i| (i * 37 + 11) as u8).collect();
    let mut rd = RangeDecoder::new(&data);
    for i in 0..100 {
        match i % 4 {
            0 => {
                rd.decode_uint(3 + (i as u32 % 250));
            }
            1 => {
                rd.bits((i % 8) as u32);
            }
            2 => {
                rd.decode_icdf(&[2, 1, 0], 2);
            }
            _ => {
                rd.decode_laplace(9216, 8128);
            }
        }
        assert_eq!(rd.tell(), (rd.tell_frac() + 7) / 8);
        assert!(rd.range() > (1u32 << 23));
        assert!(rd.value() < rd.range());
    }
}

#[test]
fn special_forms_match_general_decoder() {
    // Use a pseudo-random byte buffer and check that the special forms give
    // the same result and final state as the general interval decoder.
    let data: Vec<u8> = (0..128).map(|i| ((i * 97 + 13) & 0xff) as u8).collect();

    // Bit(logp) vs general two-symbol distribution {ft-1, 1}.
    for logp in 1..=8u32 {
        let mut a = RangeDecoder::new(&data);
        let mut b = RangeDecoder::new(&data);
        for _ in 0..50 {
            let bit = a.decode_bit(logp);
            let ft = 1u32 << logp;
            let got = b.decode_symbol(&[ft - 1, 1]);
            assert_eq!(bit, got);
            assert_eq!(a.range(), b.range());
            assert_eq!(a.value(), b.value());
        }
    }

    // ICDF vs general frequencies.
    let icdf = [2u32, 1, 0]; // ft=4 frequencies {2,1,1}
    for _ in 0..20 {
        let mut a = RangeDecoder::new(&data);
        let mut b = RangeDecoder::new(&data);
        for _ in 0..50 {
            let x = a.decode_icdf(&icdf, 2);
            let y = b.decode_symbol(&[2, 1, 1]);
            assert_eq!(x, y);
            assert_eq!(a.range(), b.range());
            assert_eq!(a.value(), b.value());
        }
    }
}

#[test]
fn triangular_and_step_closed_forms() {
    for q in (0..=64).step_by(2) {
        let h = q / 2;
        let ft = (h + 1) * (h + 1);
        // Build expected intervals by search.
        for fs in 0..ft {
            let mut k = 0u32;
            loop {
                let fl = if k <= h {
                    k * (k + 1) / 2
                } else {
                    (h + 1) * (h + 1) - (q + 1 - k) * (q + 2 - k) / 2
                };
                let freq = (k + 1).min(q + 1 - k);
                if fs >= fl && fs < fl + freq {
                    break;
                }
                k += 1;
            }
            // closed form
            let got = if fs < (h * (h + 1)) / 2 {
                ((av_opus::range::isqrt((8 * fs + 1) as u64) as u32) - 1) / 2
            } else {
                let t = (h + 1) * (h + 1) - fs - 1;
                (2 * (q + 1) - av_opus::range::isqrt((8 * t + 1) as u64) as u32) / 2
            };
            assert_eq!(got, k, "q={q} fs={fs}");
        }
        // Step distribution
        let ft2 = 3 * (h + 1) + h;
        for fs in 0..ft2 {
            let mut k = 0u32;
            loop {
                let fl = if k <= h {
                    3 * k
                } else {
                    3 * (h + 1) + (k - h - 1)
                };
                let freq = if k <= h { 3 } else { 1 };
                if fs >= fl && fs < fl + freq {
                    break;
                }
                k += 1;
            }
            let got = if fs < 3 * (h + 1) {
                fs / 3
            } else {
                h + 1 + (fs - 3 * (h + 1))
            };
            assert_eq!(got, k, "step q={q} fs={fs}");
        }
    }
}

#[test]
fn overlapping_front_and_back_reads() {
    for len in [1usize, 2] {
        let data: Vec<u8> = (0..len as u8)
            .map(|x| x.wrapping_mul(73).wrapping_add(5))
            .collect();
        let mut a = RangeDecoder::new(&data);
        let mut b = RangeDecoder::new(&data);
        for _ in 0..20 {
            let x = a.decode_bit(1);
            assert_eq!(x, b.decode_bit(1));
            let y = a.bits(2);
            assert_eq!(y, b.bits(2));
            assert_eq!(a.range(), b.range());
            assert_eq!(a.value(), b.value());
        }
        // Raw bits still match a plain LSB-first bit reader over the frame.
        let mut c = RangeDecoder::new(&data);
        let mut expected = 0u32;
        let mut bitpos = 0usize;
        for _ in 0..8 {
            let byte_index = len - 1 - (bitpos / 8);
            let bit = (data[byte_index] >> (bitpos % 8)) & 1;
            expected |= (bit as u32) << (bitpos % 8);
            bitpos += 1;
        }
        assert_eq!(c.bits(8.min(8 * len as u32)), expected);
    }
}

#[test]
fn range_shrink_and_skip() {
    let data: Vec<u8> = (0..16).map(|i| i as u8 * 7 + 3).collect();
    let mut rd = RangeDecoder::new(&data);
    let rgn = rd.range();
    let rng_before = rd.range();
    let _ = rgn;
    rd.shrink(8);
    assert_eq!(rd.storage(), 8);
    assert_eq!(rd.range(), rng_before);
    // Raw bits now come from the new end.
    let mut expected_rd = RangeDecoder::new(&data[..8]);
    // Different range state, but we can check raw bit value using a fresh decoder.
    let x = rd.bits(8);
    let y = expected_rd.bits(8);
    assert_eq!(x, y);

    let mut rd = RangeDecoder::new(&data);
    rd.skip_to_end();
    assert_eq!(rd.tell(), 8 * 16);
}

#[test]
fn extension_reference_corpus() {
    let text = std::fs::read_to_string("tests/data/extension_reference.txt").unwrap();
    let mut checked = 0;
    for (lineno, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(' ').collect();
        let status = parts[0];
        let f: usize = parts[1].parse().unwrap();
        let padding = hex_decode(parts[2]);

        // Parse expected extensions from the piece after '|'.
        let bar = line.find('|').unwrap();
        let rest = line[bar + 1..].trim();
        let (ext_part, _count) = match rest.find(';') {
            Some(i) => (rest[..i].trim(), Some(rest[i + 1..].trim())),
            None => (rest, None),
        };
        let mut expected: Vec<Extension> = Vec::new();
        if !ext_part.is_empty() {
            for item in ext_part.split(',') {
                let fields: Vec<&str> = item.split(':').collect();
                assert_eq!(fields.len(), 3, "line {}: {}", lineno + 1, line);
                expected.push(Extension {
                    frame: fields[0].parse().unwrap(),
                    id: fields[1].parse().unwrap(),
                    payload: hex_decode(fields[2]),
                });
            }
        }

        let res = parse_extensions(&padding, f, None);
        if status == "ok" {
            assert!(res.error.is_none(), "line {}: {:?}", lineno + 1, res);
            assert_eq!(res.extensions, expected, "line {}", lineno + 1);
        } else {
            assert_eq!(status, "bad");
            let code: i32 = parts[3].parse().unwrap();
            assert_eq!(res.error, Some(code), "line {}: {:?}", lineno + 1, res);
            assert_eq!(res.extensions, expected, "line {} partial", lineno + 1);
        }
        checked += 1;
    }
    assert_eq!(checked, 571);
}

#[test]
fn extension_worked_cases_and_limits() {
    let cases: &[(usize, &str, Result<Vec<(usize, u8, &str)>, i32>)] = &[
        (1, "4102aabb", Ok(vec![(0, 32, "aabb")])),
        (1, "40aabb", Ok(vec![(0, 32, "aabb")])),
        (1, "4103aabb", Err(-4)),
        (1, "0606", Ok(vec![(0, 3, "")])),
        (1, "07110722", Ok(vec![(0, 3, "11"), (0, 3, "22")])),
        (1, "0206", Err(-4)),
        (2, "0206", Ok(vec![(1, 3, "")])),
        (3, "030206", Ok(vec![(2, 3, "")])),
        (1, "010600ff", Ok(vec![(0, 3, "")])),
        (3, "0604", Ok(vec![(0, 3, ""), (1, 3, ""), (2, 3, "")])),
        (
            2,
            "071105220 8",
            Ok(vec![(0, 3, "11"), (1, 3, "22"), (0, 4, "")]),
        ),
        (2, "4101aa04bbcc", Ok(vec![(0, 32, "aa"), (1, 32, "bbcc")])),
        (
            2,
            "4101aa071104bbcc22",
            Ok(vec![
                (0, 32, "aa"),
                (0, 3, "11"),
                (1, 32, "bbcc"),
                (1, 3, "22"),
            ]),
        ),
        (2, "4101aa0501bb", Ok(vec![(0, 32, "aa"), (1, 32, "bb")])),
    ];
    for (f, hex, expected) in cases {
        let pad = hex_decode(&hex.replace(' ', ""));
        let res = parse_extensions(&pad, *f, None);
        match expected {
            Ok(exts) => {
                assert!(res.error.is_none(), "{} -> {:?}", hex, res);
                let want: Vec<Extension> = exts
                    .iter()
                    .map(|(fr, id, pl)| Extension {
                        frame: *fr,
                        id: *id,
                        payload: hex_decode(pl),
                    })
                    .collect();
                assert_eq!(res.extensions, want);
            }
            Err(code) => {
                assert_eq!(res.error, Some(*code), "{} -> {:?}", hex, res);
            }
        }
    }

    // Padding id 0 with L=1 skips one byte; L=0 stops.
    let res = parse_extensions(&hex_decode("0106"), 1, None);
    assert!(res.error.is_none());
    assert_eq!(res.extensions.len(), 1);
    let res = parse_extensions(&hex_decode("0006"), 1, None);
    assert!(res.error.is_none());
    assert_eq!(res.extensions.len(), 0);
    // Separator increment 0 does not start a new group.
    let res = parse_extensions(&hex_decode("0603000804"), 2, None);
    assert!(res.error.is_none());
    assert_eq!(res.extensions.len(), 4);
    // Frame limit X below F: stops when separator reaches X.
    let res = parse_extensions(&hex_decode("060206"), 3, Some(1));
    assert!(res.error.is_none());
    assert_eq!(res.extensions.len(), 1);
    // Repeat with frame limit consumes bytes but does not report later frames.
    let res = parse_extensions(&hex_decode("0604"), 3, Some(1));
    assert!(res.error.is_none());
    assert_eq!(res.extensions.len(), 1);
}

#[test]
fn packet_query_helpers() {
    use av_opus::packet::{packet_get_nb_frames, samples_per_frame_48k};
    // samples per frame table (packet-framing.md section 2).
    let expected = [
        480, 960, 1920, 2880, // SILK NB
        480, 960, 1920, 2880, // SILK MB
        480, 960, 1920, 2880, // SILK WB
        480, 960, 480, 960, // hybrid SWB/FB
        120, 240, 480, 960, // CELT NB
        120, 240, 480, 960, // CELT WB
        120, 240, 480, 960, // CELT SWB
        120, 240, 480, 960, // CELT FB
    ];
    for (config, &spf) in expected.iter().enumerate() {
        assert_eq!(samples_per_frame_48k(config as u8), spf, "config {config}");
    }
    // Frame count query.
    assert_eq!(packet_get_nb_frames(&[]).unwrap_err(), Error::InvalidPacket);
    assert_eq!(packet_get_nb_frames(&[0x08]).unwrap(), 1);
    assert_eq!(packet_get_nb_frames(&[0x09]).unwrap(), 2);
    assert_eq!(packet_get_nb_frames(&[0x0a]).unwrap(), 2);
    assert_eq!(
        packet_get_nb_frames(&[0x0b]).unwrap_err(),
        Error::InvalidPacket
    );
    // Does not reject M=0.
    assert_eq!(packet_get_nb_frames(&[0x0b, 0x00]).unwrap(), 0);
    assert_eq!(packet_get_nb_frames(&[0x0b, 0x05]).unwrap(), 5);
}

#[test]
fn decode_symbol_256_matches_general() {
    let data: Vec<u8> = (0..128).map(|i| (i * 97 + 13) as u8).collect();
    let tables: [[u32; 9]; 4] = [
        [26, 230, 0, 0, 0, 0, 0, 0, 0],
        [24, 74, 148, 10, 0, 0, 0, 0, 0],
        [1, 1, 2, 34, 183, 32, 1, 1, 1],
        [53, 53, 150, 0, 0, 0, 0, 0, 0],
    ];
    for table in &tables {
        let freqs: Vec<u32> = table.iter().copied().filter(|&f| f != 0).collect();
        assert_eq!(freqs.iter().sum::<u32>(), 256);
        let mut a = RangeDecoder::new(&data);
        let mut b = RangeDecoder::new(&data);
        for _ in 0..40 {
            let x = a.decode_symbol(&freqs);
            let y = b.decode_symbol_256(&freqs);
            assert_eq!(x, y);
            assert_eq!(a.range(), b.range());
            assert_eq!(a.value(), b.value());
            assert_eq!(a.tell_frac(), b.tell_frac());
        }
    }
}

#[test]
fn range_decoder_boundary_guards() {
    let data: Vec<u8> = (0..64).map(|i| (i * 73 + 19) as u8).collect();
    let mut rd = RangeDecoder::new(&data);
    assert!(rd.decode_triangular(256) <= 256);
    assert!(rd.decode_triangular(258) <= 258);
    assert!(rd.decode_step(8318) <= 8318);
    assert!(rd.decode_step(8320) <= 8320);

    let mut rd = RangeDecoder::new(&data);
    assert_eq!(rd.decode_symbol(&[]), 0);
    assert!(rd.error());

    let mut rd = RangeDecoder::new(&data);
    let _ = rd.decode_icdf_u8(&[], 8);
    assert!(rd.error());

    let mut rd = RangeDecoder::new(&data);
    let _ = rd.decode_icdf_u8(&[0], 32);
    assert!(rd.error());

    let mut rd = RangeDecoder::new(&data);
    let _ = rd.decode_icdf(&[], 15);
    assert!(rd.error());

    let mut rd = RangeDecoder::new(&data);
    let _ = rd.bits(32);

    let mut rd = RangeDecoder::new(&data);
    assert_eq!(rd.bits(33), 0);
    assert!(rd.error());
}

#[test]
fn extension_parser_rejects_too_many_frames() {
    // Padding that would otherwise emit one extension per frame; F is capped
    // at 48 by the specification, so this must fail without allocating 50k
    // Extension values.
    let res = parse_extensions(&[0x06, 0x04], 50_000, None);
    assert!(res.extensions.is_empty());
    assert_eq!(res.error, Some(av_opus::error::EXTENSIONS_BAD));
}

#[test]
fn packet_info_accessors_are_bounds_safe() {
    use av_opus::PacketInfo;
    let bad = PacketInfo {
        toc: 0,
        config: 0,
        stereo: false,
        code: 0,
        frame_count: usize::MAX,
        frame_sizes: vec![2, 2],
        payload_offset: usize::MAX - 1,
        padding_offset: usize::MAX,
        padding_size: 10_000,
        packet_size: 0,
    };
    assert!(bad.padding(&[0u8; 4]).is_empty());
    assert!(bad.frames(&[0u8; 4]).is_empty());

    let partial = PacketInfo {
        toc: 0,
        config: 0,
        stereo: false,
        code: 0,
        frame_count: 2,
        frame_sizes: vec![2, 100],
        payload_offset: 0,
        padding_offset: 0,
        padding_size: 0,
        packet_size: 0,
    };
    let frames = partial.frames(&[0u8; 4]);
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].len(), 2);
}

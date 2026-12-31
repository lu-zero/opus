use av_opus::softclip::soft_clip;

fn floats(line: &str) -> Vec<f32> {
    line.split_whitespace()
        .map(|s| s.parse::<f32>().unwrap())
        .collect()
}

#[test]
fn softclip_reference_corpus() {
    let text = std::fs::read_to_string("tests/data/softclip_reference.txt").unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    let mut blocks = 0;
    while i < lines.len() {
        if lines[i].is_empty() {
            i += 1;
            continue;
        }
        let header: Vec<&str> = lines[i].split_whitespace().collect();
        assert_eq!(header[0], "c");
        let channels: usize = header[1].parse().unwrap();
        assert_eq!(header[2], "n");
        let frames: usize = header[3].parse().unwrap();
        assert_eq!(header[4], "mem");
        let mut memory: Vec<f32> = header[5..].iter().map(|s| s.parse().unwrap()).collect();
        assert!(memory.len() >= channels);
        let mut input = floats(lines[i + 1]);
        let expected = floats(lines[i + 2]);
        assert_eq!(input.len(), channels * frames);
        assert_eq!(expected.len(), channels * frames);
        soft_clip(&mut input, channels, frames, &mut memory);
        for k in 0..input.len() {
            let diff = (input[k] - expected[k]).abs();
            assert!(
                diff <= 2e-6,
                "block {} sample {}: got {} expected {} (diff {})",
                blocks,
                k,
                input[k],
                expected[k],
                diff
            );
        }
        blocks += 1;
        i += 3;
    }
    assert_eq!(blocks, 12);
}

#[test]
fn softclip_spec_examples() {
    // soft-clip.md section 4 table.
    let cases: &[(&[f32], f32, &[f32], f32)] = &[
        (
            &[0.5, 1.5, 0.5, -0.5],
            0.0,
            &[0.444444, 1.0, 0.444444, -0.5],
            0.0,
        ),
        (
            &[0.5, 1.0, 1.5, -0.5],
            0.0,
            &[0.472222, 0.777778, 1.0, -0.5],
            0.0,
        ),
        (&[-0.5, -2.0], 0.0, &[-0.4375, -1.0], 0.25),
        (&[-0.5, 0.5], 0.25, &[-0.4375, 0.5], 0.0),
    ];
    for (input, a_before, expected, a_after) in cases {
        let mut x = input.to_vec();
        let n = x.len();
        let mut mem = vec![*a_before];
        soft_clip(&mut x, 1, n, &mut mem);
        for (got, want) in x.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 2e-6, "got {got} want {want}");
        }
        assert!(
            (mem[0] - a_after).abs() < 2e-6,
            "mem {} want {}",
            mem[0],
            a_after
        );
    }
}

#[test]
fn softclip_edge_cases() {
    // n < 1 or no channels: nothing done.
    let mut x = vec![2.0f32];
    let mut mem = vec![0.25f32];
    soft_clip(&mut x, 1, 0, &mut mem);
    assert_eq!(x, vec![2.0]);
    assert_eq!(mem, vec![0.25]);
    soft_clip(&mut x, 0, 1, &mut mem);
    assert_eq!(x, vec![2.0]);

    // Clamp input to -2..2.
    let mut x = vec![10.0f32, -10.0];
    let mut mem = vec![0.0f32];
    soft_clip(&mut x, 1, 2, &mut mem);
    assert!(x[0] <= 1.0 && x[0] >= -1.0);
    assert!(x[1] <= 1.0 && x[1] >= -1.0);
}

#[test]
fn float_to_i16_rounding() {
    use av_opus::softclip::float_to_i16;
    assert_eq!(float_to_i16(0.0), 0);
    assert_eq!(float_to_i16(1.0), 32767);
    assert_eq!(float_to_i16(-1.0), -32768);
    assert_eq!(float_to_i16(2.0), 32767);
    assert_eq!(float_to_i16(-2.0), -32768);
    // Ties to even.
    // 0.5 / 32768 -> 0.5 -> 0 (even)
    assert_eq!(float_to_i16(0.5 / 32768.0), 0);
    assert_eq!(float_to_i16(1.5 / 32768.0), 2);
    assert_eq!(float_to_i16(2.5 / 32768.0), 2);
    assert_eq!(float_to_i16(3.5 / 32768.0), 4);
    assert_eq!(float_to_i16(-0.5 / 32768.0), 0);
    assert_eq!(float_to_i16(-1.5 / 32768.0), -2);
}

#[test]
fn softclip_overflow_is_ignored() {
    let mut samples = [0.0f32; 4];
    let mut memory = [0.0f32; 2];
    soft_clip(&mut samples, 2, usize::MAX, &mut memory);
    assert_eq!(samples, [0.0; 4]);
}

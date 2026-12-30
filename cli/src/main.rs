//! `opus-tool`: analysis and decoding commands for the pure-Rust Opus decoder.

mod mka;
mod wav;

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, ErrorKind, Write};
use std::path::PathBuf;

use opus::decoder::MAX_FRAME_SAMPLES;
use opus::packet::{Bandwidth, FrameDuration, Mode, Packet};
use opus::MultistreamDecoder;
use winnow_args::{Args, Subcommand};

use crate::mka::MkaReader;
use crate::wav::WavWriter;

/// Analysis and decoding tools for the pure-Rust Opus decoder.
#[derive(Args, Debug)]
#[arg(name = "opus-tool", version, arg_required_else_help)]
struct Cli {
    #[arg(subcommand)]
    command: Command,
}

/// What to do with the input.
#[derive(Subcommand, Debug)]
enum Command {
    /// Print stream information from a Matroska Opus file.
    Info(Info),
    /// Print one line of metadata for each Opus packet in a Matroska file.
    Packets(Packets),
    /// Inspect a single raw Opus packet from a file or a hex string.
    Inspect(Inspect),
    /// Decode a Matroska Opus file to a RIFF/WAVE PCM16 file.
    Decode(Decode),
    /// Decode and print per-packet metadata plus a PCM hash.
    Compare(Compare),
    /// List the extensions carried in the Opus padding area.
    Extensions(Extensions),
    /// Decode the DRED (deep redundancy) payloads of a Matroska Opus file.
    Dred(Dred),
}

/// Arguments for `info`.
#[derive(Args, Debug)]
struct Info {
    /// Matroska (.mka) file to inspect.
    #[arg(positional, value_name = "FILE")]
    file: PathBuf,
}

/// Arguments for `packets`.
#[derive(Args, Debug)]
struct Packets {
    /// Matroska (.mka) file to analyze.
    #[arg(positional, value_name = "FILE")]
    file: PathBuf,
}

/// Arguments for `inspect`.
#[derive(Args, Debug)]
struct Inspect {
    /// File holding one raw Opus packet.
    #[arg(
        positional,
        value_name = "FILE",
        required_unless("--hex"),
        conflicts("--hex")
    )]
    file: Option<PathBuf>,
    /// The packet as a hex string instead of a file, e.g. "fc 00 01".
    #[arg(long, value_name = "HEX")]
    hex: Option<String>,
}

/// Arguments for `decode`.
#[derive(Args, Debug)]
struct Decode {
    /// Matroska (.mka) file to decode.
    #[arg(positional, value_name = "FILE")]
    file: PathBuf,
    /// Output RIFF/WAVE file (PCM16).
    #[arg(short, long, value_name = "OUT.wav")]
    output: PathBuf,
    /// Output sample rate: 8000, 12000, 16000, 24000 or 48000.
    #[arg(long, default = "48000", value_name = "HZ")]
    rate: u32,
}

/// Arguments for `compare`.
#[derive(Args, Debug)]
struct Compare {
    /// Matroska (.mka) file to decode.
    #[arg(positional, value_name = "FILE")]
    file: PathBuf,
}

/// Arguments for `extensions`.
#[derive(Args, Debug)]
struct Extensions {
    /// Matroska (.mka) file to analyze.
    #[arg(positional, value_name = "FILE")]
    file: PathBuf,
}

/// Arguments for `dred`.
#[derive(Args, Debug)]
struct Dred {
    /// Matroska (.mka) file to analyze.
    #[arg(positional, value_name = "FILE")]
    file: PathBuf,
}

fn main() {
    let cli = Cli::parse();
    if let Err(error) = run(cli) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn Error>> {
    match cli.command {
        Command::Info(args) => info(args),
        Command::Packets(args) => packets(args),
        Command::Inspect(args) => inspect(args),
        Command::Decode(args) => decode(args),
        Command::Compare(args) => compare(args),
        Command::Extensions(args) => extensions(args),
        Command::Dred(args) => dred(args),
    }
}

/// Print stream information and the aggregate packet duration.
fn info(args: Info) -> Result<(), Box<dyn Error>> {
    let mut reader = MkaReader::open(&args.file)?;
    let stream = reader.info().clone();

    let mut packets = 0u64;
    let mut bytes = 0u64;
    let mut samples = 0u64;
    let mut invalid = 0u64;
    let mut extensions = 0u64;
    let mut bad_extensions = 0u64;
    let mut extension_ids: BTreeMap<u8, u64> = BTreeMap::new();

    while let Some(data) = reader.next_packet()? {
        packets += 1;
        bytes += data.len() as u64;
        match Packet::parse(&data) {
            Ok(packet) => {
                samples += packet.duration_48k() as u64;
                let mut iter = packet.extensions();
                loop {
                    match iter.next_ext() {
                        Ok(Some(ext)) => {
                            extensions += 1;
                            *extension_ids.entry(ext.id).or_insert(0) += 1;
                        }
                        Ok(None) => break,
                        Err(_) => {
                            bad_extensions += 1;
                            break;
                        }
                    }
                }
            }
            Err(error) => {
                invalid += 1;
                if invalid <= 5 {
                    eprintln!("packet {packets}: {error}");
                }
            }
        }
    }

    println!("file: {}", args.file.display());
    println!("codec: opus");
    println!("channels: {}", stream.channels);
    println!("pre-skip: {} samples", stream.pre_skip);
    println!("input rate: {} Hz", stream.input_rate);
    println!(
        "output gain: {} ({} dB)",
        stream.gain,
        stream.gain as f64 / 256.0
    );
    println!("mapping family: {}", stream.mapping_family);
    if stream.mapping_family != 0 {
        println!(
            "streams: {} ({} coupled)",
            stream.stream_count, stream.coupled_count
        );
    }
    println!("packets: {packets} ({bytes} bytes)");
    println!(
        "duration: {samples} samples @ 48 kHz ({})",
        format_time(samples)
    );
    println!("extensions: {extensions}");
    if !extension_ids.is_empty() {
        let ids: Vec<String> = extension_ids
            .iter()
            .map(|(id, n)| format!("{id}:{n}"))
            .collect();
        println!("extension ids: {}", ids.join(" "));
    }
    if bad_extensions > 0 {
        println!("invalid extension areas: {bad_extensions}");
    }
    if invalid > 0 {
        println!("invalid packets: {invalid}");
    }
    Ok(())
}

/// Print one metadata line per Opus packet.
fn packets(args: Packets) -> Result<(), Box<dyn Error>> {
    let mut reader = MkaReader::open(&args.file)?;
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut index = 0usize;
    let mut invalid = 0usize;
    while let Some(data) = reader.next_packet()? {
        let line = match Packet::parse(&data) {
            Ok(packet) => packet_line(index, data.len(), &packet),
            Err(error) => {
                invalid += 1;
                format!("{index}: size={} error: {error}", data.len())
            }
        };
        if let Err(error) = writeln!(out, "{line}") {
            if error.kind() == ErrorKind::BrokenPipe {
                return Ok(());
            }
            return Err(error.into());
        }
        index += 1;
    }
    if invalid > 0 {
        eprintln!("{invalid} of {index} packets could not be parsed");
    }
    Ok(())
}

/// Inspect one raw packet, with payload offsets.
fn inspect(args: Inspect) -> Result<(), Box<dyn Error>> {
    let data = match (args.file, args.hex) {
        (Some(path), None) => std::fs::read(path)?,
        (None, Some(hex)) => parse_hex(&hex)?,
        _ => return Err("give exactly one of FILE or --hex".into()),
    };
    let packet = match Packet::parse(&data) {
        Ok(packet) => packet,
        Err(error) => {
            return Err(format!("not a valid Opus packet ({} bytes): {error}", data.len()).into())
        }
    };

    println!("size: {} bytes", data.len());
    println!(
        "toc: 0x{:02x} (config={}, stereo={}, code={})",
        packet.toc().byte(),
        packet.toc().config(),
        packet.stereo(),
        packet.code()
    );
    println!("mode: {}", mode_name(packet.mode()));
    println!(
        "bandwidth: {} ({} Hz)",
        bandwidth_name(packet.bandwidth()),
        packet.bandwidth().sample_rate()
    );
    println!(
        "frame duration: {} ({} samples @ 48 kHz)",
        millis(frame_x10(packet.frame_duration())),
        packet.frame_duration().samples_48k()
    );
    println!("frames: {}", packet.len());
    println!("payload offset: {}", packet.payload_offset());
    let mut offset = packet.payload_offset();
    for (index, frame) in packet.frames().iter().enumerate() {
        println!("  frame {index}: offset {offset}, size {}", frame.len());
        offset += frame.len();
    }
    println!(
        "padding: {} bytes at offset {offset} ({:02x?})",
        packet.padding(),
        packet.padding_data()
    );
    let mut iter = packet.extensions();
    loop {
        match iter.next_ext() {
            Ok(Some(ext)) => println!(
                "  extension: frame {} id {} len {} data {:02x?}",
                ext.frame,
                ext.id,
                ext.data.len(),
                ext.data
            ),
            Ok(None) => break,
            Err(error) => {
                println!("  extension error: {error}");
                break;
            }
        }
    }
    println!(
        "duration: {} samples @ 48 kHz ({})",
        packet.duration_48k(),
        millis(packet_x10(packet.duration_48k()))
    );
    Ok(())
}

/// Decode to a PCM16 WAV file, keeping whatever was decoded before an error.
fn decode(args: Decode) -> Result<(), Box<dyn Error>> {
    let mut reader = MkaReader::open(&args.file)?;
    let stream = reader.info().clone();
    let channels = stream.channels as usize;
    if channels != 1 && channels != 2 {
        return Err(format!(
            "the decoder handles mono or stereo only, this stream has {channels} channels"
        )
        .into());
    }

    let rate = args.rate;
    let mut decoder = MultistreamDecoder::new(&stream.head, rate).map_err(|e| {
        format!(
            "cannot decode mapping family {}: {e}",
            stream.mapping_family
        )
    })?;
    let mut wav = WavWriter::new(File::create(&args.output)?, rate, channels as u16)?;
    let mut pcm = vec![0i16; MAX_FRAME_SAMPLES * channels];

    let mut skip = stream.pre_skip as usize;
    let mut index = 0usize;
    let mut decoded = 0usize;
    let mut written = 0usize;
    let mut failure = None;

    while let Some(data) = reader.next_packet()? {
        match catch_decode(|| decoder.decode(&data, &mut pcm)) {
            Ok(samples) => {
                let start = skip.min(samples);
                skip -= start;
                wav.write_samples(&pcm[start * channels..samples * channels])?;
                written += samples - start;
                decoded += 1;
            }
            Err(error) => {
                failure = Some((index, error));
                break;
            }
        }
        index += 1;
    }
    wav.finish()?;

    let summary = format!(
        "{decoded} packets decoded, {written} samples ({:.3} s) written to {}",
        written as f64 / rate as f64,
        args.output.display()
    );
    match failure {
        Some((index, error)) => {
            Err(format!("decode stopped at packet {index}: {error}; {summary}").into())
        }
        None => {
            eprintln!("{summary}");
            Ok(())
        }
    }
}

/// Decode every packet and print its metadata and PCM hash.
fn compare(args: Compare) -> Result<(), Box<dyn Error>> {
    let mut reader = MkaReader::open(&args.file)?;
    let stream = reader.info().clone();
    let channels = stream.channels as usize;
    if channels != 1 && channels != 2 {
        return Err(format!(
            "the decoder handles mono or stereo only, this stream has {channels} channels"
        )
        .into());
    }

    let mut decoder = MultistreamDecoder::new(&stream.head, 48_000).map_err(|e| {
        format!(
            "cannot decode mapping family {}: {e}",
            stream.mapping_family
        )
    })?;
    let mut pcm = vec![0f32; MAX_FRAME_SAMPLES * channels];
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut index = 0usize;
    let mut decoded = 0usize;
    let mut errors = 0usize;
    while let Some(data) = reader.next_packet()? {
        let mut stop = false;
        let line = match Packet::parse(&data) {
            Ok(packet) => {
                let mut line = format!(
                    "pkt {index} size={} frames={} spf={} mode={} bw={} ch={} samples={}",
                    data.len(),
                    packet.len(),
                    packet.frame_duration().samples_48k(),
                    mode_name(packet.mode()),
                    bandwidth_name(packet.bandwidth()),
                    if packet.stereo() { 2 } else { 1 },
                    packet.duration_48k()
                );
                match catch_decode(|| decoder.decode_float(&data, &mut pcm)) {
                    Ok(samples) => {
                        decoded += 1;
                        line.push_str(&format!(
                            " hash={:016x}",
                            pcm_hash(&pcm[..samples * channels])
                        ));
                    }
                    Err(error) => {
                        errors += 1;
                        stop = matches!(&error, DecodeFailure::Panic(_));
                        line.push_str(&format!(" error=\"{error}\""));
                    }
                }
                line
            }
            Err(error) => {
                errors += 1;
                format!("pkt {index} size={} error=\"{error}\"", data.len())
            }
        };
        if let Err(error) = writeln!(out, "{line}") {
            if error.kind() == ErrorKind::BrokenPipe {
                return Ok(());
            }
            return Err(error.into());
        }
        index += 1;
        if stop {
            break;
        }
    }
    eprintln!("{index} packets, {decoded} decoded, {errors} errors");
    Ok(())
}

/// One-line packet description shared by `packets` and `inspect`.
fn packet_line(index: usize, size: usize, packet: &Packet) -> String {
    let sizes: Vec<String> = packet
        .frames()
        .iter()
        .map(|frame| frame.len().to_string())
        .collect();
    format!(
        "{index}: size={size} toc=0x{:02x} config={} mode={} bandwidth={} frame_duration={} stereo={} code={} frames={} frame_sizes={} padding={} duration={}",
        packet.toc().byte(),
        packet.toc().config(),
        mode_name(packet.mode()),
        bandwidth_name(packet.bandwidth()),
        millis(frame_x10(packet.frame_duration())),
        packet.stereo(),
        packet.code(),
        packet.len(),
        sizes.join(","),
        packet.padding(),
        millis(packet_x10(packet.duration_48k())),
    )
    + &extension_summary(packet)
}

/// Compact description of the extensions in a packet, e.g. ` extensions=2(124,126)`.
fn extension_summary(packet: &Packet) -> String {
    let mut ids = Vec::new();
    let mut iter = packet.extensions();
    loop {
        match iter.next_ext() {
            Ok(Some(ext)) => ids.push(ext.id),
            Ok(None) => break,
            Err(_) => return " extensions=invalid".to_string(),
        }
    }
    if ids.is_empty() {
        String::new()
    } else {
        let ids: Vec<String> = ids.iter().map(|id| id.to_string()).collect();
        format!(" extensions={}({})", ids.len(), ids.join(","))
    }
}

/// List every extension in the stream with a per-ID summary.
fn extensions(args: Extensions) -> Result<(), Box<dyn Error>> {
    let mut reader = MkaReader::open(&args.file)?;
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut packet_index = 0usize;
    let mut total = 0usize;
    let mut by_id: BTreeMap<u8, usize> = BTreeMap::new();
    let mut invalid = 0usize;

    while let Some(data) = reader.next_packet()? {
        let packet = match Packet::parse(&data) {
            Ok(packet) => packet,
            Err(error) => {
                invalid += 1;
                writeln!(out, "{packet_index}: bad packet: {error}")?;
                packet_index += 1;
                continue;
            }
        };
        let mut iter = packet.extensions();
        loop {
            match iter.next_ext() {
                Ok(Some(ext)) => {
                    total += 1;
                    *by_id.entry(ext.id).or_insert(0) += 1;
                    writeln!(
                        out,
                        "{packet_index}: frame {} id {}{} len {} data {:02x?}",
                        ext.frame,
                        ext.id,
                        extension_name(ext.id),
                        ext.data.len(),
                        ext.data
                    )?;
                }
                Ok(None) => break,
                Err(error) => {
                    invalid += 1;
                    writeln!(out, "{packet_index}: bad extension area: {error}")?;
                    break;
                }
            }
        }
        packet_index += 1;
    }
    out.flush()?;

    eprintln!("{total} extensions in {packet_index} packets");
    if !by_id.is_empty() {
        let ids: Vec<String> = by_id
            .iter()
            .map(|(id, n)| format!("{id}:{n}{}", extension_name(*id)))
            .collect();
        eprintln!("by id: {}", ids.join(" "));
    }
    if invalid > 0 {
        eprintln!("{invalid} invalid extension areas");
    }
    Ok(())
}

/// Name of an extension ID assigned in libopus, if any.
fn extension_name(id: u8) -> &'static str {
    match id {
        124 => " (QEXT)",
        126 => " (DRED)",
        _ => "",
    }
}

/// Decode DRED payloads (extension ID 126) to their RDOVAE state/latents.
fn dred(args: Dred) -> Result<(), Box<dyn Error>> {
    let mut reader = MkaReader::open(&args.file)?;
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut index = 0usize;
    let mut found = 0usize;
    let mut errors = 0usize;

    while let Some(data) = reader.next_packet()? {
        let packet = match Packet::parse(&data) {
            Ok(packet) => packet,
            Err(_) => {
                index += 1;
                continue;
            }
        };
        let mut iter = packet.extensions();
        loop {
            match iter.find(opus::dred::DRED_EXTENSION_ID) {
                Ok(Some(ext)) => match opus::dred::parse(ext.data) {
                    Ok(dred) => {
                        found += 1;
                        writeln!(
                            out,
                            "{index}: frame {} offset {} (2.5 ms) latents {} state_hash {:016x} latent_hash {:016x}",
                            ext.frame,
                            dred.offset,
                            dred.nb_latents,
                            hash_f32(&dred.state),
                            hash_f32(&dred.latents[..dred.nb_latents].concat()),
                        )?;
                    }
                    Err(error) => {
                        errors += 1;
                        writeln!(out, "{index}: frame {} DRED error: {error}", ext.frame)?;
                    }
                },
                Ok(None) => break,
                Err(error) => {
                    errors += 1;
                    writeln!(out, "{index}: extension error: {error}")?;
                    break;
                }
            }
        }
        index += 1;
    }
    out.flush()?;
    eprintln!("{found} DRED payloads in {index} packets ({errors} errors)");
    Ok(())
}

/// FNV-1a over the bit patterns of the values.
fn hash_f32(values: &[f32]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::SILK => "SILK",
        Mode::HYBRID => "HYBRID",
        Mode::CELT => "CELT",
    }
}

fn bandwidth_name(bandwidth: Bandwidth) -> &'static str {
    match bandwidth {
        Bandwidth::Narrow => "narrow",
        Bandwidth::Medium => "medium",
        Bandwidth::Wide => "wide",
        Bandwidth::SuperWide => "superwide",
        Bandwidth::Full => "full",
    }
}

/// Frame duration in tenths of a millisecond.
fn frame_x10(duration: FrameDuration) -> u32 {
    duration.millis_x10()
}

/// Packet duration in tenths of a millisecond.
fn packet_x10(samples_48k: usize) -> u32 {
    samples_48k as u32 * 10 / 48
}

/// Format tenths of a millisecond as `20ms` or `2.5ms`.
fn millis(x10: u32) -> String {
    if x10 % 10 == 0 {
        format!("{}ms", x10 / 10)
    } else {
        format!("{}.{}ms", x10 / 10, x10 % 10)
    }
}

/// Format 48 kHz samples as seconds and a clock reading.
fn format_time(samples_48k: u64) -> String {
    let seconds = samples_48k as f64 / 48_000.0;
    let millis = (samples_48k + 24) / 48;
    let hours = millis / 3_600_000;
    let minutes = millis / 60_000 % 60;
    let secs = millis / 1000 % 60;
    let frac = millis % 1000;
    format!("{seconds:.3} s [{hours:02}:{minutes:02}:{secs:02}.{frac:03}]")
}

/// FNV-1a over the PCM16 quantization of the samples.
fn pcm_hash(samples: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32768.0).round() as i16 as u16;
        hash ^= value as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Why a packet could not be decoded.
enum DecodeFailure {
    /// The decoder returned an error.
    Error(String),
    /// The decoder panicked on a path it has not implemented yet.
    Panic(String),
}

impl std::fmt::Display for DecodeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeFailure::Error(message) => f.write_str(message),
            DecodeFailure::Panic(message) => write!(f, "decoder panic: {message}"),
        }
    }
}

/// Run one decoder call, turning a panic of the WIP decoder into a value.
fn catch_decode<T>(decode: impl FnOnce() -> opus::Result<T>) -> Result<T, DecodeFailure> {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode));
    std::panic::set_hook(previous);
    match result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(DecodeFailure::Error(error.to_string())),
        Err(payload) => Err(DecodeFailure::Panic(panic_message(payload.as_ref()))),
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| message.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string())
}

/// Parse a hex string, ignoring whitespace, commas and underscores.
fn parse_hex(input: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut digits: String = input
        .chars()
        .filter(|c| !c.is_whitespace() && *c != ',' && *c != '_')
        .collect();
    if let Some(rest) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        digits = rest.to_string();
    }
    if digits.len() % 2 != 0 {
        return Err("hex string has an odd number of digits".into());
    }
    let mut out = Vec::with_capacity(digits.len() / 2);
    let bytes = digits.as_bytes();
    for pair in bytes.chunks(2) {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex digit `{}`", pair[0] as char))?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| format!("invalid hex digit `{}`", pair[1] as char))?;
        out.push((hi * 16 + lo) as u8);
    }
    Ok(out)
}

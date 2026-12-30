//! Generate the DRED audio-recovery model blob from the libopus reference
//! model sources.
//!
//! The blob is not committed: the model data comes from a separate download
//! (see `docs/DRED.md`) and is loaded at runtime by
//! [`opus::dred::DredAudioModel::load`].
//!
//! Usage:
//!
//! ```sh
//! cargo run --example gen_dred_audio_weights -- \
//!     --dnn-dir /tmp/dred/libopus/dnn --out /tmp/dred-audio/model.bin
//! ```
//!
//! The generator parses the C array definitions in the generated model
//! sources (`fargan_data.c`, `plc_data.c`, `pitchdnn_data.c`) and the fixed
//! LPCNet tables (`lpcnet_tables.c`), keeping only the arrays the reference
//! `init_fargan`/`init_plcmodel`/`init_pitchdnn` functions actually wire into
//! a layer. It writes the format documented in `src/dred/audio_model.rs`.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Blob magic, shared with `src/dred/audio_model.rs`.
const MAGIC: &[u8; 8] = b"DREDAUD1";
const VERSION: u32 = 1;

const KIND_F32: u8 = 0;
const KIND_I8: u8 = 1;
const KIND_I32: u8 = 2;
const KIND_U16: u8 = 3;

#[derive(Clone)]
enum Values {
    F32(Vec<f32>),
    I8(Vec<i8>),
    I32(Vec<i32>),
    U16(Vec<u16>),
}

impl Values {
    fn kind(&self) -> u8 {
        match self {
            Values::F32(_) => KIND_F32,
            Values::I8(_) => KIND_I8,
            Values::I32(_) => KIND_I32,
            Values::U16(_) => KIND_U16,
        }
    }

    fn len(&self) -> usize {
        match self {
            Values::F32(v) => v.len(),
            Values::I8(v) => v.len(),
            Values::I32(v) => v.len(),
            Values::U16(v) => v.len(),
        }
    }

    fn push_to(&self, out: &mut Vec<u8>) {
        match self {
            Values::F32(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            Values::I8(v) => v.iter().for_each(|x| out.push(*x as u8)),
            Values::I32(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
            Values::U16(v) => v
                .iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        }
    }
}

struct CArmy {
    name: String,
    values: Values,
}

fn args() -> Result<(PathBuf, PathBuf), String> {
    let mut dnn_dir = None;
    let mut out = None;
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--dnn-dir" => dnn_dir = it.next().map(PathBuf::from),
            "--out" => out = it.next().map(PathBuf::from),
            "-h" | "--help" => {
                return Err("usage: gen_dred_audio_weights --dnn-dir <dir> --out <blob>".into())
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    match (dnn_dir, out) {
        (Some(d), Some(o)) => Ok((d, o)),
        _ => Err("usage: gen_dred_audio_weights --dnn-dir <dir> --out <blob>".into()),
    }
}

/// Parse one C numeric literal (float or int) into an `f64`.
fn parse_number(token: &str) -> Result<f64, String> {
    let t = token.trim().trim_end_matches(['f', 'F']);
    t.parse::<f64>()
        .map_err(|_| format!("cannot parse C number {token:?}"))
}

/// Find the `}` matching the `{` at `open`.
fn matching_brace(text: &str, open: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut i = open;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn split_top_level_numbers(body: &str) -> Vec<&str> {
    body.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "}")
        .collect()
}

/// Collect every `const <type> <name>[...] = { ... };` definition in `text`.
fn parse_c_arrays(text: &str) -> Result<Vec<CArmy>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("const ") {
        let start = pos + rel;
        // Only accept definitions at the start of a line (after optional
        // "static "), so function-local declarations are skipped.
        let line_start = text[..start].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let prefix = &text[line_start..start];
        if !(prefix.is_empty() || prefix == "static " || prefix == "extern ") {
            pos = start + 6;
            continue;
        }
        let mut p = start + "const ".len();
        let rest = &text[p..];
        let ty_end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let ty = &rest[..ty_end];
        p += ty_end;
        let rest = text[p..].trim_start();
        p = text.len() - rest.len();
        let name_end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let name = &rest[..name_end];
        p += name_end;
        let rest = text[p..].trim_start();
        p = text.len() - rest.len();
        if !rest.starts_with('[') {
            pos = start + 6;
            continue;
        }
        let Some(close) = rest.find(']') else { break };
        let rest2 = rest[close + 1..].trim_start();
        // Ignore forward declarations without an initializer.
        if !rest2.starts_with('=') {
            pos = start + 6;
            continue;
        }
        let after_eq = rest2[1..].trim_start();
        if !after_eq.starts_with('{') {
            pos = start + 6;
            continue;
        }
        let brace = text.len() - after_eq.len();
        let Some(end) = matching_brace(text, brace) else {
            return Err(format!("unterminated array {name}"));
        };
        let body = &text[brace + 1..end];
        let values = match ty {
            "float" => Values::F32(
                split_top_level_numbers(body)
                    .into_iter()
                    .map(|t| parse_number(t).map(|v| v as f32))
                    .collect::<Result<_, _>>()?,
            ),
            "opus_int8" => Values::I8(
                split_top_level_numbers(body)
                    .into_iter()
                    .map(|t| parse_number(t).map(|v| v as i8))
                    .collect::<Result<_, _>>()?,
            ),
            "opus_int16" => Values::U16(
                split_top_level_numbers(body)
                    .into_iter()
                    .map(|t| parse_number(t).map(|v| v as u16))
                    .collect::<Result<_, _>>()?,
            ),
            "int" | "opus_int32" => Values::I32(
                split_top_level_numbers(body)
                    .into_iter()
                    .map(|t| parse_number(t).map(|v| v as i32))
                    .collect::<Result<_, _>>()?,
            ),
            "kiss_twiddle_cpx" => {
                // `{r, i}` pairs flattened to interleaved floats.
                let mut v = Vec::new();
                for part in split_top_level_numbers(body) {
                    let part = part.trim().trim_start_matches('{').trim_end_matches('}');
                    for tok in part.split(',') {
                        if !tok.trim().is_empty() {
                            v.push(parse_number(tok)? as f32);
                        }
                    }
                }
                Values::F32(v)
            }
            _ => {
                // kiss_fft_state and anything else: handled separately.
                pos = end + 1;
                continue;
            }
        };
        out.push(CArmy {
            name: name.to_string(),
            values,
        });
        pos = end + 1;
    }
    Ok(out)
}

/// Every string literal inside calls to `linear_init(`/`conv2d_init(` in
/// `text`: the arrays the reference model actually references.
fn referenced_weight_names(text: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for needle in ["linear_init(", "conv2d_init("] {
        let mut pos = 0;
        while let Some(rel) = text[pos..].find(needle) {
            let open = pos + rel + needle.len();
            let Some(close) = text[open..].find(')') else {
                break;
            };
            let call = &text[open..open + close];
            let mut rest = call;
            while let Some(q) = rest.find('"') {
                let after = &rest[q + 1..];
                let Some(q2) = after.find('"') else { break };
                names.insert(after[..q2].to_string());
                rest = &after[q2 + 1..];
            }
            pos = open + close;
        }
    }
    names
}

fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gen_dred_audio_weights: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let (dnn_dir, out_path) = args()?;

    let model_files = ["fargan_data.c", "plc_data.c", "pitchdnn_data.c"];
    let mut arrays: BTreeMap<String, Values> = BTreeMap::new();
    let mut referenced = BTreeSet::new();
    for file in model_files {
        let text = read(&dnn_dir.join(file))?;
        referenced.extend(referenced_weight_names(&text));
        for army in parse_c_arrays(&text)? {
            if arrays.insert(army.name.clone(), army.values).is_some() {
                return Err(format!("duplicate array {}", army.name));
            }
        }
    }

    // The LPCNet tables: window, DCT and the 320-point radix 5/4/4/4 FFT.
    let tables_text = read(&dnn_dir.join("lpcnet_tables.c"))?;
    let mut tables: BTreeMap<String, Values> = BTreeMap::new();
    for army in parse_c_arrays(&tables_text)? {
        tables.insert(army.name.clone(), army.values);
    }
    // The FFT factors live in the `kiss_fft_state` initializer.
    let factors_pos = tables_text
        .find("/* factors */")
        .ok_or("kiss_fft_state factors not found")?;
    let brace = tables_text[..factors_pos]
        .rfind('{')
        .ok_or("kiss_fft_state factors brace not found")?;
    let end = matching_brace(&tables_text, brace).ok_or("unterminated factors")?;
    let factors: Vec<i32> = split_top_level_numbers(&tables_text[brace + 1..end])
        .into_iter()
        .map(|t| parse_number(t).map(|v| v as i32))
        .collect::<Result<_, _>>()?;
    tables.insert("fft_factors".into(), Values::I32(factors));

    let mut keep: BTreeMap<String, Values> = BTreeMap::new();
    for name in &referenced {
        let values = arrays
            .get(name)
            .ok_or_else(|| format!("referenced array {name} not found in model data"))?;
        keep.insert(name.clone(), values.clone());
    }
    // The reference build is compiled with DISABLE_DEBUG_FLOAT, so the
    // float copy of a quantized layer is not in the binary and `compute_linear`
    // runs the int8 kernel with the per-output scale. Drop the float weights
    // of layers that also have an int8 representation.
    let have_int8: BTreeSet<String> = keep
        .keys()
        .filter_map(|n| n.strip_suffix("_weights_int8").map(str::to_string))
        .collect();
    keep.retain(|name, _| {
        if let Some(prefix) = name.strip_suffix("_weights_float") {
            if have_int8.contains(prefix) {
                return false;
            }
        }
        true
    });
    for (name, values) in tables {
        keep.insert(name, values);
    }

    let mut blob = Vec::new();
    blob.extend_from_slice(MAGIC);
    blob.extend_from_slice(&VERSION.to_le_bytes());
    blob.extend_from_slice(&(keep.len() as u32).to_le_bytes());
    for (name, values) in &keep {
        let name = name.as_bytes();
        if name.len() > u8::MAX as usize {
            return Err("record name too long".into());
        }
        blob.push(values.kind());
        blob.push(name.len() as u8);
        blob.extend_from_slice(name);
        blob.extend_from_slice(&(values.len() as u32).to_le_bytes());
        values.push_to(&mut blob);
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    fs::write(&out_path, &blob).map_err(|e| format!("{}: {e}", out_path.display()))?;

    let mut summary = String::new();
    let _ = writeln!(
        summary,
        "wrote {} records, {} bytes to {}",
        keep.len(),
        blob.len(),
        out_path.display()
    );
    let mut int8 = 0usize;
    let mut f32_bytes = 0usize;
    for (name, v) in &keep {
        match v {
            Values::I8(x) => int8 += x.len(),
            Values::F32(x) => {
                let _ = name;
                f32_bytes += x.len() * 4;
            }
            _ => {}
        }
    }
    let _ = writeln!(summary, "  int8 values: {int8}, float32 bytes: {f32_bytes}");
    print!("{summary}");
    Ok(())
}

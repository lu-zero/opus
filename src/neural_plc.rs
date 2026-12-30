//! Neural packet-loss concealment, feature analysis and FARGAN synthesis.
//!
//! The DSP in this module is available without model weights.  Network
//! objects are constructed explicitly from a user-supplied [`WeightFile`];
//! consequently a decoder which does not have weights can still use the
//! analysis routines and the DRED payload decoder.

use core::fmt;
use std::collections::VecDeque;

use crate::dred::DredModel;
use crate::nn::{Activation, ConvolutionTime, Dense, Linear, NnError, RecurrentUnit, WeightFile};

/// Number of samples in one 16 kHz analysis/concealment block.
pub const ANALYSIS_BLOCK: usize = 160;
/// Number of prediction-error values produced for one block.
pub const PREDICTION_ERROR_VALUES: usize = 36;
/// Number of values in a feature vector.
pub const FEATURE_VALUES: usize = 20;

/// Band edges in 50 Hz bins.
pub const BAND_EDGES: [usize; 18] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 136, 160,
];
/// Band gain corrections.
pub const BAND_GAIN_CORRECTION: [f64; 18] = [
    0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.666667, 0.5, 0.5, 0.5, 0.333333, 0.25, 0.25, 0.2,
    0.166667, 0.173913,
];

/// A complex spectral value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Squared magnitude.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Multiply by the conjugate of `other`.
    pub fn times_conj(self, other: Self) -> Self {
        Self {
            re: self.re * other.re + self.im * other.im,
            im: self.im * other.re - self.re * other.im,
        }
    }
}

/// Return the 320-point analysis window.  The first 160 entries are W[n],
/// and the second half is its mirror image.
pub fn analysis_window() -> [f64; 320] {
    let mut w = [0.0f64; 320];
    for n in 0..160 {
        let x = (n as f64 + 0.5) / 320.0;
        let s = (core::f64::consts::PI * x).sin();
        w[n] = (core::f64::consts::FRAC_PI_2 * s * s).sin();
        w[319 - n] = w[n];
    }
    w
}

/// Return the 18 by 18 cepstral cosine table Q.
pub fn cepstral_cosine_table() -> [[f64; 18]; 18] {
    let mut q = [[0.0f64; 18]; 18];
    for j in 0..18 {
        for i in 0..18 {
            let mut v = (2.0f64 / 18.0).sqrt()
                * (core::f64::consts::PI * i as f64 * (j as f64 + 0.5) / 18.0).cos();
            if i == 0 {
                v *= 0.5f64.sqrt();
            }
            q[j][i] = v;
        }
    }
    q
}

/// Distribute 160 bin values into the 18 bands, including the endpoint
/// doubling specified for spectra.
pub fn band_sums(values: &[f64; 160]) -> [f64; 18] {
    let mut sums = [0.0f64; 18];
    for b in 0..17 {
        let start = BAND_EDGES[b];
        let width = BAND_EDGES[b + 1] - start;
        for j in 0..width {
            let value = values[start + j];
            let fraction = j as f64 / width as f64;
            sums[b] += (1.0 - fraction) * value;
            sums[b + 1] += fraction * value;
        }
    }
    sums[0] *= 2.0;
    sums[17] *= 2.0;
    sums
}

/// Interpolate 18 band energies to bins 0..160 without endpoint doubling.
pub fn interpolate_bands(bands: &[f64; 18]) -> [f64; 161] {
    let mut out = [0.0f64; 161];
    for b in 0..17 {
        let start = BAND_EDGES[b];
        let width = BAND_EDGES[b + 1] - start;
        for j in 0..width {
            let fraction = j as f64 / width as f64;
            out[start + j] = (1.0 - fraction) * bands[b] + fraction * bands[b + 1];
        }
    }
    out[160] = 0.0;
    out
}

/// Compute thecepstrum of 18 band energies.
pub fn cepstrum(energies: &[f64; 18]) -> [f64; 18] {
    let q = cepstral_cosine_table();
    let mut y = [0.0f64; 18];
    let mut top = -2.0f64;
    let mut follow = -2.0f64;
    for j in 0..18 {
        y[j] = (0.01 + energies[j])
            .log10()
            .max(top - 8.0)
            .max(follow - 2.5);
        top = top.max(y[j]);
        follow = (follow - 2.5).max(y[j]);
    }
    let mut c = [0.0f64; 18];
    for i in 0..18 {
        for j in 0..18 {
            c[i] += y[j] * q[j][i];
        }
    }
    c[0] -= 4.0;
    c
}

/// Compute the 320-point spectrum, including the 1/320 normalization.
pub fn spectrum_320(x: &[f64; 320]) -> [Complex; 161] {
    let mut out = [Complex::default(); 161];
    for k in 0..=160 {
        let mut re = 0.0;
        let mut im = 0.0;
        for n in 0..320 {
            let angle = -2.0 * core::f64::consts::PI * k as f64 * n as f64 / 320.0;
            let (sin, cos) = angle.sin_cos();
            re += x[n] * cos;
            im += x[n] * sin;
        }
        out[k] = Complex {
            re: re / 320.0,
            im: im / 320.0,
        };
    }
    out
}

/// Levinson-Durbin recursion from `docs/spec/celt/08-plc.md` section 8.
///
/// The returned coefficients have order `ac.len() - 1` when that is smaller
/// than `order`, and are zero when `ac[0]` is at most 1e-10.
pub fn levinson_durbin(ac: &[f64], order: usize, limit: f64) -> Vec<f64> {
    if ac.is_empty() || ac[0] <= 1e-10 || order == 0 {
        return vec![0.0; order];
    }
    let mut a = vec![0.0; order];
    let mut err = ac[0];
    for i in 0..order {
        if i + 1 >= ac.len() || err == 0.0 {
            break;
        }
        let mut sum = ac[i + 1];
        for j in 0..i {
            sum += a[j] * ac[i - j];
        }
        let r = -sum / err;
        let old = a.clone();
        a[i] = r;
        for j in 0..i {
            a[j] = old[j] + r * old[i - 1 - j];
        }
        err -= r * r * err;
        if err < limit * ac[0] {
            break;
        }
    }
    a
}

fn burg_half(h: &[f64; 80]) -> [f64; 18] {
    let mut d = [0.0f64; 79];
    for n in 0..79 {
        d[n] = h[n + 1] - 0.85 * h[n];
    }
    let mut f = d;
    let mut b = d;
    let mut a = [0.0f64; 17];
    a[0] = 1.0;
    let mut g = 1.0f64;
    let energy: f64 = d.iter().map(|x| x * x).sum();
    let r0 = 1e-5 * energy + 1e-9;
    let mut stopped = false;
    for m in 0..16usize {
        let mut num = 0.0;
        let mut den = 0.0;
        for n in (m + 1)..79 {
            num += f[n] * b[n - 1];
            den += f[n] * f[n] + b[n - 1] * b[n - 1];
        }
        for k in 1..=m {
            num += r0 * a[k] * a[m + 1 - k];
            den += 2.0 * r0 * a[k] * a[k];
        }
        let mut r = if den == 0.0 { 0.0 } else { -2.0 * num / den };
        if g * (1.0 - r * r) <= 0.001 {
            let magnitude = (1.0 - 0.001 / g).max(0.0).sqrt();
            r = if num > 0.0 { -magnitude } else { magnitude };
            g = 0.001;
            stopped = true;
        } else {
            g *= 1.0 - r * r;
        }
        let old_a = a;
        for k in 0..=m + 1 {
            a[k] = old_a[k] + r * old_a[m + 1 - k];
        }
        let old_f = f;
        let old_b = b;
        for n in (m + 1)..79 {
            f[n] = old_f[n] + r * old_b[n - 1];
            b[n] = old_b[n - 1] + r * old_f[n];
        }
        if stopped {
            break;
        }
    }
    let mut residual = if stopped {
        let first: f64 = d[..16].iter().map(|x| x * x).sum();
        g * (energy - first)
    } else {
        let mut sum = 0.0;
        for n in 16..79 {
            sum += f[n] * f[n];
        }
        sum + 1e-9 * a.iter().map(|x| x * x).sum::<f64>()
    };
    residual = (residual / 50.0).max(0.0);
    let mut coefficients = [0.0f64; 320];
    for k in 0..=16 {
        coefficients[k] = a[k] * 0.995f64.powi(k as i32);
    }
    let x = spectrum_320(&coefficients);
    let mut inverse = [0.0f64; 160];
    for k in 0..160 {
        inverse[k] = 1.0 / (x[k].norm_sqr() + 1e-9);
    }
    let bands = band_sums(&inverse);
    let scale = 0.45 * residual / 320f64.powi(3);
    let mut scaled = [0.0f64; 18];
    for j in 0..18 {
        scaled[j] = bands[j] * scale;
    }
    cepstrum(&scaled)
}

/// Prediction-error spectrum for one 160-sample block.
pub fn prediction_error_spectrum(x: &[f64; ANALYSIS_BLOCK]) -> [f64; PREDICTION_ERROR_VALUES] {
    let mut first = [0.0f64; 80];
    let mut second = [0.0f64; 80];
    first.copy_from_slice(&x[..80]);
    second.copy_from_slice(&x[80..]);
    let c0 = burg_half(&first);
    let c1 = burg_half(&second);
    let mut out = [0.0f64; PREDICTION_ERROR_VALUES];
    for i in 0..18 {
        out[i] = (c0[i] + c1[i]) * 0.5;
        out[18 + i] = c0[i] - c1[i];
    }
    out
}

/// Spectral and correlation inputs to the pitch network.
#[derive(Clone, Debug, PartialEq)]
pub struct PitchInputs {
    /// Eighty-eight spectral values.
    pub spectral: [f32; 88],
    /// Two hundred twenty-four excitation correlations.
    pub correlations: [f32; 224],
}

/// Result of analyzing one block.  Pitch and voicing are filled by
/// [`FeatureAnalysis::with_pitch`] after the pitch network has run.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureAnalysis {
    /// Twenty feature values; entries 18 and 19 are initially zero.
    pub features: [f32; FEATURE_VALUES],
    /// Thirty-six prediction-error values.
    pub prediction_error: [f64; PREDICTION_ERROR_VALUES],
    /// Inputs for the pitch network.
    pub pitch_inputs: PitchInputs,
    /// Current excitation block (used by callers for diagnostics).
    pub excitation: [f64; ANALYSIS_BLOCK],
    /// Current low-pass residual block.
    pub lowpass: [f64; ANALYSIS_BLOCK],
    l_history_before: [f64; 256],
}

impl FeatureAnalysis {
    /// Set pitch and voicing and return the completed feature vector.
    pub fn with_pitch(mut self, pitch: f32, period: usize) -> [f32; FEATURE_VALUES] {
        self.features[18] = pitch;
        self.features[19] = self.voicing(period);
        self.features
    }

    /// Compute value 19 for a given pitch period.
    pub fn voicing(&self, period: usize) -> f32 {
        let t = period.clamp(1, 256);
        let mut combined = [0.0f64; 416];
        combined[..256].copy_from_slice(&self.l_history_before);
        combined[256..].copy_from_slice(&self.lowpass);
        let start = 256 - t;
        let mut u2 = 0.0;
        let mut v2 = 0.0;
        let mut dot = 0.0;
        for n in 0..160 {
            let u = self.lowpass[n];
            let v = combined[start + n];
            u2 += u * u;
            v2 += v * v;
            dot += u * v;
        }
        let q = dot / (1.0 + u2 * v2).sqrt();
        let value = (1.0 + (5.0 * q).exp()).ln() / (1.0 + 5.0f64).ln() - 0.5;
        value as f32
    }
}

/// Stateful feature analysis from `neural-plc.md` section 3.
#[derive(Clone, Debug)]
pub struct FeatureAnalyzer {
    previous_y: [f64; ANALYSIS_BLOCK],
    previous_spectrum: [Complex; 161],
    last_x: f64,
    z_history: Vec<f64>,
    e_history: Vec<f64>,
    l_history: Vec<f64>,
    r_previous: f64,
    m0: f64,
    m1: f64,
}

impl Default for FeatureAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureAnalyzer {
    /// Construct an analyzer with all state zeroed.
    pub fn new() -> Self {
        Self {
            previous_y: [0.0; ANALYSIS_BLOCK],
            previous_spectrum: [Complex::default(); 161],
            last_x: 0.0,
            z_history: vec![0.0; 16],
            e_history: Vec::new(),
            l_history: Vec::new(),
            r_previous: 0.0,
            m0: 0.0,
            m1: 0.0,
        }
    }

    /// Reset all analysis state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Analyze one block and produce cepstral features, prediction-error
    /// values and pitch-network inputs.
    pub fn analyze(&mut self, block: &[f64; ANALYSIS_BLOCK]) -> FeatureAnalysis {
        let mut y = [0.0f64; ANALYSIS_BLOCK];
        for n in 0..ANALYSIS_BLOCK {
            let previous = if n == 0 { self.last_x } else { block[n - 1] };
            y[n] = block[n] - 0.85 * previous;
        }
        self.last_x = block[ANALYSIS_BLOCK - 1];
        let window = analysis_window();
        let mut windowed = [0.0f64; 320];
        for n in 0..160 {
            windowed[n] = self.previous_y[n] * window[n];
            windowed[160 + n] = y[n] * window[160 + n];
        }
        let x = spectrum_320(&windowed);
        let old_x = self.previous_spectrum;
        let mut bins = [0.0f64; 160];
        for k in 0..160 {
            bins[k] = x[k].norm_sqr();
        }
        let c = cepstrum(&band_sums(&bins));

        // Residual prediction filter from the cepstrum.
        let q = cepstral_cosine_table();
        let mut c_filter = c;
        c_filter[0] += 4.0;
        let mut band_e = [0.0f64; 18];
        for j in 0..18 {
            let mut exponent = 0.0;
            for i in 0..18 {
                exponent += c_filter[i] * q[j][i];
            }
            band_e[j] = 10f64.powf(exponent) * BAND_GAIN_CORRECTION[j];
        }
        let e_bins = interpolate_bands(&band_e);
        let mut ac = [0.0f64; 17];
        for n in 0..17 {
            ac[n] = e_bins[0];
            for k in 1..160 {
                ac[n] += 2.0
                    * e_bins[k]
                    * (2.0 * core::f64::consts::PI * k as f64 * n as f64 / 320.0).cos();
            }
        }
        ac[0] += 0.0001 * ac[0] + 26.0 / 38.0;
        for n in 0..17 {
            ac[n] *= 1.0 - 0.00006 * (n * n) as f64;
        }
        let a = levinson_durbin(&ac, 16, 0.001);

        // Delay y by 80 samples and apply the current prediction filter.
        let mut z = [0.0f64; ANALYSIS_BLOCK];
        for n in 0..160 {
            z[n] = if n < 80 {
                self.previous_y[80 + n]
            } else {
                y[n - 80]
            };
        }
        let mut residual = [0.0f64; ANALYSIS_BLOCK];
        for n in 0..160 {
            let mut value = z[n];
            for k in 0..16 {
                let index = n as isize - 1 - k as isize;
                let previous = if index >= 0 {
                    z[index as usize]
                } else {
                    let distance = (-index) as usize;
                    self.z_history[self.z_history.len() - distance]
                };
                value += a[k] * previous;
            }
            residual[n] = value;
        }
        self.z_history.extend_from_slice(&z);
        if self.z_history.len() > 16 {
            self.z_history.drain(..self.z_history.len() - 16);
        }

        let mut excitation = [0.0f64; ANALYSIS_BLOCK];
        let mut lowpass = [0.0f64; ANALYSIS_BLOCK];
        let mut l_values = [0.0f64; ANALYSIS_BLOCK];
        for n in 0..160 {
            let previous_r = if n == 0 {
                self.r_previous
            } else {
                residual[n - 1]
            };
            excitation[n] = residual[n] + 0.7 * previous_r;
            let l = residual[n] + self.m0;
            self.m0 = self.m1 - 0.84946 * residual[n] + 1.54220 * l;
            self.m1 = residual[n] - 0.70781 * l;
            lowpass[n] = l;
            l_values[n] = l;
        }
        self.r_previous = residual[159];

        // Pitch spectral inputs use the previous spectrum as X'.
        let mut spectral = [0.0f32; 88];
        let lev = |value: Complex| -> f32 {
            (((10.0 * (1e-15 + value.norm_sqr()).log10() - 6.0) / 64.0).clamp(-1.0, 1.0)) as f32
        };
        spectral[0] = lev(x[0]);
        for k in 1..30 {
            let p = x[k].times_conj(old_x[k]);
            let scale = (1e-15 + p.norm_sqr()).sqrt();
            spectral[3 * k - 2] = (p.re / scale) as f32;
            spectral[3 * k - 1] = (p.im / scale) as f32;
            spectral[3 * k] = lev(x[k]);
        }

        let mut e_before = [0.0f64; 256];
        let count = self.e_history.len().min(256);
        e_before[256 - count..].copy_from_slice(&self.e_history[self.e_history.len() - count..]);
        let mut e_combined = [0.0f64; 416];
        e_combined[..256].copy_from_slice(&e_before);
        e_combined[256..].copy_from_slice(&excitation);
        let u2: f64 = excitation.iter().map(|v| v * v).sum();
        let mut correlations = [0.0f32; 224];
        for i in 0..224 {
            let mut dot = 0.0;
            let mut v2 = 0.0;
            for n in 0..160 {
                let v = e_combined[i + n];
                dot += excitation[n] * v;
                v2 += v * v;
            }
            correlations[i] = (2.0 * dot / (1.0 + u2 + v2)) as f32;
        }

        let mut l_before = [0.0f64; 256];
        let l_count = self.l_history.len().min(256);
        l_before[256 - l_count..]
            .copy_from_slice(&self.l_history[self.l_history.len() - l_count..]);

        self.e_history.extend_from_slice(&excitation);
        if self.e_history.len() > 256 {
            self.e_history.drain(..self.e_history.len() - 256);
        }
        self.l_history.extend_from_slice(&l_values);
        if self.l_history.len() > 256 {
            self.l_history.drain(..self.l_history.len() - 256);
        }
        self.previous_y = y;
        self.previous_spectrum = x;

        let mut features = [0.0f32; FEATURE_VALUES];
        for i in 0..18 {
            features[i] = c[i] as f32;
        }
        FeatureAnalysis {
            features,
            prediction_error: prediction_error_spectrum(block),
            pitch_inputs: PitchInputs {
                spectral,
                correlations,
            },
            excitation,
            lowpass,
            l_history_before: l_before,
        }
    }

    /// Analyze a block and immediately attach pitch and voicing values.
    pub fn analyze_with_pitch(
        &mut self,
        block: &[f64; ANALYSIS_BLOCK],
        pitch: f32,
        period: usize,
    ) -> [f32; FEATURE_VALUES] {
        self.analyze(block).with_pitch(pitch, period)
    }
}

/// Error returned by neural model construction or evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NeuralPlcError {
    /// A required network is not available because weights were not loaded.
    MissingWeights,
    /// A weight array or layer is invalid.
    Network(NnError),
    /// An input array has an invalid size.
    BadInput,
}

impl fmt::Display for NeuralPlcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NeuralPlcError::MissingWeights => write!(f, "neural PLC weights are not loaded"),
            NeuralPlcError::Network(e) => write!(f, "neural PLC network: {e}"),
            NeuralPlcError::BadInput => write!(f, "invalid neural PLC input"),
        }
    }
}

impl std::error::Error for NeuralPlcError {}

impl From<NnError> for NeuralPlcError {
    fn from(value: NnError) -> Self {
        NeuralPlcError::Network(value)
    }
}

/// Load a standard `_weights_float` array into a linear layer.
fn standard_float_linear(
    file: &WeightFile,
    name: &str,
    inputs: usize,
    outputs: usize,
) -> Result<Linear, NnError> {
    let array_name = format!("{name}_weights_float");
    let source = file.floats(&array_name)?;
    if source.len() != inputs * outputs {
        return Err(NnError::WrongSize(array_name));
    }
    Linear::from_float(
        inputs,
        outputs,
        source.to_vec(),
        file.optional_bias(name, outputs)?,
    )
}

fn float_linear_alias(
    file: &WeightFile,
    names: &[&str],
    inputs: usize,
    outputs: usize,
) -> Result<Linear, NnError> {
    let mut last = None;
    for name in names {
        match standard_float_linear(file, name, inputs, outputs) {
            Ok(layer) => return Ok(layer),
            Err(error) => last = Some(error),
        }
    }
    Err(last.unwrap_or(NnError::MissingArray("float layer".into())))
}

/// Pitch network and its two convolution histories.
#[derive(Clone, Debug)]
pub struct PitchNetwork {
    dense1: Linear,
    dense2: Linear,
    conv1_weights: Vec<f32>,
    conv2_weights: Vec<f32>,
    conv1_bias: Vec<f32>,
    conv2_bias: Vec<f32>,
    downsampler: Linear,
    gru: RecurrentUnit,
    final_upsampler: Linear,
    state: Vec<f32>,
    conv1_history: Vec<Vec<f32>>,
    conv2_history: Vec<Vec<f32>>,
}

impl PitchNetwork {
    /// Load the pitch network from a weight file.
    pub fn from_weight_file(file: &WeightFile) -> Result<Self, NnError> {
        let dense1 = Linear::int8_from_file(file, "dense_if_upsampler_1", 88, 64)?;
        let dense2 = Linear::int8_from_file(file, "dense_if_upsampler_2", 64, 64)?;
        let conv1_weights = file.floats("conv2d_1_weight_float")?.to_vec();
        let conv2_weights = file.floats("conv2d_2_weight_float")?.to_vec();
        if conv1_weights.len() != 4 * 1 * 3 * 3 || conv2_weights.len() != 1 * 4 * 3 * 3 {
            return Err(NnError::WrongSize("conv2d weights".into()));
        }
        let conv1_bias = optional_conv_bias(file, "conv2d_1", 4, 224)?;
        let conv2_bias = optional_conv_bias(file, "conv2d_2", 1, 224)?;
        let downsampler = Linear::int8_from_file(file, "dense_downsampler", 288, 64)?;
        let gru = RecurrentUnit::new(
            64,
            Linear::int8_from_file(file, "gru_1_input", 64, 192)?,
            Linear::int8_from_file(file, "gru_1_recurrent", 64, 192)?,
        )?;
        let final_upsampler = Linear::int8_from_file(file, "dense_final_upsampler", 64, 192)?;
        Ok(Self {
            dense1,
            dense2,
            conv1_weights,
            conv2_weights,
            conv1_bias,
            conv2_bias,
            downsampler,
            gru,
            final_upsampler,
            state: vec![0.0; 64],
            conv1_history: Vec::new(),
            conv2_history: Vec::new(),
        })
    }

    /// Run the pitch network.  The returned vector contains the first 180
    /// values of `dense_final_upsampler` output.
    pub fn run(
        &mut self,
        spectral: &[f32; 88],
        correlations: &[f32; 224],
    ) -> Result<Vec<f32>, NnError> {
        let mut s = self.dense1.run(spectral)?;
        s = s.into_iter().map(crate::nn::tanh_approx).collect();
        s = self.dense2.run(&s)?;
        s = s.into_iter().map(crate::nn::tanh_approx).collect();
        let c1 = conv2d(
            correlations,
            &mut self.conv1_history,
            1,
            4,
            &self.conv1_weights,
            &self.conv1_bias,
        )?;
        let c2 = conv2d(
            &c1,
            &mut self.conv2_history,
            4,
            1,
            &self.conv2_weights,
            &self.conv2_bias,
        )?;
        let mut d = c2;
        d.extend_from_slice(&s);
        let d = self.downsampler.run(&d)?;
        let d = d
            .into_iter()
            .map(crate::nn::tanh_approx)
            .collect::<Vec<_>>();
        self.state = self.gru.run(&d, &self.state)?;
        let output = self.final_upsampler.run(&self.state)?;
        Ok(output[..180].to_vec())
    }

    /// Reset pitch-network state and convolution memories.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.conv1_history.clear();
        self.conv2_history.clear();
    }
}

fn optional_conv_bias(
    file: &WeightFile,
    name: &str,
    channels: usize,
    positions: usize,
) -> Result<Vec<f32>, NnError> {
    let array_name = format!("{name}_bias");
    if file.get(&array_name).is_none() {
        return Ok(vec![0.0; channels * positions]);
    }
    let values = file.floats(&array_name)?;
    if values.len() != channels && values.len() != channels * positions {
        return Err(NnError::WrongSize(array_name));
    }
    if values.len() == channels {
        let mut expanded = vec![0.0; channels * positions];
        for c in 0..channels {
            expanded[c * positions..(c + 1) * positions].fill(values[c]);
        }
        Ok(expanded)
    } else {
        Ok(values.to_vec())
    }
}

fn conv2d(
    current: &[f32],
    history: &mut Vec<Vec<f32>>,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
    bias: &[f32],
) -> Result<Vec<f32>, NnError> {
    let positions = current.len() / input_channels;
    if current.len() != input_channels * positions || positions != 224 {
        return Err(NnError::BadInputSize);
    }
    history.push(current.to_vec());
    if history.len() > 3 {
        history.remove(0);
    }
    while history.len() < 3 {
        history.insert(0, vec![0.0; current.len()]);
    }
    let mut output = vec![0.0; output_channels * positions];
    for oc in 0..output_channels {
        for j in 0..positions {
            let mut sum = bias[oc * positions + j];
            for ic in 0..input_channels {
                for t in 0..3 {
                    for p in 0..3 {
                        let position = j as isize + p as isize - 1;
                        if position < 0 || position >= positions as isize {
                            continue;
                        }
                        let input_index = ic * positions + position as usize;
                        let weight_index = ((oc * input_channels + ic) * 3 + t) * 3 + p;
                        sum += weights[weight_index] * history[t][input_index];
                    }
                }
            }
            output[oc * positions + j] = crate::nn::tanh_approx(sum);
        }
    }
    Ok(output)
}

/// Convert a pitch value to its period in 16 kHz samples.
pub fn pitch_to_period(pitch: f32) -> usize {
    (0.5 + 256.0 / 2.0f32.powf(pitch + 1.5)).floor().max(1.0) as usize
}

/// Select pitch from the 180 pitch-network outputs.
pub fn pitch_from_output(output: &[f32]) -> Result<(f32, usize), NeuralPlcError> {
    if output.len() < 180 {
        return Err(NeuralPlcError::BadInput);
    }
    let mut maximum = f32::NEG_INFINITY;
    let mut m = 0usize;
    for i in 0..180 {
        if output[i] > maximum {
            maximum = output[i];
            m = i;
        }
    }
    if maximum <= -1.0 {
        m = 0;
    }
    let begin = m.saturating_sub(2);
    let end = (m + 2).min(179);
    let max_for_exp = (begin..=end)
        .map(|i| output[i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for i in begin..=end {
        let e = (output[i] - max_for_exp).exp();
        numerator += i as f32 * e;
        denominator += e;
    }
    if denominator == 0.0 {
        return Err(NeuralPlcError::BadInput);
    }
    let pitch = numerator / denominator / 60.0 - 1.5;
    Ok((pitch, pitch_to_period(pitch)))
}

/// State of the two prediction recurrent units.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictionState {
    /// First recurrent unit state (192 cells).
    pub gru1: Vec<f32>,
    /// Second recurrent unit state (192 cells).
    pub gru2: Vec<f32>,
}

/// Prediction network used to extrapolate feature vectors.
#[derive(Clone, Debug)]
pub struct PredictionNetwork {
    dense_in: Dense,
    gru1: RecurrentUnit,
    gru2: RecurrentUnit,
    dense_out: Linear,
    current: PredictionState,
    copy0: PredictionState,
    copy1: PredictionState,
}

impl PredictionNetwork {
    /// Load `plc_` prediction-network weights.
    pub fn from_weight_file(file: &WeightFile) -> Result<Self, NnError> {
        let dense_in = standard_float_dense(file, "plc_dense_in", 57, 128, Activation::Tanh)?;
        let gru1 = RecurrentUnit::new(
            192,
            Linear::int8_from_file(file, "plc_gru1_input", 128, 576)?,
            Linear::int8_from_file(file, "plc_gru1_recurrent", 192, 576)?,
        )?;
        let gru2 = RecurrentUnit::new(
            192,
            Linear::int8_from_file(file, "plc_gru2_input", 192, 576)?,
            Linear::int8_from_file(file, "plc_gru2_recurrent", 192, 576)?,
        )?;
        let dense_out = standard_float_linear(file, "plc_dense_out", 192, 20)?;
        Ok(Self {
            dense_in,
            gru1,
            gru2,
            dense_out,
            current: PredictionState {
                gru1: vec![0.0; 192],
                gru2: vec![0.0; 192],
            },
            copy0: PredictionState {
                gru1: vec![0.0; 192],
                gru2: vec![0.0; 192],
            },
            copy1: PredictionState {
                gru1: vec![0.0; 192],
                gru2: vec![0.0; 192],
            },
        })
    }

    /// Run one prediction step and advance the state copies.
    pub fn run(&mut self, input: &[f32; 57]) -> Result<[f32; 20], NnError> {
        self.copy0 = self.copy1.clone();
        self.copy1 = self.current.clone();
        let hidden = self.dense_in.run(input)?;
        let h1 = self.gru1.run(&hidden, &self.current.gru1)?;
        let h2 = self.gru2.run(&h1, &self.current.gru2)?;
        self.current = PredictionState { gru1: h1, gru2: h2 };
        let output = self.dense_out.run(&self.current.gru2)?;
        let mut result = [0.0; 20];
        result.copy_from_slice(&output);
        Ok(result)
    }

    /// Clear the current state and both copies.
    pub fn clear(&mut self) {
        self.current.gru1.fill(0.0);
        self.current.gru2.fill(0.0);
        self.copy0.gru1.fill(0.0);
        self.copy0.gru2.fill(0.0);
        self.copy1.gru1.fill(0.0);
        self.copy1.gru2.fill(0.0);
    }

    /// Restore the older copy selected after good audio.
    pub fn restore_copy0(&mut self) {
        self.current = self.copy0.clone();
    }

    /// Current recurrent state.
    pub fn state(&self) -> &PredictionState {
        &self.current
    }
}

fn standard_float_dense(
    file: &WeightFile,
    name: &str,
    inputs: usize,
    outputs: usize,
    activation: Activation,
) -> Result<Dense, NnError> {
    Ok(Dense::new(
        standard_float_linear(file, name, inputs, outputs)?,
        activation,
    ))
}

/// Cached user-provided weight file and constructors for all neural models.
#[derive(Clone, Debug)]
pub struct WeightCache {
    file: WeightFile,
}

impl WeightCache {
    /// Cache a parsed weight file.
    pub fn new(file: WeightFile) -> Self {
        Self { file }
    }

    /// Parse and cache a binary weight file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NeuralPlcError> {
        Ok(Self::new(WeightFile::parse(bytes)?))
    }

    /// Load and cache a binary weight file from a user-provided path.
    pub fn from_path(path: impl AsRef<std::path::Path>) -> Result<Self, NeuralPlcError> {
        let bytes = std::fs::read(path).map_err(|_| NeuralPlcError::MissingWeights)?;
        Self::from_bytes(&bytes)
    }

    /// Borrow the cached weight file.
    pub fn file(&self) -> &WeightFile {
        &self.file
    }

    /// Construct the DRED feature model.
    pub fn dred_model(&self) -> Result<DredModel, NeuralPlcError> {
        Ok(DredModel::from_weight_file(&self.file)?)
    }

    /// Construct the pitch model.
    pub fn pitch_network(&self) -> Result<PitchNetwork, NeuralPlcError> {
        Ok(PitchNetwork::from_weight_file(&self.file)?)
    }

    /// Construct the prediction model.
    pub fn prediction_network(&self) -> Result<PredictionNetwork, NeuralPlcError> {
        Ok(PredictionNetwork::from_weight_file(&self.file)?)
    }

    /// Construct the vocoder.
    pub fn vocoder(&self) -> Result<Vocoder, NeuralPlcError> {
        Ok(Vocoder::from_weight_file(&self.file)?)
    }
}

/// Mutable vocoder state.
#[derive(Clone, Debug)]
pub struct VocoderState {
    /// Last 256 synthesized/pre-emphasized samples, oldest first.
    pub samples: [f32; 256],
    /// Previous de-emphasized output sample.
    pub previous_output: f32,
    /// Period used by the next four subframes.
    pub period: usize,
    /// First recurrent state (160 cells).
    pub gru1: Vec<f32>,
    /// Second recurrent state (128 cells).
    pub gru2: Vec<f32>,
    /// Third recurrent state (128 cells).
    pub gru3: Vec<f32>,
}

/// FARGAN/vocoder network from section 6.
#[derive(Clone, Debug)]
pub struct Vocoder {
    pembed: Vec<f32>,
    fdense1: Dense,
    fconv1: ConvolutionTime,
    fdense2: Dense,
    cond_gain_dense: Linear,
    gain_dense_out: Linear,
    fwc0_conv: ConvolutionTime,
    fwc0_glu: Linear,
    gru1: RecurrentUnit,
    gru2: RecurrentUnit,
    gru3: RecurrentUnit,
    glu1: Linear,
    glu2: Linear,
    glu3: Linear,
    skip_dense: Dense,
    skip_glu: Linear,
    sig_dense_out: Linear,
    /// Current synthesis state.
    pub state: VocoderState,
}

impl Vocoder {
    /// Load the condition and synthesis networks.  Both `cond_net_` and
    /// `sig_net_` prefixes are accepted; unprefixed names are accepted too,
    /// which is useful for small standalone test models.
    pub fn from_weight_file(file: &WeightFile) -> Result<Self, NnError> {
        let pembed_name = ["cond_net_pembed", "pembed"]
            .into_iter()
            .find(|name| {
                file.get(&format!("{name}_weights_float")).is_some()
                    || file.get(&format!("{name}_weight_float")).is_some()
            })
            .ok_or_else(|| NnError::MissingArray("cond_net_pembed".into()))?;
        let pembed = if file.get(&format!("{pembed_name}_weights_float")).is_some() {
            file.floats(&format!("{pembed_name}_weights_float"))?
        } else {
            file.floats(&format!("{pembed_name}_weight_float"))?
        };
        if pembed.len() != 12 * 224 {
            return Err(NnError::WrongSize(pembed_name.into()));
        }
        let fdense1 = standard_float_dense(file, "cond_net_fdense1", 32, 64, Activation::Tanh)
            .or_else(|_| standard_float_dense(file, "fdense1", 32, 64, Activation::Tanh))?;
        let fconv1_dense = int8_dense_alias(
            file,
            &["cond_net_fconv1", "fconv1"],
            192,
            128,
            Activation::Tanh,
        )?;
        let fdense2 = int8_dense_alias(
            file,
            &["cond_net_fdense2", "fdense2"],
            128,
            320,
            Activation::Tanh,
        )?;
        let cond_gain_dense = float_linear_alias(
            file,
            &[
                "sig_net_cond_gain_dense",
                "cond_net_cond_gain_dense",
                "cond_gain_dense",
            ],
            80,
            1,
        )?;
        let gain_dense_out = float_linear_alias(
            file,
            &[
                "sig_net_gain_dense_out",
                "cond_net_gain_dense_out",
                "gain_dense_out",
            ],
            192,
            4,
        )?;
        let fwc0_conv = ConvolutionTime::new(
            int8_dense_alias(
                file,
                &["sig_net_fwc0_conv", "cond_net_fwc0_conv", "fwc0_conv"],
                328,
                192,
                Activation::Tanh,
            )?,
            1,
            164,
        );
        let fwc0_glu = int8_linear_alias(
            file,
            &[
                "sig_net_fwc0_glu_gate",
                "cond_net_fwc0_glu_gate",
                "fwc0_glu_gate",
            ],
            192,
            192,
        )?;
        let gru1 = RecurrentUnit::new(
            160,
            int8_linear_alias(
                file,
                &["sig_net_gru1_input", "cond_net_gru1_input", "gru1_input"],
                272,
                480,
            )?,
            int8_linear_alias(
                file,
                &[
                    "sig_net_gru1_recurrent",
                    "cond_net_gru1_recurrent",
                    "gru1_recurrent",
                ],
                160,
                480,
            )?,
        )?;
        let gru2 = RecurrentUnit::new(
            128,
            int8_linear_alias(
                file,
                &["sig_net_gru2_input", "cond_net_gru2_input", "gru2_input"],
                240,
                384,
            )?,
            int8_linear_alias(
                file,
                &[
                    "sig_net_gru2_recurrent",
                    "cond_net_gru2_recurrent",
                    "gru2_recurrent",
                ],
                128,
                384,
            )?,
        )?;
        let gru3 = RecurrentUnit::new(
            128,
            int8_linear_alias(
                file,
                &["sig_net_gru3_input", "cond_net_gru3_input", "gru3_input"],
                208,
                384,
            )?,
            int8_linear_alias(
                file,
                &[
                    "sig_net_gru3_recurrent",
                    "cond_net_gru3_recurrent",
                    "gru3_recurrent",
                ],
                128,
                384,
            )?,
        )?;
        let glu1 = int8_linear_alias(
            file,
            &[
                "sig_net_gru1_glu_gate",
                "cond_net_gru1_glu_gate",
                "gru1_glu_gate",
            ],
            160,
            160,
        )?;
        let glu2 = int8_linear_alias(
            file,
            &[
                "sig_net_gru2_glu_gate",
                "cond_net_gru2_glu_gate",
                "gru2_glu_gate",
            ],
            128,
            128,
        )?;
        let glu3 = int8_linear_alias(
            file,
            &[
                "sig_net_gru3_glu_gate",
                "cond_net_gru3_glu_gate",
                "gru3_glu_gate",
            ],
            128,
            128,
        )?;
        let skip_dense = int8_dense_alias(
            file,
            &["sig_net_skip_dense", "cond_net_skip_dense", "skip_dense"],
            688,
            128,
            Activation::Tanh,
        )?;
        let skip_glu = int8_linear_alias(
            file,
            &[
                "sig_net_skip_glu_gate",
                "cond_net_skip_glu_gate",
                "skip_glu_gate",
            ],
            128,
            128,
        )?;
        let sig_dense_out = int8_linear_alias(
            file,
            &[
                "sig_net_sig_dense_out",
                "cond_net_sig_dense_out",
                "sig_dense_out",
            ],
            128,
            40,
        )?;
        let fconv1 = ConvolutionTime::new(fconv1_dense, 2, 64);
        let state = VocoderState {
            samples: [0.0; 256],
            previous_output: 0.0,
            period: 0,
            gru1: vec![0.0; 160],
            gru2: vec![0.0; 128],
            gru3: vec![0.0; 128],
        };
        Ok(Self {
            pembed: pembed.to_vec(),
            fdense1,
            fconv1,
            fdense2,
            cond_gain_dense,
            gain_dense_out,
            fwc0_conv,
            fwc0_glu,
            gru1,
            gru2,
            gru3,
            glu1,
            glu2,
            glu3,
            skip_dense,
            skip_glu,
            sig_dense_out,
            state,
        })
    }

    /// Clear all synthesis and convolution state.
    pub fn clear_state(&mut self) {
        self.state.samples.fill(0.0);
        self.state.previous_output = 0.0;
        self.state.period = 0;
        self.state.gru1.fill(0.0);
        self.state.gru2.fill(0.0);
        self.state.gru3.fill(0.0);
        self.fconv1.clear(64);
        self.fwc0_conv.clear(164);
    }

    /// Compute the 320 condition values and the period of `feature`.
    pub fn condition(&mut self, feature: &[f32; 20]) -> Result<([f32; 320], usize), NnError> {
        let period = pitch_to_period(feature[18]).clamp(32, 256);
        let embedding = (period - 32).min(223);
        let mut input = [0.0f32; 32];
        input[..20].copy_from_slice(feature);
        input[20..].copy_from_slice(&self.pembed[12 * embedding..12 * embedding + 12]);
        let mut hidden = self.fdense1.run(&input)?;
        hidden = self.fconv1.run(&hidden)?;
        let mut condition = self.fdense2.run(&hidden)?;
        for value in &mut condition {
            *value = crate::nn::tanh_approx(*value);
        }
        let mut result = [0.0f32; 320];
        result.copy_from_slice(&condition);
        Ok((result, period))
    }

    /// Run one 40-sample subframe.
    pub fn subframe(&mut self, condition: &[f32], period: usize) -> Result<[f32; 40], NnError> {
        if condition.len() != 80 {
            return Err(NnError::BadInputSize);
        }
        let period = period.clamp(32, 256);
        let gain = self.cond_gain_dense.run(condition)?[0].exp();
        let q = 1.0 / (0.00001 + gain);
        let mut p = [0.0f32; 44];
        let mut position = 254i32 - period as i32;
        for value in &mut p {
            let sample = if position < 0 {
                0.0
            } else {
                self.state.samples[position as usize]
            };
            *value = (sample * q).clamp(-1.0, 1.0);
            position += 1;
            if position > 255 {
                position -= period as i32;
            }
        }
        let mut v = [0.0f32; 40];
        for n in 0..40 {
            v[n] = (self.state.samples[216 + n] * q).clamp(-1.0, 1.0);
        }
        let mut combined = Vec::with_capacity(164);
        combined.extend_from_slice(condition);
        combined.extend_from_slice(&p);
        combined.extend_from_slice(&v);
        let mut w = self.fwc0_conv.run(&combined)?;
        w = crate::nn::gated_unit(&self.fwc0_glu, &w)?;
        let gain_values = self.gain_dense_out.run(&w)?;
        let mut k = [0.0f32; 4];
        for i in 0..4 {
            k[i] = crate::nn::sigmoid_approx(gain_values[i]);
        }
        // From here on `p` means p[2..41] (40 values).
        let p_tail = &p[2..42];
        let mut input1 = Vec::with_capacity(272);
        input1.extend_from_slice(&w);
        input1.extend_from_slice(&scaled(p_tail, k[0]));
        input1.extend_from_slice(&v);
        let h1 = self.gru1.run(&input1, &self.state.gru1)?;
        self.state.gru1 = h1.clone();
        let g1 = crate::nn::gated_unit(&self.glu1, &h1)?;
        let mut input2 = Vec::with_capacity(240);
        input2.extend_from_slice(&g1);
        input2.extend_from_slice(&scaled(p_tail, k[1]));
        input2.extend_from_slice(&v);
        let h2 = self.gru2.run(&input2, &self.state.gru2)?;
        self.state.gru2 = h2.clone();
        let g2 = crate::nn::gated_unit(&self.glu2, &h2)?;
        let mut input3 = Vec::with_capacity(208);
        input3.extend_from_slice(&g2);
        input3.extend_from_slice(&scaled(p_tail, k[2]));
        input3.extend_from_slice(&v);
        let h3 = self.gru3.run(&input3, &self.state.gru3)?;
        self.state.gru3 = h3.clone();
        let g3 = crate::nn::gated_unit(&self.glu3, &h3)?;
        let mut skip_input = Vec::with_capacity(688);
        skip_input.extend_from_slice(&g1);
        skip_input.extend_from_slice(&g2);
        skip_input.extend_from_slice(&g3);
        skip_input.extend_from_slice(&w);
        skip_input.extend_from_slice(&scaled(p_tail, k[3]));
        skip_input.extend_from_slice(&v);
        let mut y = self.skip_dense.run(&skip_input)?;
        y = crate::nn::gated_unit(&self.skip_glu, &y)?;
        let mut output = self.sig_dense_out.run(&y)?;
        for n in 0..40 {
            output[n] = gain * crate::nn::tanh_approx(output[n]);
        }
        self.state.samples.copy_within(40..256, 0);
        self.state.samples[216..256].copy_from_slice(&output);
        let mut deemphasized = [0.0f32; 40];
        for n in 0..40 {
            deemphasized[n] = output[n] + 0.85 * self.state.previous_output;
            self.state.previous_output = deemphasized[n];
        }
        Ok(deemphasized)
    }

    /// Synthesize one 160-sample block from a feature vector.
    pub fn block(&mut self, feature: &[f32; 20]) -> Result<[i16; 160], NnError> {
        let (condition, new_period) = self.condition(feature)?;
        let stored_period = self.state.period;
        let mut output = [0i16; 160];
        for subframe in 0..4 {
            let values = self.subframe(
                &condition[subframe * 80..(subframe + 1) * 80],
                stored_period,
            )?;
            for n in 0..40 {
                let scaled = (32768.0 * values[n]).clamp(-32767.0, 32767.0);
                output[subframe * 40 + n] = (0.5 + scaled).floor() as i16;
            }
        }
        self.state.period = new_period;
        Ok(output)
    }

    /// Start the vocoder from 320 pre-emphasis input samples and five feature
    /// vectors, as specified in section 6.
    pub fn start(&mut self, audio: &[f32; 320], vectors: &[[f32; 20]; 5]) -> Result<(), NnError> {
        self.clear_state();
        let mut kept = [0.0f32; 320];
        let mut stored_period = 0usize;
        for i in 0..5 {
            let (condition, period) = self.condition(&vectors[i])?;
            if i == 3 {
                stored_period = period;
            }
            if i == 4 {
                kept = condition;
            }
        }
        let mut t = [0.0f32; 320];
        for n in 0..320 {
            let previous = if n == 0 { 0.0 } else { audio[n - 1] };
            t[n] = audio[n] - 0.85 * previous;
        }
        self.state.samples[96..256].copy_from_slice(&t[..160]);
        for i in 0..4 {
            let _ = self.subframe(&kept[i * 80..(i + 1) * 80], stored_period)?;
            self.state.samples[216..256].copy_from_slice(&t[160 + 40 * i..200 + 40 * i]);
        }
        self.state.period = stored_period;
        self.state.previous_output = audio[319];
        Ok(())
    }
}

fn scaled(values: &[f32], scale: f32) -> Vec<f32> {
    values.iter().map(|x| x * scale).collect()
}

fn int8_linear_alias(
    file: &WeightFile,
    names: &[&str],
    inputs: usize,
    outputs: usize,
) -> Result<Linear, NnError> {
    let mut last = None;
    for name in names {
        match Linear::int8_from_file(file, name, inputs, outputs) {
            Ok(layer) => return Ok(layer),
            Err(error) => last = Some(error),
        }
    }
    Err(last.unwrap_or(NnError::MissingArray("int8 layer".into())))
}

fn int8_dense_alias(
    file: &WeightFile,
    names: &[&str],
    inputs: usize,
    outputs: usize,
    activation: Activation,
) -> Result<Dense, NnError> {
    Ok(Dense::new(
        int8_linear_alias(file, names, inputs, outputs)?,
        activation,
    ))
}

/// Concealment counters, queues and optional neural models.
#[derive(Clone, Debug)]
pub struct ConcealmentState {
    /// Last 2400 output samples, divided by 32768, oldest first.
    pub output_history: Vec<f32>,
    /// Number of appended blocks not yet analysed.
    pub todo: u8,
    /// Blocks since the last concealed block, capped at 15.
    pub good: u8,
    /// Whether the analysis missed something.
    pub gap: bool,
    /// Whether the last operation was not a concealed block.
    pub fresh: bool,
    /// Consecutive concealed blocks without DRED.
    pub lost: u32,
    /// Feature analyzer state.
    pub analyzer: FeatureAnalyzer,
    /// Pitch network, when weights are available.
    pub pitch_network: Option<PitchNetwork>,
    /// Prediction network, when weights are available.
    pub prediction: Option<PredictionNetwork>,
    /// Vocoder, when weights are available.
    pub vocoder: Option<Vocoder>,
    /// Last five feature vectors, newest first.
    pub recent_features: VecDeque<[f32; 20]>,
    /// DRED queue for the current decoder call.
    pub dred_queue: VecDeque<[f32; 20]>,
    /// Number of missing vectors preceding the DRED queue.
    pub missing_vectors: u32,
    pending_blocks: Vec<[f64; 160]>,
}

impl Default for ConcealmentState {
    fn default() -> Self {
        Self::new()
    }
}

impl ConcealmentState {
    /// Construct a state without neural weights.
    pub fn new() -> Self {
        Self {
            output_history: vec![0.0; 2400],
            todo: 0,
            good: 0,
            gap: true,
            fresh: true,
            lost: 0,
            analyzer: FeatureAnalyzer::new(),
            pitch_network: None,
            prediction: None,
            vocoder: None,
            recent_features: VecDeque::new(),
            dred_queue: VecDeque::new(),
            missing_vectors: 0,
            pending_blocks: Vec::new(),
        }
    }

    /// Construct a state with prediction and vocoder networks.
    pub fn with_weights(file: &WeightFile) -> Result<Self, NeuralPlcError> {
        let mut state = Self::new();
        state.pitch_network = Some(PitchNetwork::from_weight_file(file)?);
        state.prediction = Some(PredictionNetwork::from_weight_file(file)?);
        state.vocoder = Some(Vocoder::from_weight_file(file)?);
        Ok(state)
    }

    /// Full reset, including the DRED queue.
    pub fn reset(&mut self) {
        let pitch_network = self.pitch_network.take();
        let prediction = self.prediction.take();
        let vocoder = self.vocoder.take();
        *self = Self::new();
        self.pitch_network = pitch_network;
        self.prediction = prediction;
        self.vocoder = vocoder;
        if let Some(p) = &mut self.pitch_network {
            p.reset();
        }
        if let Some(p) = &mut self.prediction {
            p.clear();
        }
        if let Some(v) = &mut self.vocoder {
            v.clear_state();
        }
    }

    /// CELT restart: preserve the DRED queue and missing count.
    pub fn restart(&mut self) {
        let queue = self.dred_queue.clone();
        let missing = self.missing_vectors;
        self.reset();
        self.dred_queue = queue;
        self.missing_vectors = missing;
    }

    /// Clear per-call DRED queue state.
    pub fn clear_dred_queue(&mut self) {
        self.dred_queue.clear();
        self.missing_vectors = 0;
    }

    /// Append a good block and update the good/fresh counters.
    pub fn good_block(&mut self, block: &[f64; 160]) {
        self.append_block(block);
        self.good = (self.good + 1).min(15);
        self.lost = 0;
        self.fresh = true;
    }

    /// Append a block to the analysis history.
    pub fn append_block(&mut self, block: &[f64; 160]) {
        if self.output_history.len() < 2400 {
            self.output_history.resize(2400, 0.0);
        }
        self.output_history.drain(..160);
        self.output_history
            .extend(block.iter().map(|value| *value as f32 / 32768.0));
        debug_assert_eq!(self.output_history.len(), 2400);
        if self.todo == 15 {
            self.gap = true;
        } else {
            self.todo += 1;
        }
        self.pending_blocks.push(*block);
        if self.pending_blocks.len() > 16 {
            self.pending_blocks.remove(0);
        }
    }

    /// Queue DRED feature vectors in newest-first order.  The queue is consumed
    /// oldest first by concealment.
    pub fn set_dred_features(&mut self, features: &[[f32; 20]]) {
        self.dred_queue = features.iter().copied().collect();
    }

    fn next_vector(&mut self) -> Result<([f32; 20], bool), NeuralPlcError> {
        if self.missing_vectors == 0 && !self.dred_queue.is_empty() {
            let feature = self.dred_queue.pop_back().unwrap();
            let mut input = [0.0f32; 57];
            input[36..56].copy_from_slice(&feature);
            input[56] = -1.0;
            let _ = self.prediction.as_mut().unwrap().run(&input)?;
            Ok((feature, true))
        } else {
            let input = [0.0f32; 57];
            let predicted = self.prediction.as_mut().unwrap().run(&input)?;
            if self.missing_vectors > 0 {
                self.missing_vectors -= 1;
            }
            Ok((predicted, false))
        }
    }

    /// Return a concealed block, or `MissingWeights` when no vocoder was
    /// loaded.  This method implements the state transitions and prediction
    /// path; callers can supply queued DRED vectors through `dred_queue`.
    pub fn conceal_block(&mut self) -> Result<[i16; 160], NeuralPlcError> {
        if self.vocoder.is_none() || self.prediction.is_none() {
            return Err(NeuralPlcError::MissingWeights);
        }
        if self.fresh {
            self.start_after_good()?;
        }
        let (mut feature, from_queue) = self.next_vector()?;
        if from_queue {
            self.lost = 0;
        } else {
            self.lost += 1;
            feature[0] += loss_offset(self.lost);
        }
        feature[0] = feature[0].max(-15.0);
        let vocoder = self.vocoder.as_mut().unwrap();
        let block = vocoder.block(&feature)?;
        self.recent_features.push_front(feature);
        while self.recent_features.len() > 5 {
            self.recent_features.pop_back();
        }
        self.append_concealed_history(&block);
        self.good = 0;
        self.fresh = false;
        Ok(block)
    }

    fn start_after_good(&mut self) -> Result<(), NeuralPlcError> {
        if self.gap {
            self.analyzer.reset();
        }
        if self.good == 15 {
            if let Some(p) = &mut self.prediction {
                p.clear();
            }
        } else if let Some(p) = &mut self.prediction {
            p.restore_copy0();
        }
        // Analyse pending blocks and train the prediction network on the last
        // good ones.  The first block after a gap is deliberately not stored.
        let pending = core::mem::take(&mut self.pending_blocks);
        let good_count = self.good as usize;
        for (index, block) in pending.iter().enumerate() {
            let analysis = self.analyzer.analyze(block);
            let is_good = index + good_count >= pending.len() && !(self.gap && index == 0);
            if is_good {
                let feature = if let Some(pitch_network) = &mut self.pitch_network {
                    let output = pitch_network.run(
                        &analysis.pitch_inputs.spectral,
                        &analysis.pitch_inputs.correlations,
                    )?;
                    let (pitch, period) = pitch_from_output(&output)?;
                    analysis.clone().with_pitch(pitch, period)
                } else {
                    analysis.clone().with_pitch(0.0, 128)
                };
                self.recent_features.push_front(feature);
                while self.recent_features.len() > 5 {
                    self.recent_features.pop_back();
                }
                if let Some(p) = &mut self.prediction {
                    let mut input = [0.0f32; 57];
                    for i in 0..36 {
                        input[i] = analysis.prediction_error[i] as f32;
                    }
                    input[36..56].copy_from_slice(&feature[..20]);
                    input[56] = 1.0;
                    let _ = p.run(&input)?;
                }
            }
        }
        self.todo = 0;
        for _ in 0..2 {
            let (feature, _) = self.next_vector()?;
            self.recent_features.push_front(feature);
        }
        while self.recent_features.len() > 5 {
            self.recent_features.pop_back();
        }
        let mut audio = [0.0f32; 320];
        let history = &self.output_history;
        let start = history.len().saturating_sub(320);
        for (i, value) in history[start..].iter().enumerate() {
            audio[i] = *value;
        }
        let mut vectors = [[0.0f32; 20]; 5];
        for i in 0..5 {
            // Vocoder::start consumes the five vectors oldest first; the
            // concealment queue itself is maintained newest first.
            vectors[i] = self
                .recent_features
                .get(4 - i)
                .copied()
                .unwrap_or([0.0; 20]);
        }
        self.vocoder.as_mut().unwrap().start(&audio, &vectors)?;
        self.gap = false;
        Ok(())
    }

    fn append_concealed_history(&mut self, block: &[i16; 160]) {
        if self.output_history.len() < 2400 {
            self.output_history.resize(2400, 0.0);
        }
        self.output_history.drain(..160);
        for value in block {
            self.output_history.push(*value as f32 / 32768.0);
        }
        if self.todo == 15 {
            self.gap = true;
        } else {
            self.todo += 1;
        }
    }
}

fn loss_offset(lost: u32) -> f32 {
    match lost {
        0 | 1 => 0.0,
        2 | 3 => -0.2,
        4 | 5 => -0.4,
        6 | 7 => -0.8,
        8 | 9 => -1.6,
        _ => -1.6 - 2.0 * (lost - 9) as f32,
    }
}

/// Symmetric 49-tap DTX/convolution resampler filter.  Only taps 0..24 are
/// independent; the remaining taps are the mirror image.
pub const RESAMPLER_TAPS: [f32; 49] = [
    0.000042931,
    -0.000190293,
    -0.000816132,
    -0.000637162,
    0.00141662,
    0.00354764,
    0.00184368,
    -0.00428274,
    -0.00856105,
    -0.0034003,
    0.00930201,
    0.0159616,
    0.00489785,
    -0.0169649,
    -0.0259484,
    -0.00596856,
    0.0286551,
    0.0405872,
    0.00649994,
    -0.0509284,
    -0.0716655,
    -0.00665212,
    0.134336,
    0.278927,
    0.339995,
    0.278927,
    0.134336,
    -0.00665212,
    -0.0716655,
    -0.0509284,
    0.00649994,
    0.0405872,
    0.0286551,
    -0.00596856,
    -0.0259484,
    -0.0169649,
    0.00489785,
    0.0159616,
    0.00930201,
    -0.0034003,
    -0.00856105,
    -0.00428274,
    0.00184368,
    0.00354764,
    0.00141662,
    -0.000637162,
    -0.000816132,
    -0.000190293,
    0.000042931,
];

fn round_ties_even(value: f64) -> f64 {
    let floor = value.floor();
    let fraction = value - floor;
    if fraction < 0.5 {
        floor
    } else if fraction > 0.5 {
        floor + 1.0
    } else if (floor as i64) % 2 == 0 {
        floor
    } else {
        floor + 1.0
    }
}

/// Apply the section 7.2 first-frame DTX convolution to 2048 history samples.
pub fn dtx_convolution(history: &[i32; 2048]) -> [i32; 640] {
    let mut u = [0.0f64; 2048];
    for n in 0..2048 {
        let previous = if n == 0 { 0.0 } else { u[n - 1] };
        u[n] = history[n] as f64 + 0.85 * previous;
    }
    let mut out = [0i32; 640];
    for i in 0..640 {
        let mut sum = 0.0;
        for j in 0..49 {
            sum += u[3 * i + 82 + j] * RESAMPLER_TAPS[j] as f64;
        }
        let rounded = round_ties_even(sum);
        out[i] = rounded.clamp(-32767.0, 32767.0) as i32;
    }
    out
}

/// Return the resampler taps as a slice.
pub fn resampler_taps() -> &'static [f32; 49] {
    &RESAMPLER_TAPS
}

/// Apply the section 7.2 convolution resampler to a 16 kHz buffer.
///
/// Returns the `N + 120` output samples and the buffer with `N / 3` samples
/// removed from its front.
pub fn neural_convolution_resample(
    buffer: &[i32],
    n: usize,
) -> Result<(Vec<i32>, Vec<i32>), NeuralPlcError> {
    let count = (n + 120) / 3;
    let needed = count + 16;
    if buffer.len() < needed || n % 3 != 0 {
        return Err(NeuralPlcError::BadInput);
    }
    let mut out = vec![0i32; n + 120];
    for i in 0..count {
        let mut v0 = 0.0f64;
        let mut v1 = 0.0f64;
        let mut v2 = 0.0f64;
        for j in 0..=16 {
            v0 += buffer[i + j] as f64 * 3.0 * RESAMPLER_TAPS[3 * j] as f64;
        }
        for j in 0..16 {
            v1 += buffer[i + j + 1] as f64 * 3.0 * RESAMPLER_TAPS[3 * j + 2] as f64;
            v2 += buffer[i + j + 1] as f64 * 3.0 * RESAMPLER_TAPS[3 * j + 1] as f64;
        }
        out[3 * i] = round_ties_even(v0) as i32;
        out[3 * i + 1] = round_ties_even(v1) as i32;
        out[3 * i + 2] = round_ties_even(v2) as i32;
    }
    Ok((out, buffer[n / 3..].to_vec()))
}

/// High-level optional neural-PLC facade.
///
/// Analysis is always available.  [`NeuralPlc::feature_vector`] returns
/// `Ok(None)` when no pitch model was loaded, and [`NeuralPlc::conceal`]
/// returns [`NeuralPlcError::MissingWeights`] in the same situation.
#[derive(Clone, Debug)]
pub struct NeuralPlc {
    /// Stateful block analyzer.
    pub analyzer: FeatureAnalyzer,
    /// Pitch network, if weights were supplied.
    pub pitch_network: Option<PitchNetwork>,
    /// Concealment state and its optional prediction/vocoder networks.
    pub concealment: ConcealmentState,
}

impl Default for NeuralPlc {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuralPlc {
    /// Construct the weight-independent analysis path.
    pub fn new() -> Self {
        Self {
            analyzer: FeatureAnalyzer::new(),
            pitch_network: None,
            concealment: ConcealmentState::new(),
        }
    }

    /// Construct all neural paths from a user-provided weight file.
    pub fn with_weights(file: &WeightFile) -> Result<Self, NeuralPlcError> {
        let mut result = Self::new();
        result.pitch_network = Some(PitchNetwork::from_weight_file(file)?);
        result.concealment = ConcealmentState::with_weights(file)?;
        Ok(result)
    }

    /// Analyze a block without requiring weights.
    pub fn analyze(&mut self, block: &[f64; 160]) -> FeatureAnalysis {
        self.analyzer.analyze(block)
    }

    /// Analyze a block and run the pitch network when weights are present.
    pub fn feature_vector(
        &mut self,
        block: &[f64; 160],
    ) -> Result<Option<[f32; 20]>, NeuralPlcError> {
        let analysis = self.analyzer.analyze(block);
        let Some(pitch_network) = &mut self.pitch_network else {
            return Ok(None);
        };
        let output = pitch_network.run(
            &analysis.pitch_inputs.spectral,
            &analysis.pitch_inputs.correlations,
        )?;
        let (pitch, period) = pitch_from_output(&output)?;
        Ok(Some(analysis.with_pitch(pitch, period)))
    }

    /// Conceal one 10 ms block.
    pub fn conceal(&mut self) -> Result<[i16; 160], NeuralPlcError> {
        self.concealment.conceal_block()
    }
}

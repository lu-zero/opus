//! Persistent SILK channel and concealment state.

use super::resample::Resampler;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalType {
    Inactive = 0,
    Unvoiced = 1,
    Voiced = 2,
}

impl SignalType {
    pub fn from_t(t: u32) -> Self {
        match t >> 1 {
            0 => Self::Inactive,
            1 => Self::Unvoiced,
            _ => Self::Voiced,
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn voiced(self) -> bool {
        self == Self::Voiced
    }
}

#[derive(Clone, Debug)]
pub struct PlcState {
    pub loss_count: u32,
    pub lag_estimate: i32,
    pub long_term_gain: i32,
    pub filter: [i32; 16],
    pub last_gains: [i32; 2],
    pub subframe_len: usize,
    pub subframe_count: usize,
    pub random_seed1: i32,
    pub noise_level: i32,
    pub last_ltp_scale: i32,
    pub noise_lsf: [i32; 16],
    pub noise_gain: i32,
    pub random_seed2: i32,
    pub noise_excitation: [i32; 320],
    pub noise_filter_memory: [i32; 16],
    pub conceal_energy: (i32, u32),
    pub coded_rate: u32,
}

impl Default for PlcState {
    fn default() -> Self {
        let mut noise_lsf = [0i32; 16];
        for k in 0..10 {
            noise_lsf[k] = (k as i32 + 1) * (32767 / 11);
        }
        Self {
            loss_count: 0,
            lag_estimate: 0,
            long_term_gain: 0,
            filter: [0; 16],
            last_gains: [65536; 2],
            subframe_len: 20,
            subframe_count: 2,
            random_seed1: 0,
            noise_level: 0,
            last_ltp_scale: 0,
            noise_lsf,
            noise_gain: 0,
            random_seed2: 3176576,
            noise_excitation: [0; 320],
            noise_filter_memory: [0; 16],
            conceal_energy: (0, 0),
            coded_rate: 0,
        }
    }
}

impl PlcState {
    pub fn new_rate(&mut self, fs: u32, wide: bool) {
        if self.coded_rate == fs {
            return;
        }
        self.coded_rate = fs;
        self.lag_estimate = 0; // N << 7 is filled by the caller when N is known.
        self.last_gains = [65536; 2];
        self.subframe_len = 20;
        self.subframe_count = 2;
        self.noise_gain = 0;
        self.random_seed2 = 3176576;
        let d = if wide { 16 } else { 10 };
        for k in 0..d {
            self.noise_lsf[k] = (k as i32 + 1) * (32767 / (d as i32 + 1));
        }
    }

    pub fn new_rate_n(&mut self, fs: u32, n: usize, wide: bool) {
        if self.coded_rate == fs {
            return;
        }
        self.new_rate(fs, wide);
        self.lag_estimate = (n as i32) << 7;
    }
}

#[derive(Clone, Debug)]
pub struct ChannelState {
    pub rate: u32,
    pub output_rate: u32,
    pub history: Vec<i32>,
    pub filter_memory: [i32; 16],
    pub last_gain: i32,
    pub gain_index: i32,
    pub last_lsf: [i32; 16],
    pub first: bool,
    pub last_lag: usize,
    pub last_signal: SignalType,
    pub last_coded_signal: SignalType,
    pub last_coded_lag_index: i32,
    pub excitation: [i32; 320],
    pub samples_buf: Vec<i32>,
    pub resampler: Resampler,
    pub plc: PlcState,
    pub was_lost: bool,
}

impl Default for ChannelState {
    fn default() -> Self {
        Self {
            rate: 0,
            output_rate: 0,
            history: Vec::new(),
            filter_memory: [0; 16],
            last_gain: 65536,
            gain_index: 10,
            last_lsf: [0; 16],
            first: true,
            last_lag: 100,
            last_signal: SignalType::Inactive,
            last_coded_signal: SignalType::Inactive,
            last_coded_lag_index: 0i32,
            excitation: [0; 320],
            samples_buf: Vec::new(),
            resampler: Resampler::new(),
            plc: PlcState::default(),
            was_lost: false,
        }
    }
}

impl ChannelState {
    pub fn set_rate(&mut self, internal_rate: u32, output_rate: u32) {
        let rate_changed = self.rate != internal_rate;
        if self.output_rate != output_rate {
            self.resampler.reset();
        }
        if rate_changed {
            let m = (internal_rate as usize * 20) / 1000;
            self.history = vec![0; m];
            self.filter_memory = [0; 16];
            self.last_lag = 100;
            self.gain_index = 10;
            self.last_signal = SignalType::Inactive;
            self.first = true;
        }
        self.rate = internal_rate;
        self.output_rate = output_rate;
        self.resampler
            .ensure_rate(internal_rate / 1000, output_rate / 1000);
    }

    pub fn reset_channel_signal(&mut self) {
        let m = (self.rate as usize * 20) / 1000;
        self.history = vec![0; m];
        self.filter_memory = [0; 16];
        self.last_lag = 100;
        self.gain_index = 10;
        self.last_signal = SignalType::Inactive;
        self.first = true;
    }
}

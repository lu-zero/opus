//! Parameters of the fixed 48 kHz CELT mode used by the Opus decoder.

use super::mdct::MdctLookup;
use super::tables;

/// Number of Bark-scale coded bands.
pub const NB_EBANDS: usize = 21;
/// Maximum number of MDCT blocks (LM).  Also the number of short blocks of a
/// 20 ms frame.
pub const MAX_LM: usize = 3;
/// Length of a 2.5 ms block at 48 kHz.
pub const SHORT_MDCT_SIZE: usize = 120;
/// MDCT overlap.
pub const OVERLAP: usize = 120;
/// Size of the decoder history buffer, in samples.
pub const DECODE_BUFFER_SIZE: usize = 2048;
/// Minimum post-filter period.
pub const COMBFILTER_MINPERIOD: usize = 15;

/// Pre-emphasis / de-emphasis coefficients for the 48 kHz mode.
pub const PREEMPH: [f32; 4] = [0.8500061035, 0.0, 1.0, 1.0];

/// Number of bands in the QEXT layer (`NB_QEXT_BANDS`).
pub const NB_QEXT_BANDS: usize = 14;

/// QEXT band edges for the 48 kHz mode (`qext_eBands_240`): the layer
/// covers 20 kHz to 48 kHz in 14 bands.
pub const QEXT_EBANDS: [i16; NB_QEXT_BANDS + 1] = [
    100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240,
];

/// QEXT per-band log2(N) (`qext_logN_240`).
pub const QEXT_LOG_N: [i16; NB_QEXT_BANDS] = [27; NB_QEXT_BANDS];

/// The parameters `quant_all_bands()` needs from a CELT mode.
pub struct BandConfig<'a> {
    pub ebands: &'a [i16],
    pub log_n: &'a [i16],
    pub nb_ebands: usize,
    pub eff_ebands: usize,
    pub cache_index: &'a [i16],
    pub cache_bits: &'a [u8],
}

impl BandConfig<'_> {
    #[inline]
    pub fn eb(&self, i: usize) -> usize {
        self.ebands[i] as usize
    }
}

/// The 48 kHz CELT mode.
pub struct Mode {
    pub ebands: [i16; 22],
    pub log_n: [i16; 21],
    pub nb_alloc_vectors: usize,
    pub mdct: MdctLookup,
}

impl Mode {
    pub fn standard() -> Self {
        let mut ebands = [0i16; 22];
        ebands.copy_from_slice(&tables::EBANDS);
        let mut log_n = [0i16; 21];
        log_n.copy_from_slice(&tables::LOG_N);
        Mode {
            ebands,
            log_n,
            nb_alloc_vectors: 11,
            mdct: MdctLookup::new(2 * SHORT_MDCT_SIZE * (1 << MAX_LM), MAX_LM),
        }
    }

    #[inline]
    pub fn eb(&self, i: usize) -> usize {
        self.ebands[i] as usize
    }

    /// Band parameters for the main CELT layer.
    pub fn band_config(&self) -> BandConfig<'_> {
        BandConfig {
            ebands: &self.ebands,
            log_n: &self.log_n,
            nb_ebands: NB_EBANDS,
            eff_ebands: NB_EBANDS,
            cache_index: &tables::CACHE_INDEX,
            cache_bits: &tables::CACHE_BITS,
        }
    }
}

/// The QEXT (quality extension) mode: a CELT mode with 14 extra bands
/// covering 20-48 kHz, sharing the MDCT size of the base mode.
#[cfg_attr(not(feature = "qext"), allow(dead_code))]
pub struct QextMode {
    ebands: [i16; NB_QEXT_BANDS + 1],
    log_n: [i16; NB_QEXT_BANDS],
    eff_ebands: usize,
}

#[cfg_attr(not(feature = "qext"), allow(dead_code))]
impl QextMode {
    pub fn new() -> Self {
        let ebands = QEXT_EBANDS;
        let log_n = QEXT_LOG_N;
        let mut eff_ebands = NB_QEXT_BANDS;
        while ebands[eff_ebands] > SHORT_MDCT_SIZE as i16 {
            eff_ebands -= 1;
        }
        QextMode {
            ebands,
            log_n,
            eff_ebands,
        }
    }

    #[inline]
    pub fn eb(&self, i: usize) -> usize {
        self.ebands[i] as usize
    }

    /// Band edges of the QEXT layer.
    #[inline]
    pub fn ebands(&self) -> &[i16] {
        &self.ebands
    }

    /// Band parameters for the QEXT layer.
    #[cfg(feature = "qext")]
    pub fn band_config(&self) -> BandConfig<'_> {
        BandConfig {
            ebands: &self.ebands,
            log_n: &self.log_n,
            nb_ebands: NB_QEXT_BANDS,
            eff_ebands: self.eff_ebands,
            cache_index: &tables::QEXT_CACHE_INDEX,
            cache_bits: &tables::QEXT_CACHE_BITS,
        }
    }
}

impl Default for QextMode {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qext_mode_covers_the_top_of_the_spectrum() {
        let q = QextMode::new();
        assert_eq!(q.eb(0), 100);
        assert_eq!(q.eb(2), SHORT_MDCT_SIZE);
        assert_eq!(q.eff_ebands, 2);
        assert_eq!(q.eb(NB_QEXT_BANDS), 240);
        assert_eq!(q.log_n[0], 27);
    }
}

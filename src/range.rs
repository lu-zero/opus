//! Opus range decoder (`docs/spec/range-coder.md`).
//!
//! All arithmetic is exact integer arithmetic.  Every special form of the
//! reference decoder is implemented through the general symbol decoder of
//! section 4, which the spec states is equivalent.

use crate::error::ilog;

/// Range decoder over one Opus frame.
#[derive(Clone, Debug)]
pub struct RangeDecoder<'a> {
    data: &'a [u8],
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u64,
    nend_bits: u32,
    rng: u32,
    val: u32,
    rem: u32,
    total: u32,
    error: bool,
}

const MAX_DIV_SMALL: usize = 16641;

const fn build_div_magic() -> [u64; MAX_DIV_SMALL + 1] {
    let mut table = [0u64; MAX_DIV_SMALL + 1];
    let mut ft = 2usize;
    while ft <= MAX_DIV_SMALL {
        table[ft] = ((1u64 << 32) + ft as u64 - 1) / ft as u64;
        ft += 1;
    }
    table
}

const DIV_MAGIC: [u64; MAX_DIV_SMALL + 1] = build_div_magic();

#[inline]
pub(crate) fn div_small(x: u32, ft: u32) -> u32 {
    if ft == 0 {
        return 0;
    }
    if ft as usize > MAX_DIV_SMALL {
        return x / ft;
    }
    let q = ((x as u64 * DIV_MAGIC[ft as usize]) >> 32) as u32;
    if q as u64 * ft as u64 > x as u64 {
        q - 1
    } else {
        q
    }
}

impl<'a> RangeDecoder<'a> {
    /// Create a new range decoder on the bytes of one Opus frame.
    pub fn new(data: &'a [u8]) -> Self {
        let mut rd = RangeDecoder {
            data,
            storage: data.len(),
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            rng: 128,
            val: 0,
            rem: 0,
            total: 9,
            error: false,
        };

        // Section 2: read the first byte (zero for an empty frame).
        let b0 = rd.read_front_byte();
        rd.rng = 128;
        rd.val = 127 - (b0 >> 1);
        rd.rem = b0;
        rd.total = 9;

        rd.normalize();
        rd
    }

    #[inline]
    fn read_front_byte(&mut self) -> u32 {
        if self.offs < self.storage {
            let b = self.data[self.offs] as u32;
            self.offs += 1;
            b
        } else {
            self.offs = self.storage;
            0
        }
    }

    #[inline]
    fn read_back_byte(&mut self) -> u32 {
        if self.end_offs < self.storage {
            let b = self.data[self.storage - 1 - self.end_offs] as u32;
            self.end_offs += 1;
            b
        } else {
            0
        }
    }

    /// Section 3: renormalise until `rng > 2^23`.
    #[inline]
    fn normalize(&mut self) {
        while self.rng <= (1u32 << 23) {
            self.total = self.total.wrapping_add(8);
            self.rng <<= 8;
            let b = self.read_front_byte();
            let sym = ((self.rem & 1) << 7) | (b >> 1);
            self.rem = b;
            self.val = (self.val.wrapping_mul(256).wrapping_add(255 - sym)) & 0x7fff_ffff;
        }
    }

    /// Current range size (`rng`).
    #[inline]
    pub fn range(&self) -> u32 {
        self.rng
    }

    /// Current value (`val`).
    #[inline]
    pub fn value(&self) -> u32 {
        self.val
    }

    /// Whether a decoded integer was out of range.
    #[inline]
    pub fn error(&self) -> bool {
        self.error
    }

    /// Section 7: whole bits used.
    #[inline]
    pub fn tell(&self) -> u32 {
        self.total - ilog(self.rng)
    }

    /// Section 7: bits used in 1/8 bit units.
    #[inline]
    pub fn tell_frac(&self) -> u32 {
        let mut l = ilog(self.rng);
        let mut r = self.rng >> (l - 16);
        for _ in 0..3 {
            r = (r * r) >> 15;
            let c = r >> 16;
            l = 2 * l + c;
            r >>= c;
        }
        8 * self.total - l
    }

    /// Section 9: final range value.
    #[inline]
    pub fn final_range(&self) -> u32 {
        self.rng
    }

    /// Section 9: shrink storage by `bytes` (used for redundant CELT frames).
    pub fn shrink(&mut self, bytes: usize) {
        self.storage = self.storage.saturating_sub(bytes);
    }

    /// Section 9: skip to the end of the frame so `tell() == 8 * storage`.
    pub fn skip_to_end(&mut self) {
        let target = (8u32).wrapping_mul(self.storage as u32);
        self.total = target + ilog(self.rng);
    }

    /// Section 2 / raw bit autodetection helper: number of storage bytes.
    #[inline]
    pub fn storage(&self) -> usize {
        self.storage
    }

    /// General symbol decoding, section 4.
    ///
    /// `ft` is the total frequency, `fl..fh` the interval of the symbol.
    fn decode_interval(&mut self, fl: u32, fh: u32, ft: u32) -> u32 {
        let scale = self.rng / ft;
        // val = val - scale * (ft - fh)
        self.val = self.val.wrapping_sub(scale.wrapping_mul(ft - fh));
        if fl > 0 {
            self.rng = scale.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(scale.wrapping_mul(ft - fh));
        }
        self.normalize();
        scale // return not used; kept for clarity
    }

    /// Decode a symbol from a frequency list.
    ///
    /// The frequencies need not sum to 256; any positive total is supported.
    pub fn decode_symbol(&mut self, freqs: &[u32]) -> u32 {
        let mut ft: u32 = 0;
        for &f in freqs {
            ft = ft.wrapping_add(f);
        }
        if ft == 0 {
            self.error = true;
            return 0;
        }
        let scale = self.rng / ft;
        let fs = ft - (self.val / scale + 1).min(ft);
        let mut fl = 0u32;
        for (i, &f) in freqs.iter().enumerate() {
            if f == 0 {
                continue;
            }
            let fh = fl + f;
            if fs < fh {
                self.val = self.val.wrapping_sub(scale.wrapping_mul(ft - fh));
                if fl > 0 {
                    self.rng = scale.wrapping_mul(fh - fl);
                } else {
                    self.rng = self.rng.wrapping_sub(scale.wrapping_mul(ft - fh));
                }
                self.normalize();
                return i as u32;
            }
            fl = fh;
        }
        self.error = true;
        0
    }

    /// Fast path of [`RangeDecoder::decode_symbol`] for frequency tables
    /// whose entries sum to 256 (all SILK PDFs).
    ///
    /// It uses `rng >> 8` and an interval walk without a division or a
    /// separate frequency sum; the result and final state are identical to
    /// `decode_symbol`.
    #[inline]
    pub fn decode_symbol_256(&mut self, freqs: &[u32]) -> u32 {
        let scale = self.rng >> 8;
        let mut fl = 0u32;
        for (i, &f) in freqs.iter().enumerate() {
            if f == 0 {
                continue;
            }
            let fh = fl + f;
            let entry = 256 - fh;
            let threshold = scale.wrapping_mul(entry);
            if self.val >= threshold {
                self.val = self.val.wrapping_sub(threshold);
                if fl > 0 {
                    self.rng = scale.wrapping_mul(fh - fl);
                } else {
                    self.rng = self.rng.wrapping_sub(threshold);
                }
                self.normalize();
                return i as u32;
            }
            fl = fh;
        }
        self.error = true;
        0
    }

    /// Fast path of [`RangeDecoder::decode_symbol`] using an 8-bit inverse
    /// cumulative frequency table whose entries sum to 256.
    ///
    /// Entry `k` is `256 - fh[k]`, matching `decode_symbol_256`.
    #[inline]
    pub fn decode_symbol_256_icdf(&mut self, icdf: &[u8]) -> u32 {
        let scale = self.rng >> 8;
        let len = icdf.len();
        let mut k = 0usize;
        let mut prev = 256u32;
        loop {
            if k >= len {
                self.error = true;
                return 0;
            }
            let cur = unsafe { *icdf.get_unchecked(k) } as u32;
            let threshold = scale.wrapping_mul(cur);
            if self.val >= threshold {
                self.val = self.val.wrapping_sub(threshold);
                if prev == 256 {
                    self.rng = self.rng.wrapping_sub(threshold);
                } else {
                    self.rng = scale.wrapping_mul(prev - cur);
                }
                self.normalize();
                return k as u32;
            }
            prev = cur;
            k += 1;
        }
    }

    /// Two-symbol specialization of [`RangeDecoder::decode_symbol_256_icdf`].
    ///
    /// `icdf0` is the inverse cumulative entry for the first symbol, i.e.
    /// the frequency of the second symbol.
    #[inline]
    pub fn decode_symbol_256_icdf2(&mut self, icdf0: u8) -> u32 {
        let scale = self.rng >> 8;
        let icdf0 = icdf0 as u32;
        let threshold = scale.wrapping_mul(icdf0);
        if self.val >= threshold {
            self.val = self.val.wrapping_sub(threshold);
            self.rng = self.rng.wrapping_sub(threshold);
            self.normalize();
            0
        } else {
            self.rng = scale.wrapping_mul(icdf0);
            self.normalize();
            1
        }
    }

    /// Decode a symbol from a list of inverse cumulative frequencies.
    ///
    /// `icdf[k] = ft - fh[k]`, entries non-increasing, last is 0.
    /// `ftb` is log2 of the total frequency.
    pub fn decode_icdf(&mut self, icdf: &[u32], ftb: u32) -> u32 {
        if icdf.is_empty() || ftb >= 32 {
            self.error = true;
            return 0;
        }
        let ft = 1u32 << ftb;
        let scale = self.rng >> ftb;
        if scale == 0 {
            self.error = true;
            return 0;
        }
        let fs = ft - (self.val / scale + 1).min(ft);
        let mut k = 0usize;
        while k < icdf.len() {
            let fh = ft - icdf[k];
            let fl = if k == 0 { 0 } else { ft - icdf[k - 1] };
            if fs >= fl && fs < fh {
                break;
            }
            k += 1;
        }
        if k >= icdf.len() {
            self.error = true;
            return (icdf.len() as u32).saturating_sub(1);
        }
        let fh = ft - icdf[k];
        let fl = if k == 0 { 0 } else { ft - icdf[k - 1] };
        let _ = self.decode_interval(fl, fh, ft);
        k as u32
    }

    /// Decode an inverse cumulative table stored as 8-bit entries.
    pub fn decode_icdf_u8(&mut self, icdf: &[u8], ftb: u32) -> u32 {
        // Convert on the fly without allocation.
        if icdf.is_empty() || ftb >= 32 {
            self.error = true;
            return 0;
        }
        let ft = 1u32 << ftb;
        let scale = self.rng >> ftb;
        if scale == 0 {
            self.error = true;
            return 0;
        }
        let fs = ft - (self.val / scale + 1).min(ft);
        let mut k = 0usize;
        loop {
            let fh = ft - icdf[k] as u32;
            let fl = if k == 0 { 0 } else { ft - icdf[k - 1] as u32 };
            if fs >= fl && fs < fh {
                break;
            }
            k += 1;
            if k >= icdf.len() {
                self.error = true;
                return (icdf.len() as u32).saturating_sub(1);
            }
        }
        let fh = ft - icdf[k] as u32;
        let fl = if k == 0 { 0 } else { ft - icdf[k - 1] as u32 };
        let scale2 = scale;
        self.val = self.val.wrapping_sub(scale2.wrapping_mul(ft - fh));
        if fl > 0 {
            self.rng = scale2.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(scale2.wrapping_mul(ft - fh));
        }
        self.normalize();
        k as u32
    }

    /// Single bit with probability `2^-logp` of being 1 (section 5).
    pub fn decode_bit(&mut self, logp: u32) -> u32 {
        let s = self.rng >> logp;
        if self.val < s {
            self.rng = s;
            self.normalize();
            1
        } else {
            self.val = self.val.wrapping_sub(s);
            self.rng = self.rng.wrapping_sub(s);
            self.normalize();
            0
        }
    }

    /// Decode a uniform integer in `0..ft` (section 6.2).
    #[inline]
    pub fn decode_uint(&mut self, ft: u32) -> u32 {
        if ft <= 1 {
            return 0;
        }
        let m = ft - 1;
        let b = ilog(m);
        if b <= 8 {
            self.decode_uniform_small(ft)
        } else {
            let r = b - 8;
            let high_ft = (m >> r) + 1;
            let h = self.decode_uniform_small(high_ft);
            let low = self.bits(r);
            let result = h.wrapping_shl(r) | low;
            if result > m {
                self.error = true;
                m
            } else {
                result
            }
        }
    }

    /// Helper for uniform decode with total <= 256 (every symbol frequency 1).
    #[inline]
    fn decode_uniform_small(&mut self, ft: u32) -> u32 {
        let scale = div_small(self.rng, ft);
        let fs = ft - (self.val / scale + 1).min(ft);
        let fl = fs;
        let fh = fs + 1;
        self.val = self.val.wrapping_sub(scale.wrapping_mul(ft - fh));
        if fl > 0 {
            self.rng = scale;
        } else {
            self.rng = self.rng.wrapping_sub(scale.wrapping_mul(ft - 1));
        }
        self.normalize();
        fs
    }

    /// Read `n` raw bits from the end of the frame (section 6.1).
    ///
    /// The codec uses at most 25 bits at once. Requests up to 32 bits are
    /// supported; larger requests set the error flag and return 0.
    pub fn bits(&mut self, n: u32) -> u32 {
        if n < 32 {
            if n == 0 {
                return 0;
            }
            self.total = self.total.wrapping_add(n);
            while self.nend_bits < n {
                let b = self.read_back_byte() as u64;
                self.end_window |= b << self.nend_bits;
                self.nend_bits += 8;
            }
            let ret = (self.end_window as u32) & ((1u32 << n) - 1);
            self.end_window >>= n;
            self.nend_bits -= n;
            return ret;
        }
        if n == 32 {
            self.total = self.total.wrapping_add(n);
            while self.nend_bits < n {
                let b = self.read_back_byte() as u64;
                self.end_window |= b << self.nend_bits;
                self.nend_bits += 8;
            }
            let ret = self.end_window as u32;
            self.end_window >>= 32;
            self.nend_bits -= 32;
            return ret;
        }
        self.error = true;
        0
    }

    /// Decode a Laplace-distributed integer (section 8.1).
    ///
    /// Used for CELT coarse energy: `f0` frequency of 0 and `decay`, both on
    /// a scale of 2^15.
    pub fn decode_laplace(&mut self, f0: u32, decay: u32) -> i32 {
        let ft: u32 = 1 << 15;
        let scale = self.rng >> 15;
        let fs = ft - (self.val / scale + 1).min(ft);

        let fl: u32;
        let mut fh: u32;
        let value: i32;

        if fs < f0 {
            fl = 0;
            fh = f0;
            value = 0;
        } else {
            // w(1) = ((2^15 - 32 - f0) * (2^14 - decay)) >> 15
            let mut w = (((32768u32 - 32 - f0) as u64 * (16384u32 - decay) as u64) >> 15) as u32;
            let mut l = f0;
            let mut k: i32 = 1;
            loop {
                if w == 0 {
                    // Tail: each magnitude has frequency 1 for -k and +k.
                    let delta = (fs - l) / 2;
                    k += delta as i32;
                    l += delta * 2;
                    if fs == l {
                        // -k
                        fl = l;
                        fh = l + 1;
                        value = -k;
                    } else {
                        // +k
                        fl = l + 1;
                        fh = l + 2;
                        value = k;
                    }
                    break;
                }
                // -k occupies [l, l + w + 1)
                let neg_end = l + w + 1;
                if fs < neg_end {
                    fl = l;
                    fh = neg_end;
                    value = -k;
                    break;
                }
                // +k occupies [neg_end, neg_end + w + 1)
                let pos_end = neg_end + w + 1;
                if fs < pos_end {
                    fl = neg_end;
                    fh = pos_end;
                    value = k;
                    break;
                }
                l = pos_end;
                w = (((2u64 * w as u64) * decay as u64) >> 15) as u32;
                k += 1;
            }
        }

        // Clip upper end to ft.
        if fh > ft {
            fh = ft;
        }
        let scale2 = scale;
        self.val = self.val.wrapping_sub(scale2.wrapping_mul(ft - fh));
        if fl > 0 {
            self.rng = scale2.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(scale2.wrapping_mul(ft - fh));
        }
        self.normalize();
        value
    }

    /// Decode a triangular-distribution split angle (section 8.2).
    ///
    /// `q` must be even; the result is in `0..=q`.
    pub fn decode_triangular(&mut self, q: u32) -> u32 {
        let h = q / 2;
        let ft = (h + 1) * (h + 1);
        let scale = div_small(self.rng, ft);
        let fs = ft - (self.val / scale + 1).min(ft);

        let k: u32;
        if fs < (h * (h + 1)) / 2 {
            k = ((isqrt((8 * fs + 1) as u64) as u32) - 1) / 2;
        } else {
            let t = (h + 1) * (h + 1) - fs - 1;
            k = (2 * (q + 1) - isqrt((8 * t + 1) as u64) as u32) / 2;
        }
        let fl = if k <= h {
            k * (k + 1) / 2
        } else {
            (h + 1) * (h + 1) - (q + 1 - k) * (q + 2 - k) / 2
        };
        let freq = (k + 1).min(q + 1 - k);
        let fh = fl + freq;

        self.val = self.val.wrapping_sub(scale.wrapping_mul(ft - fh));
        if fl > 0 {
            self.rng = scale.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(scale.wrapping_mul(ft - fh));
        }
        self.normalize();
        k
    }

    /// Decode a step-distribution split angle (section 8.3).
    ///
    /// `q` must be even; the result is in `0..=q`.
    pub fn decode_step(&mut self, q: u32) -> u32 {
        let h = q / 2;
        let ft = 3 * (h + 1) + h;
        let scale = div_small(self.rng, ft);
        let fs = ft - (self.val / scale + 1).min(ft);

        let k: u32;
        if fs < 3 * (h + 1) {
            k = fs / 3;
        } else {
            k = h + 1 + (fs - 3 * (h + 1));
        }
        let fl = if k <= h {
            3 * k
        } else {
            3 * (h + 1) + (k - h - 1)
        };
        let freq = if k <= h { 3 } else { 1 };
        let fh = fl + freq;

        self.val = self.val.wrapping_sub(scale.wrapping_mul(ft - fh));
        if fl > 0 {
            self.rng = scale.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(scale.wrapping_mul(ft - fh));
        }
        self.normalize();
        k
    }

    /// Laplace variant with explicit zero probability (section 8.4, DRED).
    ///
    /// `p0` and `decay` are out of 2^15.
    pub fn decode_laplace_dred(&mut self, p0: i32, decay: i32) -> i32 {
        let z = 32768 - p0;
        // Sign class inverse table: z, z/2, 0 with ftb 15.
        let tab = [z as u32, (z / 2) as u32, 0u32];
        let cls = self.decode_icdf(&tab, 15);
        if cls == 0 {
            return 0;
        }
        let mut table = [0u32; 8];
        table[0] = 7.max(decay as u32);
        for i in 1..7 {
            table[i] =
                (7 - i as i32).max(((table[i - 1] as i64 * decay as i64) >> 15) as i32) as u32;
        }
        table[7] = 0;
        let mut mag: i64 = 1;
        loop {
            let sym = self.decode_icdf(&table, 15);
            mag += sym as i64;
            if sym != 7 {
                break;
            }
            if mag > 1 << 30 {
                mag = 1 << 30;
                break;
            }
        }
        if cls == 1 {
            mag as i32
        } else {
            -(mag as i32)
        }
    }
}

/// Exact integer square root, rounded down.
#[inline]
pub fn isqrt(x: u64) -> u64 {
    x.isqrt()
}

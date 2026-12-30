//! Opus range decoder.
//!
//! This is a faithful port of the reference range coder described in
//! RFC 6716 section 4.1 (`celt/entdec.c` in libopus), using 32-bit
//! arithmetic so that the behaviour is identical on every platform.
//!
//! The decoder reads the range-coded symbols from the front of the buffer
//! and "raw" bits from the end, which is what allows the two to share one
//! packet without an explicit split point.

/// Total of a CELT ICDF table and its cumulative distribution.
///
/// `dist` is the *ascending* cumulative distribution: symbol `k` occupies
/// `[dist[k-1], dist[k])`, with an implicit lower bound of zero.  The last
/// entry is always `total`.
#[derive(Debug, Clone, Copy)]
pub struct ICDFContext {
    /// Total frequency of the distribution (always a power of two).
    pub total: usize,
    /// Ascending cumulative distribution, ending with `total`.
    pub dist: &'static [usize],
}

impl ICDFContext {
    /// Total frequency.
    #[inline]
    pub fn total(&self) -> u32 {
        self.total as u32
    }
}

const EC_SYM_BITS: u32 = 8;
const EC_CODE_BITS: u32 = 32;
const EC_SYM_MAX: u32 = (1 << EC_SYM_BITS) - 1;
const EC_CODE_TOP: u32 = 1 << (EC_CODE_BITS - 1);
const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS;
const EC_CODE_EXTRA: u32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1;
const EC_WINDOW_SIZE: u32 = 32;
const EC_UINT_BITS: u32 = 8;
const BITRES: u32 = 3;

/// Integer log2, rounded up: `ilog(0) == 0`, `ilog(1) == 1`, `ilog(2) == 2`.
#[inline]
pub(crate) fn ilog(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// Opus range decoder.
#[derive(Debug)]
pub struct RangeDecoder<'a> {
    buf: &'a [u8],
    /// Offset of the next byte read from the front.
    offs: usize,
    /// Offset of the next byte read from the end.
    end_offs: usize,
    /// Bits buffered from the end of the buffer.
    end_window: u32,
    /// Number of valid bits in `end_window`.
    nend_bits: u32,
    /// Offset from which `tell()` subtracts partial bits.
    nbits_total: u32,
    /// Size of the current range.
    pub(crate) range: u32,
    /// Difference between the coded value and the low end of the range.
    value: u32,
    /// The last byte read from the front.
    rem: u8,
    /// Saved normalization factor from `decode()`.
    ext: u32,
    /// Set when a decode operation detected an inconsistency.
    error: bool,
    /// Total size of the buffer in bits.
    size_in_bits: usize,
}

impl<'a> RangeDecoder<'a> {
    /// Create a decoder for `buf`.
    pub fn new(buf: &'a [u8]) -> Self {
        let mut dec = RangeDecoder {
            buf,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            // Compensate for the bits added by the initial normalization.
            nbits_total: EC_CODE_BITS + 1
                - ((EC_CODE_BITS - EC_CODE_EXTRA) / EC_SYM_BITS) * EC_SYM_BITS,
            range: 1 << EC_CODE_EXTRA,
            value: 0,
            rem: 0,
            ext: 0,
            error: false,
            size_in_bits: buf.len() * 8,
        };
        dec.rem = dec.read_byte();
        dec.value = dec.range - 1 - (dec.rem as u32 >> (EC_SYM_BITS - EC_CODE_EXTRA));
        dec.normalize();
        dec
    }

    #[inline]
    fn read_byte(&mut self) -> u8 {
        let byte = self.buf.get(self.offs).copied().unwrap_or(0);
        self.offs += 1;
        byte
    }

    #[inline]
    fn read_byte_from_end(&mut self) -> u8 {
        // Raw bits are read from the end of the *current* storage, which can
        // be shorter than the input after shrink_storage().
        let storage = self.size_in_bits / 8;
        if self.end_offs < storage {
            self.end_offs += 1;
            self.buf[storage - self.end_offs]
        } else {
            0
        }
    }

    /// Normalize the range so it lies entirely in the high-order symbol.
    #[inline]
    fn normalize(&mut self) {
        while self.range <= EC_CODE_BOT {
            self.nbits_total += EC_SYM_BITS;
            self.range <<= EC_SYM_BITS;
            // Use the remaining bits from the last symbol and the new one.
            let sym = self.rem as u32;
            self.rem = self.read_byte();
            let sym = (sym << EC_SYM_BITS | self.rem as u32) >> (EC_SYM_BITS - EC_CODE_EXTRA);
            self.value =
                (self.value << EC_SYM_BITS).wrapping_add(EC_SYM_MAX & !sym) & (EC_CODE_TOP - 1);
        }
    }

    /// Decode a symbol with total frequency `ft` (RFC 6716 `ec_decode()`).
    ///
    /// Returns the "high" value: the decoder counterpart of the cumulative
    /// frequency, counted from the top of the interval.
    #[inline]
    pub fn decode(&mut self, ft: u32) -> u32 {
        debug_assert!(ft > 0);
        self.ext = self.range / ft;
        let s = self.value / self.ext;
        ft - (s + 1).min(ft)
    }

    /// Like [`decode`](Self::decode) for `ft == 1 << bits`.
    #[inline]
    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        debug_assert!(bits < 32);
        self.ext = self.range >> bits;
        let s = self.value / self.ext;
        (1u32 << bits) - (s + 1).min(1u32 << bits)
    }

    /// Consume the decoded symbol (RFC 6716 `ec_dec_update()`).
    #[inline]
    pub fn update(&mut self, fl: u32, fh: u32, ft: u32) {
        let s = self.ext * (ft - fh);
        self.value -= s;
        self.range = if fl > 0 {
            self.ext * (fh - fl)
        } else {
            self.range - s
        };
        debug_assert_ne!(self.range, 0);
        self.normalize();
    }

    /// Decode a bit with probability `1/(1 << logp)` of being one.
    #[inline]
    pub fn decode_bit_logp(&mut self, logp: u32) -> bool {
        let r = self.range;
        let d = self.value;
        let s = r >> logp;
        let ret = d < s;
        if !ret {
            self.value = d - s;
        }
        self.range = if ret { s } else { r - s };
        self.normalize();
        ret
    }

    /// Decode a symbol from a descending ICDF table (`icdf[i] == total - cdf[i]`,
    /// ending with 0), as used by the reference implementation.
    pub fn decode_icdf_raw(&mut self, icdf: &[u8], ftb: u32) -> usize {
        let mut s = self.range;
        let d = self.value;
        let r = s >> ftb;
        let mut ret = 0;
        loop {
            let t = s;
            s = r * icdf[ret] as u32;
            // This mirrors the reference do/while: stop as soon as d >= s.
            if d >= s {
                self.value = d - s;
                self.range = t - s;
                self.normalize();
                return ret;
            }
            ret += 1;
        }
    }

    /// Alias of [`decode_bit_logp`](Self::decode_bit_logp) kept for CELT.
    #[inline]
    pub fn decode_logp(&mut self, logp: usize) -> bool {
        self.decode_bit_logp(logp as u32)
    }

    /// Alias of [`decode_bits`](Self::decode_bits) kept for CELT.
    #[inline]
    pub fn rawbits(&mut self, len: usize) -> usize {
        self.decode_bits(len as u32) as usize
    }

    /// Alias of [`decode_uint`](Self::decode_uint) kept for CELT/SILK.
    #[inline]
    pub fn decode_uniform(&mut self, len: usize) -> usize {
        self.decode_uint(len as u32) as usize
    }

    /// Decode a symbol from a descending 16-bit ICDF table
    /// (`ec_dec_icdf16()` in the reference).
    pub fn decode_icdf16_raw(&mut self, icdf: &[u16], ftb: u32) -> usize {
        let mut s = self.range;
        let d = self.value;
        let r = s >> ftb;
        let mut ret = 0;
        loop {
            let t = s;
            s = r * icdf[ret] as u32;
            if d >= s {
                self.value = d - s;
                self.range = t - s;
                self.normalize();
                return ret;
            }
            ret += 1;
        }
    }

    /// Decode a symbol from an [`ICDFContext`] (ascending cumulative form).
    pub fn decode_icdf(&mut self, icdf: &ICDFContext) -> usize {
        let total = icdf.total as u32;
        let ftb = ilog(total - 1);
        debug_assert_eq!(1 << ftb, total);
        let mut s = self.range;
        let d = self.value;
        let r = s >> ftb;
        let mut ret = 0;
        loop {
            let t = s;
            // Convert the ascending CDF to the reference descending ICDF.
            s = r * (total - icdf.dist[ret] as u32);
            if d >= s {
                self.value = d - s;
                self.range = t - s;
                self.normalize();
                return ret;
            }
            ret += 1;
        }
    }

    /// Decode a uniformly distributed integer in `0..ft` (RFC 6716
    /// `ec_dec_uint()`).
    pub fn decode_uint(&mut self, ft: u32) -> u32 {
        debug_assert!(ft > 0);
        if ft <= 1 {
            return 0;
        }
        let ft_max = ft - 1;
        let ftb = ilog(ft_max);
        if ftb > EC_UINT_BITS {
            let ftb = ftb - EC_UINT_BITS;
            let ft = (ft_max >> ftb) + 1;
            let s = self.decode(ft);
            self.update(s, s + 1, ft);
            let t = (s << ftb) | self.decode_bits(ftb);
            if t <= ft_max {
                t
            } else {
                self.error = true;
                ft_max
            }
        } else {
            let s = self.decode(ft_max + 1);
            self.update(s, s + 1, ft_max + 1);
            s
        }
    }

    /// Decode `bits` raw bits from the end of the buffer
    /// (RFC 6716 `ec_dec_bits()`).
    pub fn decode_bits(&mut self, bits: u32) -> u32 {
        debug_assert!(bits <= 32);
        let mut window = self.end_window;
        let mut available = self.nend_bits;
        if available < bits {
            loop {
                window |= (self.read_byte_from_end() as u32) << available;
                available += EC_SYM_BITS;
                if available > EC_WINDOW_SIZE - EC_SYM_BITS {
                    break;
                }
            }
        }
        let ret = if bits == 32 {
            window
        } else {
            window & ((1u32 << bits) - 1)
        };
        window >>= bits;
        available -= bits;
        self.end_window = window;
        self.nend_bits = available;
        self.nbits_total += bits;
        ret
    }

    /// Number of bits used so far, rounded up (RFC 6716 `ec_tell()`).
    #[inline]
    pub fn tell(&self) -> u32 {
        self.nbits_total - ilog(self.range)
    }

    /// Number of bits used so far, in 1/8 bit units
    /// (RFC 6716 `ec_tell_frac()`).
    pub fn tell_frac(&self) -> u32 {
        let nbits = self.nbits_total << BITRES;
        let mut l = ilog(self.range);
        let mut r = self.range >> (l - 16);
        for _ in 0..BITRES {
            r = r * r >> 15;
            let b = r >> 16;
            l = l << 1 | b;
            r >>= b;
        }
        nbits - l
    }

    /// Total size of the input, in bits.
    #[inline]
    pub fn len(&self) -> usize {
        self.size_in_bits
    }

    /// Whether the input is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size_in_bits == 0
    }

    /// Bits still available, saturating at zero.
    #[inline]
    pub fn available(&self) -> usize {
        self.size_in_bits.saturating_sub(self.tell() as usize)
    }

    /// 1/8 bits still available, saturating at zero.
    #[inline]
    pub fn available_frac(&self) -> usize {
        (self.size_in_bits * 8).saturating_sub(self.tell_frac() as usize)
    }

    /// Whether the decoder detected an error.
    #[inline]
    pub fn error(&self) -> bool {
        self.error
    }

    /// Current range, for tests and diagnostics.
    #[inline]
    pub fn range(&self) -> u32 {
        self.range
    }

    /// Remove `bytes` from the end of the storage.
    ///
    /// This mirrors libopus' `dec.storage -= bytes` when a redundant CELT
    /// frame occupies the tail of an Opus frame: raw bits are then read
    /// before the redundant frame instead of from the very end.
    #[inline]
    pub fn shrink_storage(&mut self, bytes: usize) {
        debug_assert_eq!(self.nend_bits, 0, "shrink before raw bits are read");
        let storage = self.size_in_bits / 8;
        let storage = storage.saturating_sub(bytes);
        self.size_in_bits = storage * 8;
    }

    /// Pretend all remaining bits have been read.
    #[inline]
    pub fn to_end(&mut self) {
        let remaining = self.size_in_bits.saturating_sub(self.tell() as usize);
        self.nbits_total += remaining as u32;
    }
}

/// CELT-specific decoding operations built on the range coder primitives.
///
/// These keep the API used by the CELT decoder while the underlying
/// implementation is the reference one.
pub trait CeltOnly {
    /// `ec_laplace_decode()` from `celt/laplace.c`.
    fn decode_laplace(&mut self, fs: usize, decay: isize) -> isize;
    /// Triangular PDF used for theta when there is no stereo/time split.
    fn decode_triangular(&mut self, qn: usize) -> usize;
    /// Step PDF used for theta in the stereo case with N > 2.
    fn decode_step(&mut self, k0: usize) -> usize;
}

/// Minimum probability of an energy delta (out of 32768).
const LAPLACE_MINP: u32 = 1;
/// Minimum number of guaranteed representable energy deltas (one direction).
const LAPLACE_NMIN: u32 = 16;

#[inline]
fn laplace_get_freq1(fs0: u32, decay: i32) -> u32 {
    let ft = 32768 - LAPLACE_MINP * (2 * LAPLACE_NMIN) - fs0;
    (ft as i32 * (16384 - decay) >> 15) as u32
}

impl<'a> CeltOnly for RangeDecoder<'a> {
    fn decode_laplace(&mut self, fs: usize, decay: isize) -> isize {
        let mut fs = fs as u32;
        let decay = decay as i32;
        let mut val = 0isize;
        let mut fl = 0u32;
        let fm = self.decode_bin(15);
        if fm >= fs {
            val += 1;
            fl = fs;
            fs = laplace_get_freq1(fs, decay) + LAPLACE_MINP;
            // Search the decaying part of the PDF.
            while fs > LAPLACE_MINP && fm >= fl + 2 * fs {
                fs *= 2;
                fl += fs;
                fs = ((fs - 2 * LAPLACE_MINP) as i32 * decay >> 15) as u32;
                fs += LAPLACE_MINP;
                val += 1;
            }
            // Everything beyond that has probability LAPLACE_MINP.
            if fs <= LAPLACE_MINP {
                let di = (fm - fl) >> 1;
                val += di as isize;
                fl += 2 * di * LAPLACE_MINP;
            }
            if fm < fl + fs {
                val = -val;
            } else {
                fl += fs;
            }
        }
        debug_assert!(fl < 32768);
        debug_assert!(fs > 0);
        self.update(fl, (fl + fs).min(32768), 32768);
        val
    }

    fn decode_triangular(&mut self, qn: usize) -> usize {
        let qn2 = qn >> 1;
        let ft = ((qn2 + 1) * (qn2 + 1)) as u32;
        let fm = self.decode(ft);
        let (itheta, fs, fl) = if fm < (qn2 * (qn2 + 1) / 2) as u32 {
            let itheta = ((isqrt32(8 * fm + 1) - 1) >> 1) as usize;
            let fs = itheta + 1;
            let fl = itheta * (itheta + 1) >> 1;
            (itheta, fs, fl)
        } else {
            let itheta = ((2 * (qn + 1) - isqrt32(8 * (ft - fm - 1) + 1) as usize) >> 1) as usize;
            let fs = qn + 1 - itheta;
            let fl = ft as usize - ((qn + 1 - itheta) * (qn + 2 - itheta) >> 1);
            (itheta, fs, fl)
        };
        self.update(fl as u32, (fl + fs) as u32, ft);
        itheta
    }

    fn decode_step(&mut self, k0: usize) -> usize {
        // Step distribution: p0 = 3 up to x0 = qn/2, 1 afterwards.
        let x0 = k0;
        let p0 = 3usize;
        let ft = (p0 * (x0 + 1) + x0) as u32;
        let fs = self.decode(ft) as usize;
        let x = if fs < (x0 + 1) * p0 {
            fs / p0
        } else {
            x0 + 1 + (fs - (x0 + 1) * p0)
        };
        let fl = if x <= x0 {
            p0 * x
        } else {
            (x - 1 - x0) + (x0 + 1) * p0
        };
        let fh = if x <= x0 {
            p0 * (x + 1)
        } else {
            (x - x0) + (x0 + 1) * p0
        };
        self.update(fl as u32, fh as u32, ft);
        x
    }
}

/// Integer square root.
#[inline]
fn isqrt32(v: u32) -> u32 {
    if v == 0 {
        return 0;
    }
    let mut res = 0u32;
    let mut bit = 1u32 << ((31 - v.leading_zeros()) & !1);
    let mut n = v;
    while bit != 0 {
        if n >= res + bit {
            n -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn replay_reference(text: &str) {
        let mut data = None;
        let mut ops = Vec::new();
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let kind = it.next().unwrap();
            match kind {
                "seed" => {}
                "data" => {
                    let hex = it.next().unwrap();
                    data = Some(
                        (0..hex.len())
                            .step_by(2)
                            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                            .collect::<Vec<u8>>(),
                    );
                }
                "u" => ops.push((
                    0u8,
                    it.next().unwrap().parse::<u32>().unwrap(),
                    it.next().unwrap().parse::<u32>().unwrap(),
                )),
                "b" => ops.push((
                    1,
                    it.next().unwrap().parse::<u32>().unwrap(),
                    it.next().unwrap().parse::<u32>().unwrap(),
                )),
                "i" => {
                    let sym = it.next().unwrap().parse::<u32>().unwrap();
                    ops.push((2, sym, sym));
                }
                "l" => {
                    let fs = it.next().unwrap().parse::<u32>().unwrap();
                    let decay = it.next().unwrap().parse::<u32>().unwrap();
                    let val = it.next().unwrap().parse::<i32>().unwrap();
                    ops.push((3, fs | decay << 16, val as u32));
                }
                other => panic!("unknown line {other}"),
            }
        }
        let data = data.unwrap();
        let mut dec = RangeDecoder::new(&data);
        for (n, &(kind, aux, expected)) in ops.iter().enumerate() {
            let got = match kind {
                0 => dec.decode_uint(aux),
                1 => dec.decode_bits(aux),
                2 => dec.decode_icdf_raw(&[2, 1, 0], 2) as u32,
                _ => dec.decode_laplace((aux & 0xffff) as usize, (aux >> 16) as isize) as u32,
            };
            assert_eq!(got, expected, "op {n} kind {kind}");
        }
    }

    #[test]
    fn matches_reference_range_coder() {
        replay_reference(include_str!("../tests/data/range_seed1.txt"));
        replay_reference(include_str!("../tests/data/range_seed7.txt"));
    }

    fn xs(state: &mut u32) -> u32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *state = x;
        x
    }

    #[test]
    fn arbitrary_input_never_panics() {
        let mut state = 0x1234_5678u32;
        for _ in 0..200 {
            let len = (xs(&mut state) % 65) as usize;
            let data: Vec<u8> = (0..len).map(|_| xs(&mut state) as u8).collect();
            let mut dec = RangeDecoder::new(&data);
            for _ in 0..50 {
                match xs(&mut state) % 6 {
                    0 => {
                        let ft = 2 + xs(&mut state) % 30000;
                        let fs = dec.decode(ft);
                        dec.update(fs, fs + 1, ft);
                    }
                    1 => {
                        let bits = 1 + xs(&mut state) % 16;
                        let _ = dec.decode_bin(bits);
                    }
                    2 => {
                        let _ = dec.decode_bit_logp(1 + xs(&mut state) % 15);
                    }
                    3 => {
                        let _ = dec.decode_bits(xs(&mut state) % 25);
                    }
                    4 => {
                        let fs = 1 + xs(&mut state) % 32767;
                        let decay = xs(&mut state) % 16384;
                        let _ = dec.decode_laplace(fs as usize, decay as isize);
                    }
                    _ => {
                        let _ = dec.decode_icdf_raw(&[25, 23, 2, 0], 5);
                    }
                }
                assert_ne!(dec.range(), 0);
            }
        }
    }

    #[test]
    fn redundant_frame_prefix() {
        // First seven bytes of the redundant CELT frame of testvector12
        // packet 136.  The reference decoder gives bit=0 and rng=0x7fff0000.
        let data = [0x67u8, 0xbc, 0x92, 0xac, 0xbb, 0x83, 0xb1];
        let mut rd = RangeDecoder::new(&data);
        assert_eq!(rd.tell(), 1);
        assert!(!rd.decode_bit_logp(15));
        assert_eq!(rd.range(), 0x7fff_0000);
    }

    #[test]
    fn initial_tell_is_one_bit() {
        let dec = RangeDecoder::new(&[]);
        assert_eq!(dec.tell(), 1);
        assert_eq!(dec.tell_frac(), 8);
    }

    #[test]
    fn tell_is_ceil_tell_frac() {
        let data = [0xa5u8; 64];
        let mut dec = RangeDecoder::new(&data);
        for _ in 0..20 {
            let before = dec.tell_frac();
            assert_eq!(dec.tell(), (before + 7) >> 3);
            let _ = dec.decode_bit_logp(2);
        }
    }

    #[test]
    fn shrink_storage_moves_the_raw_bit_region() {
        let data = [0xaa, 0xbb, 0x34, 0x12];
        let mut dec = RangeDecoder::new(&data);
        dec.shrink_storage(2);
        assert_eq!(dec.decode_bits(8), 0xbb);
        assert_eq!(dec.decode_bits(8), 0xaa);
    }

    #[test]
    fn raw_bits_come_from_the_end() {
        // Raw bits are packed at the end of the buffer, least significant
        // byte last. Two bytes hold 16 raw bits.
        let data = [0x00, 0x00, 0x34, 0x12];
        let mut dec = RangeDecoder::new(&data);
        assert_eq!(dec.decode_bits(8), 0x12);
        assert_eq!(dec.decode_bits(8), 0x34);
        // Reading past the start of the raw region yields zeros.
        assert_eq!(dec.decode_bits(8), 0);
    }

    #[test]
    fn icdf16_matches_icdf8() {
        let data = [0x5au8; 32];
        let mut a = RangeDecoder::new(&data);
        let mut b = RangeDecoder::new(&data);
        for _ in 0..16 {
            assert_eq!(
                a.decode_icdf16_raw(&[2, 1, 0], 2),
                b.decode_icdf_raw(&[2, 1, 0], 2)
            );
        }
    }

    #[test]
    fn icdf_matches_raw_convention() {
        // Our ascending table [2,3,4]/4 is the reference [2,1,0]/4.
        let ctx = ICDFContext {
            total: 4,
            dist: &[2, 3, 4],
        };
        let data = [0x5au8; 32];
        let mut a = RangeDecoder::new(&data);
        let mut b = RangeDecoder::new(&data);
        for _ in 0..16 {
            assert_eq!(a.decode_icdf(&ctx), b.decode_icdf_raw(&[2, 1, 0], 2));
        }
    }

    #[test]
    fn isqrt() {
        for v in [0u32, 1, 2, 3, 4, 8, 9, 15, 16, 17, 1000, u32::MAX / 9] {
            let s = isqrt32(v);
            assert!(s * s <= v);
            assert!((s + 1) * (s + 1) > v);
        }
    }
}

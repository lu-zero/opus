//! SILK resampler, a port of `silk/resampler.c` and the
//! `silk/resampler_private_*` routines.
//!
//! The decoder produces 8/12/16 kHz speech which is converted to the API
//! rate with this resampler.  All arithmetic is fixed point with the same
//! rounding and delay as the reference implementation.

use super::fix::*;
use super::tables::*;

const RESAMPLER_MAX_BATCH_SIZE_MS: usize = 10;
const RESAMPLER_MAX_FS_KHZ: usize = 48;
const RESAMPLER_MAX_BATCH_SIZE_IN: usize = RESAMPLER_MAX_BATCH_SIZE_MS * RESAMPLER_MAX_FS_KHZ;
const RESAMPLER_MAX_FIR_ORDER: usize = 36;
const RESAMPLER_ORDER_FIR_12: usize = 8;
const RESAMPLER_DOWN_ORDER_FIR0: usize = 18;
const RESAMPLER_DOWN_ORDER_FIR1: usize = 24;
const RESAMPLER_DOWN_ORDER_FIR2: usize = 36;

const UP2_HQ_0: [i32; 3] = [1746, 14986, 39083 - 65536];
const UP2_HQ_1: [i32; 3] = [6854, 25769, 55542 - 65536];

const USE_COPY: usize = 0;
const USE_UP2_HQ: usize = 1;
const USE_IIR_FIR: usize = 2;
const USE_DOWN_FIR: usize = 3;

/// Decoder delay compensation, indexed `[in][out]` over
/// `{8, 12, 16}` x `{8, 12, 16, 24, 48, 96}` kHz.
const DELAY_MATRIX_DEC: [[i8; 6]; 3] =
    [[4, 0, 2, 0, 0, 0], [0, 9, 4, 7, 4, 4], [0, 3, 12, 7, 7, 7]];

fn rate_id(r: usize) -> usize {
    // IMIN(5, (((R >> 12) - (R > 16000)) >> (R > 24000)) - 1)
    let v = (((r >> 12) - (r > 16000) as usize) >> (r > 24000) as usize) - 1;
    v.min(5)
}

#[derive(Debug, Clone)]
pub struct ResamplerState {
    iir: [i32; 6],
    fir32: [i32; RESAMPLER_MAX_FIR_ORDER],
    fir16: [i16; RESAMPLER_MAX_FIR_ORDER],
    delay_buf: [i16; 96],
    function: usize,
    batch_size: usize,
    inv_ratio_q16: i32,
    fir_order: usize,
    fir_fracs: usize,
    fs_in_khz: usize,
    fs_out_khz: usize,
    input_delay: usize,
    coefs: &'static [i16],
}

impl Default for ResamplerState {
    fn default() -> Self {
        ResamplerState {
            iir: [0; 6],
            fir32: [0; RESAMPLER_MAX_FIR_ORDER],
            fir16: [0; RESAMPLER_MAX_FIR_ORDER],
            delay_buf: [0; 96],
            function: 0,
            batch_size: 0,
            inv_ratio_q16: 0,
            fir_order: 0,
            fir_fracs: 0,
            fs_in_khz: 0,
            fs_out_khz: 0,
            input_delay: 0,
            coefs: &[],
        }
    }
}

/// The 12 polyphase rows of [`RESAMPLER_FRAC_FIR_12`] laid out as one
/// contiguous 8-tap vector: `[fwd[0..4], rev[3], rev[2], rev[1], rev[0]]`.
/// Entry `k` then multiplies `buf[b + k]`.
const FIR12_COEFS: [[i16; 8]; 12] = build_fir12_coefs();

const fn build_fir12_coefs() -> [[i16; 8]; 12] {
    let mut rows = [[0i16; 8]; 12];
    let mut t = 0;
    while t < 12 {
        let f = t * 4;
        let r = (11 - t) * 4;
        let mut k = 0;
        while k < 4 {
            rows[t][k] = RESAMPLER_FRAC_FIR_12[f + k];
            rows[t][4 + k] = RESAMPLER_FRAC_FIR_12[r + 3 - k];
            k += 1;
        }
        t += 1;
    }
    rows
}

/// Eight-tap fixed-point FIR with the coefficients of one
/// [`FIR12_COEFS`] row.
#[inline(always)]
fn fir8_row(buf: &[i16], coefs: &[i16; 8]) -> i32 {
    debug_assert!(buf.len() >= 8);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and the slice is long enough
        // for the 8-lane load by the debug assertion above.
        unsafe { fir8_row_neon(buf.as_ptr(), coefs.as_ptr()) }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if crate::arch::has_rvv() {
            // SAFETY: as above; the kernel only reads the eight taps.
            unsafe { rvv::fir8_dot_rvv(buf.as_ptr(), coefs.as_ptr()) }
        } else {
            fir8_row_scalar(buf, coefs)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        fir8_row_scalar(buf, coefs)
    }
}

/// Portable eight-tap dot: wrapping i32 accumulation of the i16 products.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn fir8_row_scalar(buf: &[i16], coefs: &[i16; 8]) -> i32 {
    let mut res = 0i32;
    for k in 0..8 {
        res = smlabb(res, buf[k] as i32, coefs[k] as i32);
    }
    res
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fir8_row_neon(buf: *const i16, coefs: *const i16) -> i32 {
    use core::arch::aarch64::*;
    let x = vld1q_s16(buf);
    let c = vld1q_s16(coefs);
    let acc = vmlal_s16(
        vmull_s16(vget_low_s16(x), vget_low_s16(c)),
        vget_high_s16(x),
        vget_high_s16(c),
    );
    vaddvq_s32(acc)
}

/// Two 8-tap dots, rounded and saturated to the two output samples.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fir8_pair_neon(
    b1: *const i16,
    b2: *const i16,
    c1: *const i16,
    c2: *const i16,
) -> core::arch::aarch64::int16x4_t {
    use core::arch::aarch64::*;
    let x1 = vld1q_s16(b1);
    let x2 = vld1q_s16(b2);
    let c1 = vld1q_s16(c1);
    let c2 = vld1q_s16(c2);
    let a1 = vmlal_s16(
        vmull_s16(vget_low_s16(x1), vget_low_s16(c1)),
        vget_high_s16(x1),
        vget_high_s16(c1),
    );
    let a2 = vmlal_s16(
        vmull_s16(vget_low_s16(x2), vget_low_s16(c2)),
        vget_high_s16(x2),
        vget_high_s16(c2),
    );
    // [a0+a1, a2+a3, b0+b1, b2+b3] then [sumA, sumB, sumA, sumB].
    let p = vpaddq_s32(a1, a2);
    let p = vpaddq_s32(p, p);
    let r = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<14>(p), vdupq_n_s32(1)));
    vqmovn_s32(r)
}

/// Four 8-tap dots, rounded and saturated to the four output samples.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fir8_quad_neon(
    b1: *const i16,
    b2: *const i16,
    b3: *const i16,
    b4: *const i16,
    c1: *const i16,
    c2: *const i16,
    c3: *const i16,
    c4: *const i16,
) -> core::arch::aarch64::int16x4_t {
    use core::arch::aarch64::*;
    macro_rules! dot {
        ($b:expr, $c:expr) => {{
            let x = vld1q_s16($b);
            let c = vld1q_s16($c);
            vmlal_s16(
                vmull_s16(vget_low_s16(x), vget_low_s16(c)),
                vget_high_s16(x),
                vget_high_s16(c),
            )
        }};
    }
    let a1 = dot!(b1, c1);
    let a2 = dot!(b2, c2);
    let a3 = dot!(b3, c3);
    let a4 = dot!(b4, c4);
    let p = vpaddq_s32(vpaddq_s32(a1, a2), vpaddq_s32(a3, a4));
    let r = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<14>(p), vdupq_n_s32(1)));
    vqmovn_s32(r)
}

/// RVV 1.0 kernels for the resampler FIR interpolation.
///
/// Every kernel is vector-length agnostic: no lane count is assumed, each
/// `vsetvli` uses the remaining element count as AVL, and no buffer is sized
/// from `VLEN`.  `e16/m1` and `e32/m2` are the only configurations used and
/// both are valid down to VLEN=64 (VLMAX 4), where the tap loops simply run
/// more iterations.  All vector memory accesses are e16 on i16-aligned
/// pointers, so they stay naturally aligned.
///
/// The kernels are only entered when [`rvv_available`] reports the V
/// extension; the module itself is compiled on every riscv64 target and
/// `.option arch, +v` lets the assembler accept the instructions without a
/// global `+v` target feature.
#[cfg(target_arch = "riscv64")]
mod rvv {
    use core::arch::global_asm;

    global_asm!(
        r#"
        .option push
        .option arch, +v
        .text

        // i32 fir8_dot(const i16 *buf, const i16 *coefs)
        //
        // Wrapping i32 sum of the eight i16 products.  The tap loop runs with
        // AVL = remaining taps and accumulates every chunk into the same
        // e32/m2 lanes, so one vredsum over the whole group is exact for any
        // VLEN: with VLEN=64 the two chunks of four taps land in the same
        // four lanes and the reduce covers exactly those.
        //
        // Clobbers: t0-t2, a0-a1, v8-v14, vl, vtype.
        .balign 4
        .globl fir8_dot_rvv
        .hidden fir8_dot_rvv
        .type fir8_dot_rvv, @function
    fir8_dot_rvv:
        li t1, 8
        vsetvli t0, x0, e32, m2, ta, ma
        vmv.v.i v10, 0
    1:  vsetvli t0, t1, e16, m1, ta, ma
        sub t1, t1, t0
        vle16.v v8, (a0)
        vle16.v v9, (a1)
        vwmacc.vv v10, v8, v9
        slli t2, t0, 1
        add a0, a0, t2
        add a1, a1, t2
        bnez t1, 1b
        vsetvli t0, x0, e32, m2, ta, ma
        vmv.v.i v12, 0
        vredsum.vs v14, v10, v12
        vmv.x.s a0, v14
        ret
        .size fir8_dot_rvv, .-fir8_dot_rvv

        // void fir8_quad(i16 *out, const i16 *b1, const i16 *b2,
        //                const i16 *b3, const i16 *b4, const i16 *c1,
        //                const i16 *c2, const i16 *c3, const i16 *c4)
        //
        // Four independent 8-tap dots, each rounded as
        // ((p >> 14) + 1) >> 1 and saturated to i16, stored as four samples.
        // c4 is the ninth argument, passed on the stack at 0(sp).
        //
        // Clobbers: t0-t5, a1-a7, v8-v26, vl, vtype.
        .balign 4
        .globl fir8_quad_rvv
        .hidden fir8_quad_rvv
        .type fir8_quad_rvv, @function
    fir8_quad_rvv:
        ld t5, 0(sp)
        li t1, 8
        vsetvli t0, x0, e32, m2, ta, ma
        vmv.v.i v10, 0
        vmv.v.i v12, 0
        vmv.v.i v14, 0
        vmv.v.i v16, 0
    1:  vsetvli t0, t1, e16, m1, ta, ma
        vle16.v v8, (a1)
        vle16.v v9, (a5)
        vwmacc.vv v10, v8, v9
        vle16.v v8, (a2)
        vle16.v v9, (a6)
        vwmacc.vv v12, v8, v9
        vle16.v v8, (a3)
        vle16.v v9, (a7)
        vwmacc.vv v14, v8, v9
        vle16.v v8, (a4)
        vle16.v v9, (t5)
        vwmacc.vv v16, v8, v9
        sub t1, t1, t0
        beqz t1, 2f
        slli t2, t0, 1
        add a1, a1, t2
        add a2, a2, t2
        add a3, a3, t2
        add a4, a4, t2
        add a5, a5, t2
        add a6, a6, t2
        add a7, a7, t2
        add t5, t5, t2
        j 1b
    2:  vsetvli t0, x0, e32, m2, ta, ma
        vmv.v.i v18, 0
        vredsum.vs v20, v10, v18
        vredsum.vs v22, v12, v18
        vredsum.vs v24, v14, v18
        vredsum.vs v26, v16, v18
        vslideup.vi v20, v22, 1
        vslideup.vi v20, v24, 2
        vslideup.vi v20, v26, 3
        li t1, 4
        vsetvli t0, t1, e32, m2, ta, ma
        vsra.vi v20, v20, 14
        vadd.vi v20, v20, 1
        vsra.vi v20, v20, 1
        vsetvli t0, t1, e16, m1, ta, ma
        vnclip.wi v8, v20, 0
        vse16.v v8, (a0)
        ret
        .size fir8_quad_rvv, .-fir8_quad_rvv


        .section .note.GNU-stack,"",@progbits
        .option pop
        "#
    );

    extern "C" {
        /// Dot product of eight i16 taps, wrapping i32 accumulation.
        pub fn fir8_dot_rvv(buf: *const i16, coefs: *const i16) -> i32;
        /// Four 8-tap dots, rounded and saturated, stored to `out[0..4]`.
        #[allow(clippy::too_many_arguments)]
        pub fn fir8_quad_rvv(
            out: *mut i16,
            b1: *const i16,
            b2: *const i16,
            b3: *const i16,
            b4: *const i16,
            c1: *const i16,
            c2: *const i16,
            c3: *const i16,
            c4: *const i16,
        );
    }
}

impl ResamplerState {
    /// `silk_resampler_init` for the decoder direction.
    pub fn init(&mut self, fs_hz_in: usize, fs_hz_out: usize) {
        *self = ResamplerState::default();
        self.input_delay = DELAY_MATRIX_DEC[rate_id(fs_hz_in)][rate_id(fs_hz_out)] as usize;
        self.fs_in_khz = fs_hz_in / 1000;
        self.fs_out_khz = fs_hz_out / 1000;
        self.batch_size = self.fs_in_khz * RESAMPLER_MAX_BATCH_SIZE_MS;

        let mut up2x = 0;
        if fs_hz_out > fs_hz_in {
            if fs_hz_out == fs_hz_in * 2 {
                self.function = USE_UP2_HQ;
            } else {
                self.function = USE_IIR_FIR;
                up2x = 1;
            }
        } else if fs_hz_out < fs_hz_in {
            self.function = USE_DOWN_FIR;
            if fs_hz_out * 4 == fs_hz_in * 3 {
                self.fir_fracs = 3;
                self.fir_order = RESAMPLER_DOWN_ORDER_FIR0;
                self.coefs = RESAMPLER_3_4_COEFS;
            } else if fs_hz_out * 3 == fs_hz_in * 2 {
                self.fir_fracs = 2;
                self.fir_order = RESAMPLER_DOWN_ORDER_FIR0;
                self.coefs = RESAMPLER_2_3_COEFS;
            } else if fs_hz_out * 2 == fs_hz_in {
                self.fir_fracs = 1;
                self.fir_order = RESAMPLER_DOWN_ORDER_FIR1;
                self.coefs = RESAMPLER_1_2_COEFS;
            } else if fs_hz_out * 3 == fs_hz_in {
                self.fir_fracs = 1;
                self.fir_order = RESAMPLER_DOWN_ORDER_FIR2;
                self.coefs = RESAMPLER_1_3_COEFS;
            } else if fs_hz_out * 4 == fs_hz_in {
                self.fir_fracs = 1;
                self.fir_order = RESAMPLER_DOWN_ORDER_FIR2;
                self.coefs = RESAMPLER_1_4_COEFS;
            } else if fs_hz_out * 6 == fs_hz_in {
                self.fir_fracs = 1;
                self.fir_order = RESAMPLER_DOWN_ORDER_FIR2;
                self.coefs = RESAMPLER_1_6_COEFS;
            } else {
                self.function = USE_COPY;
            }
        } else {
            self.function = USE_COPY;
        }

        self.inv_ratio_q16 = (((fs_hz_in as i32) << (14 + up2x)) / fs_hz_out as i32) << 2;
        while smulww(self.inv_ratio_q16, fs_hz_out as i32) < ((fs_hz_in as i32) << up2x) {
            self.inv_ratio_q16 += 1;
        }
    }

    /// Output sample rate this resampler was configured for.
    pub fn api_hz(&self) -> usize {
        self.fs_out_khz * 1000
    }

    /// `silk_resampler`: resample one frame into `out`.
    ///
    /// Writes at most `out.len()` samples; the reference can produce a
    /// couple of extra samples at the tail which its callers discard.
    pub fn resample(&mut self, out: &mut [i16], input: &[i16], in_len: usize) {
        debug_assert!(in_len >= self.fs_in_khz);
        debug_assert!(self.input_delay <= self.fs_in_khz);

        let n_samples = self.fs_in_khz - self.input_delay;
        self.delay_buf[self.input_delay..self.input_delay + n_samples]
            .copy_from_slice(&input[..n_samples]);

        let delay_buf = self.delay_buf;
        match self.function {
            USE_UP2_HQ => {
                self.up2_hq_wrapper(out, &delay_buf[..self.fs_in_khz]);
                if out.len() > self.fs_out_khz {
                    // The second call covers `inLen - Fs_in_kHz` samples
                    // starting at `in[nSamples]`, i.e. it stops `input_delay`
                    // samples before the end of `input`.
                    self.up2_hq_wrapper(
                        &mut out[self.fs_out_khz..],
                        &input[n_samples..in_len - self.input_delay],
                    );
                }
            }
            USE_IIR_FIR => {
                self.iir_fir(out, &delay_buf[..self.fs_in_khz], self.fs_in_khz);
                if out.len() > self.fs_out_khz {
                    self.iir_fir(
                        &mut out[self.fs_out_khz..],
                        &input[n_samples..in_len],
                        in_len - self.fs_in_khz,
                    );
                }
            }
            USE_DOWN_FIR => {
                self.down_fir(out, &delay_buf[..self.fs_in_khz], self.fs_in_khz);
                if out.len() > self.fs_out_khz {
                    self.down_fir(
                        &mut out[self.fs_out_khz..],
                        &input[n_samples..in_len],
                        in_len - self.fs_in_khz,
                    );
                }
            }
            _ => {
                let n = self.fs_in_khz.min(out.len());
                out[..n].copy_from_slice(&delay_buf[..n]);
                let start = self.fs_out_khz;
                if out.len() > start {
                    let n = (in_len - self.fs_in_khz).min(out.len() - start);
                    out[start..start + n].copy_from_slice(&input[n_samples..n_samples + n]);
                }
            }
        }

        let d = self.input_delay;
        self.delay_buf[..d].copy_from_slice(&input[in_len - d..in_len]);
    }

    /// `silk_resampler_private_up2_HQ_wrapper`.
    fn up2_hq_wrapper(&mut self, out: &mut [i16], input: &[i16]) {
        self.up2_hq(out, input, input.len());
    }

    /// `silk_resampler_private_up2_HQ`.
    fn up2_hq(&mut self, out: &mut [i16], input: &[i16], len: usize) {
        let s = &mut self.iir;
        for k in 0..len {
            let in32 = (input[k] as i32) << 10;

            // even output sample
            let y = in32.wrapping_sub(s[0]);
            let x = smulwb(y, UP2_HQ_0[0]);
            let out32_1 = s[0].wrapping_add(x);
            s[0] = in32.wrapping_add(x);

            let y = out32_1.wrapping_sub(s[1]);
            let x = smulwb(y, UP2_HQ_0[1]);
            let out32_2 = s[1].wrapping_add(x);
            s[1] = out32_1.wrapping_add(x);

            let y = out32_2.wrapping_sub(s[2]);
            let x = smlawb(y, y, UP2_HQ_0[2]);
            let out32_1 = s[2].wrapping_add(x);
            s[2] = out32_2.wrapping_add(x);

            out[2 * k] = sat16(rshift_round(out32_1, 10));

            // odd output sample
            let y = in32.wrapping_sub(s[3]);
            let x = smulwb(y, UP2_HQ_1[0]);
            let out32_1 = s[3].wrapping_add(x);
            s[3] = in32.wrapping_add(x);

            let y = out32_1.wrapping_sub(s[4]);
            let x = smulwb(y, UP2_HQ_1[1]);
            let out32_2 = s[4].wrapping_add(x);
            s[4] = out32_1.wrapping_add(x);

            let y = out32_2.wrapping_sub(s[5]);
            let x = smlawb(y, y, UP2_HQ_1[2]);
            let out32_1 = s[5].wrapping_add(x);
            s[5] = out32_2.wrapping_add(x);

            out[2 * k + 1] = sat16(rshift_round(out32_1, 10));
        }
    }

    /// `silk_resampler_private_IIR_FIR`, with the per-output table row
    /// precomputed and the output-capacity check hoisted out of the loop.
    /// Four output samples at a time: their dots are reduced together and
    /// stored with one 64-bit write.
    fn iir_fir(&mut self, out: &mut [i16], input: &[i16], in_len: usize) {
        #[cfg(target_arch = "aarch64")]
        use core::arch::aarch64::*;

        let mut buf = [0i16; 2 * RESAMPLER_MAX_BATCH_SIZE_IN + RESAMPLER_ORDER_FIR_12];
        buf[..RESAMPLER_ORDER_FIR_12].copy_from_slice(&self.fir16[..RESAMPLER_ORDER_FIR_12]);

        let index_increment = self.inv_ratio_q16;
        let mut in_pos = 0;
        let mut remaining = in_len;
        let mut out_pos = 0;
        loop {
            let n_samples_in = remaining.min(self.batch_size);
            self.up2_hq(
                &mut buf[RESAMPLER_ORDER_FIR_12..RESAMPLER_ORDER_FIR_12 + 2 * n_samples_in],
                &input[in_pos..in_pos + n_samples_in],
                n_samples_in,
            );

            let max_index_q16 = (n_samples_in as i32) << 17;
            if max_index_q16 > 0 {
                let n_generated = ((max_index_q16 - 1) / index_increment + 1) as usize;
                let n_write = n_generated.min(out.len().saturating_sub(out_pos));
                let mut index_q16 = 0i32;
                let mut j = 0usize;
                #[cfg(target_arch = "riscv64")]
                if crate::arch::has_rvv() {
                    while j + 4 <= n_write {
                        let t1 = smulwb(index_q16 & 0xffff, 12) as usize;
                        let b1 = (index_q16 >> 16) as usize;
                        index_q16 += index_increment;
                        let t2 = smulwb(index_q16 & 0xffff, 12) as usize;
                        let b2 = (index_q16 >> 16) as usize;
                        index_q16 += index_increment;
                        let t3 = smulwb(index_q16 & 0xffff, 12) as usize;
                        let b3 = (index_q16 >> 16) as usize;
                        index_q16 += index_increment;
                        let t4 = smulwb(index_q16 & 0xffff, 12) as usize;
                        let b4 = (index_q16 >> 16) as usize;
                        index_q16 += index_increment;
                        // SAFETY: all indices come from `index_q16` values
                        // below `n_samples_in << 17`, so
                        // `b1..b4 <= 2 * n_samples_in - 1` and the 8-tap
                        // windows fit in `buf`; all table rows are below 12 as
                        // in the single-row loop, and the caller guarantees
                        // four samples of room at `out_pos + j`.
                        unsafe {
                            rvv::fir8_quad_rvv(
                                out.as_mut_ptr().add(out_pos + j),
                                buf.as_ptr().add(b1),
                                buf.as_ptr().add(b2),
                                buf.as_ptr().add(b3),
                                buf.as_ptr().add(b4),
                                FIR12_COEFS.as_ptr().cast::<i16>().add(t1 * 8),
                                FIR12_COEFS.as_ptr().cast::<i16>().add(t2 * 8),
                                FIR12_COEFS.as_ptr().cast::<i16>().add(t3 * 8),
                                FIR12_COEFS.as_ptr().cast::<i16>().add(t4 * 8),
                            );
                        }
                        j += 4;
                    }
                }
                #[cfg(target_arch = "aarch64")]
                while j + 4 <= n_write {
                    let t1 = smulwb(index_q16 & 0xffff, 12) as usize;
                    let b1 = (index_q16 >> 16) as usize;
                    index_q16 += index_increment;
                    let t2 = smulwb(index_q16 & 0xffff, 12) as usize;
                    let b2 = (index_q16 >> 16) as usize;
                    index_q16 += index_increment;
                    let t3 = smulwb(index_q16 & 0xffff, 12) as usize;
                    let b3 = (index_q16 >> 16) as usize;
                    index_q16 += index_increment;
                    let t4 = smulwb(index_q16 & 0xffff, 12) as usize;
                    let b4 = (index_q16 >> 16) as usize;
                    index_q16 += index_increment;
                    // SAFETY: all indices come from `index_q16` values below
                    // `n_samples_in << 17`, so `b1..b4 <= 2 * n_samples_in - 1`
                    // and the 8-tap windows fit in `buf`; all table rows are
                    // below 12 as in the single-row loop.
                    let packed = unsafe {
                        fir8_quad_neon(
                            buf.as_ptr().add(b1),
                            buf.as_ptr().add(b2),
                            buf.as_ptr().add(b3),
                            buf.as_ptr().add(b4),
                            FIR12_COEFS.as_ptr().cast::<i16>().add(t1 * 8),
                            FIR12_COEFS.as_ptr().cast::<i16>().add(t2 * 8),
                            FIR12_COEFS.as_ptr().cast::<i16>().add(t3 * 8),
                            FIR12_COEFS.as_ptr().cast::<i16>().add(t4 * 8),
                        )
                    };
                    unsafe {
                        vst1_s16(out.as_mut_ptr().add(out_pos + j), packed);
                    }
                    j += 4;
                }
                #[cfg(target_arch = "aarch64")]
                while j + 2 <= n_write {
                    let t1 = smulwb(index_q16 & 0xffff, 12) as usize;
                    let b1 = (index_q16 >> 16) as usize;
                    index_q16 += index_increment;
                    let t2 = smulwb(index_q16 & 0xffff, 12) as usize;
                    let b2 = (index_q16 >> 16) as usize;
                    index_q16 += index_increment;
                    // SAFETY: both indices come from `index_q16` values
                    // below `n_samples_in << 17`, so `b1, b2 <= 2 *
                    // n_samples_in - 1` and the 8-tap windows fit in `buf`;
                    // both table rows are below 12 as in the single-row loop.
                    let packed = unsafe {
                        fir8_pair_neon(
                            buf.as_ptr().add(b1),
                            buf.as_ptr().add(b2),
                            FIR12_COEFS.as_ptr().cast::<i16>().add(t1 * 8),
                            FIR12_COEFS.as_ptr().cast::<i16>().add(t2 * 8),
                        )
                    };
                    unsafe {
                        vst1_lane_u32(
                            out.as_mut_ptr().add(out_pos + j) as *mut u32,
                            vreinterpret_u32_s16(packed),
                            0,
                        );
                    }
                    j += 2;
                }
                while j < n_write {
                    let table_index = smulwb(index_q16 & 0xffff, 12) as usize;
                    let b = (index_q16 >> 16) as usize;
                    // SAFETY: as above.
                    let res_q15 = fir8_row(unsafe { buf.get_unchecked(b..b + 8) }, unsafe {
                        FIR12_COEFS.get_unchecked(table_index)
                    });
                    out[out_pos + j] = sat16(rshift_round(res_q15, 15));
                    index_q16 += index_increment;
                    j += 1;
                }
                out_pos += n_generated;
            }

            in_pos += n_samples_in;
            remaining -= n_samples_in;
            if remaining > 0 {
                buf.copy_within(
                    2 * n_samples_in..2 * n_samples_in + RESAMPLER_ORDER_FIR_12,
                    0,
                );
            } else {
                self.fir16[..RESAMPLER_ORDER_FIR_12].copy_from_slice(
                    &buf[2 * n_samples_in..2 * n_samples_in + RESAMPLER_ORDER_FIR_12],
                );
                break;
            }
        }
    }

    /// `silk_resampler_private_down_FIR`.
    fn down_fir(&mut self, out: &mut [i16], input: &[i16], in_len: usize) {
        let mut buf = [0i32; RESAMPLER_MAX_BATCH_SIZE_IN + RESAMPLER_MAX_FIR_ORDER];
        buf[..self.fir_order].copy_from_slice(&self.fir32[..self.fir_order]);
        let fir_coefs = &self.coefs[2..];

        let index_increment = self.inv_ratio_q16;
        let mut in_pos = 0;
        let mut remaining = in_len;
        let mut out_pos = 0;
        let mut n_samples_in;
        loop {
            n_samples_in = remaining.min(self.batch_size);

            // Second-order AR filter, output in Q8.
            self.ar2(
                &mut buf[self.fir_order..self.fir_order + n_samples_in],
                &input[in_pos..in_pos + n_samples_in],
                &self.coefs[..2],
                n_samples_in,
            );

            let max_index_q16 = (n_samples_in as i32) << 16;
            let mut index_q16 = 0i32;
            while index_q16 < max_index_q16 {
                let b = (index_q16 >> 16) as usize;
                let res_q6 = match self.fir_order {
                    RESAMPLER_DOWN_ORDER_FIR0 => {
                        let interpol_ind =
                            smulwb(index_q16 & 0xffff, self.fir_fracs as i32) as usize;
                        let fwd = &fir_coefs[RESAMPLER_DOWN_ORDER_FIR0 / 2 * interpol_ind..];
                        let rev = &fir_coefs
                            [RESAMPLER_DOWN_ORDER_FIR0 / 2 * (self.fir_fracs - 1 - interpol_ind)..];
                        let mut r = 0i32;
                        for k in 0..9 {
                            r = smlawb(r, buf[b + k], fwd[k] as i32);
                        }
                        for k in 0..9 {
                            r = smlawb(r, buf[b + 17 - k], rev[k] as i32);
                        }
                        r
                    }
                    RESAMPLER_DOWN_ORDER_FIR1 => {
                        let mut r = 0i32;
                        for k in 0..12 {
                            r = smlawb(
                                r,
                                buf[b + k].wrapping_add(buf[b + 23 - k]),
                                fir_coefs[k] as i32,
                            );
                        }
                        r
                    }
                    _ => {
                        let mut r = 0i32;
                        for k in 0..18 {
                            r = smlawb(
                                r,
                                buf[b + k].wrapping_add(buf[b + 35 - k]),
                                fir_coefs[k] as i32,
                            );
                        }
                        r
                    }
                };
                if out_pos < out.len() {
                    out[out_pos] = sat16(rshift_round(res_q6, 6));
                }
                out_pos += 1;
                index_q16 += index_increment;
            }

            in_pos += n_samples_in;
            remaining -= n_samples_in;
            if remaining > 1 {
                buf.copy_within(n_samples_in..n_samples_in + self.fir_order, 0);
            } else {
                self.fir32[..self.fir_order]
                    .copy_from_slice(&buf[n_samples_in..n_samples_in + self.fir_order]);
                break;
            }
        }
    }

    /// `silk_resampler_private_AR2`.
    fn ar2(&mut self, out_q8: &mut [i32], input: &[i16], a_q14: &[i16], len: usize) {
        let s = &mut self.iir;
        for k in 0..len {
            let mut out32 = s[0].wrapping_add((input[k] as i32) << 8);
            out_q8[k] = out32;
            out32 <<= 2;
            s[0] = smlawb(s[1], out32, a_q14[0] as i32);
            s[1] = smulwb(out32, a_q14[1] as i32);
        }
    }
}

#[cfg(all(test, target_arch = "riscv64"))]
mod rvv_tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    fn lcg(seed: &mut u32) -> i16 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 16) as i16
    }

    fn fir8_scalar(buf: &[i16], coefs: &[i16; 8]) -> i32 {
        let mut res = 0i32;
        for k in 0..8 {
            res = res.wrapping_add((buf[k] as i32) * (coefs[k] as i32));
        }
        res
    }

    #[test]
    fn fir8_dot_matches_scalar() {
        let mut seed = 0x1234_5678u32;
        for _ in 0..2000 {
            let buf: Vec<i16> = (0..16).map(|_| lcg(&mut seed)).collect();
            let coefs: [i16; 8] = core::array::from_fn(|_| lcg(&mut seed));
            let want = fir8_scalar(&buf, &coefs);
            let got = unsafe { rvv::fir8_dot_rvv(buf.as_ptr(), coefs.as_ptr()) };
            assert_eq!(got, want);
        }
        // Extremes exercise the wrapping accumulation.
        for (x, c) in [
            (i16::MIN, i16::MIN),
            (i16::MAX, i16::MAX),
            (i16::MIN, i16::MAX),
        ] {
            let buf = [x; 16];
            let coefs = [c; 8];
            let want = fir8_scalar(&buf, &coefs);
            let got = unsafe { rvv::fir8_dot_rvv(buf.as_ptr(), coefs.as_ptr()) };
            assert_eq!(got, want);
        }
    }

    #[test]
    fn fir8_quad_matches_scalar() {
        let mut seed = 0x9e37_79b9u32;
        let mut out = [0i16; 8];
        for _ in 0..2000 {
            let buf: Vec<i16> = (0..32).map(|_| lcg(&mut seed)).collect();
            let mut t = [0usize; 4];
            let mut b = [0usize; 4];
            for i in 0..4 {
                t[i] = (lcg(&mut seed) as u16 as usize) % 12;
                b[i] = (lcg(&mut seed) as u16 as usize) % 24;
            }
            unsafe {
                rvv::fir8_quad_rvv(
                    out.as_mut_ptr(),
                    buf.as_ptr().add(b[0]),
                    buf.as_ptr().add(b[1]),
                    buf.as_ptr().add(b[2]),
                    buf.as_ptr().add(b[3]),
                    FIR12_COEFS.as_ptr().cast::<i16>().add(t[0] * 8),
                    FIR12_COEFS.as_ptr().cast::<i16>().add(t[1] * 8),
                    FIR12_COEFS.as_ptr().cast::<i16>().add(t[2] * 8),
                    FIR12_COEFS.as_ptr().cast::<i16>().add(t[3] * 8),
                );
            }
            for i in 0..4 {
                let want = sat16(rshift_round(
                    fir8_scalar(&buf[b[i]..], &FIR12_COEFS[t[i]]),
                    15,
                ));
                assert_eq!(out[i], want, "dot {i}");
            }
        }
    }

    #[test]
    #[ignore = "benchmark, run with --ignored --nocapture on RVV hardware"]
    fn bench_resample() {
        let mut rs = ResamplerState::default();
        rs.init(16000, 48000);
        let mut seed = 3u32;
        let input: Vec<i16> = (0..320 * 2000).map(|_| lcg(&mut seed)).collect();
        let mut out = [0i16; 968];
        let start = Instant::now();
        let mut frames = 0u32;
        for chunk in input.chunks_exact(320) {
            rs.resample(&mut out, chunk, 320);
            frames += 1;
        }
        let ns = start.elapsed().as_nanos() as f64 / frames as f64;
        black_box(&out);
        println!(
            "resample 16->48 kHz: {ns:7.1} ns per 20 ms frame ({:.1}x realtime)",
            20_000_000.0 / ns
        );
    }

    #[test]
    #[ignore = "benchmark, run with --ignored --nocapture on RVV hardware"]
    fn bench_fir8() {
        let mut seed = 7u32;
        let buf: Vec<i16> = (0..64).map(|_| lcg(&mut seed)).collect();
        let coefs: [i16; 8] = core::array::from_fn(|_| lcg(&mut seed));
        let iters = 20_000_000u32;

        let start = Instant::now();
        let mut acc = 0i32;
        for _ in 0..iters {
            acc = acc.wrapping_add(fir8_scalar(
                black_box(&buf[black_box(3)..]),
                black_box(&coefs),
            ));
        }
        let scalar_ns = start.elapsed().as_nanos() as f64 / iters as f64;
        black_box(acc);

        let start = Instant::now();
        let mut acc = 0i32;
        for _ in 0..iters {
            acc = acc.wrapping_add(unsafe {
                rvv::fir8_dot_rvv(
                    black_box(buf.as_ptr().add(black_box(3))),
                    black_box(coefs.as_ptr()),
                )
            });
        }
        let rvv_ns = start.elapsed().as_nanos() as f64 / iters as f64;
        black_box(acc);

        // Quad: four dots + rounding vs the same in scalar.
        let mut out = [0i16; 8];
        let quad_iters = 5_000_000u32;
        let start = Instant::now();
        for _ in 0..quad_iters {
            for i in 0..4 {
                let p = fir8_scalar(&buf[black_box(i * 3)..], &FIR12_COEFS[black_box(i * 2)]);
                out[i] = sat16(rshift_round(p, 15));
            }
            black_box(&out);
        }
        let quad_scalar_ns = start.elapsed().as_nanos() as f64 / quad_iters as f64;
        let start = Instant::now();
        for _ in 0..quad_iters {
            unsafe {
                rvv::fir8_quad_rvv(
                    out.as_mut_ptr(),
                    buf.as_ptr().add(black_box(0)),
                    buf.as_ptr().add(black_box(3)),
                    buf.as_ptr().add(black_box(6)),
                    buf.as_ptr().add(black_box(9)),
                    FIR12_COEFS.as_ptr().cast::<i16>().add(black_box(0)),
                    FIR12_COEFS.as_ptr().cast::<i16>().add(black_box(16)),
                    FIR12_COEFS.as_ptr().cast::<i16>().add(black_box(32)),
                    FIR12_COEFS.as_ptr().cast::<i16>().add(black_box(48)),
                );
            }
            black_box(&out);
        }
        let quad_rvv_ns = start.elapsed().as_nanos() as f64 / quad_iters as f64;

        println!(
            "fir8 dot:      scalar {scalar_ns:7.2} ns/op  rvv {rvv_ns:7.2} ns/op  speedup {:.2}x",
            scalar_ns / rvv_ns
        );
        println!(
            "fir8 quad x4:  scalar {quad_scalar_ns:7.2} ns/op  rvv {quad_rvv_ns:7.2} ns/op  speedup {:.2}x",
            quad_scalar_ns / quad_rvv_ns
        );
    }
}

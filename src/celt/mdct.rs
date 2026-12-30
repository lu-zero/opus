//! Inverse MDCT for the 48 kHz CELT mode.
//!
//! A port of the float path of `clt_mdct_backward()` from `celt/mdct.c`.

use super::fft::KissFft;
use super::tables;

/// The MDCT lookup: the transform size and the FFT for each shift.
pub struct MdctLookup {
    n: usize,
    kfft: [KissFft; 4],
}

impl MdctLookup {
    /// `n` is the full MDCT size (2 * frame size of the largest frame) and
    /// `maxshift` is the maximum number of halvings.
    pub fn new(n: usize, maxshift: usize) -> Self {
        assert!(maxshift <= 3);
        let kfft = [
            KissFft::new(n >> 2),
            KissFft::new(n >> 3),
            KissFft::new(n >> 4),
            KissFft::new(n >> 5),
        ];
        MdctLookup { n, kfft }
    }

    /// Size of the transform for `shift`.
    fn size(&self, shift: usize) -> (usize, usize, usize) {
        let mut n = self.n;
        let mut trig_off = 0;
        for _ in 0..shift {
            n >>= 1;
            trig_off += n;
        }
        (n, n >> 1, trig_off)
    }

    /// Backward (inverse) MDCT with a separate input buffer.
    ///
    /// `input` holds the MDCT coefficients, read with `stride`; `out` receives
    /// `n >> shift` samples (including the overlap region at its start).
    pub fn backward(
        &self,
        input: &[f32],
        out: &mut [f32],
        window: &[f32],
        overlap: usize,
        shift: usize,
        stride: usize,
    ) {
        let (n, n2, trig_off) = self.size(shift);
        let n4 = n >> 2;
        let half_overlap = overlap >> 1;
        assert!(input.len() > stride * (n2 - 1));
        assert!(out.len() >= half_overlap + n2 + 2);
        assert!(window.len() >= overlap);

        let trig = &tables::MDCT_TRIG[trig_off..];
        let st = &self.kfft[shift];

        // Pre-rotation: read the two halves of the spectrum with opposite
        // directions and scatter the result in bit-reversed order.
        //
        // SAFETY: xp1 = 2 * stride * i <= 2 * stride * (n4 - 1) < stride * n2
        // <= input.len(); xp2 = stride * (n2 - 1 - 2 * i) with 0 <= i < n4, so
        // n2 - 1 - 2 * i >= 1 and xp2 < input.len().  rev < n4, so
        // yp + 2 * rev + 1 <= half_overlap + n2 - 1 < out.len().  trig has
        // n2 + 2 * n4 = 2 * n entries available at this offset, and
        // 2 * i + 1 < 2 * n4.
        unsafe {
            let yp = half_overlap;
            for i in 0..n4 {
                let rev = st.bitrev_unchecked(i);
                let x1 = *input.get_unchecked(2 * stride * i);
                let x2 = *input.get_unchecked(stride * (n2 - 1 - 2 * i));
                let t0 = *trig.get_unchecked(2 * i);
                let t1 = *trig.get_unchecked(2 * i + 1);
                let yr = x2 * t1 + x1 * t0;
                let yi = x1 * t1 - x2 * t0;
                *out.get_unchecked_mut(yp + 2 * rev + 1) = yr;
                *out.get_unchecked_mut(yp + 2 * rev) = yi;
            }
        }

        self.backward_after_pre_rotate(out, window, overlap, shift, n);
    }

    /// FFT, post-rotation and TDAC folding after the pre-rotation has been
    /// stored in `out`.
    fn backward_after_pre_rotate(
        &self,
        out: &mut [f32],
        window: &[f32],
        overlap: usize,
        shift: usize,
        n: usize,
    ) {
        let n2 = n >> 1;
        let n4 = n >> 2;
        let half_overlap = overlap >> 1;
        let trig = &tables::MDCT_TRIG[self.size(shift).2..];
        let st = &self.kfft[shift];

        // N/4 complex FFT, in place.
        st.fft_impl(&mut out[half_overlap..half_overlap + 2 * n4]);

        // Post-rotate and de-shuffle from both ends of the buffer at once:
        // the imaginary part computed at one end is stored at the other.
        post_rotate(out, trig, n4, n2, half_overlap);

        // Mirror on both sides for TDAC.
        tdac_fold(out, window, overlap);
    }
}

/// Post-rotation and de-shuffle of the `n4` complex pairs starting at `yp`.
///
/// For every pair `i` the rotated real part lands at `2 * i` while the
/// rotated imaginary part lands at `2 * (n4 - 1 - i) + 1`, so the loop walks
/// both ends of the buffer at once and exchanges the imaginary parts.
#[inline]
fn post_rotate(out: &mut [f32], trig: &[f32], n4: usize, n2: usize, yp: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: only called with buffers whose lengths the caller checked.
        unsafe { neon::post_rotate(out, trig, n4, n2, yp) };
    }
    #[cfg(target_arch = "riscv64")]
    {
        if crate::arch::has_rvv() {
            // SAFETY: only called with buffers whose lengths the caller checked.
            unsafe { rvv::post_rotate(out, trig, n4, n2, yp) };
        } else {
            post_rotate_scalar(out, trig, n4, n2, yp);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    post_rotate_scalar(out, trig, n4, n2, yp);
}

fn post_rotate_scalar(out: &mut [f32], trig: &[f32], n4: usize, n2: usize, yp: usize) {
    // SAFETY: the loop touches out[yp .. yp + n2] only, which the caller
    // guarantees; trig has at least 2 * n4 entries for every shift.
    unsafe {
        let mut yp0 = yp;
        let mut yp1 = yp + n2 - 2;
        for i in 0..(n4 + 1) >> 1 {
            let mut re = *out.get_unchecked(yp0 + 1);
            let mut im = *out.get_unchecked(yp0);
            let t0 = *trig.get_unchecked(2 * i);
            let t1 = *trig.get_unchecked(2 * i + 1);
            let yr = re * t1 + im * t0;
            let yi = re * t0 - im * t1;

            re = *out.get_unchecked(yp1 + 1);
            im = *out.get_unchecked(yp1);
            *out.get_unchecked_mut(yp0) = yr;
            *out.get_unchecked_mut(yp1 + 1) = yi;

            let t0 = *trig.get_unchecked(2 * (n4 - i - 1));
            let t1 = *trig.get_unchecked(2 * (n4 - i - 1) + 1);
            let yr = re * t1 + im * t0;
            let yi = re * t0 - im * t1;
            *out.get_unchecked_mut(yp1) = yr;
            *out.get_unchecked_mut(yp0 + 1) = yi;

            yp0 += 2;
            yp1 -= 2;
        }
    }
}

/// TDAC mirror on both sides of the overlap region.
#[inline]
fn tdac_fold(out: &mut [f32], window: &[f32], overlap: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: only called with buffers whose lengths the caller checked.
        unsafe { neon::tdac_fold(out, window, overlap) };
    }
    #[cfg(target_arch = "riscv64")]
    {
        if crate::arch::has_rvv() {
            // SAFETY: only called with buffers whose lengths the caller checked.
            unsafe { rvv::tdac_fold(out, window, overlap) };
        } else {
            tdac_fold_scalar(out, window, overlap);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    tdac_fold_scalar(out, window, overlap);
}

#[allow(dead_code)] // scalar reference for non-accelerated targets and the tests
fn tdac_fold_scalar(out: &mut [f32], window: &[f32], overlap: usize) {
    // SAFETY: the loop stays inside out[0..overlap] and window[0..overlap],
    // both guaranteed by the caller.
    unsafe {
        let mut xp1 = overlap - 1;
        let mut yp1 = 0;
        let mut wp1 = 0;
        let mut wp2 = overlap - 1;
        for _ in 0..overlap / 2 {
            let x1 = *out.get_unchecked(xp1);
            let x2 = *out.get_unchecked(yp1);
            let w1 = *window.get_unchecked(wp1);
            let w2 = *window.get_unchecked(wp2);
            *out.get_unchecked_mut(yp1) = x2 * w2 - x1 * w1;
            *out.get_unchecked_mut(xp1) = x2 * w1 + x1 * w2;
            yp1 += 1;
            xp1 -= 1;
            wp1 += 1;
            wp2 -= 1;
        }
    }
}

/// NEON versions of the MDCT loops.  Every lane performs exactly the same
/// `f32` multiply/add sequence as the scalar code, so the output is
/// bit-identical.
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// Reverse the four lanes of `v`.
    #[inline(always)]
    unsafe fn rev4(v: float32x4_t) -> float32x4_t {
        let r = vrev64q_f32(v);
        vextq_f32(r, r, 2)
    }

    #[inline(always)]
    unsafe fn load_pairs(p: *const f32) -> (float32x4_t, float32x4_t) {
        let v = vld2q_f32(p);
        (v.0, v.1)
    }

    #[inline(always)]
    unsafe fn store_pairs(p: *mut f32, a: float32x4_t, b: float32x4_t) {
        vst2q_f32(p, float32x4x2_t(a, b));
    }

    /// See [`super::post_rotate`].
    ///
    /// # Safety
    ///
    /// `out` must hold `yp + n2` valid samples and `trig` at least `2 * n4`.
    pub(super) unsafe fn post_rotate(
        out: &mut [f32],
        trig: &[f32],
        n4: usize,
        n2: usize,
        yp: usize,
    ) {
        let h = (n4 + 1) >> 1;
        if n4 % 2 != 0 {
            // The paired ends would meet in the middle; use the scalar loop.
            super::post_rotate_scalar(out, trig, n4, n2, yp);
            return;
        }
        let op = out.as_mut_ptr();
        let tp = trig.as_ptr();
        let mut i = 0;
        while i + 4 <= h {
            let f = op.add(yp + 2 * i);
            let j0 = n4 - 1 - i;
            // Lowest address of the back block: lanes ascend with the pair
            // index j0 - 3 ..= j0.
            let b = op.add(yp + 2 * (j0 - 3));
            let (t0f, t1f) = load_pairs(tp.add(2 * i));
            let (t0b, t1b) = load_pairs(tp.add(2 * (j0 - 3)));
            let (imf, ref_) = load_pairs(f);
            let (imb, reb) = load_pairs(b);

            let yrf = vaddq_f32(vmulq_f32(ref_, t1f), vmulq_f32(imf, t0f));
            let yif = vsubq_f32(vmulq_f32(ref_, t0f), vmulq_f32(imf, t1f));
            let yrb = vaddq_f32(vmulq_f32(reb, t1b), vmulq_f32(imb, t0b));
            let yib = vsubq_f32(vmulq_f32(reb, t0b), vmulq_f32(imb, t1b));

            // The ends exchange their imaginary parts, in reverse lane order.
            store_pairs(f, yrf, rev4(yib));
            store_pairs(b, yrb, rev4(yif));
            i += 4;
        }
        if i < h {
            // Scalar tail, same indexing as the reference loop.
            let mut yp0 = yp + 2 * i;
            let mut yp1 = yp + n2 - 2 - 2 * i;
            for i in i..h {
                let mut re = *out.get_unchecked(yp0 + 1);
                let mut im = *out.get_unchecked(yp0);
                let t0 = *trig.get_unchecked(2 * i);
                let t1 = *trig.get_unchecked(2 * i + 1);
                let yr = re * t1 + im * t0;
                let yi = re * t0 - im * t1;

                re = *out.get_unchecked(yp1 + 1);
                im = *out.get_unchecked(yp1);
                *out.get_unchecked_mut(yp0) = yr;
                *out.get_unchecked_mut(yp1 + 1) = yi;

                let t0 = *trig.get_unchecked(2 * (n4 - i - 1));
                let t1 = *trig.get_unchecked(2 * (n4 - i - 1) + 1);
                let yr = re * t1 + im * t0;
                let yi = re * t0 - im * t1;
                *out.get_unchecked_mut(yp1) = yr;
                *out.get_unchecked_mut(yp0 + 1) = yi;

                yp0 += 2;
                yp1 -= 2;
            }
        }
    }

    /// See [`super::tdac_fold`].
    ///
    /// # Safety
    ///
    /// `out` and `window` must hold at least `overlap` samples.
    pub(super) unsafe fn tdac_fold(out: &mut [f32], window: &[f32], overlap: usize) {
        let half = overlap / 2;
        let op = out.as_mut_ptr();
        let wp = window.as_ptr();
        let mut k = 0;
        while k + 4 <= half {
            let lo = op.add(k);
            let hi = op.add(overlap - 4 - k);
            let x2 = vld1q_f32(lo);
            let x1 = rev4(vld1q_f32(hi));
            let w1 = vld1q_f32(wp.add(k));
            let w2 = rev4(vld1q_f32(wp.add(overlap - 4 - k)));
            let a = vsubq_f32(vmulq_f32(x2, w2), vmulq_f32(x1, w1));
            let b = vaddq_f32(vmulq_f32(x2, w1), vmulq_f32(x1, w2));
            vst1q_f32(lo, a);
            vst1q_f32(hi, rev4(b));
            k += 4;
        }
        while k < half {
            let xp1 = overlap - 1 - k;
            let x1 = *out.get_unchecked(xp1);
            let x2 = *out.get_unchecked(k);
            let w1 = *window.get_unchecked(k);
            let w2 = *window.get_unchecked(xp1);
            *out.get_unchecked_mut(k) = x2 * w2 - x1 * w1;
            *out.get_unchecked_mut(xp1) = x2 * w1 + x1 * w2;
            k += 1;
        }
    }
}

/// RVV versions of the MDCT loops.  Every lane performs exactly the same
/// `f32` multiply/add sequence as the scalar code, so the output is
/// bit-identical.
///
/// Both kernels are vector-length agnostic: `vsetvli` gets the remaining
/// element count in every iteration, only `e32, m1` is used (valid down to
/// VLEN=64), and no vector state is kept in memory.  The assembly contract:
/// the functions clobber the vector registers they name plus `vl`/`vtype`,
/// which they save and restore; integer `s0`-`s5` are preserved.
#[cfg(target_arch = "riscv64")]
mod rvv {
    use core::arch::global_asm;

    extern "C" {
        fn mdct_post_rotate_rvv(
            front: *mut f32,
            back: *mut f32,
            trig_front: *const f32,
            trig_back: *const f32,
            h: usize,
        );
        fn mdct_tdac_fold_rvv(out: *mut f32, window: *const f32, overlap: usize);
        fn mdct_tdac_fold_gather_rvv(out: *mut f32, window: *const f32, overlap: usize);
    }

    /// See [`super::post_rotate`].
    ///
    /// # Safety
    ///
    /// `out` must hold `yp + n2` valid samples and `trig` at least `2 * n4`.
    pub(super) unsafe fn post_rotate(
        out: &mut [f32],
        trig: &[f32],
        n4: usize,
        n2: usize,
        yp: usize,
    ) {
        let h = (n4 + 1) >> 1;
        if h == 0 || n4 % 2 != 0 {
            // Nothing to pair, or the paired ends would meet in the middle;
            // use the scalar loop.
            super::post_rotate_scalar(out, trig, n4, n2, yp);
            return;
        }
        let front = out.as_mut_ptr().add(yp);
        let back = front.add(2 * (n4 - 1));
        let trig_front = trig.as_ptr();
        let trig_back = trig_front.add(2 * (n4 - 1));
        mdct_post_rotate_rvv(front, back, trig_front, trig_back, h);
    }

    /// See [`super::tdac_fold`].
    ///
    /// # Safety
    ///
    /// `out` and `window` must hold at least `overlap` samples.
    pub(super) unsafe fn tdac_fold(out: &mut [f32], window: &[f32], overlap: usize) {
        if overlap == 0 {
            return;
        }
        mdct_tdac_fold_rvv(out.as_mut_ptr(), window.as_ptr(), overlap);
    }

    /// Gather-based variant of [`tdac_fold`], kept for the A/B benchmark.
    ///
    /// # Safety
    ///
    /// `out` and `window` must hold at least `overlap` samples.
    #[allow(dead_code)]
    pub(super) unsafe fn tdac_fold_gather(out: &mut [f32], window: &[f32], overlap: usize) {
        mdct_tdac_fold_gather_rvv(out.as_mut_ptr(), window.as_ptr(), overlap);
    }

    global_asm!(
        r#"
        .text
        .option push
        .option arch, +v

        # void mdct_post_rotate_rvv(float *front, float *back, const float *tf,
        #                           const float *tb, size_t h)
        # front/back point at the first pair of the two ends and walk towards
        # each other; tf/tb are the matching twiddle pointers.
        .global mdct_post_rotate_rvv
        .type mdct_post_rotate_rvv, @function
mdct_post_rotate_rvv:
        addi sp, sp, -64
        sd s0, 0(sp)
        sd s1, 8(sp)
        sd s2, 16(sp)
        sd s3, 24(sp)
        sd s4, 32(sp)
        sd s5, 40(sp)
        csrr t0, vtype
        csrr t1, vl
        sd t0, 48(sp)
        sd t1, 56(sp)

        mv s0, a0
        mv s1, a1
        mv s2, a2
        mv s3, a3
        mv s4, a4
        li s5, 0
        li t4, 8
        li t5, -8
1:
        sub a1, s4, s5
        vsetvli a0, a1, e32, m1, ta, ma
        slli t3, s5, 3
        add t0, s0, t3
        sub t1, s1, t3
        add t2, s2, t3
        sub t6, s3, t3

        vlse32.v v1, (t0), t4
        add t3, t0, 4
        vlse32.v v2, (t3), t4
        vlse32.v v3, (t1), t5
        add t3, t1, 4
        vlse32.v v4, (t3), t5
        vlse32.v v5, (t2), t4
        add t3, t2, 4
        vlse32.v v6, (t3), t4
        vlse32.v v7, (t6), t5
        add t3, t6, 4
        vlse32.v v8, (t3), t5

        vfmul.vv v9, v2, v6
        vfmul.vv v13, v1, v5
        vfadd.vv v9, v9, v13
        vfmul.vv v10, v2, v5
        vfmul.vv v13, v1, v6
        vfsub.vv v10, v10, v13
        vfmul.vv v11, v4, v8
        vfmul.vv v13, v3, v7
        vfadd.vv v11, v11, v13
        vfmul.vv v12, v4, v7
        vfmul.vv v13, v3, v8
        vfsub.vv v12, v12, v13

        vsse32.v v9, (t0), t4
        add t3, t0, 4
        vsse32.v v12, (t3), t4
        vsse32.v v11, (t1), t5
        add t3, t1, 4
        vsse32.v v10, (t3), t5

        add s5, s5, a0
        blt s5, s4, 1b

        ld t0, 48(sp)
        ld t1, 56(sp)
        vsetvl zero, t1, t0
        ld s0, 0(sp)
        ld s1, 8(sp)
        ld s2, 16(sp)
        ld s3, 24(sp)
        ld s4, 32(sp)
        ld s5, 40(sp)
        addi sp, sp, 64
        ret
        .size mdct_post_rotate_rvv, .-mdct_post_rotate_rvv

        # void mdct_tdac_fold_rvv(float *out, const float *window, size_t overlap)
        .global mdct_tdac_fold_rvv
        .type mdct_tdac_fold_rvv, @function
mdct_tdac_fold_rvv:
        addi sp, sp, -64
        sd s0, 0(sp)
        sd s1, 8(sp)
        sd s2, 16(sp)
        sd s3, 24(sp)
        sd s4, 32(sp)
        sd s5, 40(sp)
        csrr t0, vtype
        csrr t1, vl
        sd t0, 48(sp)
        sd t1, 56(sp)

        mv s0, a0
        mv s1, a1
        srli s2, a2, 1        # half = overlap / 2
        addi t3, a2, -1
        slli t3, t3, 2
        add s4, s0, t3       # &out[overlap - 1]
        add s5, s1, t3       # &window[overlap - 1]
        li s3, 0
        li t5, -4
1:
        sub a1, s2, s3
        vsetvli a0, a1, e32, m1, ta, ma
        slli t3, s3, 2
        add t0, s0, t3
        sub t1, s4, t3
        add t2, s1, t3
        sub t6, s5, t3

        vle32.v v1, (t0)
        vlse32.v v2, (t1), t5
        vle32.v v3, (t2)
        vlse32.v v4, (t6), t5
        vfmul.vv v5, v1, v4
        vfmul.vv v6, v2, v3
        vfsub.vv v5, v5, v6
        vfmul.vv v6, v1, v3
        vfmul.vv v7, v2, v4
        vfadd.vv v6, v6, v7
        vse32.v v5, (t0)
        vsse32.v v6, (t1), t5

        add s3, s3, a0
        blt s3, s2, 1b

        ld t0, 48(sp)
        ld t1, 56(sp)
        vsetvl zero, t1, t0
        ld s0, 0(sp)
        ld s1, 8(sp)
        ld s2, 16(sp)
        ld s3, 24(sp)
        ld s4, 32(sp)
        ld s5, 40(sp)
        addi sp, sp, 64
        ret
        .size mdct_tdac_fold_rvv, .-mdct_tdac_fold_rvv

        # void mdct_tdac_fold_gather_rvv(float *out, const float *window,
        #                                size_t overlap)
        # Same fold as above but with contiguous accesses only: the high half
        # is loaded in ascending order and lane-reversed with vrgather.
        .global mdct_tdac_fold_gather_rvv
        .type mdct_tdac_fold_gather_rvv, @function
mdct_tdac_fold_gather_rvv:
        addi sp, sp, -64
        sd s0, 0(sp)
        sd s1, 8(sp)
        sd s2, 16(sp)
        sd s3, 24(sp)
        sd s4, 32(sp)
        sd s5, 40(sp)
        csrr t0, vtype
        csrr t1, vl
        sd t0, 48(sp)
        sd t1, 56(sp)

        mv s0, a0
        mv s1, a1
        srli s2, a2, 1        # half = overlap / 2
        addi t3, a2, -1
        slli t3, t3, 2
        add s4, s0, t3       # &out[overlap - 1]
        add s5, s1, t3       # &window[overlap - 1]
        li s3, 0
1:
        sub a1, s2, s3
        vsetvli a0, a1, e32, m1, ta, ma
        slli t3, s3, 2
        add t0, s0, t3
        sub t1, s4, t3
        add t2, s1, t3
        sub t6, s5, t3
        addi a1, a0, -1
        slli a1, a1, 2
        sub t1, t1, a1       # lowest address of the ascending high block
        sub t6, t6, a1

        vle32.v v1, (t0)
        vle32.v v2, (t1)
        vle32.v v3, (t2)
        vle32.v v4, (t6)
        vid.v v6
        addi a1, a0, -1
        vmv.v.x v7, a1
        vsub.vv v6, v7, v6
        vrgather.vv v7, v2, v6
        vrgather.vv v8, v4, v6
        vfmul.vv v5, v1, v8
        vfmul.vv v9, v7, v3
        vfsub.vv v5, v5, v9
        vfmul.vv v9, v1, v3
        vfmul.vv v2, v7, v8
        vfadd.vv v9, v9, v2
        vse32.v v5, (t0)
        vrgather.vv v2, v9, v6
        vse32.v v2, (t1)

        add s3, s3, a0
        blt s3, s2, 1b

        ld t0, 48(sp)
        ld t1, 56(sp)
        vsetvl zero, t1, t0
        ld s0, 0(sp)
        ld s1, 8(sp)
        ld s2, 16(sp)
        ld s3, 24(sp)
        ld s4, 32(sp)
        ld s5, 40(sp)
        addi sp, sp, 64
        ret
        .size mdct_tdac_fold_gather_rvv, .-mdct_tdac_fold_gather_rvv
        .option pop
        "#
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        let mdct = MdctLookup::new(1920, 3);
        assert_eq!(mdct.kfft[0].len(), 480);
        assert_eq!(mdct.kfft[1].len(), 240);
        assert_eq!(mdct.kfft[2].len(), 120);
        assert_eq!(mdct.kfft[3].len(), 60);
    }

    /// Characterize the post-rotation de-shuffle: for every pair `k` the
    /// rotated real part lands at `2 * k` while the rotated imaginary part
    /// lands at `2 * (n4 - 1 - k) + 1` (the two ends of the buffer exchange
    /// their imaginary parts).
    #[test]
    fn post_rotation_de_shuffle() {
        let mdct = MdctLookup::new(1920, 3);
        for shift in 0..=3 {
            let (n, n2, trig_off) = mdct.size(shift);
            let n4 = n >> 2;
            let trig = &tables::MDCT_TRIG[trig_off..];
            let src: Vec<f32> = (0..n2)
                .map(|k| ((k * 29 % 97) as f32) * 0.031 - 1.5)
                .collect();
            let mut data = src.clone();
            post_rotate_scalar(&mut data, trig, n4, n2, 0);

            for k in 0..n4 {
                let re = src[2 * k + 1];
                let im = src[2 * k];
                let t0 = trig[2 * k];
                let t1 = trig[2 * k + 1];
                let yr = re * t1 + im * t0;
                let yi = re * t0 - im * t1;
                assert_eq!(data[2 * k].to_bits(), yr.to_bits(), "shift={shift} k={k}");
                assert_eq!(
                    data[2 * (n4 - 1 - k) + 1].to_bits(),
                    yi.to_bits(),
                    "shift={shift} k={k}"
                );
            }
        }
    }

    /// The architecture fast paths must be bit-identical to the scalar
    /// reference.
    #[test]
    fn fast_paths_match_scalar() {
        let mdct = MdctLookup::new(1920, 3);
        let mut seed = 12345u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for shift in 0..=3 {
            let (n, n2, trig_off) = mdct.size(shift);
            let n4 = n >> 2;
            let trig = &tables::MDCT_TRIG[trig_off..];
            let half_overlap = 60;
            let src: Vec<f32> = (0..half_overlap + n2 + 2).map(|_| next() * 4.0).collect();

            let mut fast = src.clone();
            let mut slow = src.clone();
            post_rotate(&mut fast, trig, n4, n2, half_overlap);
            post_rotate_scalar(&mut slow, trig, n4, n2, half_overlap);
            for (i, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "post_rotate shift={shift} i={i}");
            }

            let overlap = 120;
            let window: Vec<f32> = (0..overlap).map(|_| next()).collect();
            let mut fast = src.clone();
            let mut slow = src.clone();
            tdac_fold(&mut fast, &window, overlap);
            tdac_fold_scalar(&mut slow, &window, overlap);
            for (i, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "tdac shift={shift} i={i}");
            }
        }
    }

    #[test]
    fn impulse_output_is_finite() {
        let mdct = MdctLookup::new(1920, 3);
        let mut input = [0f32; 960];
        input[0] = 1.0;
        let mut out = [0f32; 1080];
        mdct.backward(&input, &mut out, &tables::WINDOW, 120, 3, 1);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|v| v.abs() > 1e-6));
    }

    /// The riscv64 vector post-rotation and TDAC kernels against the scalar
    /// reference over many small sizes, so every vector tail is exercised at
    /// every VLEN (the loop takes a different number of blocks and a
    /// different tail at VLEN 64, 128, 256 and 512).
    #[cfg(target_arch = "riscv64")]
    #[test]
    fn rvv_mdct_loops_match_scalar_all_tails() {
        if !crate::arch::has_rvv() {
            return;
        }
        let mut seed = 99u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for n4 in (2..=130usize).step_by(2) {
            let n2 = 2 * n4;
            let yp = 3;
            let trig: Vec<f32> = (0..2 * n4).map(|_| next()).collect();
            let src: Vec<f32> = (0..yp + n2 + 2).map(|_| next()).collect();
            let mut fast = src.clone();
            let mut slow = src;
            unsafe { rvv::post_rotate(&mut fast, &trig, n4, n2, yp) };
            post_rotate_scalar(&mut slow, &trig, n4, n2, yp);
            for (i, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "post_rotate n4={n4} i={i}");
            }
        }
        for overlap in (2..=130usize).step_by(2) {
            let window: Vec<f32> = (0..overlap).map(|_| next()).collect();
            let src: Vec<f32> = (0..overlap).map(|_| next()).collect();
            let mut fast = src.clone();
            let mut gather = src.clone();
            let mut slow = src;
            unsafe { rvv::tdac_fold(&mut fast, &window, overlap) };
            unsafe { rvv::tdac_fold_gather(&mut gather, &window, overlap) };
            tdac_fold_scalar(&mut slow, &window, overlap);
            for (i, (a, b)) in fast.iter().zip(slow.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "tdac overlap={overlap} i={i}");
            }
            for (i, (a, b)) in gather.iter().zip(slow.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "tdac-gather overlap={overlap} i={i}"
                );
            }
        }
    }

    /// A/B micro-benchmark of the riscv64 MDCT kernels against the scalar
    /// reference; run with
    /// `cargo test --release --lib celt::mdct::tests::bench_mdct_rvv -- --ignored --nocapture`.
    #[cfg(target_arch = "riscv64")]
    #[test]
    #[ignore]
    fn bench_mdct_rvv() {
        use std::hint::black_box;
        use std::time::Instant;
        assert!(
            crate::arch::has_rvv(),
            "the vector extension is required for this benchmark"
        );
        let mdct = MdctLookup::new(1920, 3);
        let mut seed = 3u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for shift in 0..=3 {
            let (n, n2, trig_off) = mdct.size(shift);
            let n4 = n >> 2;
            let trig = &tables::MDCT_TRIG[trig_off..];
            let half_overlap = 60;
            let src: Vec<f32> = (0..half_overlap + n2 + 2).map(|_| next()).collect();
            let iters = 20_000;

            let mut data = src.clone();
            for _ in 0..200 {
                post_rotate_scalar(&mut data, trig, n4, n2, half_overlap);
            }
            let start = Instant::now();
            for _ in 0..iters {
                post_rotate_scalar(black_box(&mut data), black_box(trig), n4, n2, half_overlap);
            }
            let scalar = start.elapsed().as_secs_f64();
            for _ in 0..200 {
                unsafe { rvv::post_rotate(&mut data, trig, n4, n2, half_overlap) };
            }
            let start = Instant::now();
            for _ in 0..iters {
                unsafe {
                    rvv::post_rotate(black_box(&mut data), black_box(trig), n4, n2, half_overlap)
                };
            }
            let vector = start.elapsed().as_secs_f64();
            black_box(&data);
            println!(
                "post_rotate n4={n4}: scalar {:6.1} ns/op  rvv {:6.1} ns/op  speedup {:.2}x",
                scalar * 1e9 / iters as f64,
                vector * 1e9 / iters as f64,
                scalar / vector
            );
        }

        // The fold only touches overlap samples, so sweep it independently of
        // the FFT size to find where (if anywhere) the vector versions win.
        for &(overlap, iters) in &[(120usize, 20_000usize), (480, 5_000), (960, 2_500)] {
            let window: Vec<f32> = (0..overlap).map(|_| next()).collect();
            let src: Vec<f32> = (0..overlap + 2).map(|_| next()).collect();

            let mut data = src.clone();
            for _ in 0..200 {
                tdac_fold_scalar(&mut data, &window, overlap);
            }
            let start = Instant::now();
            for _ in 0..iters {
                tdac_fold_scalar(black_box(&mut data), black_box(&window), overlap);
            }
            let scalar = start.elapsed().as_secs_f64();
            for _ in 0..200 {
                unsafe { rvv::tdac_fold(&mut data, &window, overlap) };
            }
            let start = Instant::now();
            for _ in 0..iters {
                unsafe { rvv::tdac_fold(black_box(&mut data), black_box(&window), overlap) };
            }
            let vector = start.elapsed().as_secs_f64();
            for _ in 0..200 {
                unsafe { rvv::tdac_fold_gather(&mut data, &window, overlap) };
            }
            let start = Instant::now();
            for _ in 0..iters {
                unsafe { rvv::tdac_fold_gather(black_box(&mut data), black_box(&window), overlap) };
            }
            let gather = start.elapsed().as_secs_f64();
            black_box(&data);
            println!(
                "tdac_fold overlap={overlap}: scalar {:6.1} ns/op  rvv-strided {:6.1} ns/op  rvv-gather {:6.1} ns/op",
                scalar * 1e9 / iters as f64,
                vector * 1e9 / iters as f64,
                gather * 1e9 / iters as f64,
            );
        }
    }

    /// Micro-benchmark for `backward`; run with
    /// `cargo test --release --lib celt::mdct::tests::bench_mdct_backward -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_mdct_backward() {
        use std::hint::black_box;
        use std::time::Instant;
        let mdct = MdctLookup::new(1920, 3);
        let input: Vec<f32> = (0..960)
            .map(|k| (((k * 37) % 101) as f32) * 0.01 - 0.5)
            .collect();
        let mut out = vec![0f32; 1200];
        let iters = 20_000;
        for shift in 0..=3 {
            for _ in 0..100 {
                mdct.backward(&input, &mut out, &tables::WINDOW, 120, shift, 1);
            }
            let start = Instant::now();
            for _ in 0..iters {
                mdct.backward(
                    black_box(&input),
                    black_box(&mut out),
                    black_box(&tables::WINDOW),
                    120,
                    shift,
                    1,
                );
            }
            let e = start.elapsed().as_secs_f64();
            black_box(&out);
            println!("mdct shift={shift}: {:7.1} ns/op", e * 1e9 / iters as f64);
        }
    }
}

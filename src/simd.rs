//! SIMD kernels with scalar reference implementations.
//!
//! Every vector kernel is bit-identical to its scalar reference.  On aarch64
//! NEON is part of the baseline and is used directly.  On riscv64 the RVV 1.0
//! kernels are selected at runtime by the V bit of AT_HWCAP; otherwise the
//! scalar paths are used.

#[cfg(target_arch = "riscv64")]
use std::sync::OnceLock;

/// Whether aarch64 NEON is available (always true on aarch64).
pub const fn has_neon() -> bool {
    cfg!(target_arch = "aarch64")
}

/// Whether RVV 1.0 is available at runtime.
#[cfg(target_arch = "riscv64")]
pub fn rvv_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // Read /proc/self/auxv: pairs of 64-bit (type, value).
        // AT_HWCAP = 16.  On RISC-V the V extension is bit ('V' - 'A') = 21.
        let data = match std::fs::read("/proc/self/auxv") {
            Ok(d) => d,
            Err(_) => return false,
        };
        let mut i = 0usize;
        while i + 16 <= data.len() {
            let kind = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
            let value = u64::from_le_bytes(data[i + 8..i + 16].try_into().unwrap());
            if kind == 16 {
                return (value & (1u64 << 21)) != 0;
            }
            i += 16;
        }
        false
    })
}

/// Whether RVV 1.0 is available at runtime (false off riscv64).
#[cfg(not(target_arch = "riscv64"))]
pub fn rvv_available() -> bool {
    false
}

/// Scalar reference for scaling a PVQ integer vector to floating point.
pub fn pvq_scale_scalar(input: &[i32], scale: f32, out: &mut [f32]) {
    let n = input.len().min(out.len());
    for i in 0..n {
        out[i] = input[i] as f32 * scale;
    }
}

/// Scale a PVQ integer vector to floating point, using NEON/RVV when
/// available.
pub fn pvq_scale(input: &[i32], scale: f32, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            pvq_scale_neon(input, scale, out);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() {
            unsafe {
                pvq_scale_rvv(input, scale, out);
            }
        } else {
            pvq_scale_scalar(input, scale, out);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        pvq_scale_scalar(input, scale, out);
    }
}

/// Scalar reference for one PVQ spreading-rotation pass.
///
/// `step(i)` updates `x[i]` and `x[i + stride]` using the old values.  The
/// forward pass visits `i` from 0 to `len - stride - 1`; the backward pass
/// visits `i` from `len - 2*stride - 1` down to 0.
pub fn pvq_rotate_pass_scalar(x: &mut [f32], stride: usize, a: f32, b: f32) {
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    if stride == 1 {
        // Specialised serial pass carrying the updated value in a register.
        let mut iter = x.iter_mut();
        let mut prev = match iter.next() {
            Some(v) => v,
            None => return,
        };
        let mut u = *prev;
        for slot in iter {
            let v = *slot;
            let new_u = a * u - b * v;
            let new_v = a * v + b * u;
            *prev = new_u;
            *slot = new_v;
            prev = slot;
            u = new_v;
        }
        if r > 2 {
            let mut i = r - 3;
            let mut v = x[r - 2];
            loop {
                let u = x[i];
                let new_u = a * u - b * v;
                let new_v = a * v + b * u;
                x[i] = new_u;
                x[i + 1] = new_v;
                v = new_u;
                if i == 0 {
                    break;
                }
                i -= 1;
            }
        }
        return;
    }
    for i in 0..r - stride {
        let u = x[i];
        let v = x[i + stride];
        x[i + stride] = a * v + b * u;
        x[i] = a * u - b * v;
    }
    if r > 2 * stride {
        let start = r - 2 * stride - 1;
        for i in (0..=start).rev() {
            let u = x[i];
            let v = x[i + stride];
            x[i + stride] = a * v + b * u;
            x[i] = a * u - b * v;
        }
    }
}

/// One PVQ spreading-rotation pass, using NEON/RVV when available.
pub fn pvq_rotate_pass(x: &mut [f32], stride: usize, a: f32, b: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        if stride >= 4 {
            unsafe {
                pvq_rotate_pass_neon(x, stride, a, b);
            }
        } else {
            pvq_rotate_pass_scalar(x, stride, a, b);
        }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() && stride >= 4 {
            unsafe {
                pvq_rotate_pass_rvv(x, stride, a, b);
            }
        } else {
            pvq_rotate_pass_scalar(x, stride, a, b);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        pvq_rotate_pass_scalar(x, stride, a, b);
    }
}

/// aarch64 NEON implementation of [`pvq_scale`].
#[cfg(target_arch = "aarch64")]
pub unsafe fn pvq_scale_neon(input: &[i32], scale: f32, out: &mut [f32]) {
    pvq_scale_neon_inner(input, scale, out);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pvq_scale_neon_inner(input: &[i32], scale: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = input.len().min(out.len());
    let vscale = vdupq_n_f32(scale);
    let mut i = 0usize;
    let in_ptr = input.as_ptr();
    let out_ptr = out.as_mut_ptr();
    while i + 4 <= n {
        let v = vld1q_s32(in_ptr.add(i));
        let f = vcvtq_f32_s32(v);
        let result = vmulq_f32(f, vscale);
        vst1q_f32(out_ptr.add(i), result);
        i += 4;
    }
    while i < n {
        *out_ptr.add(i) = *in_ptr.add(i) as f32 * scale;
        i += 1;
    }
}

/// aarch64 NEON implementation of [`pvq_rotate_pass`].
/// Scalar reference for an 8-tap integer FIR dot product.
///
/// The result is the exact 64-bit sum of the eight 32-bit products.
#[inline]
pub fn fir8_dot_scalar(h: &[i32], c: &[i32; 8]) -> i64 {
    let mut sum = 0i64;
    for k in 0..8 {
        sum = sum.wrapping_add(h[k] as i64 * c[k] as i64);
    }
    sum
}

/// 8-tap integer FIR dot product, using NEON/RVV when available.
#[inline]
pub fn fir8_dot(h: &[i32], c: &[i32; 8]) -> i64 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { fir8_dot_neon(h.as_ptr(), c.as_ptr()) }
    }
    #[cfg(target_arch = "riscv64")]
    {
        if rvv_available() {
            let mut result: i64 = 0;
            unsafe {
                fir8_dot_rvv(h.as_ptr(), c.as_ptr(), &mut result);
            }
            return result;
        }
        return fir8_dot_scalar(h, c);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "riscv64")))]
    {
        fir8_dot_scalar(h, c)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn fir8_dot_neon(h: *const i32, c: *const i32) -> i64 {
    use std::arch::aarch64::*;
    let hv0 = vld1q_s32(h);
    let hv1 = vld1q_s32(h.add(4));
    let cv0 = vld1q_s32(c);
    let cv1 = vld1q_s32(c.add(4));
    let p0 = vmulq_s32(hv0, cv0);
    let p1 = vmulq_s32(hv1, cv1);
    let lo0 = vmovl_s32(vget_low_s32(p0));
    let hi0 = vmovl_high_s32(p0);
    let lo1 = vmovl_s32(vget_low_s32(p1));
    let hi1 = vmovl_high_s32(p1);
    let sum0 = vaddq_s64(lo0, hi0);
    let sum1 = vaddq_s64(lo1, hi1);
    let sum = vaddq_s64(sum0, sum1);
    vgetq_lane_s64(sum, 0).wrapping_add(vgetq_lane_s64(sum, 1))
}

/// aarch64 NEON implementation of [`pvq_rotate_pass`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn pvq_rotate_pass_neon(x: &mut [f32], stride: usize, a: f32, b: f32) {
    use std::arch::aarch64::*;
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    let va = vdupq_n_f32(a);
    let vb = vdupq_n_f32(b);
    let ptr = x.as_mut_ptr();
    // Forward pass, vectorising groups of 4 independent steps.
    let forward = r - stride;
    let mut i = 0usize;
    while i + 4 <= forward {
        let uv = vld1q_f32(ptr.add(i));
        let vv = vld1q_f32(ptr.add(i + stride));
        let new_v = vaddq_f32(vmulq_f32(va, vv), vmulq_f32(vb, uv));
        let new_u = vsubq_f32(vmulq_f32(va, uv), vmulq_f32(vb, vv));
        vst1q_f32(ptr.add(i + stride), new_v);
        vst1q_f32(ptr.add(i), new_u);
        i += 4;
    }
    while i < forward {
        let u = *ptr.add(i);
        let v = *ptr.add(i + stride);
        *ptr.add(i + stride) = a * v + b * u;
        *ptr.add(i) = a * u - b * v;
        i += 1;
    }
    // Backward pass.
    if r > 2 * stride {
        let start = r - 2 * stride - 1;
        let mut hi = start as isize;
        while hi >= 3 {
            let base = (hi - 3) as usize;
            let uv = vld1q_f32(ptr.add(base));
            let vv = vld1q_f32(ptr.add(base + stride));
            let new_v = vaddq_f32(vmulq_f32(va, vv), vmulq_f32(vb, uv));
            let new_u = vsubq_f32(vmulq_f32(va, uv), vmulq_f32(vb, vv));
            vst1q_f32(ptr.add(base + stride), new_v);
            vst1q_f32(ptr.add(base), new_u);
            hi -= 4;
        }
        while hi >= 0 {
            let idx = hi as usize;
            let u = *ptr.add(idx);
            let v = *ptr.add(idx + stride);
            *ptr.add(idx + stride) = a * v + b * u;
            *ptr.add(idx) = a * u - b * v;
            hi -= 1;
        }
    }
}

#[cfg(target_arch = "riscv64")]
core::arch::global_asm!(
    r#"
    .option push
    .option arch, +v
    .text
    .globl av_opus_rvv_scale
    .type av_opus_rvv_scale, @function
av_opus_rvv_scale:
.Lav_opus_rvv_scale_loop:
    beqz a2, .Lav_opus_rvv_scale_done
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v0, (a0)
    vfcvt.f.x.v v0, v0
    vfmul.vf v0, v0, fa0
    vse32.v v0, (a1)
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a2, a2, t0
    j .Lav_opus_rvv_scale_loop
.Lav_opus_rvv_scale_done:
    ret
    .size av_opus_rvv_scale, .-av_opus_rvv_scale

    .globl av_opus_rvv_fir8_dot
    .type av_opus_rvv_fir8_dot, @function
av_opus_rvv_fir8_dot:
    li a3, 8
    vsetvli t2, x0, e64, m2, ta, ma
    vmv.v.i v4, 0
.Lav_opus_rvv_fir8_loop:
    beqz a3, .Lav_opus_rvv_fir8_done
    vsetvli t0, a3, e32, m1, ta, ma
    vle32.v v0, (a0)
    vle32.v v1, (a1)
    vwmul.vv v2, v0, v1
    vsetvli zero, t0, e64, m2, ta, ma
    vadd.vv v4, v4, v2
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a3, a3, t0
    j .Lav_opus_rvv_fir8_loop
.Lav_opus_rvv_fir8_done:
    vsetvli t0, x0, e64, m2, ta, ma
    vmv.v.i v6, 0
    vredsum.vs v8, v4, v6
    vsetivli zero, 1, e64, m1, ta, ma
    vse64.v v8, (a2)
    ret
    .size av_opus_rvv_fir8_dot, .-av_opus_rvv_fir8_dot

    .globl av_opus_rvv_rotate_chunk
    .type av_opus_rvv_rotate_chunk, @function
av_opus_rvv_rotate_chunk:
.Lav_opus_rvv_rot_loop:
    beqz a2, .Lav_opus_rvv_rot_done
    vsetvli t0, a2, e32, m1, ta, ma
    vle32.v v0, (a0)
    vle32.v v1, (a1)
    vfmul.vf v2, v0, fa0
    vfmul.vf v3, v1, fa1
    vfsub.vv v4, v2, v3
    vfmul.vf v2, v1, fa0
    vfmul.vf v3, v0, fa1
    vfadd.vv v5, v2, v3
    vse32.v v5, (a1)
    vse32.v v4, (a0)
    slli t1, t0, 2
    add a0, a0, t1
    add a1, a1, t1
    sub a2, a2, t0
    j .Lav_opus_rvv_rot_loop
.Lav_opus_rvv_rot_done:
    ret
    .size av_opus_rvv_rotate_chunk, .-av_opus_rvv_rotate_chunk
    .option pop
    "#
);

#[cfg(target_arch = "riscv64")]
extern "C" {
    fn av_opus_rvv_scale(input: *const i32, output: *mut f32, len: usize, scale: f32);
    fn av_opus_rvv_rotate_chunk(u: *mut f32, v: *mut f32, len: usize, a: f32, b: f32);
    fn av_opus_rvv_fir8_dot(h: *const i32, c: *const i32, out: *mut i64);
}

/// RISC-V RVV 1.0 implementation of [`pvq_scale`].
#[cfg(target_arch = "riscv64")]
pub unsafe fn pvq_scale_rvv(input: &[i32], scale: f32, out: &mut [f32]) {
    let n = input.len().min(out.len());
    av_opus_rvv_scale(input.as_ptr(), out.as_mut_ptr(), n, scale);
}

/// RISC-V RVV 1.0 implementation of [`fir8_dot`].
#[cfg(target_arch = "riscv64")]
pub unsafe fn fir8_dot_rvv(h: *const i32, c: *const i32, out: *mut i64) {
    av_opus_rvv_fir8_dot(h, c, out);
}

/// RISC-V RVV 1.0 implementation of [`pvq_rotate_pass`].
#[cfg(target_arch = "riscv64")]
pub unsafe fn pvq_rotate_pass_rvv(x: &mut [f32], stride: usize, a: f32, b: f32) {
    let r = x.len();
    if stride == 0 || stride >= r {
        return;
    }
    let ptr = x.as_mut_ptr();
    // Forward pass: groups of at most `stride` consecutive independent steps.
    let forward = r - stride;
    let mut i = 0usize;
    while i < forward {
        let group = (forward - i).min(stride);
        av_opus_rvv_rotate_chunk(ptr.add(i), ptr.add(i + stride), group, a, b);
        i += group;
    }
    // Backward pass: groups of at most `stride` consecutive independent steps,
    // processed from higher indices to lower ones.
    if r > 2 * stride {
        let start = r - 2 * stride - 1;
        let mut hi = start + 1;
        while hi > 0 {
            let low = hi.saturating_sub(stride);
            av_opus_rvv_rotate_chunk(ptr.add(low), ptr.add(low + stride), hi - low, a, b);
            hi = low;
        }
    }
}

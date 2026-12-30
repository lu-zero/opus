//! Runtime CPU feature detection.

/// Whether the CPU implements the RISC-V Vector extension (RVV 1.0).
///
/// `cfg(target_feature = "v")` cannot be used: `v` is an unstable LLVM
/// feature and rustc only exposes stable target features through `cfg`
/// (`rustc --print cfg -C target-feature=+v` shows none of it).  The kernel
/// reports the extension in `AT_HWCAP` (bit `'V' - 'A'`), read once from
/// `/proc/self/auxv` and cached.  Unknown or unreadable auxv means no vector
/// code.
///
/// The vector assembly is assembled even without global `+v` (each kernel
/// enables it locally with `.option arch, +v`), so a binary built for plain
/// RV64GC still runs the vector kernels on a CPU that has them.
#[cfg(target_arch = "riscv64")]
pub(crate) fn has_rvv() -> bool {
    use std::sync::OnceLock;

    /// `AT_HWCAP` in `elf.h`.
    const AT_HWCAP: usize = 16;
    /// `COMPAT_HWCAP_ISA_V` in `arch/riscv/include/uapi/asm/hwcap.h`.
    const HWCAP_ISA_V: usize = 1 << (b'V' - b'A');

    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let Ok(data) = std::fs::read("/proc/self/auxv") else {
            return false;
        };
        let word = core::mem::size_of::<usize>();
        for entry in data.chunks_exact(2 * word) {
            let (Ok(ty), Ok(val)) = (
                entry[..word].try_into().map(usize::from_ne_bytes),
                entry[word..].try_into().map(usize::from_ne_bytes),
            ) else {
                return false;
            };
            if ty == AT_HWCAP {
                return val & HWCAP_ISA_V != 0;
            }
        }
        false
    })
}

/// Non-RISC-V targets never have RVV.
///
/// Kept on every target so call sites do not need their own cfg.
#[cfg(not(target_arch = "riscv64"))]
#[allow(dead_code)]
pub(crate) fn has_rvv() -> bool {
    false
}

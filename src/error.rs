//! Error types shared by the decoder modules.

use core::fmt;

/// Error returned by the decoder and its helper modules.
///
/// The numeric values follow the usual Opus error code convention.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Error {
    /// An argument was out of range (bad sample rate, channels, gain, ...).
    BadArg = -1,
    /// The output buffer is too small for the decoded packet.
    BufferTooSmall = -2,
    /// An internal consistency check failed.
    InternalError = -3,
    /// The packet or header is malformed.
    InvalidPacket = -4,
    /// The feature is not implemented.
    Unimplemented = -5,
}

impl Error {
    /// Numeric error code.
    pub fn code(self) -> i32 {
        self as i32
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BadArg => write!(f, "bad argument"),
            Error::BufferTooSmall => write!(f, "buffer too small"),
            Error::InternalError => write!(f, "internal error"),
            Error::InvalidPacket => write!(f, "invalid packet"),
            Error::Unimplemented => write!(f, "unimplemented"),
        }
    }
}

impl std::error::Error for Error {}

/// Numeric code reported for a malformed extension container.
pub const EXTENSIONS_BAD: i32 = -4;

/// `ilog(x)`: number of bits needed to represent `x`; `ilog(0) = 0`.
#[inline]
pub fn ilog(x: u32) -> u32 {
    32 - x.leading_zeros()
}

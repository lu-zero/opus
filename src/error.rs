//! Error type for the Opus decoder.
//!
//! Deliberately small and dependency free so the core codec can be used
//! without rust-av and, eventually, without `std`.

use core::fmt;

/// Errors produced while parsing or decoding Opus data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The packet violates one of the framing rules `R1`-`R7` of RFC 6716.
    InvalidPacket,
    /// The input ended before a complete structure could be read.
    Truncated,
    /// The decoder configuration (sample rate, channel count, ...) is invalid.
    InvalidConfig,
    /// The output buffer is too small for the decoded packet.
    BufferTooSmall,
    /// The stream uses a feature that is not supported yet.
    Unsupported,
    /// The entropy decoder detected an inconsistent state.
    CorruptStream,
    /// An internal invariant was violated.
    Internal,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Error::InvalidPacket => "invalid Opus packet",
            Error::Truncated => "truncated input",
            Error::InvalidConfig => "invalid decoder configuration",
            Error::BufferTooSmall => "output buffer too small",
            Error::Unsupported => "unsupported Opus feature",
            Error::CorruptStream => "corrupt Opus stream",
            Error::Internal => "internal decoder error",
        };
        f.write_str(s)
    }
}

impl std::error::Error for Error {}

/// Result alias used throughout the crate.
pub type Result<T> = core::result::Result<T, Error>;

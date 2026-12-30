//! A pure-Rust Opus decoder.
//!
//! The crate is organized in layers:
//!
//! * [`packet`] - RFC 6716 section 3 framing, allocation free.
//! * [`range`] - RFC 6716 section 4 range decoder, 32-bit and platform
//!   independent.
//! * [`decoder`] - the public decoder API.
//!
//! The SILK and CELT modules are private implementation details.

#![warn(missing_docs)]
// DSP tables are transcribed from the reference implementation; their
// literals keep the reference's digits even where f32 cannot represent them.
#![allow(clippy::excessive_precision)]
#![allow(clippy::approx_constant)]

#[cfg(feature = "capi")]
pub mod capi;
pub mod decoder;
pub mod dred;
pub mod error;
pub mod extensions;
pub mod mapping;
pub mod multistream;
pub mod opus_head;
pub mod packet;
pub mod projection;
pub mod range;

mod ambisonic_tables;
mod arch;
mod celt;
mod maths;
mod silk;
mod softclip;

#[cfg(feature = "rustav")]
pub mod rustav;

pub use crate::decoder::OpusDecoder;
pub use crate::error::{Error, Result};
pub use crate::extensions::{Extension, ExtensionIter};
pub use crate::multistream::MultistreamDecoder;
pub use crate::opus_head::OpusHead;
pub use crate::projection::ProjectionMatrix;

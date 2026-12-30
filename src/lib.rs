//! Clean-room pure-Rust Opus decoder.
//!
//! This crate is implemented only from the specification documents under
//! `docs/spec/`, which describe the Opus decoder behaviour (RFC 6716,
//! RFC 8251, RFC 7845, RFC 8486 and the experimental extensions).
//!
//! It must not read or depend on the reference C implementation or on the
//! parent crate's source code.

#![warn(missing_docs)]

pub mod celt;
pub mod dred;
pub mod error;
pub mod extensions;
pub mod multistream;
pub mod neural_plc;
pub mod nn;
pub mod opus_layer;
pub mod packet;
pub mod range;
pub mod silk;
pub mod softclip;

pub use error::{ilog, Error};
pub use extensions::{parse_extensions, Extension, ExtensionParse};
pub use multistream::{MultistreamDecoder, OpusHead, ProjectionDecoder};
pub use opus_layer::{gain_factor, packet_has_fec, Mode, OpusDecoder};
pub use packet::{parse_packet, PacketInfo};
pub use range::RangeDecoder;

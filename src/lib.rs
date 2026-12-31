//! Pure-Rust Opus decoder implemented from the specifications in `docs/spec/`
//! (RFC 6716, RFC 8251, RFC 7845, RFC 8486 and the experimental QEXT, DRED
//! and neural PLC extensions).

#![warn(missing_docs)]
#![cfg_attr(
    all(target_arch = "powerpc64", feature = "power9"),
    feature(
        stdarch_powerpc,
        powerpc_target_feature,
        stdarch_powerpc_feature_detection
    )
)]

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
pub mod simd;
pub mod softclip;

pub use error::{ilog, Error};
pub use extensions::{parse_extensions, Extension, ExtensionParse};
pub use multistream::{MultistreamDecoder, OpusHead, ProjectionDecoder};
pub use opus_layer::{gain_factor, packet_has_fec, Mode, OpusDecoder};
pub use packet::{parse_packet, PacketInfo};
pub use range::RangeDecoder;

//! # secp384k1
//!
//! A 384-bit analogue of Bitcoin's secp256k1: the curve `y² = x³ + 7` over the
//! pseudo-Mersenne prime `p = 2³⁸⁴ − 225114369`, with prime group order,
//! cofactor one, and the same cheap endomorphism `(x, y) → (βx, y)` that
//! libsecp256k1 uses for its GLV speedup.
//!
//! This is a Rust port of the Go implementation at
//! <https://github.com/Roasbeef/secp384k1>, which also contains the curve
//! search, parameter verification and Lean proofs.
//!
//! ## ⚠️ Warning
//!
//! SEC 2 never defined a `secp384k1`; the name and parameters come from the
//! upstream project and have had no outside review. The Schnorr scheme is
//! not a standard. The signing path is *written* to be constant time but has
//! not been measured. **Don't use this for real keys.**
//!
//! ## Example
//!
//! ```
//! use secp384k1::schnorr::SigningKey;
//!
//! let mut sk = [0u8; 48];
//! sk[47] = 42;
//! let key = SigningKey::from_bytes(&sk).unwrap();
//! let sig = key.sign(b"hello", None);
//! assert!(key.verifying_key().verify(b"hello", &sig));
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
// Limb arithmetic reads more clearly as indexed carry chains.
#![allow(clippy::needless_range_loop)]

mod arith;
mod ct;
mod ecmult;
mod field;
mod group;
mod modinv;
mod scalar;
pub mod schnorr;

#[cfg(test)]
mod tests;

pub use ct::scalar_base_mult;
pub use ecmult::{double_scalar_mult_vartime, scalar_base_mult_vartime, scalar_mult_vartime};
pub use field::FieldElement;
pub use group::{AffinePoint, JacobianPoint};
pub use scalar::Scalar;

//! BIP340-style Schnorr signatures moved to the 384-bit curve.
//!
//! The structure follows BIP340: x-only public keys, an implicit even y for
//! both the key and the nonce point, a challenge that commits to the key, and
//! nonces derived from the key, the message and optional auxiliary
//! randomness. Coordinates and scalars take 48 bytes (keys are 48 bytes,
//! signatures 96), the hash is SHA-384, and the tags are this scheme's own so
//! its hashes can't collide with BIP340's.
//!
//! **This scheme is not a standard.** Its only test vectors are the ones in
//! this crate, which match the reference Go implementation byte for byte.

use core::fmt;

use sha2::{Digest, Sha384};
use zeroize::Zeroize;

use crate::ct::scalar_base_mult_ct;
use crate::ecmult::double_scalar_mult_vartime;
use crate::field::FieldElement;
use crate::group::AffinePoint;
use crate::scalar::Scalar;

/// Size of an x-only public key in bytes.
pub const PUBLIC_KEY_SIZE: usize = 48;
/// Size of a secret key in bytes.
pub const SECRET_KEY_SIZE: usize = 48;
/// Size of a signature in bytes: the nonce point's x-coordinate, then `s`.
pub const SIGNATURE_SIZE: usize = 96;

const TAG_AUX: &[u8] = b"secp384k1/aux";
const TAG_NONCE: &[u8] = b"secp384k1/nonce";
const TAG_CHALLENGE: &[u8] = b"secp384k1/challenge";

/// Errors from key parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The secret key is zero or not below the group order.
    InvalidSecretKey,
    /// The bytes are not the x-coordinate of a curve point.
    InvalidPublicKey,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::InvalidSecretKey => "secp384k1: secret key out of range",
            Error::InvalidPublicKey => "secp384k1: not a valid public key",
        })
    }
}

impl std::error::Error for Error {}

/// `SHA384(SHA384(tag) || SHA384(tag) || parts...)`.
fn tagged_hash(tag: &[u8], parts: &[&[u8]]) -> [u8; 48] {
    let t = Sha384::digest(tag);
    let mut h = Sha384::new();
    h.update(t);
    h.update(t);
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

/// `e = H_challenge(R.x || P.x || msg) mod n`.
fn challenge(rx: &[u8; 48], px: &[u8; 48], msg: &[u8]) -> Scalar {
    Scalar::from_bytes_reduced(&tagged_hash(TAG_CHALLENGE, &[rx, px, msg]))
}

/// An x-only public key, stored with its lifted even-y point so repeated
/// verification under the same key costs no extra square root.
#[derive(Clone, Copy, Debug)]
pub struct VerifyingKey {
    point: AffinePoint,
    x: [u8; 48],
}

impl PartialEq for VerifyingKey {
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x
    }
}

impl Eq for VerifyingKey {}

impl VerifyingKey {
    /// Lifts a 48-byte x-coordinate to the curve point with even y.
    pub fn from_bytes(b: &[u8; PUBLIC_KEY_SIZE]) -> Result<Self, Error> {
        let x = FieldElement::from_bytes(b).ok_or(Error::InvalidPublicKey)?;
        let point = AffinePoint::lift_x(&x, false).ok_or(Error::InvalidPublicKey)?;
        Ok(Self { point, x: *b })
    }

    /// The 48-byte x-only encoding.
    pub fn to_bytes(&self) -> [u8; PUBLIC_KEY_SIZE] {
        self.x
    }

    /// The even-y curve point this key names.
    pub fn as_affine(&self) -> &AffinePoint {
        &self.point
    }

    /// Reports whether `sig` is a valid signature on `msg` under this key.
    pub fn verify(&self, msg: &[u8], sig: &[u8; SIGNATURE_SIZE]) -> bool {
        let mut rb = [0u8; 48];
        let mut sb = [0u8; 48];
        rb.copy_from_slice(&sig[..48]);
        sb.copy_from_slice(&sig[48..]);
        let Some(r) = FieldElement::from_bytes(&rb) else {
            return false;
        };
        let Some(s) = Scalar::from_bytes(&sb) else {
            return false;
        };

        // R = s*G - e*P must have x = r and an even y.
        let e = -challenge(&rb, &self.x, msg);
        let big_r = double_scalar_mult_vartime(Some(&e), &self.point, Some(&s));
        // A finite point has nonzero Z; the extra check guards against a
        // malformed key point driving every coordinate to zero.
        if big_r.infinity || big_r.z.is_zero() {
            return false;
        }

        // Compare x in Jacobian form first (X = r*Z^2), so most forgeries
        // fail before the inversion the parity check needs.
        let z2 = big_r.z.square();
        if r * z2 != big_r.x {
            return false;
        }

        let zi = big_r.z.invert_vartime();
        let y = big_r.y * zi.square() * zi;
        !y.is_odd()
    }
}

/// A Schnorr signing key. The stored scalar is already adjusted so its
/// public point has an even y-coordinate. Zeroized on drop.
#[derive(Clone)]
pub struct SigningKey {
    d: Scalar,
    public: VerifyingKey,
}

impl fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigningKey")
            .field("public", &self.public)
            .finish_non_exhaustive()
    }
}

impl Drop for SigningKey {
    fn drop(&mut self) {
        self.d.zeroize();
    }
}

impl SigningKey {
    /// Builds a signing key from 48 big-endian bytes encoding an integer in
    /// `[1, n-1]`.
    pub fn from_bytes(b: &[u8; SECRET_KEY_SIZE]) -> Result<Self, Error> {
        let (mut d, ok) = Scalar::from_bytes_checked(b);
        if !ok || d.is_zero() {
            d.zeroize();
            return Err(Error::InvalidSecretKey);
        }

        let (mut p, _) = scalar_base_mult_ct(&d);

        // Negate the key when its point has odd y, so the stored scalar
        // always belongs to the even-y point the x-only key names.
        let odd = (p.y.0[0] & 1).wrapping_neg();
        d.cond_negate(odd);
        let neg_y = (-p.y).normalize();
        p.y.select(&neg_y, odd);

        let x = p.x.to_bytes();
        let key = Self {
            d,
            public: VerifyingKey { point: p, x },
        };
        d.zeroize();
        Ok(key)
    }

    /// The public key.
    pub fn verifying_key(&self) -> &VerifyingKey {
        &self.public
    }

    /// Signs `msg`. `aux` is optional extra randomness mixed into the nonce;
    /// `None` gives a deterministic signature. The signing path doesn't
    /// branch on the key or the nonce (see the crate docs for the limits of
    /// that claim). The output is not self-verified; call
    /// [`VerifyingKey::verify`] if you want fault protection.
    ///
    /// # Panics
    ///
    /// Panics if the derived nonce is zero modulo `n`, which happens with
    /// probability about 2^-383 (BIP340 fails in the same case).
    pub fn sign(&self, msg: &[u8], aux: Option<&[u8; 48]>) -> [u8; SIGNATURE_SIZE] {
        let aux = aux.copied().unwrap_or([0u8; 48]);

        // t = d xor H_aux(aux), so a bad or repeated aux can't cancel the
        // key out of the nonce derivation.
        let mut d_bytes = self.d.to_bytes();
        let mut t = tagged_hash(TAG_AUX, &[&aux]);
        for (ti, di) in t.iter_mut().zip(d_bytes.iter()) {
            *ti ^= di;
        }
        let px = self.public.x;
        let mut rand = tagged_hash(TAG_NONCE, &[&t, &px, msg]);
        let mut nonce = Scalar::from_bytes_reduced(&rand);

        let (r, ok) = scalar_base_mult_ct(&nonce);
        // The hash reduced to zero mod n: probability about 2^-383. BIP340
        // fails here too.
        assert!(ok, "secp384k1: zero nonce");
        nonce.cond_negate((r.y.0[0] & 1).wrapping_neg());

        let rx = r.x.to_bytes();
        let e = challenge(&rx, &px, msg);
        let s = e * self.d + nonce;

        let mut sig = [0u8; SIGNATURE_SIZE];
        sig[..48].copy_from_slice(&rx);
        sig[48..].copy_from_slice(&s.to_bytes());

        d_bytes.zeroize();
        t.zeroize();
        rand.zeroize();
        nonce.zeroize();
        sig
    }
}

/// The stored (even-y adjusted) secret scalar, for crate tests.
#[cfg(test)]
pub(crate) fn secret_scalar(key: &SigningKey) -> Scalar {
    key.d
}

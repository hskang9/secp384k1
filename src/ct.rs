//! The secret-handling path: a fixed-base multiplication whose sequence of
//! field operations and memory accesses doesn't depend on the scalar.
//!
//! It combines complete addition formulas (Renes–Costello–Batina 2016, which
//! cover the identity and doubling with no special cases), table lookups that
//! read every entry and keep one by masking, and branch-free field/scalar
//! arithmetic including the fixed-length safegcd inverse.
//!
//! Rust makes no promise that the optimizer preserves branch-freedom, and
//! this code has not been measured for timing leaks. Treat it as *written* to
//! be constant time, not *verified* to be.

use crate::arith::ct_eq;
use crate::ecmult::{base_digit, tables, BASE_DIGITS};
use crate::field::FieldElement;
use crate::group::{AffinePoint, CURVE_B};
use crate::scalar::Scalar;

/// `3*b`, the constant used by the complete formulas.
const CURVE_B3: u64 = 3 * CURVE_B;

/// Homogeneous projective point `(X : Y : Z)` standing for `(X/Z, Y/Z)`;
/// `(0 : 1 : 0)` is the identity.
#[derive(Clone, Copy)]
struct ProjPoint {
    x: FieldElement,
    y: FieldElement,
    z: FieldElement,
}

impl ProjPoint {
    const IDENTITY: Self = Self {
        x: FieldElement::ZERO,
        y: FieldElement::ONE,
        z: FieldElement::ZERO,
    };

    /// `self + q` for a finite affine `q`, valid for every `self` including
    /// the identity and `self == q` (RCB algorithm 8, specialised to a = 0).
    fn add_mixed_complete(&self, q: &AffinePoint) -> Self {
        let (x1, y1, z1) = (self.x, self.y, self.z);
        let (x2, y2) = (q.x, q.y);

        let mut t0 = x1 * x2;
        let mut t1 = y1 * y2;
        let mut t3 = x2 + y2;
        let mut t4 = x1 + y1;
        t3 = t3 * t4;
        t4 = t0 + t1;
        t3 = t3 - t4;
        t4 = y2 * z1;
        t4 = t4 + y1;
        let mut y3 = x2 * z1;
        y3 = y3 + x1;
        let mut x3 = t0 + t0;
        t0 = x3 + t0;
        let mut t2 = z1.mul_int(CURVE_B3);
        let mut z3 = t1 + t2;
        t1 = t1 - t2;
        y3 = y3.mul_int(CURVE_B3);
        x3 = t4 * y3;
        t2 = t3 * t1;
        x3 = t2 - x3;
        y3 = y3 * t0;
        t1 = t1 * z3;
        y3 = t1 + y3;
        t0 = t0 * t3;
        z3 = z3 * t4;
        z3 = z3 + t0;

        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    fn select(&mut self, other: &Self, mask: u64) {
        self.x.select(&other.x, mask);
        self.y.select(&other.y, mask);
        self.z.select(&other.z, mask);
    }
}

/// Returns entry `d - 1` of a table row, reading every entry. For `d = 0`
/// the result is all zeros (not a point).
#[inline]
fn base_lookup(row: &[AffinePoint; BASE_DIGITS], d: u64) -> AffinePoint {
    let mut x = [0u64; 6];
    let mut y = [0u64; 6];
    for (j, entry) in row.iter().enumerate() {
        let mask = ct_eq(j as u64 + 1, d);
        for i in 0..6 {
            x[i] |= entry.x.0[i] & mask;
            y[i] |= entry.y.0[i] & mask;
        }
    }
    AffinePoint {
        x: FieldElement(x),
        y: FieldElement(y),
        infinity: false,
    }
}

/// `k*G` in affine coordinates without branching on `k` or indexing memory
/// by it. The flag is false when `k` is zero (the result is then the
/// identity, which has no affine form; the returned coordinates are zero).
pub(crate) fn scalar_base_mult_ct(k: &Scalar) -> (AffinePoint, bool) {
    let t = tables();
    let mut acc = ProjPoint::IDENTITY;

    for (i, row) in t.base.iter().enumerate() {
        let d = base_digit(k, i);
        let entry = base_lookup(row, d);

        // Always add; keep the sum only for a nonzero digit.
        let sum = acc.add_mixed_complete(&entry);
        acc.select(&sum, !ct_eq(d, 0));
    }

    // Z is zero exactly for the identity, and the constant-time inverse
    // maps zero to zero, so the conversion needs no branch either.
    let zi = acc.z.invert();
    let p = AffinePoint {
        x: (acc.x * zi).normalize(),
        y: (acc.y * zi).normalize(),
        infinity: false,
    };
    (p, !acc.z.is_zero())
}

/// Returns `k*G`, written to run in constant time with respect to `k`. Zero
/// gives the point at infinity.
pub fn scalar_base_mult(k: &Scalar) -> AffinePoint {
    let (p, ok) = scalar_base_mult_ct(k);
    if ok {
        p
    } else {
        AffinePoint::IDENTITY
    }
}

/// Adds the points in order to the identity with the complete formula and
/// returns the affine result (`None` for the identity).
#[cfg(test)]
pub(crate) fn complete_add_for_test(pts: &[AffinePoint]) -> Option<AffinePoint> {
    let mut acc = ProjPoint::IDENTITY;
    for p in pts {
        acc = acc.add_mixed_complete(p);
    }
    if acc.z.is_zero() {
        return None;
    }
    let zi = acc.z.invert();
    Some(AffinePoint {
        x: (acc.x * zi).normalize(),
        y: (acc.y * zi).normalize(),
        infinity: false,
    })
}

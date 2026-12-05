//! Arithmetic modulo the group order `n`.

use core::ops::{Add, Mul, Neg, Sub};

use zeroize::Zeroize;

use crate::arith::{
    adc, hex_limbs, limbs_from_be, limbs_to_be, mac, mul_wide, sbb, select6, sqr_wide,
};
use crate::modinv::{mod_inv, mod_inv_vartime, ModInfo};

/// The group order.
pub(crate) const SCALAR_N: [u64; 6] = hex_limbs(
    "fffffffffffffffffffffffffffffffffffffffffffffffe267ad6b9071c1733\
     0362ea374cbd1d5136432c91592e0c71",
);

/// `2^384 - n`, a 193-bit value. Since `2^384 ≡ D (mod n)`, a wide value
/// folds down by almost three limbs per round.
const SCALAR_D: [u64; 4] = hex_limbs("1d9852946f8e3e8ccfc9d15c8b342e2aec9bcd36ea6d1f38f");

/// `(n - 1) / 2`, the largest scalar that counts as "low".
const SCALAR_HALF_N: [u64; 6] = hex_limbs(
    "7fffffffffffffffffffffffffffffffffffffffffffffff133d6b5c838e0b99\
     81b1751ba65e8ea89b219648ac970638",
);

static SCALAR_INFO: ModInfo = ModInfo::new(&SCALAR_N);

/// An integer modulo the group order `n`, always fully reduced.
///
/// `Debug` output is redacted. `==` is variable time; don't compare secrets
/// with it.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Scalar(pub(crate) [u64; 6]);

impl core::fmt::Debug for Scalar {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Scalar(..)")
    }
}

impl Zeroize for Scalar {
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

/// `a + m*D` over six limbs, with the carry out.
#[inline(always)]
fn add_d(a: &[u64; 6], m: u64) -> ([u64; 6], u64) {
    let mut r = [0u64; 6];
    let mut c = 0;
    for i in 0..4 {
        let (lo, hi) = mac(a[i], m, SCALAR_D[i], c);
        r[i] = lo;
        c = hi;
    }
    for i in 4..6 {
        let (v, c2) = adc(a[i], c, 0);
        r[i] = v;
        c = c2;
    }
    (r, c)
}

/// Subtracts `n` from the 385-bit value `(top, s)` when it is at least `n`.
/// The input must be below `2n`.
#[inline(always)]
fn reduce_once(s: &mut [u64; 6], top: u64) {
    // s - n = s + D - 2^384: applies when that sum carries out, or when the
    // 385th bit was already set.
    let (t, c) = add_d(s, 1);
    select6(s, &t, (c | top).wrapping_neg());
}

impl Scalar {
    /// Zero.
    pub const ZERO: Self = Self([0; 6]);
    /// One.
    pub const ONE: Self = Self([1, 0, 0, 0, 0, 0]);

    /// Builds a scalar from a small integer.
    pub const fn from_u64(v: u64) -> Self {
        Self([v, 0, 0, 0, 0, 0])
    }

    pub(crate) const fn from_hex(s: &str) -> Self {
        Self(hex_limbs(s))
    }

    /// Reduces a 768-bit value modulo `n`.
    fn reduce_wide(t: &[u64; 12]) -> Self {
        // Round one: fold the top six limbs. The result is below
        // 2^384 + 2^577, which fits in ten limbs.
        let mut a = [0u64; 10];
        a[..6].copy_from_slice(&t[..6]);
        for i in 0..6 {
            let m = t[6 + i];
            let mut c = 0;
            for j in 0..4 {
                let (lo, hi) = mac(a[i + j], m, SCALAR_D[j], c);
                a[i + j] = lo;
                c = hi;
            }
            for limb in a.iter_mut().skip(i + 4) {
                let (v, c2) = adc(*limb, c, 0);
                *limb = v;
                c = c2;
            }
        }

        // Round two: fold the top four limbs (below 2^194). The seventh limb
        // of the result stays below 9.
        let mut b = [0u64; 7];
        b[..6].copy_from_slice(&a[..6]);
        for i in 0..4 {
            let m = a[6 + i];
            let mut c = 0;
            for j in 0..4 {
                let (lo, hi) = mac(b[i + j], m, SCALAR_D[j], c);
                b[i + j] = lo;
                c = hi;
            }
            for limb in b.iter_mut().skip(i + 4) {
                let (v, c2) = adc(*limb, c, 0);
                *limb = v;
                c = c2;
            }
        }

        // Round three folds the small seventh limb and can carry out once;
        // round four folds that carry and cannot carry again.
        let mut lo = [0u64; 6];
        lo.copy_from_slice(&b[..6]);
        let (s, c) = add_d(&lo, b[6]);
        let (mut s, _) = add_d(&s, c);
        reduce_once(&mut s, 0);
        Self(s)
    }

    /// Returns `self^2`.
    pub fn square(&self) -> Self {
        Self::reduce_wide(&sqr_wide(&self.0))
    }

    /// Reports whether the scalar is zero.
    pub fn is_zero(&self) -> bool {
        let s = &self.0;
        (s[0] | s[1] | s[2] | s[3] | s[4] | s[5]) == 0
    }

    /// Reports whether the scalar exceeds `(n - 1) / 2`.
    pub fn is_high(&self) -> bool {
        let mut bw = 0;
        for i in 0..6 {
            bw = sbb(SCALAR_HALF_N[i], self.0[i], bw).1;
        }
        bw == 1
    }

    /// Negates `self` in place when `mask` is all ones.
    #[inline(always)]
    pub(crate) fn cond_negate(&mut self, mask: u64) {
        let neg = -*self;
        select6(&mut self.0, &neg.0, mask);
    }

    /// Parses 48 big-endian bytes, reducing modulo `n`. The flag reports
    /// whether the input was already canonical (below `n`).
    pub(crate) fn from_bytes_checked(b: &[u8; 48]) -> (Self, bool) {
        let raw = limbs_from_be(b);
        let mut s = raw;
        reduce_once(&mut s, 0);
        (Self(s), s == raw)
    }

    /// Parses a canonical 48-byte big-endian encoding. Returns `None` for
    /// values not below `n`.
    pub fn from_bytes(b: &[u8; 48]) -> Option<Self> {
        let (s, ok) = Self::from_bytes_checked(b);
        ok.then_some(s)
    }

    /// Parses 48 big-endian bytes and reduces the value modulo `n`.
    pub fn from_bytes_reduced(b: &[u8; 48]) -> Self {
        Self::from_bytes_checked(b).0
    }

    /// Returns the 48-byte big-endian encoding.
    pub fn to_bytes(&self) -> [u8; 48] {
        limbs_to_be(&self.0)
    }

    /// Returns `1/self` in constant time. The inverse of zero is zero.
    pub fn invert(&self) -> Self {
        Self(mod_inv(&self.0, &SCALAR_INFO))
    }

    /// Returns `1/self` in variable time. Only use on public values. The
    /// inverse of zero is zero.
    pub fn invert_vartime(&self) -> Self {
        Self(mod_inv_vartime(&self.0, &SCALAR_INFO))
    }

    /// Fermat inversion `self^(n-2)` with a fixed 4-bit window, kept as an
    /// independent check on the safegcd code.
    #[cfg(test)]
    pub(crate) fn invert_fermat(&self) -> Self {
        let mut table = [Self::ONE; 16];
        for i in 1..16 {
            table[i] = table[i - 1] * *self;
        }
        let mut exp = SCALAR_N;
        exp[0] -= 2;

        let mut r = Self::ONE;
        for i in (0..96).rev() {
            for _ in 0..4 {
                r = r.square();
            }
            let d = (exp[i / 16] >> ((i % 16) * 4)) & 0xf;
            if d != 0 {
                r = r * table[d as usize];
            }
        }
        r
    }
}

impl Add for Scalar {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let mut r = [0u64; 6];
        let mut c = 0;
        for i in 0..6 {
            let (v, c2) = adc(self.0[i], rhs.0[i], c);
            r[i] = v;
            c = c2;
        }
        reduce_once(&mut r, c);
        Self(r)
    }
}

impl Sub for Scalar {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for Scalar {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::reduce_wide(&mul_wide(&self.0, &rhs.0))
    }
}

impl Neg for Scalar {
    type Output = Self;

    fn neg(self) -> Self {
        let s = &self.0;
        let nonzero = s[0] | s[1] | s[2] | s[3] | s[4] | s[5];
        let mask = ((nonzero | nonzero.wrapping_neg()) >> 63).wrapping_neg();

        let mut r = [0u64; 6];
        let mut bw = 0;
        for i in 0..6 {
            let (v, b2) = sbb(SCALAR_N[i], s[i], bw);
            r[i] = v & mask;
            bw = b2;
        }
        Self(r)
    }
}

#[cfg(test)]
pub(crate) fn reduce_wide_for_test(t: &[u64; 12]) -> Scalar {
    Scalar::reduce_wide(t)
}

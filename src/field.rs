//! Arithmetic modulo the field prime `p = 2^384 - 225114369`.

use core::ops::{Add, Mul, Neg, Sub};

use crate::arith::{
    adc, hex_limbs, limbs_from_be, limbs_to_be, mac, mul_wide, sbb, select6, sqr_wide,
};
use crate::modinv::{mod_inv, mod_inv_vartime, ModInfo};

/// `p = 2^384 - FIELD_C`, so `2^384 ≡ FIELD_C (mod p)`. The constant has 28
/// bits, which keeps every reduction fold within a single word.
pub(crate) const FIELD_C: u64 = 225_114_369;

/// The field prime as little-endian limbs.
pub(crate) const FIELD_P: [u64; 6] = [
    FIELD_C.wrapping_neg(),
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    u64::MAX,
];

static FIELD_INFO: ModInfo = ModInfo::new(&FIELD_P);

/// An element of GF(p), as six little-endian 64-bit limbs.
///
/// Values are kept *weakly reduced*: every operation returns something in
/// `[0, 2^384)`, which may exceed `p` by less than `FIELD_C`. Comparison,
/// parity and serialization normalize first, so callers never see the
/// difference.
#[derive(Clone, Copy, Debug, Default)]
pub struct FieldElement(pub(crate) [u64; 6]);

/// Adds `c * 2^384` to `r` modulo `p`. Requires `c * FIELD_C < 2^64`.
#[inline(always)]
fn fold_carry(r: &mut [u64; 6], c: u64) {
    let (v, mut cc) = adc(r[0], c * FIELD_C, 0);
    r[0] = v;
    for limb in r.iter_mut().skip(1) {
        let (v, c2) = adc(*limb, 0, cc);
        *limb = v;
        cc = c2;
    }
    // Wrapping past 2^384 leaves r below c*FIELD_C < 2^57, with the upper
    // limbs zero, so this addition cannot carry.
    r[0] += cc * FIELD_C;
}

impl FieldElement {
    /// The additive identity.
    pub const ZERO: Self = Self([0; 6]);
    /// The multiplicative identity.
    pub const ONE: Self = Self([1, 0, 0, 0, 0, 0]);

    /// Builds an element from a small integer.
    pub const fn from_u64(v: u64) -> Self {
        Self([v, 0, 0, 0, 0, 0])
    }

    pub(crate) const fn from_hex(s: &str) -> Self {
        Self(hex_limbs(s))
    }

    /// Reduces a 768-bit value `lo + 2^384*hi` to `lo + FIELD_C*hi`, then
    /// folds the small overflow once more.
    #[inline(always)]
    fn reduce(t: &[u64; 12]) -> Self {
        let mut r = [0u64; 6];
        let mut c = 0;
        for i in 0..6 {
            let (lo, hi) = mac(t[i], t[i + 6], FIELD_C, c);
            r[i] = lo;
            c = hi;
        }
        // hi*FIELD_C < 2^412, so c < 2^29 and c*FIELD_C fits a word.
        fold_carry(&mut r, c);
        Self(r)
    }

    /// Returns `self^2`.
    #[inline]
    pub fn square(&self) -> Self {
        Self::reduce(&sqr_wide(&self.0))
    }

    fn square_n(&self, k: usize) -> Self {
        let mut r = self.square();
        for _ in 1..k {
            r = r.square();
        }
        r
    }

    /// Returns `2 * self`.
    #[inline]
    pub fn double(&self) -> Self {
        *self + *self
    }

    /// Returns `self * k` for a small `k` (below 2^36).
    #[inline]
    pub(crate) fn mul_int(&self, k: u64) -> Self {
        let mut r = [0u64; 6];
        let mut c = 0;
        for i in 0..6 {
            let (lo, hi) = mac(0, self.0[i], k, c);
            r[i] = lo;
            c = hi;
        }
        fold_carry(&mut r, c);
        Self(r)
    }

    /// Returns the canonical representative in `[0, p)`.
    #[inline]
    pub fn normalize(&self) -> Self {
        // self >= p exactly when self + FIELD_C carries out of 2^384, and the
        // low limbs of that sum are then self - p.
        let mut t = [0u64; 6];
        let (v, mut c) = adc(self.0[0], FIELD_C, 0);
        t[0] = v;
        for i in 1..6 {
            let (v, c2) = adc(self.0[i], 0, c);
            t[i] = v;
            c = c2;
        }
        let mut r = self.0;
        select6(&mut r, &t, c.wrapping_neg());
        Self(r)
    }

    /// Reports whether the element is zero modulo `p`.
    pub fn is_zero(&self) -> bool {
        let t = self.normalize().0;
        (t[0] | t[1] | t[2] | t[3] | t[4] | t[5]) == 0
    }

    /// Reports whether the canonical representative is odd.
    pub fn is_odd(&self) -> bool {
        self.normalize().0[0] & 1 == 1
    }

    /// Sets `self = a` when `mask` is all ones; leaves it unchanged for zero.
    #[inline(always)]
    pub(crate) fn select(&mut self, a: &Self, mask: u64) {
        select6(&mut self.0, &a.0, mask);
    }

    /// Parses 48 big-endian bytes, reducing modulo `p`. The flag reports
    /// whether the input was already canonical (below `p`).
    pub(crate) fn from_bytes_checked(b: &[u8; 48]) -> (Self, bool) {
        let raw = limbs_from_be(b);
        let r = Self(raw).normalize();
        (r, r.0 == raw)
    }

    /// Parses a canonical 48-byte big-endian encoding. Returns `None` for
    /// values not below `p`.
    pub fn from_bytes(b: &[u8; 48]) -> Option<Self> {
        let (f, ok) = Self::from_bytes_checked(b);
        ok.then_some(f)
    }

    /// Returns the canonical 48-byte big-endian encoding.
    pub fn to_bytes(&self) -> [u8; 48] {
        limbs_to_be(&self.normalize().0)
    }

    /// `self^(2^356 - 1)`, the run of ones that starts both the inversion
    /// and square-root exponents. Runs of 1, 2, 3, 6, ..., 192 ones are
    /// built and joined as 192 + 96 + 48 + 12 + 6 + 2 = 356.
    fn pow_2_356m1(&self) -> Self {
        let a = *self;
        let x2 = a.square() * a;
        let x3 = x2.square() * a;
        let x6 = x3.square_n(3) * x3;
        let x12 = x6.square_n(6) * x6;
        let x24 = x12.square_n(12) * x12;
        let x48 = x24.square_n(24) * x24;
        let x96 = x48.square_n(48) * x48;
        let x192 = x96.square_n(96) * x96;

        let mut t = x192.square_n(96) * x96;
        t = t.square_n(48) * x48;
        t = t.square_n(12) * x12;
        t = t.square_n(6) * x6;
        t.square_n(2) * x2
    }

    /// `self^(2^nbits) * a^tail` by square-and-multiply over a public tail.
    fn pow_tail(self, a: &Self, tail: u32, nbits: u32) -> Self {
        let mut f = self;
        for i in (0..nbits).rev() {
            f = f.square();
            if (tail >> i) & 1 == 1 {
                f = f * *a;
            }
        }
        f
    }

    /// Returns `1/self` in constant time (safegcd with a fixed number of
    /// divsteps). The inverse of zero is zero.
    pub fn invert(&self) -> Self {
        Self(mod_inv(&self.normalize().0, &FIELD_INFO))
    }

    /// Returns `1/self` in variable time. Only use on public values. The
    /// inverse of zero is zero.
    pub fn invert_vartime(&self) -> Self {
        Self(mod_inv_vartime(&self.normalize().0, &FIELD_INFO))
    }

    /// Fermat inversion, `self^(p-2)`, kept as an independent check on the
    /// safegcd code. `p - 2 = (2^356 - 1)*2^28 + 0x29506fd`.
    #[cfg(test)]
    pub(crate) fn invert_fermat(&self) -> Self {
        self.pow_2_356m1().pow_tail(self, 0x029_506fd, 28)
    }

    /// Returns a square root of `self`, or `None` if it is not a square.
    /// Since `p ≡ 3 (mod 4)` the candidate is `self^((p+1)/4)`, and
    /// `(p+1)/4 = (2^356 - 1)*2^26 + 0xa541c0`.
    pub fn sqrt(&self) -> Option<Self> {
        let r = self.pow_2_356m1().pow_tail(self, 0x00a5_41c0, 26);
        (r.square() == *self).then_some(r)
    }
}

impl PartialEq for FieldElement {
    fn eq(&self, other: &Self) -> bool {
        (*self - *other).is_zero()
    }
}

impl Eq for FieldElement {}

impl Add for FieldElement {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut r = [0u64; 6];
        let mut c = 0;
        for i in 0..6 {
            let (v, c2) = adc(self.0[i], rhs.0[i], c);
            r[i] = v;
            c = c2;
        }
        fold_carry(&mut r, c);
        Self(r)
    }
}

impl Sub for FieldElement {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut r = [0u64; 6];
        let mut bw = 0;
        for i in 0..6 {
            let (v, b2) = sbb(self.0[i], rhs.0[i], bw);
            r[i] = v;
            bw = b2;
        }
        // A borrow means r holds self - rhs + 2^384, which is FIELD_C too
        // large modulo p.
        let (v, mut b) = sbb(r[0], bw * FIELD_C, 0);
        r[0] = v;
        for limb in r.iter_mut().skip(1) {
            let (v, b2) = sbb(*limb, 0, b);
            *limb = v;
            b = b2;
        }
        // A second borrow leaves r within FIELD_C of 2^384, so this cannot
        // borrow again.
        r[0] -= b * FIELD_C;
        Self(r)
    }
}

impl Mul for FieldElement {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::reduce(&mul_wide(&self.0, &rhs.0))
    }
}

impl Neg for FieldElement {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::ZERO - self
    }
}

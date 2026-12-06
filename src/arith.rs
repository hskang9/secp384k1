//! Word-level helpers shared by the field and scalar arithmetic.

/// Returns `(a + b + carry) mod 2^64` and the carry out.
#[inline(always)]
pub(crate) const fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = a as u128 + b as u128 + carry as u128;
    (t as u64, (t >> 64) as u64)
}

/// Returns `(a - b - borrow) mod 2^64` and the borrow out (0 or 1).
#[inline(always)]
pub(crate) const fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let t = (a as u128).wrapping_sub(b as u128 + borrow as u128);
    (t as u64, (t >> 127) as u64)
}

/// Returns the low and high words of `acc + a*b + carry`, which always fits
/// in 128 bits.
#[inline(always)]
pub(crate) const fn mac(acc: u64, a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = acc as u128 + (a as u128) * (b as u128) + carry as u128;
    (t as u64, (t >> 64) as u64)
}

/// The 768-bit product of two 384-bit values.
#[inline]
pub(crate) fn mul_wide(a: &[u64; 6], b: &[u64; 6]) -> [u64; 12] {
    let mut t = [0u64; 12];
    for i in 0..6 {
        let mut c = 0;
        for j in 0..6 {
            let (lo, hi) = mac(t[i + j], a[i], b[j], c);
            t[i + j] = lo;
            c = hi;
        }
        t[i + 6] = c;
    }
    t
}

/// The 768-bit square of a 384-bit value: 15 cross products computed once and
/// doubled, plus the six diagonal squares.
#[inline]
pub(crate) fn sqr_wide(a: &[u64; 6]) -> [u64; 12] {
    let mut t = [0u64; 12];
    for i in 0..6 {
        let mut c = 0;
        for j in (i + 1)..6 {
            let (lo, hi) = mac(t[i + j], a[i], a[j], c);
            t[i + j] = lo;
            c = hi;
        }
        t[i + 6] = c;
    }

    let mut top = 0;
    for w in t.iter_mut() {
        let v = *w;
        *w = (v << 1) | top;
        top = v >> 63;
    }

    let mut c = 0;
    for i in 0..6 {
        let sq = (a[i] as u128) * (a[i] as u128);
        let (lo, c1) = adc(t[2 * i], sq as u64, c);
        let (hi, c2) = adc(t[2 * i + 1], (sq >> 64) as u64, c1);
        t[2 * i] = lo;
        t[2 * i + 1] = hi;
        c = c2;
    }
    t
}

/// Parses a big-endian hexadecimal constant into little-endian limbs at
/// compile time.
pub(crate) const fn hex_limbs<const N: usize>(s: &str) -> [u64; N] {
    let b = s.as_bytes();
    let mut out = [0u64; N];
    let mut i = 0;
    while i < b.len() {
        let c = b[b.len() - 1 - i];
        let v = (match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("bad hex constant"),
        }) as u64;
        assert!(i / 16 < N, "hex constant too long");
        out[i / 16] |= v << ((i % 16) * 4);
        i += 1;
    }
    out
}

/// Returns an all-ones mask when `a == b` and zero otherwise, without a
/// branch.
#[inline(always)]
pub(crate) fn ct_eq(a: u64, b: u64) -> u64 {
    let x = a ^ b;
    ((x | x.wrapping_neg()) >> 63).wrapping_sub(1)
}

/// Sets `dst = src` where `mask` is all ones, and leaves `dst` alone where it
/// is zero.
#[inline(always)]
pub(crate) fn select6(dst: &mut [u64; 6], src: &[u64; 6], mask: u64) {
    for i in 0..6 {
        dst[i] ^= mask & (dst[i] ^ src[i]);
    }
}

/// Reads 48 big-endian bytes into little-endian limbs.
#[inline]
pub(crate) fn limbs_from_be(b: &[u8; 48]) -> [u64; 6] {
    let mut n = [0u64; 6];
    for (i, limb) in n.iter_mut().enumerate() {
        let off = 40 - 8 * i;
        let mut w = [0u8; 8];
        w.copy_from_slice(&b[off..off + 8]);
        *limb = u64::from_be_bytes(w);
    }
    n
}

/// Writes little-endian limbs as 48 big-endian bytes.
#[inline]
pub(crate) fn limbs_to_be(n: &[u64; 6]) -> [u8; 48] {
    let mut b = [0u8; 48];
    for (i, limb) in n.iter().enumerate() {
        let off = 40 - 8 * i;
        b[off..off + 8].copy_from_slice(&limb.to_be_bytes());
    }
    b
}

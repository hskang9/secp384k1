//! Variable-time point multiplication: the GLV endomorphism split, wNAF
//! recoding, Strauss interleaving, the shared-z ("effective affine") table for
//! the variable point, and precomputed generator tables.

use std::sync::OnceLock;

use crate::arith::{adc, hex_limbs, mac};
use crate::field::FieldElement;
use crate::group::{batch_affine, AffinePoint, JacobianPoint};
use crate::scalar::Scalar;

/// A primitive cube root of unity modulo `p`. `(BETA*x, y) = LAMBDA*(x, y)`
/// for every point on the curve.
pub(crate) const BETA: FieldElement = FieldElement::from_hex(
    "7096eccefa2057c85292100cf31e330d82ba2e5a7fa3ed0d44a178f27282f01b\
     4b1ac1a17616e57647a1cf30efa78cfc",
);

/// The cube root of unity modulo `n` that matches [`BETA`].
pub(crate) const LAMBDA: Scalar = Scalar::from_hex(
    "1ed8c9e3ee45b84875020eea10bab47a8688231ff136628392fcfbfe630b5851\
     9d3a4d5bd879c1d4c5c7f45bb95b0608",
);

// The lattice {(u, v) : u + LAMBDA*v ≡ 0 (mod n)} has the reduced basis
// A = (Ax, Ay), B = (Bx, By). NEG_AY is -Ay and BY is By; both are positive.
const NEG_AY: Scalar = Scalar::from_hex("706e83756048d046513ee92df4188392689ec0fea9efbffd");
const BY: Scalar = Scalar::from_hex("124f9d65e2c965c89a6edff7b53adb320992dca36a1ab5d45");

// G1 = round(2^576 * By / n), G2 = round(2^576 * -Ay / n). Multiplying by one
// and keeping the bits above 2^576 approximates the division by n.
const G1: [u64; 7] = hex_limbs(
    "124f9d65e2c965c89a6edff7b53adb320992dca36a1ab5d471dea021d9bcb899\
     e0209e3a8e9b2e219d7f02eccd22ad27f",
);
const G2: [u64; 7] = hex_limbs(
    "706e83756048d046513ee92df4188392689ec0fea9efbffdcff6ac6f097674c0\
     92697aa13adf9d13033b6603e77d3bd8",
);

/// `round(k*g / 2^576)`, which is below 2^193.
fn mul_shift_576(k: &Scalar, g: &[u64; 7]) -> Scalar {
    let mut t = [0u64; 13];
    for i in 0..6 {
        let mut c = 0;
        for j in 0..7 {
            let (lo, hi) = mac(t[i + j], k.0[i], g[j], c);
            t[i + j] = lo;
            c = hi;
        }
        t[i + 7] = c;
    }

    // Bit 575, the top bit of limb 8, rounds the quotient.
    let mut r = [0u64; 6];
    let (v, mut c) = adc(t[9], t[8] >> 63, 0);
    r[0] = v;
    for i in 1..4 {
        let (v, c2) = adc(t[9 + i], 0, c);
        r[i] = v;
        c = c2;
    }
    Scalar(r)
}

/// Splits `k` as `k1 + k2*LAMBDA (mod n)` and returns the magnitudes of `k1`
/// and `k2` (both below 2^192) together with their signs.
pub(crate) fn split_lambda(k: &Scalar) -> (Scalar, Scalar, bool, bool) {
    // (k1, k2) = (k, 0) - u*A - v*B with u = round(k*By/n) and
    // v = round(-k*Ay/n), so k2 = u*(-Ay) - v*By.
    let u = mul_shift_576(k, &G1);
    let v = mul_shift_576(k, &G2);

    let mut k2 = u * NEG_AY - v * BY;
    let mut k1 = *k - k2 * LAMBDA;

    let neg1 = k1.is_high();
    if neg1 {
        k1 = -k1;
    }
    let neg2 = k2.is_high();
    if neg2 {
        k2 = -k2;
    }
    (k1, k2, neg1, neg2)
}

/// Upper bound on wNAF length: full scalars are below 2^384 and the recoding
/// may carry one bit past the top.
pub(crate) const WNAF_LEN: usize = 386;

/// Writes the width-`w` NAF of `k` into `out` and returns the number of
/// digits used. Nonzero digits are odd, lie strictly between `-2^(w-1)` and
/// `2^(w-1)`, and are followed by at least `w-1` zeros.
pub(crate) fn wnaf(out: &mut [i16; WNAF_LEN], k: &Scalar, w: usize) -> usize {
    *out = [0; WNAF_LEN];

    let get_bits = |pos: usize, count: usize| -> u64 {
        let (limb, off) = (pos / 64, pos % 64);
        if limb >= 6 {
            return 0;
        }
        let mut v = k.0[limb] >> off;
        if off + count > 64 && limb + 1 < 6 {
            v |= k.0[limb + 1] << (64 - off);
        }
        v & ((1u64 << count) - 1)
    };

    let mut carry = 0u64;
    let mut last = 0;
    let mut bit = 0;
    while bit < WNAF_LEN {
        if get_bits(bit, 1) == carry {
            bit += 1;
            continue;
        }
        let word = get_bits(bit, w) + carry;
        carry = (word >> (w - 1)) & 1;
        out[bit] = (word as i64 - (carry << w) as i64) as i16;
        last = bit + 1;
        bit += w;
    }
    last
}

/// wNAF width for the variable point: 8 odd multiples P, 3P, ..., 15P.
const WINDOW_P: usize = 5;
/// wNAF width for the generator: 2048 odd multiples G, ..., 4095G.
const WINDOW_G: usize = 13;
/// Digit width of the fixed-base table, which stores `d*16^i*G`.
pub(crate) const BASE_WINDOW: usize = 4;
pub(crate) const BASE_ROWS: usize = 384 / BASE_WINDOW;
pub(crate) const BASE_DIGITS: usize = (1 << BASE_WINDOW) - 1;
const TABLE_SIZE_P: usize = 1 << (WINDOW_P - 2);

/// Precomputed generator tables, built once on first use.
pub(crate) struct Tables {
    /// Odd multiples of G.
    gen: Vec<AffinePoint>,
    /// Odd multiples of LAMBDA*G (same y-coordinates as `gen`).
    gen_lam: Vec<AffinePoint>,
    /// `base[i][d-1] = d * 16^i * G`.
    pub(crate) base: Vec<[AffinePoint; BASE_DIGITS]>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub(crate) fn tables() -> &'static Tables {
    TABLES.get_or_init(Tables::build)
}

/// `P, 3P, ..., (2n-1)P` in Jacobian coordinates.
fn odd_multiples(p: &AffinePoint, n: usize) -> Vec<JacobianPoint> {
    let mut tbl = Vec::with_capacity(n);
    tbl.push(JacobianPoint::from(p));
    let d = tbl[0].double();
    for i in 1..n {
        let next = tbl[i - 1].add(&d);
        tbl.push(next);
    }
    tbl
}

impl Tables {
    fn build() -> Self {
        let g = AffinePoint::GENERATOR;
        let gen = batch_affine(&odd_multiples(&g, 1 << (WINDOW_G - 2)));
        let gen_lam = gen
            .iter()
            .map(|p| AffinePoint {
                x: (p.x * BETA).normalize(),
                y: p.y,
                infinity: false,
            })
            .collect();

        let mut jac = Vec::with_capacity(BASE_ROWS * BASE_DIGITS);
        let mut base = JacobianPoint::from(&g);
        for _ in 0..BASE_ROWS {
            let mut acc = base;
            for _ in 0..BASE_DIGITS {
                jac.push(acc);
                acc = acc.add(&base);
            }
            // acc is now 16*base, the base of the next row.
            base = acc;
        }
        let aff = batch_affine(&jac);
        let base = aff
            .chunks_exact(BASE_DIGITS)
            .map(|row| {
                let mut r = [AffinePoint::IDENTITY; BASE_DIGITS];
                r.copy_from_slice(row);
                r
            })
            .collect();

        Self { gen, gen_lam, base }
    }
}

/// The 4-bit digit of `k` at row `i` of the fixed-base table.
#[inline(always)]
pub(crate) fn base_digit(k: &Scalar, i: usize) -> u64 {
    (k.0[i / 16] >> ((i % 16) * 4)) & 0xf
}

/// Returns `k*G` from the fixed-base table: one mixed addition per nonzero
/// 4-bit digit, no doublings.
///
/// **Variable time**: table lookups index by the digits of `k`. Use
/// [`crate::scalar_base_mult`] for secrets.
pub fn scalar_base_mult_vartime(k: &Scalar) -> JacobianPoint {
    let t = tables();
    let mut acc = JacobianPoint::IDENTITY;
    for (i, row) in t.base.iter().enumerate() {
        let d = base_digit(k, i) as usize;
        if d != 0 {
            acc = acc.add_affine(&row[d - 1]);
        }
    }
    acc
}

/// Fills `tbl` with `P, 3P, ..., 15P` without an inversion and returns the
/// z-coordinate all entries share (libsecp256k1's effective-affine trick).
///
/// With `D = 2P` and `dz = Z(D)`, the map `(x, y) -> (x*dz^2, y*dz^3)` carries
/// the curve to an isomorphic one on which `D` is affine; the `a = 0` formulas
/// never read the constant term, so they work there unchanged. Rescaling every
/// entry to the last z gives a table with one shared z, which is another
/// isomorphism; the final result's z is multiplied by the returned value.
fn odd_multiples_global_z(p: &AffinePoint, tbl: &mut [AffinePoint; TABLE_SIZE_P]) -> FieldElement {
    let d = JacobianPoint::from(p).double();
    let dz2 = d.z.square();
    let dz3 = dz2 * d.z;
    let da = AffinePoint {
        x: d.x,
        y: d.y,
        infinity: false,
    };

    let mut jac = [JacobianPoint::IDENTITY; TABLE_SIZE_P];
    let mut zr = [FieldElement::ZERO; TABLE_SIZE_P];
    jac[0] = JacobianPoint {
        x: p.x * dz2,
        y: p.y * dz3,
        z: FieldElement::ONE,
        infinity: false,
    };

    // (2i-1)P and 2P differ by a nonzero multiple of P below the group order,
    // so every addition takes the generic path and writes zr.
    for i in 1..TABLE_SIZE_P {
        let (prev, rest) = jac.split_at_mut(i);
        rest[0] = prev[i - 1].add_affine_zr(&da, Some(&mut zr[i]));
    }

    // zs runs through z_last / z_i from the top down.
    let last = TABLE_SIZE_P - 1;
    tbl[last] = AffinePoint {
        x: jac[last].x,
        y: jac[last].y,
        infinity: false,
    };
    let mut zs = zr[last];
    for i in (0..last).rev() {
        let zs2 = zs.square();
        tbl[i] = AffinePoint {
            x: jac[i].x * zs2,
            y: jac[i].y * zs2 * zs,
            infinity: false,
        };
        if i > 0 {
            zs = zs * zr[i];
        }
    }

    jac[last].z * d.z
}

/// One scalar–point pair of an interleaved multiplication.
struct Stream<'a> {
    naf: [i16; WNAF_LEN],
    len: usize,
    table: &'a [AffinePoint],
    neg: bool,
    /// The table holds true affine points that must be added through the
    /// shared z of the variable-point table.
    scaled: bool,
}

impl<'a> Stream<'a> {
    fn new(k: &Scalar, w: usize, table: &'a [AffinePoint], neg: bool, scaled: bool) -> Self {
        let mut naf = [0i16; WNAF_LEN];
        let len = wnaf(&mut naf, k, w);
        Self {
            naf,
            len,
            table,
            neg,
            scaled,
        }
    }

    #[inline]
    fn add(&self, acc: &JacobianPoint, bit: usize, global_z: &FieldElement) -> JacobianPoint {
        if bit >= self.len {
            return *acc;
        }
        let mut d = self.naf[bit];
        if d == 0 {
            return *acc;
        }
        let mut neg = self.neg;
        if d < 0 {
            d = -d;
            neg = !neg;
        }
        let mut pt = self.table[(d >> 1) as usize];
        if neg {
            pt.y = -pt.y;
        }
        if self.scaled {
            acc.add_affine_scaled(&pt, global_z)
        } else {
            acc.add_affine(&pt)
        }
    }
}

/// Returns `a*P + b*G` in variable time — the core of signature
/// verification. `P` must be on the curve. Either scalar may be `None`.
///
/// Each scalar is split with the endomorphism into two ~192-bit halves, giving
/// four wNAF streams (P, λP, G, λG) that share one run of ~193 doublings.
pub fn double_scalar_mult_vartime(
    a: Option<&Scalar>,
    p: &AffinePoint,
    b: Option<&Scalar>,
) -> JacobianPoint {
    let a = a.filter(|a| !a.is_zero() && !p.infinity);
    let b = b.filter(|b| !b.is_zero());
    let have_p = a.is_some();

    let mut tbl = [AffinePoint::IDENTITY; TABLE_SIZE_P];
    let mut lam = [AffinePoint::IDENTITY; TABLE_SIZE_P];
    let mut global_z = FieldElement::ONE;
    let mut split_a = None;
    if let Some(a) = a {
        split_a = Some(split_lambda(a));
        global_z = odd_multiples_global_z(p, &mut tbl);
        // λP's table reuses the y-coordinates and scales x by BETA.
        for (l, t) in lam.iter_mut().zip(tbl.iter()) {
            *l = AffinePoint {
                x: t.x * BETA,
                y: t.y,
                infinity: false,
            };
        }
    }

    let mut streams: Vec<Stream<'_>> = Vec::with_capacity(4);
    if let Some((k1, k2, n1, n2)) = split_a {
        streams.push(Stream::new(&k1, WINDOW_P, &tbl, n1, false));
        streams.push(Stream::new(&k2, WINDOW_P, &lam, n2, false));
    }
    if let Some(b) = b {
        let t = tables();
        let (k1, k2, n1, n2) = split_lambda(b);
        streams.push(Stream::new(&k1, WINDOW_G, &t.gen, n1, have_p));
        streams.push(Stream::new(&k2, WINDOW_G, &t.gen_lam, n2, have_p));
    }

    let top = streams.iter().map(|s| s.len).max().unwrap_or(0);
    let mut acc = JacobianPoint::IDENTITY;
    for bit in (0..top).rev() {
        acc = acc.double();
        for s in &streams {
            acc = s.add(&acc, bit, &global_z);
        }
    }
    if have_p && !acc.infinity {
        acc.z = acc.z * global_z;
    }
    acc
}

/// Returns `k*P` in variable time, using the endomorphism split.
pub fn scalar_mult_vartime(k: &Scalar, p: &AffinePoint) -> JacobianPoint {
    double_scalar_mult_vartime(Some(k), p, None)
}

/// `k*P` with one width-5 wNAF and no endomorphism; a reference for tests.
#[cfg(test)]
pub(crate) fn scalar_mult_plain(k: &Scalar, p: &AffinePoint) -> JacobianPoint {
    if p.infinity {
        return JacobianPoint::IDENTITY;
    }
    let mut tbl = [AffinePoint::IDENTITY; TABLE_SIZE_P];
    let global_z = odd_multiples_global_z(p, &mut tbl);
    let s = Stream::new(k, WINDOW_P, &tbl, false, false);

    let mut acc = JacobianPoint::IDENTITY;
    for bit in (0..s.len).rev() {
        acc = acc.double();
        acc = s.add(&acc, bit, &global_z);
    }
    if !acc.infinity {
        acc.z = acc.z * global_z;
    }
    acc
}

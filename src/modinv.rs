//! Modular inversion with the Bernstein–Yang "safegcd" divsteps, after
//! libsecp256k1's `modinv64`, widened to 384-bit moduli.
//!
//! Divsteps run in batches of 62 on single words; the full-width values are
//! updated once per batch with the resulting transition matrix. There are two
//! drivers: [`mod_inv`] runs a fixed number of branch-free batches and is the
//! one for secrets, and [`mod_inv_vartime`] stops as soon as `g` reaches zero.

const M62: u64 = (1 << 62) - 1;

/// A signed integer in seven 62-bit limbs, least significant first. Limbs
/// may be negative mid-computation.
type Signed62 = [i64; 7];

/// A modulus in signed62 form together with its inverse modulo 2^62.
pub(crate) struct ModInfo {
    modulus: Signed62,
    inv62: u64,
}

/// The transition matrix of 62 divsteps, scaled by 2^62.
struct Trans {
    u: i64,
    v: i64,
    q: i64,
    r: i64,
}

/// Number of 62-divstep batches for the constant-time driver. Theorem 11.2 of
/// Bernstein–Yang bounds the divsteps for `d`-bit inputs (`d >= 46`) by
/// `floor((49d + 57)/17)`, which is 1110 for `d = 384`; 18 batches give 1116.
const CT_BATCHES: usize = 18;

const fn to_signed62(a: &[u64; 6]) -> Signed62 {
    [
        (a[0] & M62) as i64,
        ((a[0] >> 62 | a[1] << 2) & M62) as i64,
        ((a[1] >> 60 | a[2] << 4) & M62) as i64,
        ((a[2] >> 58 | a[3] << 6) & M62) as i64,
        ((a[3] >> 56 | a[4] << 8) & M62) as i64,
        ((a[4] >> 54 | a[5] << 10) & M62) as i64,
        (a[5] >> 52) as i64,
    ]
}

/// Converts a normalized signed62 (every limb in `[0, 2^62)`) back to six
/// 64-bit limbs.
fn from_signed62(v: &Signed62) -> [u64; 6] {
    let v: [u64; 7] = v.map(|x| x as u64);
    [
        v[0] | v[1] << 62,
        v[1] >> 2 | v[2] << 60,
        v[2] >> 4 | v[3] << 58,
        v[3] >> 6 | v[4] << 56,
        v[4] >> 8 | v[5] << 54,
        v[5] >> 10 | v[6] << 52,
    ]
}

impl ModInfo {
    /// Builds the inversion context for an odd modulus.
    pub(crate) const fn new(m: &[u64; 6]) -> Self {
        // Newton iteration for m^-1 mod 2^64; x = m is already correct to
        // three bits for any odd m, and each step doubles that.
        let mut x = m[0];
        let mut i = 0;
        while i < 6 {
            x = x.wrapping_mul(2u64.wrapping_sub(m[0].wrapping_mul(x)));
            i += 1;
        }
        Self {
            modulus: to_signed62(m),
            inv62: x & M62,
        }
    }
}

#[inline(always)]
fn wide(a: i64, b: i64) -> i128 {
    a as i128 * b as i128
}

/// 62 divsteps on the low words of `f` and `g`, variable time. `eta` is minus
/// the paper's delta.
fn divsteps62_vartime(mut eta: i64, f0: u64, g0: u64) -> (i64, Trans) {
    let (mut u, mut v, mut q, mut r) = (1u64, 0u64, 0u64, 1u64);
    let (mut f, mut g) = (f0, g0);
    let mut i: u32 = 62;

    loop {
        // Strip at most i trailing zeros of g.
        let zeros = (g | (u64::MAX << i)).trailing_zeros();
        g >>= zeros;
        u <<= zeros;
        v <<= zeros;
        eta -= zeros as i64;
        i -= zeros;
        if i == 0 {
            break;
        }

        // f and g are both odd. Pick a multiple w of f that clears as many
        // low bits of g as the remaining budget allows.
        let w;
        if eta < 0 {
            eta = -eta;
            let t = f;
            f = g;
            g = t.wrapping_neg();
            let t = u;
            u = q;
            q = t.wrapping_neg();
            let t = v;
            v = r;
            r = t.wrapping_neg();

            let limit = (eta + 1).min(i as i64) as u32;
            let mask = (u64::MAX >> (64 - limit)) & 63;
            // f*(f*f - 2) is the inverse of -f modulo 64.
            w = f
                .wrapping_mul(g)
                .wrapping_mul(f.wrapping_mul(f).wrapping_sub(2))
                & mask;
        } else {
            let limit = (eta + 1).min(i as i64) as u32;
            let mask = (u64::MAX >> (64 - limit)) & 15;
            // w0 is the inverse of -f modulo 16.
            let w0 = f.wrapping_add((f.wrapping_add(1) & 4) << 1);
            w = w0.wrapping_neg().wrapping_mul(g) & mask;
        }

        g = g.wrapping_add(f.wrapping_mul(w));
        q = q.wrapping_add(u.wrapping_mul(w));
        r = r.wrapping_add(v.wrapping_mul(w));
    }

    (
        eta,
        Trans {
            u: u as i64,
            v: v as i64,
            q: q as i64,
            r: r as i64,
        },
    )
}

/// 62 divsteps on the low words of `f` and `g`, without branches.
fn divsteps62(mut eta: i64, f0: u64, g0: u64) -> (i64, Trans) {
    let (mut u, mut v, mut q, mut r) = (1u64, 0u64, 0u64, 1u64);
    let (mut f, mut g) = (f0, g0);

    for _ in 0..62 {
        // c1: eta < 0 (delta > 0). c2: g is odd.
        let c1 = (eta >> 63) as u64;
        let c2 = (g & 1).wrapping_neg();

        // f, u, v, negated when delta > 0.
        let x = (f ^ c1).wrapping_sub(c1);
        let y = (u ^ c1).wrapping_sub(c1);
        let z = (v ^ c1).wrapping_sub(c1);

        // When g is odd, add them in, making g even.
        g = g.wrapping_add(x & c2);
        q = q.wrapping_add(y & c2);
        r = r.wrapping_add(z & c2);

        // When delta > 0 and g was odd, negate eta and move the old g, q, r
        // into f, u, v. Either way eta drops by one.
        let c1 = c1 & c2;
        eta = ((eta as u64 ^ c1).wrapping_sub(c1.wrapping_add(1))) as i64;
        f = f.wrapping_add(g & c1);
        u = u.wrapping_add(q & c1);
        v = v.wrapping_add(r & c1);

        g >>= 1;
        u <<= 1;
        v <<= 1;
    }

    (
        eta,
        Trans {
            u: u as i64,
            v: v as i64,
            q: q as i64,
            r: r as i64,
        },
    )
}

/// Applies the transition matrix to `(d, e)` modulo the modulus:
/// `(d, e) <- t*(d, e) / 2^62`. Inputs and outputs lie in `(-2m, m)`.
fn update_de(d: &mut Signed62, e: &mut Signed62, t: &Trans, info: &ModInfo) {
    let (u, v, q, r) = (t.u, t.v, t.q, t.r);
    let sd = d[6] >> 63;
    let se = e[6] >> 63;

    // Start from the multiples of the modulus that bring negative inputs
    // back into range.
    let mut md = (u & sd).wrapping_add(v & se);
    let mut me = (q & sd).wrapping_add(r & se);

    let mut cd = wide(u, d[0]).wrapping_add(wide(v, e[0]));
    let mut ce = wide(q, d[0]).wrapping_add(wide(r, e[0]));

    // Adjust them so the low 62 bits of both sums cancel.
    md = md.wrapping_sub((info.inv62.wrapping_mul(cd as u64).wrapping_add(md as u64) & M62) as i64);
    me = me.wrapping_sub((info.inv62.wrapping_mul(ce as u64).wrapping_add(me as u64) & M62) as i64);

    cd = cd.wrapping_add(wide(info.modulus[0], md));
    ce = ce.wrapping_add(wide(info.modulus[0], me));
    cd >>= 62;
    ce >>= 62;

    for i in 1..7 {
        cd = cd
            .wrapping_add(wide(u, d[i]))
            .wrapping_add(wide(v, e[i]))
            .wrapping_add(wide(info.modulus[i], md));
        ce = ce
            .wrapping_add(wide(q, d[i]))
            .wrapping_add(wide(r, e[i]))
            .wrapping_add(wide(info.modulus[i], me));
        d[i - 1] = (cd as u64 & M62) as i64;
        e[i - 1] = (ce as u64 & M62) as i64;
        cd >>= 62;
        ce >>= 62;
    }
    d[6] = cd as i64;
    e[6] = ce as i64;
}

/// Applies the transition matrix to the low `n` limbs of `(f, g)`:
/// `(f, g) <- t*(f, g) / 2^62`, which is exact.
fn update_fg(n: usize, f: &mut Signed62, g: &mut Signed62, t: &Trans) {
    let (u, v, q, r) = (t.u, t.v, t.q, t.r);

    let mut cf = wide(u, f[0]).wrapping_add(wide(v, g[0]));
    let mut cg = wide(q, f[0]).wrapping_add(wide(r, g[0]));
    cf >>= 62;
    cg >>= 62;

    for i in 1..n {
        cf = cf.wrapping_add(wide(u, f[i])).wrapping_add(wide(v, g[i]));
        cg = cg.wrapping_add(wide(q, f[i])).wrapping_add(wide(r, g[i]));
        f[i - 1] = (cf as u64 & M62) as i64;
        g[i - 1] = (cg as u64 & M62) as i64;
        cf >>= 62;
        cg >>= 62;
    }
    f[n - 1] = cf as i64;
    g[n - 1] = cg as i64;
}

fn carry62(r: &mut Signed62) {
    for i in 0..6 {
        r[i + 1] = r[i + 1].wrapping_add(r[i] >> 62);
        r[i] &= M62 as i64;
    }
}

/// Brings `r` from `(-2m, m)` into `[0, m)`, negating it first when `sign` is
/// negative.
fn normalize62(r: &mut Signed62, sign: i64, info: &ModInfo) {
    let cond_add = r[6] >> 63;
    for i in 0..7 {
        r[i] = r[i].wrapping_add(info.modulus[i] & cond_add);
    }

    let cond_neg = sign >> 63;
    for x in r.iter_mut() {
        *x = (*x ^ cond_neg).wrapping_sub(cond_neg);
    }
    carry62(r);

    let cond_add = r[6] >> 63;
    for i in 0..7 {
        r[i] = r[i].wrapping_add(info.modulus[i] & cond_add);
    }
    carry62(r);
}

/// Returns `x^-1` modulo the modulus of `info`, with a sequence of operations
/// independent of `x`. `x` must be below the modulus. Zero maps to zero.
pub(crate) fn mod_inv(x: &[u64; 6], info: &ModInfo) -> [u64; 6] {
    let mut d: Signed62 = [0; 7];
    let mut e: Signed62 = [1, 0, 0, 0, 0, 0, 0];
    let mut f = info.modulus;
    let mut g = to_signed62(x);
    let mut eta = -1i64;

    for _ in 0..CT_BATCHES {
        let (ne, t) = divsteps62(eta, f[0] as u64, g[0] as u64);
        eta = ne;
        update_de(&mut d, &mut e, &t, info);
        update_fg(7, &mut f, &mut g, &t);
    }

    // g is zero and f is ±gcd = ±1 for nonzero x; d is the inverse up to
    // that sign.
    normalize62(&mut d, f[6], info);
    from_signed62(&d)
}

/// Returns `x^-1` modulo the modulus of `info` in variable time. `x` must be
/// below the modulus. Zero maps to zero.
pub(crate) fn mod_inv_vartime(x: &[u64; 6], info: &ModInfo) -> [u64; 6] {
    let mut d: Signed62 = [0; 7];
    let mut e: Signed62 = [1, 0, 0, 0, 0, 0, 0];
    let mut f = info.modulus;
    let mut g = to_signed62(x);
    let mut n = 7usize;
    let mut eta = -1i64;

    loop {
        let (ne, t) = divsteps62_vartime(eta, f[0] as u64, g[0] as u64);
        eta = ne;
        update_de(&mut d, &mut e, &t, info);
        update_fg(n, &mut f, &mut g, &t);

        if g[0] == 0 && g[1..n].iter().all(|&x| x == 0) {
            break;
        }

        // Drop the top limb once it is only sign extension in both f and g.
        let (fn_, gn) = (f[n - 1], g[n - 1]);
        let cond = ((n as i64 - 2) >> 63) | (fn_ ^ (fn_ >> 63)) | (gn ^ (gn >> 63));
        if cond == 0 {
            f[n - 2] |= ((fn_ as u64) << 62) as i64;
            g[n - 2] |= ((gn as u64) << 62) as i64;
            n -= 1;
        }
    }

    normalize62(&mut d, f[n - 1], info);
    from_signed62(&d)
}

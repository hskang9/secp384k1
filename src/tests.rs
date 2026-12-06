//! Internal tests: big-integer oracles for the arithmetic, cross-checks of
//! independent code paths, and the known-answer vectors from the Go code.

use num_bigint::BigUint;
use num_traits::{One, Zero};

use crate::ct::scalar_base_mult_ct;
use crate::ecmult::{
    double_scalar_mult_vartime, scalar_base_mult_vartime, scalar_mult_plain, scalar_mult_vartime,
    split_lambda, wnaf, BETA, LAMBDA, WNAF_LEN,
};
use crate::field::{FieldElement, FIELD_P};
use crate::group::{AffinePoint, JacobianPoint};
use crate::scalar::{Scalar, SCALAR_N};
use crate::schnorr::{SigningKey, VerifyingKey};

/// xorshift64*: deterministic test randomness without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn bytes48(&mut self) -> [u8; 48] {
        let mut b = [0u8; 48];
        for c in b.chunks_mut(8) {
            c.copy_from_slice(&self.next().to_le_bytes());
        }
        b
    }
    fn limbs(&mut self) -> [u64; 6] {
        core::array::from_fn(|_| self.next())
    }
}

fn big(limbs: &[u64]) -> BigUint {
    let mut b = BigUint::zero();
    for &l in limbs.iter().rev() {
        b = (b << 64u32) + BigUint::from(l);
    }
    b
}

fn p_big() -> BigUint {
    big(&FIELD_P)
}

fn n_big() -> BigUint {
    big(&SCALAR_N)
}

fn fe_big(f: &FieldElement) -> BigUint {
    BigUint::from_bytes_be(&f.to_bytes())
}

fn sc_big(s: &Scalar) -> BigUint {
    BigUint::from_bytes_be(&s.to_bytes())
}

fn to48(b: &BigUint) -> [u8; 48] {
    let v = b.to_bytes_be();
    let mut out = [0u8; 48];
    out[48 - v.len()..].copy_from_slice(&v);
    out
}

/// Interesting limb patterns, including weakly reduced values in [p, 2^384).
fn field_cases(rng: &mut Rng, n: usize) -> Vec<FieldElement> {
    let mut v = vec![
        FieldElement::ZERO,
        FieldElement::ONE,
        FieldElement(FIELD_P), // p itself (≡ 0)
        FieldElement([
            FIELD_P[0] - 1,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
        ]), // p - 1
        FieldElement([u64::MAX; 6]), // 2^384 - 1
    ];
    for _ in 0..n {
        v.push(FieldElement(rng.limbs()));
    }
    v
}

#[test]
fn constants() {
    let p = (BigUint::one() << 384u32) - BigUint::from(225_114_369u64);
    assert_eq!(p_big(), p);
    let n = BigUint::parse_bytes(
        b"fffffffffffffffffffffffffffffffffffffffffffffffe267ad6b9071c17330362ea374cbd1d5136432c91592e0c71",
        16,
    )
    .unwrap();
    assert_eq!(n_big(), n);

    // D = 2^384 - n and HALF_N = (n-1)/2, checked through their effects.
    let half = Scalar::from_bytes(&to48(&((&n - 1u32) >> 1u32))).unwrap();
    assert!(!half.is_high());
    assert!((half + Scalar::ONE).is_high());

    let g = AffinePoint::GENERATOR;
    assert!(g.is_on_curve());
    // y is the smaller root of 8.
    assert!(fe_big(&g.y) < &p - fe_big(&g.y));

    let one = FieldElement::ONE;
    assert!(BETA != one);
    assert!(BETA * BETA * BETA == one);
    assert!(LAMBDA != Scalar::ONE);
    assert_eq!(LAMBDA * LAMBDA * LAMBDA, Scalar::ONE);

    // λG = (βx, y).
    let lg = scalar_mult_vartime(&LAMBDA, &g).to_affine();
    assert_eq!(
        lg,
        AffinePoint {
            x: (g.x * BETA).normalize(),
            y: g.y,
            infinity: false
        }
    );

    // (n-1)G = -G, and adding G gives the identity: the order is n.
    let nm1 = -Scalar::ONE;
    let p1 = scalar_base_mult_vartime(&nm1);
    assert_eq!(p1.to_affine(), g.neg());
    assert!(p1.add_affine(&g).is_identity());
}

#[test]
fn field_arithmetic() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let p = p_big();
    let cases = field_cases(&mut rng, 200);
    for (i, a) in cases.iter().enumerate() {
        let b = &cases[(i * 7 + 3) % cases.len()];
        let (ab, bb) = (big(&a.0) % &p, big(&b.0) % &p);
        assert_eq!(fe_big(&(*a + *b)), (&ab + &bb) % &p);
        assert_eq!(fe_big(&(*a - *b)), (&ab + &p - &bb) % &p);
        assert_eq!(fe_big(&(*a * *b)), (&ab * &bb) % &p);
        assert_eq!(fe_big(&a.square()), (&ab * &ab) % &p);
        assert_eq!(fe_big(&-*a), (&p - &ab) % &p);
        assert_eq!(fe_big(&a.mul_int(21)), (&ab * 21u32) % &p);
        assert_eq!(
            fe_big(&a.mul_int((1 << 36) - 1)),
            (&ab * ((1u64 << 36) - 1)) % &p
        );
        assert_eq!(big(&a.normalize().0), ab);
    }
}

#[test]
fn field_inverse_and_sqrt() {
    let mut rng = Rng(77);
    let p = p_big();
    for a in field_cases(&mut rng, 100) {
        let inv = a.invert();
        assert_eq!(fe_big(&inv), fe_big(&a.invert_vartime()));
        assert_eq!(fe_big(&inv), fe_big(&a.invert_fermat()));
        if a.is_zero() {
            assert!(inv.is_zero());
        } else {
            assert!(inv * a == FieldElement::ONE);
        }

        let sq = a.square();
        let r = sq.sqrt().expect("a square has a root");
        assert!(r.square() == sq);

        // Euler's criterion decides whether a itself has a root.
        let ab = fe_big(&a);
        let is_qr = ab.is_zero() || ab.modpow(&((&p - 1u32) >> 1u32), &p).is_one();
        assert_eq!(a.sqrt().is_some(), is_qr);
    }
}

#[test]
fn field_encoding() {
    let p = p_big();
    assert!(FieldElement::from_bytes(&to48(&p)).is_none());
    assert!(FieldElement::from_bytes(&[0xff; 48]).is_none());
    let pm1 = FieldElement::from_bytes(&to48(&(&p - 1u32))).unwrap();
    assert_eq!(fe_big(&pm1), &p - 1u32);
    assert!((pm1 + FieldElement::ONE).is_zero());
}

#[test]
fn scalar_arithmetic() {
    let mut rng = Rng(99);
    let n = n_big();
    let mut cases = vec![Scalar::ZERO, Scalar::ONE, -Scalar::ONE];
    for _ in 0..200 {
        cases.push(Scalar::from_bytes_reduced(&rng.bytes48()));
    }
    for (i, a) in cases.iter().enumerate() {
        let b = &cases[(i * 5 + 1) % cases.len()];
        let (ab, bb) = (sc_big(a), sc_big(b));
        assert_eq!(sc_big(&(*a + *b)), (&ab + &bb) % &n);
        assert_eq!(sc_big(&(*a - *b)), (&ab + &n - &bb) % &n);
        assert_eq!(sc_big(&(*a * *b)), (&ab * &bb) % &n);
        assert_eq!(sc_big(&a.square()), (&ab * &ab) % &n);
        assert_eq!(sc_big(&-*a), (&n - &ab) % &n);
        assert_eq!(a.is_high(), ab > (&n - 1u32) >> 1u32);

        let inv = a.invert();
        assert_eq!(inv, a.invert_vartime());
        assert_eq!(inv, a.invert_fermat());
        if !a.is_zero() {
            assert_eq!(inv * *a, Scalar::ONE);
        }
    }

    // Wide reduction on arbitrary 768-bit products, including the maximum.
    for _ in 0..200 {
        let (x, y) = (rng.limbs(), rng.limbs());
        let got = Scalar(x) * Scalar(y);
        assert_eq!(sc_big(&got), (big(&x) * big(&y)) % &n);
    }
    let m = Scalar([u64::MAX; 6]);
    assert_eq!(sc_big(&(m * m)), (big(&m.0) * big(&m.0)) % &n);

    // Encoding range checks.
    assert!(Scalar::from_bytes(&to48(&n)).is_none());
    assert!(Scalar::from_bytes(&to48(&(&n - 1u32))).is_some());
    assert_eq!(
        sc_big(&Scalar::from_bytes_reduced(&[0xff; 48])),
        ((BigUint::one() << 384u32) - 1u32) % &n
    );
}

#[test]
fn split_and_wnaf() {
    let mut rng = Rng(5);
    let bound = BigUint::one() << 192u32;
    let mut cases = vec![Scalar::ZERO, Scalar::ONE, -Scalar::ONE, LAMBDA, -LAMBDA];
    for _ in 0..500 {
        cases.push(Scalar::from_bytes_reduced(&rng.bytes48()));
    }
    for k in cases {
        let (k1, k2, n1, n2) = split_lambda(&k);
        assert!(sc_big(&k1) < bound && sc_big(&k2) < bound);
        let s1 = if n1 { -k1 } else { k1 };
        let s2 = if n2 { -k2 } else { k2 };
        assert_eq!(s1 + s2 * LAMBDA, k);

        for (w, s) in [(5usize, &k), (13, &k1)] {
            let mut naf = [0i16; WNAF_LEN];
            let len = wnaf(&mut naf, s, w);
            let mut acc = num_bigint::BigInt::from(0);
            for i in (0..len).rev() {
                acc = acc * 2 + naf[i];
                if naf[i] != 0 {
                    assert!(naf[i] % 2 != 0 && (naf[i].unsigned_abs() as u32) < (1 << (w - 1)));
                }
            }
            assert_eq!(acc, num_bigint::BigInt::from(sc_big(s)));
        }
    }
}

/// Simple double-and-add reference using only the generic group law.
fn naive_mult(k: &Scalar, p: &AffinePoint) -> AffinePoint {
    let mut acc = JacobianPoint::IDENTITY;
    for i in (0..384).rev() {
        acc = acc.double();
        if (k.0[i / 64] >> (i % 64)) & 1 == 1 {
            acc = acc.add_affine(p);
        }
    }
    acc.to_affine()
}

#[test]
fn point_multiplication() {
    let mut rng = Rng(11);
    let g = AffinePoint::GENERATOR;
    for i in 0..40 {
        let k = Scalar::from_bytes_reduced(&rng.bytes48());
        let m = Scalar::from_bytes_reduced(&rng.bytes48());
        let p = scalar_base_mult_vartime(&m).to_affine();
        assert!(p.is_on_curve());

        let want = naive_mult(&k, &p);
        assert_eq!(scalar_mult_vartime(&k, &p).to_affine(), want);
        assert_eq!(scalar_mult_plain(&k, &p).to_affine(), want);

        let kg = naive_mult(&k, &g);
        assert_eq!(scalar_base_mult_vartime(&k).to_affine(), kg);
        assert_eq!(crate::scalar_base_mult(&k), kg);

        // a*P + b*G against the sum of the parts; also cancellation.
        let b = if i % 5 == 0 {
            Scalar::ZERO
        } else {
            Scalar::from_bytes_reduced(&rng.bytes48())
        };
        let sum = JacobianPoint::from(&want).add(&scalar_base_mult_vartime(&b));
        assert_eq!(
            double_scalar_mult_vartime(Some(&k), &p, Some(&b)).to_affine(),
            sum.to_affine()
        );
        let mk = -(k * m);
        assert!(double_scalar_mult_vartime(Some(&k), &p, Some(&mk))
            .to_affine()
            .is_identity());
    }
    assert!(scalar_mult_vartime(&Scalar::ZERO, &g).is_identity());
    assert!(double_scalar_mult_vartime(None, &g, None).is_identity());
    assert!(crate::scalar_base_mult(&Scalar::ZERO).is_identity());
}

#[test]
fn constant_time_base_mult_edge_digits() {
    // Single nonzero digits, so the accumulator meets table entries from
    // the identity, and runs of equal digits.
    for i in 0..96 {
        for d in [1u64, 15] {
            let mut k = Scalar::ZERO;
            k.0[i / 16] = d << ((i % 16) * 4);
            let k = Scalar::from_bytes_reduced(&k.to_bytes());
            let (got, ok) = scalar_base_mult_ct(&k);
            let want = scalar_base_mult_vartime(&k);
            assert_eq!(ok, !want.is_identity());
            if ok {
                assert_eq!(got, want.to_affine());
                assert!(got.is_on_curve());
            }
        }
    }
    let k = Scalar::from_hex("111111111111111111111111");
    assert_eq!(
        scalar_base_mult_ct(&k).0,
        scalar_base_mult_vartime(&k).to_affine()
    );
}

fn signing_key(rng: &mut Rng) -> SigningKey {
    loop {
        if let Ok(k) = SigningKey::from_bytes(&rng.bytes48()) {
            return k;
        }
    }
}

#[test]
fn schnorr_roundtrip_and_rejections() {
    let mut rng = Rng(31);
    for i in 0..60 {
        let key = signing_key(&mut rng);
        let pk = key.verifying_key();
        assert!(!pk.as_affine().y.is_odd() && pk.as_affine().is_on_curve());
        let parsed = VerifyingKey::from_bytes(&pk.to_bytes()).unwrap();
        assert_eq!(parsed.as_affine(), pk.as_affine());

        let msg: Vec<u8> = (0..(rng.next() % 100)).map(|_| rng.next() as u8).collect();
        let aux = rng.bytes48();
        let sig = key.sign(&msg, if i % 2 == 0 { None } else { Some(&aux) });
        assert!(parsed.verify(&msg, &sig));
        if i % 2 == 0 {
            assert_eq!(sig, key.sign(&msg, None));
        }

        let mut bad = sig;
        bad[(rng.next() % 96) as usize] ^= 1 << (rng.next() % 8);
        assert!(!parsed.verify(&msg, &bad));
        let mut longer = msg.clone();
        longer.push(0);
        assert!(!parsed.verify(&longer, &sig));
        assert!(!signing_key(&mut rng).verifying_key().verify(&msg, &sig));

        // Negating the nonce point keeps x but makes y odd: s' = 2ed - s.
        let mut rx = [0u8; 48];
        rx.copy_from_slice(&sig[..48]);
        let e = Scalar::from_bytes_reduced(&challenge_hash(&rx, &pk.to_bytes(), &msg));
        let mut sb = [0u8; 48];
        sb.copy_from_slice(&sig[48..]);
        let s = Scalar::from_bytes(&sb).unwrap();
        let s2 = e * key_scalar(&key) + e * key_scalar(&key) - s;
        let mut neg = sig;
        neg[48..].copy_from_slice(&s2.to_bytes());
        assert!(!parsed.verify(&msg, &neg));
    }
}

fn challenge_hash(rx: &[u8; 48], px: &[u8; 48], msg: &[u8]) -> [u8; 48] {
    use sha2::{Digest, Sha384};
    let t = Sha384::digest(b"secp384k1/challenge");
    let mut h = Sha384::new();
    h.update(t);
    h.update(t);
    h.update(rx);
    h.update(px);
    h.update(msg);
    h.finalize().into()
}

fn key_scalar(key: &SigningKey) -> Scalar {
    crate::schnorr::secret_scalar(key)
}

#[test]
fn schnorr_encoding() {
    let p = p_big();
    let n = n_big();
    assert!(SigningKey::from_bytes(&[0; 48]).is_err());
    assert!(SigningKey::from_bytes(&to48(&n)).is_err());
    assert!(SigningKey::from_bytes(&to48(&(&n - 1u32))).is_ok());
    assert!(VerifyingKey::from_bytes(&to48(&p)).is_err());

    // Find an x with x^3 + 7 a non-residue and check it is rejected.
    let mut x = 0u64;
    loop {
        let rhs = (BigUint::from(x).pow(3) + 7u32) % &p;
        if !rhs.modpow(&((&p - 1u32) >> 1u32), &p).is_one() {
            assert!(VerifyingKey::from_bytes(&to48(&BigUint::from(x))).is_err());
            break;
        }
        x += 1;
    }

    let key = SigningKey::from_bytes(&to48(&BigUint::from(12345u32))).unwrap();
    let msg = b"range checks";
    let sig = key.sign(msg, None);
    let mut high = sig;
    high[..48].copy_from_slice(&to48(&p));
    assert!(!key.verifying_key().verify(msg, &high));
    let mut high = sig;
    high[48..].copy_from_slice(&to48(&n));
    assert!(!key.verifying_key().verify(msg, &high));
}

// ---------------------------------------------------------------------------
// Known-answer vectors produced by the Go reference implementation.

fn hex48(s: &str) -> [u8; 48] {
    let v: Vec<u8> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect();
    v.try_into().unwrap()
}

fn hexv(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

const VECTORS: &str = include_str!("../tests/data/vectors.txt");

#[test]
fn go_vectors() {
    let mut counts = [0usize; 6];
    for line in VECTORS.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        match f[0] {
            "MUL" => {
                let k = Scalar::from_bytes(&hex48(f[1])).unwrap();
                let want = AffinePoint::new(
                    FieldElement::from_bytes(&hex48(f[2])).unwrap(),
                    FieldElement::from_bytes(&hex48(f[3])).unwrap(),
                )
                .unwrap();
                assert_eq!(scalar_base_mult_vartime(&k).to_affine(), want);
                assert_eq!(crate::scalar_base_mult(&k), want);
                counts[0] += 1;
            }
            "SIG" => {
                let key = SigningKey::from_bytes(&hex48(f[1])).unwrap();
                assert_eq!(key.verifying_key().to_bytes(), hex48(f[2]));
                let msg = hexv(f[3]);
                let aux = (f[4] != "-").then(|| hex48(f[4]));
                let sig = key.sign(&msg, aux.as_ref());
                assert_eq!(sig.to_vec(), hexv(f[5]), "signature mismatch");
                let pk = VerifyingKey::from_bytes(&hex48(f[2])).unwrap();
                assert!(pk.verify(&msg, &sig));
                counts[1] += 1;
            }
            "SMUL" | "DMUL" => {
                let m = Scalar::from_bytes(&hex48(f[1])).unwrap();
                let p = scalar_base_mult_vartime(&m).to_affine();
                let (got, xs, ys) = if f[0] == "SMUL" {
                    let k = Scalar::from_bytes(&hex48(f[2])).unwrap();
                    counts[2] += 1;
                    (scalar_mult_vartime(&k, &p), f[3], f[4])
                } else {
                    let a = Scalar::from_bytes(&hex48(f[2])).unwrap();
                    let b = Scalar::from_bytes(&hex48(f[3])).unwrap();
                    counts[3] += 1;
                    (
                        double_scalar_mult_vartime(Some(&a), &p, Some(&b)),
                        f[4],
                        f[5],
                    )
                };
                let got = got.to_affine();
                assert_eq!(got.x().to_bytes(), hex48(xs));
                assert_eq!(got.y().to_bytes(), hex48(ys));
            }
            "SPLIT" => {
                let k = Scalar::from_bytes(&hex48(f[1])).unwrap();
                let (k1, k2, n1, n2) = split_lambda(&k);
                assert_eq!(k1.to_bytes(), hex48(f[2]));
                assert_eq!(n1, f[3] == "true");
                assert_eq!(k2.to_bytes(), hex48(f[4]));
                assert_eq!(n2, f[5] == "true");
                counts[4] += 1;
            }
            "INV" => {
                let a = FieldElement::from_bytes(&hex48(f[1])).unwrap();
                assert_eq!(a.invert().to_bytes(), hex48(f[2]));
                assert_eq!(a.invert_vartime().to_bytes(), hex48(f[2]));
                match f[3] {
                    "-" => assert!(a.sqrt().is_none()),
                    r => assert_eq!(a.sqrt().unwrap().to_bytes(), hex48(r)),
                }
                let k = Scalar::from_bytes(&hex48(f[4])).unwrap();
                assert_eq!(k.invert().to_bytes(), hex48(f[5]));
                counts[5] += 1;
            }
            other => panic!("unknown vector kind {other}"),
        }
    }
    assert_eq!(counts, [6, 6, 4, 4, 4, 4]);
}

#[test]
fn small_inverses() {
    // Small values and their negations end divstep batches early or run them
    // long, and exercise the limb-dropping path of the vartime driver.
    for i in 0..2000u64 {
        for f in [FieldElement::from_u64(i), -FieldElement::from_u64(i)] {
            let inv = f.invert();
            assert!(inv == f.invert_vartime());
            assert!(
                inv * f
                    == if f.is_zero() {
                        FieldElement::ZERO
                    } else {
                        FieldElement::ONE
                    }
            );
        }
        for s in [Scalar::from_u64(i), -Scalar::from_u64(i)] {
            let inv = s.invert();
            assert_eq!(inv, s.invert_vartime());
            assert_eq!(
                inv * s,
                if s.is_zero() {
                    Scalar::ZERO
                } else {
                    Scalar::ONE
                }
            );
        }
    }
}

#[test]
fn reduce_wide_limb_patterns() {
    // Every pattern of all-zero / all-one limbs hits the largest carries each
    // fold round can produce.
    let n = n_big();
    for mask in 0u32..4096 {
        let t: [u64; 12] = core::array::from_fn(|i| if mask >> i & 1 == 1 { u64::MAX } else { 0 });
        let got = crate::scalar::reduce_wide_for_test(&t);
        assert_eq!(sc_big(&got), big(&t) % &n, "pattern {mask:#x}");
    }
}

#[test]
fn group_law_special_cases() {
    let g = AffinePoint::GENERATOR;
    let gj = JacobianPoint::from(&g);
    let two = scalar_base_mult_vartime(&Scalar::from_u64(2)).to_affine();
    // Scale a Jacobian point to a non-trivial z to exercise the full formulas.
    let z = FieldElement::from_u64(12345);
    let scale = |p: &JacobianPoint| JacobianPoint {
        x: p.x * z.square(),
        y: p.y * z.square() * z,
        z: p.z * z,
        infinity: p.infinity,
    };
    let g3 = scale(&gj);

    assert_eq!(g3.add(&g3).to_affine(), two); // doubling branch
    assert!(g3.add(&scale(&JacobianPoint::from(&g.neg()))).is_identity());
    assert_eq!(JacobianPoint::IDENTITY.add(&g3).to_affine(), g);
    assert_eq!(g3.add(&JacobianPoint::IDENTITY).to_affine(), g);
    assert_eq!(g3.add_affine(&g).to_affine(), two);
    assert!(g3.add_affine(&g.neg()).is_identity());
    assert_eq!(g3.add_affine(&AffinePoint::IDENTITY).to_affine(), g);
    assert!(JacobianPoint::IDENTITY.double().is_identity());

    // add_affine_scaled with zscale = 1 behaves like add_affine, including
    // its special cases.
    let one = FieldElement::ONE;
    assert_eq!(gj.add_affine_scaled(&g, &one).to_affine(), two);
    assert!(gj.add_affine_scaled(&g.neg(), &one).is_identity());
    assert_eq!(
        JacobianPoint::IDENTITY
            .add_affine_scaled(&g, &one)
            .to_affine(),
        g
    );
    // With zscale = s, a stored point (X, Y, Z) stands for (X, Y, Z*s).
    let s = FieldElement::from_u64(777);
    let stored = JacobianPoint {
        x: gj.x * s.square(),
        y: gj.y * s.square() * s,
        z: FieldElement::ONE,
        infinity: false,
    };
    let mut sum = stored.add_affine_scaled(&two, &s);
    sum.z = sum.z * s;
    let three = scalar_base_mult_vartime(&Scalar::from_u64(3)).to_affine();
    assert_eq!(sum.to_affine(), three);
}

#[test]
fn complete_addition_special_cases() {
    let sum0 = crate::ct::complete_add_for_test(&[AffinePoint::GENERATOR]);
    assert_eq!(sum0, Some(AffinePoint::GENERATOR)); // 0 + G
    let g = AffinePoint::GENERATOR;
    let two = scalar_base_mult_vartime(&Scalar::from_u64(2)).to_affine();
    assert_eq!(crate::ct::complete_add_for_test(&[g, g]), Some(two)); // G + G
    assert_eq!(crate::ct::complete_add_for_test(&[g, g, g.neg()]), Some(g)); // 2G - G
    assert_eq!(
        crate::ct::complete_add_for_test(&[g, g, g.neg(), g.neg()]),
        None
    ); // identity
}

/// Replays the cases written by `tests/differential/diffgen_test.go` (run
/// through `scripts/differential.sh`) and requires byte-identical results
/// to the Go implementation. Ignored by default because it needs the file
/// named by `SECP384K1_DIFF_VECTORS`.
#[test]
#[ignore]
fn differential_vs_go() {
    let path = std::env::var("SECP384K1_DIFF_VECTORS")
        .expect("set SECP384K1_DIFF_VECTORS to the generator's output");
    let data = std::fs::read_to_string(&path).unwrap();

    fn fe(f: &FieldElement) -> String {
        hex(&f.to_bytes())
    }
    fn sc(s: &Scalar) -> String {
        hex(&s.to_bytes())
    }
    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }
    fn pt(p: &AffinePoint) -> String {
        if p.is_identity() {
            "INF INF".into()
        } else {
            format!("{} {}", fe(&p.x()), fe(&p.y()))
        }
    }
    fn jpt(p: &JacobianPoint) -> String {
        pt(&p.to_affine())
    }

    let mut cases = std::collections::BTreeMap::<&str, usize>::new();
    let mut failures = Vec::new();
    for (lineno, line) in data.lines().enumerate() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let got: String = match f[0] {
            "FIELD" => {
                let (a, oka) = FieldElement::from_bytes_checked(&hex48(f[1]));
                let (b, okb) = FieldElement::from_bytes_checked(&hex48(f[2]));
                let inv = a.invert();
                assert_eq!(inv, a.invert_vartime(), "line {}", lineno + 1);
                let rt = a.sqrt().map_or("-".into(), |r| fe(&r));
                format!(
                    "{oka} {okb} {} {} {} {} {} {} {rt}",
                    fe(&(a + b)),
                    fe(&(a - b)),
                    fe(&(a * b)),
                    fe(&a.square()),
                    fe(&-a),
                    fe(&inv)
                )
            }
            "SCALAR" => {
                let (a, oka) = Scalar::from_bytes_checked(&hex48(f[1]));
                let (b, okb) = Scalar::from_bytes_checked(&hex48(f[2]));
                let inv = a.invert();
                assert_eq!(inv, a.invert_vartime(), "line {}", lineno + 1);
                format!(
                    "{oka} {okb} {} {} {} {} {} {} {}",
                    sc(&(a + b)),
                    sc(&(a - b)),
                    sc(&(a * b)),
                    sc(&a.square()),
                    sc(&-a),
                    sc(&inv),
                    a.is_high()
                )
            }
            "BASE" => {
                let k = Scalar::from_bytes_reduced(&hex48(f[1]));
                let (p, nonzero) = scalar_base_mult_ct(&k);
                let ct = if nonzero { pt(&p) } else { "INF INF".into() };
                assert_eq!(pt(&crate::scalar_base_mult(&k)), ct);
                format!("{} {ct}", jpt(&scalar_base_mult_vartime(&k)))
            }
            "MULTS" => {
                let [m, k, a, b] = [1, 2, 3, 4].map(|i| Scalar::from_bytes_reduced(&hex48(f[i])));
                let p = scalar_base_mult_vartime(&m).to_affine();
                let (k1, k2, n1, n2) = split_lambda(&k);
                format!(
                    "{} {} {} {} {} {n1} {} {n2}",
                    jpt(&scalar_mult_vartime(&k, &p)),
                    jpt(&double_scalar_mult_vartime(Some(&a), &p, Some(&b))),
                    jpt(&double_scalar_mult_vartime(Some(&a), &p, None)),
                    jpt(&double_scalar_mult_vartime(None, &p, Some(&b))),
                    sc(&k1),
                    sc(&k2)
                )
            }
            "LIFT" => {
                let (x, _) = FieldElement::from_bytes_checked(&hex48(f[1]));
                let odd = f[2] == "true";
                let y = AffinePoint::lift_x(&x, odd).map_or("-".into(), |p| fe(&p.y()));
                format!("{} {y}", f[2])
            }
            "KEY" => SigningKey::from_bytes(&hex48(f[1]))
                .map_or("-".into(), |k| hex(&k.verifying_key().to_bytes())),
            "PARSE" => VerifyingKey::from_bytes(&hex48(f[1])).is_ok().to_string(),
            "SIG" => {
                let key = SigningKey::from_bytes(&hex48(f[1])).unwrap();
                let msg = hexv(&f[2][1..]);
                let aux = (f[3] != "-").then(|| hex48(f[3]));
                format!(
                    "{} {} {}",
                    f[3],
                    hex(&key.verifying_key().to_bytes()),
                    hex(&key.sign(&msg, aux.as_ref()))
                )
            }
            "VERIFY" => {
                let msg = hexv(&f[2][1..]);
                let sig: [u8; 96] = hexv(f[3]).try_into().unwrap();
                VerifyingKey::from_bytes(&hex48(f[1]))
                    .is_ok_and(|pk| pk.verify(&msg, &sig))
                    .to_string()
            }
            other => panic!("unknown case kind {other}"),
        };

        // Each kind's expected outputs follow a fixed number of input fields.
        let inputs = match f[0] {
            "FIELD" | "SCALAR" => 3,
            "MULTS" => 5,
            "SIG" => 3,
            "LIFT" => 2,
            "VERIFY" => 4,
            _ => 2,
        };
        let want = f[inputs..].join(" ");
        *cases.entry(f[0]).or_default() += 1;
        if got != want {
            failures.push(format!("line {}: {line}\n  rust: {got}", lineno + 1));
        }
    }

    eprintln!("differential cases: {cases:?}");
    for msg in failures.iter().take(10) {
        eprintln!("{msg}");
    }
    assert!(failures.is_empty(), "{} mismatches with Go", failures.len());
    assert!(cases.values().sum::<usize>() > 0, "no cases in {path}");
}

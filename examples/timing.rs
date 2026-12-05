//! Rough timings: `cargo run --release --example timing`.

use std::hint::black_box;
use std::time::Instant;

use secp384k1::schnorr::SigningKey;
use secp384k1::{scalar_base_mult, scalar_mult_vartime, AffinePoint, Scalar};

fn time(name: &str, iters: u32, mut f: impl FnMut()) {
    f();
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    println!(
        "{name:<28} {:>9.1} µs",
        start.elapsed().as_secs_f64() * 1e6 / iters as f64
    );
}

fn main() {
    let k = Scalar::from_bytes_reduced(&[0x5a; 48]);
    let g = AffinePoint::GENERATOR;
    let key = SigningKey::from_bytes(&[0x11; 48]).unwrap();
    let msg = [0u8; 32];
    let sig = key.sign(&msg, None);

    time("scalar_mult_vartime (GLV)", 2000, || {
        black_box(scalar_mult_vartime(black_box(&k), &g));
    });
    time("scalar_base_mult (CT)", 2000, || {
        black_box(scalar_base_mult(black_box(&k)));
    });
    time("schnorr sign", 2000, || {
        black_box(key.sign(black_box(&msg), None));
    });
    time("schnorr verify", 2000, || {
        assert!(key.verifying_key().verify(black_box(&msg), &sig));
    });
}

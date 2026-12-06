//! Curve points and the variable-time group law for `y^2 = x^3 + 7`.

use crate::field::FieldElement;

/// The constant `b` in `y^2 = x^3 + b`.
pub(crate) const CURVE_B: u64 = 7;

pub(crate) const GENERATOR_X: FieldElement = FieldElement::from_u64(1);
pub(crate) const GENERATOR_Y: FieldElement = FieldElement::from_hex(
    "74ca6fba6612e219b7e2e1100ca93b9ca808c90a692df81d671c842fceeaed94\
     22614bee9aece32569bd9f8e6eef0065",
);

/// A point in affine coordinates, or the point at infinity.
#[derive(Clone, Copy, Debug)]
pub struct AffinePoint {
    pub(crate) x: FieldElement,
    pub(crate) y: FieldElement,
    pub(crate) infinity: bool,
}

/// A point `(X/Z^2, Y/Z^3)` in Jacobian coordinates, or the point at
/// infinity.
#[derive(Clone, Copy, Debug)]
pub struct JacobianPoint {
    pub(crate) x: FieldElement,
    pub(crate) y: FieldElement,
    pub(crate) z: FieldElement,
    pub(crate) infinity: bool,
}

impl AffinePoint {
    /// The point at infinity.
    pub const IDENTITY: Self = Self {
        x: FieldElement::ZERO,
        y: FieldElement::ZERO,
        infinity: true,
    };

    /// The generator `G = (1, y)`, where `y` is the smaller square root of 8.
    pub const GENERATOR: Self = Self {
        x: GENERATOR_X,
        y: GENERATOR_Y,
        infinity: false,
    };

    /// Builds a finite point from coordinates, returning `None` when it is
    /// not on the curve.
    pub fn new(x: FieldElement, y: FieldElement) -> Option<Self> {
        let p = Self {
            x: x.normalize(),
            y: y.normalize(),
            infinity: false,
        };
        p.is_on_curve().then_some(p)
    }

    /// The x-coordinate (zero for the point at infinity).
    pub fn x(&self) -> FieldElement {
        self.x.normalize()
    }

    /// The y-coordinate (zero for the point at infinity).
    pub fn y(&self) -> FieldElement {
        self.y.normalize()
    }

    /// Reports whether this is the point at infinity.
    pub fn is_identity(&self) -> bool {
        self.infinity
    }

    /// Reports whether the point satisfies `y^2 = x^3 + 7`.
    pub fn is_on_curve(&self) -> bool {
        if self.infinity {
            return true;
        }
        let lhs = self.y.square();
        let rhs = self.x.square() * self.x + FieldElement::from_u64(CURVE_B);
        lhs == rhs
    }

    /// Returns `-self`.
    pub fn neg(&self) -> Self {
        Self {
            x: self.x,
            y: -self.y,
            infinity: self.infinity,
        }
    }

    /// Returns the point with x-coordinate `x` whose y-coordinate has the
    /// requested parity, or `None` if `x` is not on the curve.
    pub fn lift_x(x: &FieldElement, odd: bool) -> Option<Self> {
        let rhs = x.square() * *x + FieldElement::from_u64(CURVE_B);
        let mut y = rhs.sqrt()?;
        if y.is_odd() != odd {
            y = -y;
        }
        Some(Self {
            x: x.normalize(),
            y: y.normalize(),
            infinity: false,
        })
    }
}

impl PartialEq for AffinePoint {
    fn eq(&self, other: &Self) -> bool {
        if self.infinity || other.infinity {
            return self.infinity == other.infinity;
        }
        self.x == other.x && self.y == other.y
    }
}

impl Eq for AffinePoint {}

impl From<&AffinePoint> for JacobianPoint {
    fn from(a: &AffinePoint) -> Self {
        Self {
            x: a.x,
            y: a.y,
            z: FieldElement::ONE,
            infinity: a.infinity,
        }
    }
}

impl JacobianPoint {
    /// The point at infinity.
    pub const IDENTITY: Self = Self {
        x: FieldElement::ZERO,
        y: FieldElement::ZERO,
        z: FieldElement::ZERO,
        infinity: true,
    };

    /// Reports whether this is the point at infinity.
    pub fn is_identity(&self) -> bool {
        self.infinity
    }

    /// Converts to affine coordinates.
    ///
    /// # Security
    ///
    /// Uses a variable-time inversion and branches on the identity, so the
    /// point must not depend on a secret.
    pub fn to_affine(&self) -> AffinePoint {
        if self.infinity {
            return AffinePoint::IDENTITY;
        }
        let zi = self.z.invert_vartime();
        let zi2 = zi.square();
        let zi3 = zi2 * zi;
        AffinePoint {
            x: (self.x * zi2).normalize(),
            y: (self.y * zi3).normalize(),
            infinity: false,
        }
    }

    /// Returns `2 * self`. With `a = 0` this costs 3M + 4S.
    pub(crate) fn double(&self) -> Self {
        // A point with y = 0 would have order two; the group order is an odd
        // prime, so only infinity needs a check.
        if self.infinity {
            return Self::IDENTITY;
        }
        let a = self.x.square();
        let b = self.y.square();
        let c = b.square();

        // D = 4*X*Y^2. Trading this multiplication for a squaring costs
        // three extra additions, which is not a win with saturated limbs.
        let d = (self.x * b).mul_int(4);
        let e = a.mul_int(3);
        let f = e.square();

        let z3 = (self.y * self.z).double();
        let x3 = f - d.double();
        let y3 = (d - x3) * e - c.mul_int(8);
        Self {
            x: x3,
            y: y3,
            z: z3,
            infinity: false,
        }
    }

    /// Returns `self + b` for an affine `b`, in variable time (8M + 3S).
    pub(crate) fn add_affine(&self, b: &AffinePoint) -> Self {
        self.add_affine_zr(b, None)
    }

    /// [`Self::add_affine`] that also reports `Z3/Z1` through `zr`. The ratio
    /// is only written on the generic path (neither input infinite, points
    /// distinct).
    pub(crate) fn add_affine_zr(&self, b: &AffinePoint, zr: Option<&mut FieldElement>) -> Self {
        if b.infinity {
            return *self;
        }
        if self.infinity {
            return b.into();
        }

        let z1z1 = self.z.square();
        let u2 = b.x * z1z1;
        let s2 = b.y * self.z * z1z1;
        let h = u2 - self.x;
        let r = s2 - self.y;

        if h.is_zero() {
            if r.is_zero() {
                return self.double();
            }
            return Self::IDENTITY;
        }

        let hh = h.square();
        let i = hh.mul_int(4);
        let j = h * i;
        let r = r.double();
        let v = self.x * i;
        if let Some(zr) = zr {
            *zr = h.double();
        }

        let z3 = (self.z * h).double();
        let x3 = r.square() - j - v.double();
        let y3 = (v - x3) * r - (self.y * j).double();
        Self {
            x: x3,
            y: y3,
            z: z3,
            infinity: false,
        }
    }

    /// Returns `self + b` in variable time.
    pub(crate) fn add(&self, b: &Self) -> Self {
        if self.infinity {
            return *b;
        }
        if b.infinity {
            return *self;
        }

        let z1z1 = self.z.square();
        let z2z2 = b.z.square();
        let u1 = self.x * z2z2;
        let u2 = b.x * z1z1;
        let s1 = self.y * b.z * z2z2;
        let s2 = b.y * self.z * z1z1;
        let h = u2 - u1;
        let r = s2 - s1;

        if h.is_zero() {
            if r.is_zero() {
                return self.double();
            }
            return Self::IDENTITY;
        }

        let i = h.double().square();
        let j = h * i;
        let r = r.double();
        let v = u1 * i;

        // Z3 = ((Z1 + Z2)^2 - Z1Z1 - Z2Z2) * H = 2*Z1*Z2*H.
        let z3 = ((self.z + b.z).square() - z1z1 - z2z2) * h;
        let x3 = r.square() - j - v.double();
        let y3 = (v - x3) * r - (s1 * j).double();
        Self {
            x: x3,
            y: y3,
            z: z3,
            infinity: false,
        }
    }

    /// Returns `self + b` for an affine `b`, where `self` and the result are
    /// stored with their z-coordinate divided by `zscale` (they stand for
    /// `(X, Y, Z*zscale)`). This is libsecp256k1's `gej_add_zinv_var`: it lets
    /// true affine points join an accumulation that runs on the isomorphic
    /// curve of a table with a shared z.
    pub(crate) fn add_affine_scaled(&self, b: &AffinePoint, zscale: &FieldElement) -> Self {
        if b.infinity {
            return *self;
        }
        if self.infinity {
            // Store b as (x*s^2, y*s^3, 1), which stands for (x, y) once the
            // z-coordinate is scaled back by s.
            let s2 = zscale.square();
            return Self {
                x: b.x * s2,
                y: b.y * s2 * *zscale,
                z: FieldElement::ONE,
                infinity: false,
            };
        }

        let az = self.z * *zscale;
        let z1z1 = az.square();
        let u2 = b.x * z1z1;
        let s2 = b.y * az * z1z1;
        let h = u2 - self.x;
        let r = s2 - self.y;

        if h.is_zero() {
            if r.is_zero() {
                return self.double();
            }
            return Self::IDENTITY;
        }

        let hh = h.square();
        let i = hh.mul_int(4);
        let j = h * i;
        let r = r.double();
        let v = self.x * i;

        // The stored Z3 uses the stored Z1, not the scaled one.
        let z3 = (self.z * h).double();
        let x3 = r.square() - j - v.double();
        let y3 = (v - x3) * r - (self.y * j).double();
        Self {
            x: x3,
            y: y3,
            z: z3,
            infinity: false,
        }
    }
}

/// Converts finite Jacobian points to affine with a single inversion
/// (Montgomery's trick).
pub(crate) fn batch_affine(input: &[JacobianPoint]) -> Vec<AffinePoint> {
    let mut out = vec![AffinePoint::IDENTITY; input.len()];
    if input.is_empty() {
        return out;
    }

    // prefix[i] = Z_0 * ... * Z_i.
    let mut prefix = Vec::with_capacity(input.len());
    prefix.push(input[0].z);
    for i in 1..input.len() {
        let p = prefix[i - 1] * input[i].z;
        prefix.push(p);
    }

    let mut inv = prefix[input.len() - 1].invert_vartime();
    for i in (0..input.len()).rev() {
        // zi = 1/Z_i, and inv becomes the inverse of the shorter prefix.
        let zi = if i == 0 {
            inv
        } else {
            let zi = inv * prefix[i - 1];
            inv = inv * input[i].z;
            zi
        };
        let zi2 = zi.square();
        out[i].x = (input[i].x * zi2).normalize();
        out[i].y = (input[i].y * zi2 * zi).normalize();
        out[i].infinity = false;
    }
    out
}

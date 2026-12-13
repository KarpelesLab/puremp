//! Hand-written `serde` support (the `serde` feature).
//!
//! Exact strings for scalars and tuples or sequences for structured values.
//! No `serde_derive` dependency.

mod extended;

use alloc::string::String;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::int::Int;
use crate::nat::Nat;

macro_rules! serde_via_string {
    ($ty:ty) => {
        impl Serialize for $ty {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.collect_str(self)
            }
        }
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = String::deserialize(d)?;
                s.parse().map_err(D::Error::custom)
            }
        }
    };
}

serde_via_string!(Nat);
serde_via_string!(Int);

#[cfg(feature = "rational")]
serde_via_string!(crate::rational::Rational);

// Float uses its exact (lossless) string encoding rather than `Display`.
#[cfg(feature = "float")]
impl Serialize for crate::float::Float {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_exact_string())
    }
}

#[cfg(feature = "float")]
impl<'de> Deserialize<'de> for crate::float::Float {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        // An exact finite significand uses at most four bits per decimal
        // digit. Allow compact spellings at ordinary precision, but prevent
        // a short string from requesting an arbitrary amount of padding.
        let (body, precision) = s
            .rsplit_once('@')
            .ok_or_else(|| D::Error::custom("missing precision"))?;
        let p = precision.parse::<u64>().map_err(D::Error::custom)?;
        if p == 0 || (body.contains('p') && p > (body.len() as u64).saturating_mul(4).max(65536)) {
            return Err(D::Error::custom("invalid binary precision"));
        }
        crate::float::Float::from_exact_string(&s).map_err(D::Error::custom)
    }
}

// ===========================================================================
// Extended numeric types.
// ===========================================================================

// --- string round-trip types (Display + FromStr) ---

#[cfg(feature = "dyadic")]
serde_via_string!(crate::dyadic::Dyadic);

#[cfg(feature = "decimal")]
impl Serialize for crate::decimal::Decimal {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        // Keep ordinary fixed-point strings readable. Plain notation loses
        // positive exponents and can require unbounded padding for tiny values.
        if (-1024..=0).contains(&self.exponent()) {
            s.collect_str(self)
        } else {
            s.serialize_str(&self.to_exact_string())
        }
    }
}

#[cfg(feature = "decimal")]
impl<'de> Deserialize<'de> for crate::decimal::Decimal {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?.parse().map_err(D::Error::custom)
    }
}

#[cfg(feature = "rational")]
serde_via_string!(crate::inf_rational::InfRational);

// --- composite types serialized as tuples of their components ---

#[cfg(feature = "padic")]
impl Serialize for crate::Padic {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (
            self.prime(),
            self.valuation(),
            self.serialized_unit(),
            self.absolute_precision(),
        )
            .serialize(s)
    }
}

#[cfg(feature = "padic")]
impl<'de> Deserialize<'de> for crate::Padic {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (prime, valuation, unit, absolute) = Deserialize::deserialize(d)?;
        Self::from_serialized_parts(prime, valuation, unit, absolute)
            .ok_or_else(|| D::Error::custom("invalid p-adic representation"))
    }
}

#[cfg(feature = "ball")]
impl Serialize for crate::Ball {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self.midpoint(), self.radius()).serialize(s)
    }
}

#[cfg(feature = "ball")]
impl<'de> Deserialize<'de> for crate::Ball {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use crate::Float;
        let (mid, rad) = <(Float, Float)>::deserialize(d)?;
        // Ball::new takes the absolute value and rounds the radius upwards.
        // Require an already canonical radius so no such conversion can
        // hide malformed input or overflow the normalized exponent.
        if rad.is_nan()
            || rad.is_sign_negative()
            || rad.precision() != Self::point(Float::zero(1)).radius().precision()
            || (mid.is_nan() && !rad.is_infinite())
        {
            return Err(D::Error::custom("invalid ball representation"));
        }
        Ok(Self::new(mid, rad))
    }
}

#[cfg(feature = "int")]
impl Serialize for crate::mod_int::ModInt {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self.to_int(), self.modulus()).serialize(s)
    }
}
#[cfg(feature = "int")]
impl<'de> Deserialize<'de> for crate::mod_int::ModInt {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (value, modulus) = <(Int, Int)>::deserialize(d)?;
        crate::ModInt::checked_new(value, modulus).map_err(D::Error::custom)
    }
}

#[cfg(feature = "algebraic")]
impl Serialize for crate::quadratic::Quadratic {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (
            self.rational_part(),
            self.surd_coefficient(),
            self.radicand(),
        )
            .serialize(s)
    }
}
#[cfg(feature = "algebraic")]
impl<'de> Deserialize<'de> for crate::quadratic::Quadratic {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use crate::rational::Rational;
        let (a, b, dd) = <(Rational, Rational, Int)>::deserialize(d)?;
        Ok(crate::quadratic::Quadratic::new(a, b, dd))
    }
}

#[cfg(feature = "algebraic")]
impl Serialize for crate::algebraic::Algebraic {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let (lo, hi) = self.interval();
        (self.defining_polynomial(), lo, hi).serialize(s)
    }
}
#[cfg(feature = "algebraic")]
impl<'de> Deserialize<'de> for crate::algebraic::Algebraic {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use crate::poly::Poly;
        use crate::rational::Rational;
        let (poly, lo, hi) = <(Poly<Rational>, Rational, Rational)>::deserialize(d)?;
        // Algebraic::new assumes its input isolates a unique root. Exact
        // rational values use the special singleton representation [r,r].
        if poly.degree().unwrap_or(0) == 0
            || lo > hi
            || if lo == hi {
                !poly.eval(&lo).is_zero()
            } else {
                poly.count_real_roots_in(&lo, &hi) != 1
            }
        {
            return Err(D::Error::custom("invalid algebraic root interval"));
        }
        Ok(crate::algebraic::Algebraic::new(poly, lo, hi))
    }
}

#[cfg(feature = "interval")]
impl Serialize for crate::interval::Interval {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self.lower(), self.upper(), self.precision()).serialize(s)
    }
}
#[cfg(feature = "interval")]
impl<'de> Deserialize<'de> for crate::interval::Interval {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use crate::float::Float;
        let (lo, hi, precision) = <(Float, Float, u64)>::deserialize(d)?;
        if precision == 0 || lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(D::Error::custom("invalid interval endpoints or precision"));
        }
        Ok(crate::interval::Interval::new(lo, hi, precision))
    }
}

// FixedFloat: the exact float plus a rounding-mode code.
#[cfg(feature = "float")]
fn mode_to_u8(m: crate::float::RoundingMode) -> u8 {
    use crate::float::RoundingMode::*;
    match m {
        Nearest => 0,
        TowardZero => 1,
        TowardPositive => 2,
        TowardNegative => 3,
        AwayFromZero => 4,
    }
}
#[cfg(feature = "float")]
fn mode_from_u8(v: u8) -> Option<crate::float::RoundingMode> {
    use crate::float::RoundingMode::*;
    Some(match v {
        0 => Nearest,
        1 => TowardZero,
        2 => TowardPositive,
        3 => TowardNegative,
        4 => AwayFromZero,
        _ => return None,
    })
}

#[cfg(feature = "float")]
impl Serialize for crate::fixed_float::FixedFloat {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self.as_float(), mode_to_u8(self.rounding_mode())).serialize(s)
    }
}
#[cfg(feature = "float")]
impl<'de> Deserialize<'de> for crate::fixed_float::FixedFloat {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use crate::float::Float;
        let (value, code) = <(Float, u8)>::deserialize(d)?;
        let mode = mode_from_u8(code).ok_or_else(|| D::Error::custom("invalid rounding mode"))?;
        Ok(crate::fixed_float::FixedFloat::from_float(value, mode))
    }
}

// --- generic container types ---

#[cfg(feature = "complex")]
impl<T: Serialize> Serialize for crate::complex::Complex<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (&self.re, &self.im).serialize(s)
    }
}
#[cfg(feature = "complex")]
impl<'de, T: Deserialize<'de>> Deserialize<'de> for crate::complex::Complex<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (re, im) = <(T, T)>::deserialize(d)?;
        Ok(crate::complex::Complex::new(re, im))
    }
}

#[cfg(feature = "poly")]
impl<T: Serialize + crate::ring::Ring> Serialize for crate::poly::Poly<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.coeffs().serialize(s)
    }
}
#[cfg(feature = "poly")]
impl<'de, T> Deserialize<'de> for crate::poly::Poly<T>
where
    T: Deserialize<'de> + crate::ring::Ring,
{
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let coeffs = alloc::vec::Vec::<T>::deserialize(d)?;
        Ok(crate::poly::Poly::new(coeffs))
    }
}

#[cfg(feature = "matrix")]
impl<T: Serialize> Serialize for crate::matrix::Matrix<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self.rows(), self.cols(), self.as_slice()).serialize(s)
    }
}
#[cfg(feature = "matrix")]
impl<'de, T> Deserialize<'de> for crate::matrix::Matrix<T>
where
    T: Deserialize<'de>,
{
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (rows, cols, data) = <(usize, usize, alloc::vec::Vec<T>)>::deserialize(d)?;
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(D::Error::custom("invalid matrix dimensions"));
        }
        Ok(crate::matrix::Matrix::new(rows, cols, data))
    }
}

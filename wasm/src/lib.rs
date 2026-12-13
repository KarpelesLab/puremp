//! Immutable JavaScript wrappers over exact integers and rationals and
//! finite binary floats. Decimal inputs are parsed before any rounding.

use puremp::{Float as F, Int as Z, Rational as Q, RoundingMode, RoundingMode::Nearest};
use wasm_bindgen::prelude::*;

mod special;

type JsResult<T> = Result<T, JsError>;

// Validate signed/fractional JS arguments *before* converting to a WebAssembly
// integer. A u32 parameter in the generated shim would silently wrap/truncate.
const MAX_PRECISION: u32 = 1 << 20;
const MAX_EXPANSION: u64 = 1 << 24;
const MAX_DECIMAL: u32 = 1_000_000;

fn bounded(x: f64, lo: u32, hi: u32, name: &str) -> JsResult<u32> {
    if x.fract() != 0. || x < f64::from(lo) || x > f64::from(hi) {
        return Err(JsError::new(&format!(
            "{name} must be an integer in {lo}..={hi}"
        )));
    }
    Ok(x as u32)
}
fn bits(p: f64) -> JsResult<u64> {
    Ok(u64::from(bounded(p, 1, MAX_PRECISION, "precision")?))
}
fn digits(n: f64) -> JsResult<u32> {
    bounded(n, 0, MAX_DECIMAL, "decimal places")
}
fn radix(n: f64) -> JsResult<u32> {
    bounded(n, 2, 62, "radix")
}
fn power(exp: f64, width: u32) -> JsResult<i32> {
    let n = bounded(exp.abs(), 0, i32::MAX as u32, "absolute exponent")?;
    if u64::from(width) * u64::from(n) > MAX_EXPANSION {
        return Err(JsError::new("power too large"));
    }
    Ok(exp as i32)
}
fn rational(text: &str) -> JsResult<Q> {
    let Some((mantissa, e)) = text.split_once(['e', 'E']) else {
        return Ok(text.parse()?);
    };
    if mantissa.contains('/') {
        return Err(JsError::new("invalid decimal mantissa"));
    }
    let m: Q = mantissa.parse()?;
    let exp: i32 = e.parse()?;
    if exp.unsigned_abs() > MAX_DECIMAL {
        return Err(JsError::new("decimal exponent out of range"));
    }
    if m.is_zero() {
        return Ok(m);
    }
    Ok(m.mul(&Q::from(10).pow(exp)))
}

/// The version of the linked puremp Rust library.
#[wasm_bindgen]
pub fn version() -> String {
    puremp::VERSION.to_owned()
}

/// A signed arbitrary-precision integer. Construction accepts a decimal string.
#[wasm_bindgen]
pub struct Int(Z);

#[wasm_bindgen]
impl Int {
    #[wasm_bindgen(constructor)]
    pub fn new(text: &str) -> JsResult<Int> {
        Ok(Self(text.parse()?))
    }
    #[wasm_bindgen(js_name=fromRadix)]
    pub fn from_radix(text: &str, base: f64) -> JsResult<Int> {
        Ok(Self(Z::from_str_radix(text, radix(base)?)?))
    }
    /// Base defaults to 10.
    #[wasm_bindgen(js_name=toString)]
    pub fn text(&self, base: Option<f64>) -> JsResult<String> {
        let mut s = String::new();
        self.0.write_radix(&mut s, radix(base.unwrap_or(10.))?)?;
        Ok(s)
    }
    #[wasm_bindgen(getter,js_name=bitLength)]
    pub fn bit_length(&self) -> u32 {
        self.0.bit_len()
    }
    pub fn compare(&self, other: &Int) -> i32 {
        self.0.cmp(&other.0) as i32
    }
    pub fn abs(&self) -> Int {
        Self(self.0.abs())
    }
    pub fn neg(&self) -> Int {
        Self(self.0.neg())
    }
    pub fn add(&self, other: &Int) -> Int {
        Self(self.0.add(&other.0))
    }
    pub fn sub(&self, other: &Int) -> Int {
        Self(self.0.sub(&other.0))
    }
    pub fn mul(&self, other: &Int) -> Int {
        Self(self.0.mul(&other.0))
    }
    /// Division toward zero.
    pub fn div(&self, other: &Int) -> JsResult<Int> {
        Ok(Self(self.0.checked_div(&other.0)?))
    }
    /// Remainder with the dividend's sign.
    pub fn rem(&self, other: &Int) -> JsResult<Int> {
        Ok(Self(self.0.checked_rem(&other.0)?))
    }
    /// Euclidean remainder in [0, |modulus|).
    #[wasm_bindgen(js_name=mod)]
    pub fn modulo(&self, modulus: &Int) -> JsResult<Int> {
        if modulus.0.is_zero() {
            return Err(puremp::Error::DivisionByZero.into());
        }
        Ok(Self(self.0.rem_euclid(&modulus.0)))
    }
    pub fn pow(&self, exponent: f64) -> JsResult<Int> {
        let e = power(exponent, self.0.bit_len())?;
        if e < 0 {
            return Err(JsError::new("negative integer exponent"));
        }
        Ok(Self(self.0.pow(e as u64)))
    }
    pub fn gcd(&self, other: &Int) -> Int {
        Self(self.0.gcd(&other.0))
    }
    pub fn lcm(&self, other: &Int) -> Int {
        Self(self.0.lcm(&other.0))
    }
    pub fn isqrt(&self) -> JsResult<Int> {
        Ok(Self(self.0.checked_isqrt()?))
    }
    #[wasm_bindgen(js_name=isProbablePrime)]
    pub fn is_probable_prime(&self) -> bool {
        self.0.is_prime_bpsw()
    }
    #[wasm_bindgen(js_name=modInverse)]
    pub fn mod_inverse(&self, modulus: &Int) -> JsResult<Int> {
        if modulus.0.is_zero() {
            return Err(puremp::Error::DivisionByZero.into());
        }
        self.0
            .modinv(&modulus.0)
            .map(Int)
            .ok_or_else(|| JsError::new("no modular inverse"))
    }
    /// Negative exponents require an invertible base modulo the modulus.
    #[wasm_bindgen(js_name=modPow)]
    pub fn mod_pow(&self, exponent: &Int, modulus: &Int) -> JsResult<Int> {
        if exponent.0.is_negative() {
            let inverse = self.mod_inverse(modulus)?;
            return Ok(Self(
                inverse.0.checked_modpow(&exponent.0.abs(), &modulus.0)?,
            ));
        }
        Ok(Self(self.0.checked_modpow(&exponent.0, &modulus.0)?))
    }
    #[wasm_bindgen(js_name=toRational)]
    pub fn to_rational(&self) -> Rational {
        Rational(Q::from(self.0.clone()))
    }
    #[wasm_bindgen(js_name=toFloat)]
    pub fn to_float(&self, precision: f64) -> JsResult<Float> {
        Float::wrap(F::from_int(&self.0, bits(precision)?, Nearest))
    }
}

/// An exact, reduced rational. Accepts fractions and decimal strings.
#[wasm_bindgen]
pub struct Rational(Q);

#[wasm_bindgen]
impl Rational {
    #[wasm_bindgen(constructor)]
    pub fn new(text: &str) -> JsResult<Rational> {
        Ok(Self(rational(text)?))
    }
    #[wasm_bindgen(js_name=fromInts)]
    pub fn from_ints(numerator: &Int, denominator: &Int) -> JsResult<Rational> {
        Q::checked_new(numerator.0.clone(), denominator.0.clone())
            .map(Self)
            .ok_or_else(|| puremp::Error::DivisionByZero.into())
    }
    #[wasm_bindgen(getter)]
    pub fn numerator(&self) -> Int {
        Int(self.0.numerator().clone())
    }
    #[wasm_bindgen(getter)]
    pub fn denominator(&self) -> Int {
        Int(self.0.denominator().clone())
    }
    #[wasm_bindgen(js_name=toString)]
    pub fn text(&self) -> String {
        self.0.to_string()
    }
    #[wasm_bindgen(js_name=toFixed)]
    pub fn to_fixed(&self, places: f64) -> JsResult<String> {
        Ok(self.0.to_decimal_string(digits(places)?))
    }
    pub fn compare(&self, other: &Rational) -> i32 {
        self.0.cmp(&other.0) as i32
    }
    pub fn neg(&self) -> Rational {
        Self(self.0.neg())
    }
    pub fn abs(&self) -> Rational {
        Self(self.0.abs())
    }
    pub fn add(&self, other: &Rational) -> Rational {
        Self(self.0.add(&other.0))
    }
    pub fn sub(&self, other: &Rational) -> Rational {
        Self(self.0.sub(&other.0))
    }
    pub fn mul(&self, other: &Rational) -> Rational {
        Self(self.0.mul(&other.0))
    }
    pub fn div(&self, other: &Rational) -> JsResult<Rational> {
        Ok(Self(self.0.checked_div(&other.0)?))
    }
    pub fn reciprocal(&self) -> JsResult<Rational> {
        Ok(Self(self.0.checked_recip()?))
    }
    pub fn pow(&self, exponent: f64) -> JsResult<Rational> {
        let width = self
            .0
            .numerator()
            .bit_len()
            .max(self.0.denominator().bit_len());
        Ok(Self(self.0.checked_pow(power(exponent, width)?)?))
    }
    pub fn floor(&self) -> Int {
        Int(self.0.floor())
    }
    pub fn ceil(&self) -> Int {
        Int(self.0.ceil())
    }
    pub fn trunc(&self) -> Int {
        Int(self.0.trunc())
    }
    /// Round to the nearest integer with ties to even.
    pub fn round(&self) -> Int {
        Int(self.0.round())
    }
    #[wasm_bindgen(js_name=toFloat)]
    pub fn to_float(&self, precision: f64) -> JsResult<Float> {
        Float::wrap(F::from_rational(&self.0, bits(precision)?, Nearest))
    }
}

/// A finite binary float. Optional result precision defaults to the highest
/// input precision. Arithmetic uses nearest-even rounding.
#[wasm_bindgen]
pub struct Float(F);

impl Float {
    fn wrap(x: F) -> JsResult<Self> {
        if !x.is_finite() {
            return Err(puremp::Error::Domain.into());
        }
        // Keep compact inputs from forcing unbounded expansion to decimal
        // or a rational and leave exponent headroom for arithmetic.
        if x.exponent()
            .is_some_and(|e| e.unsigned_abs() > MAX_EXPANSION)
        {
            return Err(JsError::new("binary exponent out of range"));
        }
        Ok(Self(x))
    }
    fn p(&self, precision: Option<f64>) -> JsResult<u64> {
        precision.map_or(Ok(self.0.precision()), bits)
    }
    fn binary(&self, other: &Self, precision: Option<f64>) -> JsResult<u64> {
        precision.map_or(Ok(self.0.precision().max(other.0.precision())), bits)
    }
}

#[wasm_bindgen]
impl Float {
    #[wasm_bindgen(constructor)]
    pub fn new(text: &str, precision: f64) -> JsResult<Float> {
        let p = bits(precision)?;
        let q = rational(text)?;
        let value = if q.is_zero() && text.starts_with('-') {
            F::neg_zero(p)
        } else {
            F::from_rational(&q, p, Nearest)
        };
        Self::wrap(value)
    }
    #[wasm_bindgen(js_name=fromNumber)]
    pub fn from_number(value: f64, precision: f64) -> JsResult<Float> {
        Self::wrap(F::from_f64(value, bits(precision)?, Nearest))
    }
    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> u32 {
        self.0.precision() as u32
    }
    #[wasm_bindgen(js_name=toNumber)]
    pub fn to_number(&self) -> f64 {
        self.0.to_f64()
    }
    #[wasm_bindgen(js_name=toRational)]
    pub fn to_rational(&self) -> Rational {
        Rational(self.0.to_rational().expect("finite float"))
    }
    #[wasm_bindgen(js_name=toFixed)]
    pub fn to_fixed(&self, places: f64) -> JsResult<String> {
        Ok(self.0.to_decimal_string(digits(places)?))
    }
    /// A decimal string that round-trips at this precision.
    #[wasm_bindgen(js_name=toString)]
    pub fn text(&self) -> String {
        let Some(e) = self.0.exponent() else {
            return if self.0.is_sign_negative() {
                "-0".into()
            } else {
                "0".into()
            };
        };
        if self.0.precision() <= 1024 && e.unsigned_abs() <= 4096 {
            return self.0.to_shortest_string();
        }
        // A decimal unit smaller than 2^(e-2) suffices even at the lower
        // binade boundary. 30103/100000 is an upper bound on log10(2).
        let places = if e < 0 {
            ((e.unsigned_abs() + 2) * 30103).div_ceil(100000) as u32
        } else {
            0
        };
        let text = self.0.to_decimal_string(places);
        if places == 0 {
            text
        } else {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        }
    }
    pub fn compare(&self, other: &Float) -> i32 {
        self.0.partial_cmp(&other.0).expect("finite float") as i32
    }
    pub fn neg(&self) -> Float {
        Self(self.0.neg())
    }
    pub fn abs(&self) -> Float {
        Self(self.0.abs())
    }
    /// Changes precision. Modes are nearest, zero, up, down and away.
    pub fn round(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        let dir = match mode.as_deref().unwrap_or("nearest") {
            "nearest" => Nearest,
            "zero" => RoundingMode::TowardZero,
            "up" => RoundingMode::TowardPositive,
            "down" => RoundingMode::TowardNegative,
            "away" => RoundingMode::AwayFromZero,
            _ => return Err(JsError::new("invalid rounding mode")),
        };
        Self::wrap(self.0.round(bits(precision)?, dir))
    }
    pub fn add(&self, other: &Float, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(
            self.0
                .add(&other.0, self.binary(other, precision)?, Nearest),
        )
    }
    pub fn sub(&self, other: &Float, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(
            self.0
                .sub(&other.0, self.binary(other, precision)?, Nearest),
        )
    }
    pub fn mul(&self, other: &Float, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(
            self.0
                .checked_mul(&other.0, self.binary(other, precision)?, Nearest)?,
        )
    }
    pub fn div(&self, other: &Float, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(
            self.0
                .checked_div(&other.0, self.binary(other, precision)?, Nearest)?,
        )
    }
    pub fn sqrt(&self, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(self.0.checked_sqrt(self.p(precision)?, Nearest)?)
    }
    pub fn hypot(&self, other: &Float, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(
            self.0
                .checked_hypot(&other.0, self.binary(other, precision)?, Nearest)?,
        )
    }
    pub fn atan2(&self, x: &Float, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(
            self.0
                .checked_atan2(&x.0, self.binary(x, precision)?, Nearest)?,
        )
    }
    pub fn pow(&self, exponent: &Float, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(
            self.0
                .checked_pow(&exponent.0, self.binary(exponent, precision)?, Nearest)?,
        )
    }
    /// Multiplies by multiplier and adds addend with one final rounding.
    pub fn fma(
        &self,
        multiplier: &Float,
        addend: &Float,
        precision: Option<f64>,
    ) -> JsResult<Float> {
        let p = match precision {
            Some(p) => bits(p)?,
            None => self.binary(multiplier, None)?.max(addend.0.precision()),
        };
        Self::wrap(self.0.checked_fma(&multiplier.0, &addend.0, p, Nearest)?)
    }
    #[wasm_bindgen(js_name=lnGamma)]
    pub fn ln_gamma(&self, precision: Option<f64>) -> JsResult<Float> {
        Self::wrap(self.0.checked_ln_gamma(self.p(precision)?, Nearest)?)
    }
    pub fn pi(precision: f64) -> JsResult<Float> {
        Self::wrap(F::checked_pi(bits(precision)?, Nearest)?)
    }
    pub fn e(precision: f64) -> JsResult<Float> {
        Self::wrap(F::checked_e(bits(precision)?, Nearest)?)
    }
    #[wasm_bindgen(js_name=eulerGamma)]
    pub fn euler_gamma(precision: f64) -> JsResult<Float> {
        Self::wrap(F::checked_euler_gamma(bits(precision)?, Nearest)?)
    }
    pub fn catalan(precision: f64) -> JsResult<Float> {
        Self::wrap(F::checked_catalan(bits(precision)?, Nearest)?)
    }
    pub fn ln2(precision: f64) -> JsResult<Float> {
        Self::wrap(F::checked_ln2(bits(precision)?, Nearest)?)
    }
}

macro_rules! unary {
    ($($name:ident => $checked:ident),* $(,)?) => {
        #[wasm_bindgen]
        impl Float {
            $(pub fn $name(&self,precision:Option<f64>)->JsResult<Float>{
                Self::wrap(self.0.$checked(self.p(precision)?,Nearest)?)
            })*
        }
    };
}
unary! {
    exp=>checked_exp, ln=>checked_ln, expm1=>checked_expm1, log1p=>checked_log1p,
    exp2=>checked_exp2, log2=>checked_log2, sin=>checked_sin, cos=>checked_cos,
    sinpi=>checked_sinpi, cospi=>checked_cospi, tan=>checked_tan,
    asin=>checked_asin, acos=>checked_acos, atan=>checked_atan,
    sinh=>checked_sinh, cosh=>checked_cosh, tanh=>checked_tanh,
    asinh=>checked_asinh, acosh=>checked_acosh, atanh=>checked_atanh,
    erf=>checked_erf, erfc=>checked_erfc, gamma=>checked_gamma, zeta=>checked_zeta
}

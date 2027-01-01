//! Immutable JavaScript wrappers over exact integers and rationals and
//! finite binary floats. Decimal inputs are parsed before any rounding.

use puremp::{Float as F, Int as Z, Rational as Q, RoundingMode};
use wasm_bindgen::prelude::*;

macro_rules! float_methods {
    ($($name:ident => $js:ident: $method:ident $(, $arg:ident)*;)*) => {
        #[wasm_bindgen]
        impl Float {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, $($arg: &Float,)* precision: Option<f64>, mode: Option<String>) -> JsResult<Float> {
                    let p = match precision {
                        Some(n) => bits(n)?,
                        None => self.0.precision()$(.max($arg.0.precision()))*,
                    };
                    Self::wrap(self.0.$method($(&$arg.0,)*p, rounding(mode)?)?)
                }
            )*
        }
    }
}

mod approximation;
mod complex;
mod exact_matrix;
mod fourier;
mod lattice;
mod learning;
#[cfg(feature = "lfunctions")]
mod lfunctions;
mod matrix;
mod numerics;
mod pi;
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
fn rounding(mode: Option<String>) -> JsResult<RoundingMode> {
    Ok(match mode.as_deref().unwrap_or("nearest") {
        "nearest" => RoundingMode::Nearest,
        "zero" => RoundingMode::TowardZero,
        "up" => RoundingMode::TowardPositive,
        "down" => RoundingMode::TowardNegative,
        "away" => RoundingMode::AwayFromZero,
        _ => return Err(JsError::new("invalid rounding mode")),
    })
}
fn digits(n: f64) -> JsResult<u32> {
    bounded(n, 0, MAX_DECIMAL, "decimal places")
}
fn radix(n: f64) -> JsResult<u32> {
    bounded(n, 2, 62, "radix")
}
// Numbers cannot distinguish all consecutive integers past 2^53−1.
// The checked BigInt conversion also rejects truncation to a low word.
fn signed_integer(x: JsValue, name: &str) -> JsResult<i64> {
    match x.as_f64() {
        Some(n) if n.fract() == 0.0 && n.abs() <= 9_007_199_254_740_991.0 => Ok(n as i64),
        Some(_) => Err(JsError::new(&format!("{name} must be a safe integer"))),
        None => i64::try_from(x)
            .map_err(|_| JsError::new(&format!("expected a signed 64-bit BigInt {name}"))),
    }
}

fn signed_exponent(x: JsValue) -> JsResult<i64> {
    signed_integer(x, "exponent")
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
    pub fn to_float(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::from_int(&self.0, bits(precision)?, rounding(mode)?))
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
    pub fn square(&self) -> Rational {
        Self(self.0.square())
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
    pub fn to_float(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::from_rational(&self.0, bits(precision)?, rounding(mode)?))
    }
}

/// A finite binary float. Optional result precision defaults to the highest
/// input precision. Arithmetic defaults to nearest-even rounding.
#[wasm_bindgen]
pub struct Float(F);

impl Float {
    fn validate(x: &F) -> JsResult<()> {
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
        Ok(())
    }

    fn wrap(x: F) -> JsResult<Self> {
        Self::validate(&x)?;
        Ok(Self(x))
    }
    fn p(&self, precision: Option<f64>) -> JsResult<u64> {
        precision.map_or(Ok(self.0.precision()), bits)
    }
}

#[wasm_bindgen]
impl Float {
    #[wasm_bindgen(constructor)]
    pub fn new(text: &str, precision: f64, mode: Option<String>) -> JsResult<Float> {
        let p = bits(precision)?;
        let dir = rounding(mode)?;
        let q = rational(text)?;
        let value = if q.is_zero() && text.starts_with('-') {
            F::neg_zero(p)
        } else {
            F::from_rational(&q, p, dir)
        };
        Self::wrap(value)
    }
    #[wasm_bindgen(js_name=fromNumber)]
    pub fn from_number(value: f64, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Self::wrap(F::from_f64(value, bits(precision)?, rounding(mode)?))
    }
    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> u32 {
        self.0.precision() as u32
    }
    #[wasm_bindgen(js_name=toNumber)]
    pub fn to_number(&self, mode: Option<String>) -> JsResult<f64> {
        Ok(self.0.to_f64_round(rounding(mode)?))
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
    /// Round the square root of an exact rational once.
    #[wasm_bindgen(js_name=sqrtRational)]
    pub fn sqrt_rational(x: &Rational, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Self::wrap(F::checked_sqrt_rational(
            &x.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// Changes precision. Modes are nearest, zero, up, down and away.
    pub fn round(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Self::wrap(self.0.checked_round(bits(precision)?, rounding(mode)?)?)
    }
    /// Signed integer power, accepting a safe integer or a signed 64-bit BigInt.
    pub fn powi(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] exponent: JsValue,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Self::wrap(self.0.checked_powi(
            signed_exponent(exponent)?,
            self.p(precision)?,
            rounding(mode)?,
        )?)
    }

    /// Exact exponent n/d. Negative bases require an odd reduced denominator.
    #[wasm_bindgen(js_name=powRatio)]
    pub fn pow_ratio(
        &self,
        #[wasm_bindgen(unchecked_param_type = "number | bigint")] numerator: JsValue,
        denominator: f64,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Self::wrap(self.0.checked_pow_ratio(
            signed_exponent(numerator)?,
            bounded(denominator, 1, u32::MAX, "denominator")?,
            self.p(precision)?,
            rounding(mode)?,
        )?)
    }

    /// Real nth root. A negative nonzero value requires odd n.
    pub fn rootn(&self, n: f64, precision: Option<f64>, mode: Option<String>) -> JsResult<Float> {
        let n = bounded(n, 1, u32::MAX, "root index")?;
        Self::wrap(
            self.0
                .checked_rootn(n, self.p(precision)?, rounding(mode)?)?,
        )
    }
}

float_methods! {
    add => add: checked_add, other;
    sub => sub: checked_sub, other;
    mul => mul: checked_mul, other;
    div => div: checked_div, other;
    fma => fma: checked_fma, multiplier, addend;
    midpoint => midpoint: checked_midpoint, other;
    lerp => lerp: checked_lerp, other, weight;
    sqrt_ratio => sqrtRatio: checked_sqrt_ratio, divisor;
    sqrt => sqrt: checked_sqrt;
    cbrt => cbrt: checked_cbrt;
    recip_sqrt => recipSqrt: checked_recip_sqrt;
    hypot => hypot: checked_hypot, other;
    agm => agm: checked_agm, other;
    atan2 => atan2: checked_atan2, x;
    pow => pow: checked_pow, exponent;
    ln_gamma => lnGamma: checked_ln_gamma;
    exp => exp: checked_exp;
    ln => ln: checked_ln;
    expm1 => expm1: checked_expm1;
    exp2m1 => exp2m1: checked_exp2m1;
    exp10m1 => exp10m1: checked_exp10m1;
    log1p => log1p: checked_log1p;
    log2p1 => log2p1: checked_log2p1;
    log10p1 => log10p1: checked_log10p1;
    exprel => exprel: checked_exprel;
    expm1mx => expm1mx: checked_expm1mx;
    log1pmx => log1pmx: checked_log1pmx;
    cosm1 => cosm1: checked_cosm1;
    cospi_m1 => cospiM1: checked_cospi_m1;
    sigmoid => sigmoid: checked_sigmoid;
    sigmoid_derivative => sigmoidDerivative: checked_sigmoid_derivative;
    silu => silu: checked_silu;
    silu_derivative => siluDerivative: checked_silu_derivative;
    gelu => gelu: checked_gelu;
    gelu_derivative => geluDerivative: checked_gelu_derivative;
    binary_cross_entropy => binaryCrossEntropyWithLogits: checked_binary_cross_entropy_with_logits, target;
    softplus => softplus: checked_softplus;
    log_sigmoid => logSigmoid: checked_log_sigmoid;
    logit => logit: checked_logit;
    exp2 => exp2: checked_exp2;
    log2 => log2: checked_log2;
    sin => sin: checked_sin;
    cos => cos: checked_cos;
    sinpi => sinpi: checked_sinpi;
    sinc => sinc: checked_sinc;
    sincpi => sincpi: checked_sincpi;
    cospi => cospi: checked_cospi;
    tan => tan: checked_tan;
    asin => asin: checked_asin;
    acos => acos: checked_acos;
    atan => atan: checked_atan;
    coshm1 => coshm1: checked_coshm1;
    sinhc => sinhc: checked_sinhc;
    tanhc => tanhc: checked_tanhc;
    asinhc => asinhc: checked_asinhc;
    sinh => sinh: checked_sinh;
    cosh => cosh: checked_cosh;
    tanh => tanh: checked_tanh;
    asinh => asinh: checked_asinh;
    acosh => acosh: checked_acosh;
    atanh => atanh: checked_atanh;
    erf => erf: checked_erf;
    erfc => erfc: checked_erfc;
    gamma => gamma: checked_gamma;
    zeta => zeta: checked_zeta;
    log10 => log10: checked_log10;
    exp10 => exp10: checked_exp10;
}

macro_rules! constants {
    ($($name:ident => $js:ident: $method:ident;)*) => {
        #[wasm_bindgen]
        impl Float {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(precision: f64, mode: Option<String>) -> JsResult<Float> {
                    Self::wrap(F::$method(bits(precision)?, rounding(mode)?)?)
                }
            )*
        }
    }
}

constants! {
    pi => pi: checked_pi;
    pi_chudnovsky => piChudnovsky: checked_pi_chudnovsky;
    pi_machin => piMachin: checked_pi_machin;
    tau => tau: checked_tau;
    sqrt_pi => sqrtPi: checked_sqrt_pi;
    inv_pi => invPi: checked_inv_pi;
    golden_ratio => goldenRatio: checked_golden_ratio;
    apery => apery: checked_apery;
    glaisher => glaisher: checked_glaisher;
    khinchin => khinchin: checked_khinchin;
    e => e: checked_e;
    euler_gamma => eulerGamma: checked_euler_gamma;
    catalan => catalan: checked_catalan;
    ln2 => ln2: checked_ln2;
}

/// A sequence of copied Float values for single-rounding reductions.
#[derive(Default)]
#[wasm_bindgen]
pub struct FloatVector(Vec<F>);

#[wasm_bindgen]
impl FloatVector {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Copy the input. The caller retains ownership of the Float handle.
    pub fn push(&mut self, value: &Float) {
        self.0.push(value.0.clone());
    }

    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.0.len()
    }

    /// Sum the stored values with one final rounding.
    pub fn sum(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::checked_sum(&self.0, bits(precision)?, rounding(mode)?)?)
    }

    /// Dot product with one final rounding. Both vectors must have equal length.
    pub fn dot(
        &self,
        other: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Float::wrap(F::checked_dot(
            &self.0,
            &other.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
}

/// Fraction and signed exponent returned by frexp().
#[wasm_bindgen]
pub struct BinaryParts(F, i32);
#[wasm_bindgen]
impl BinaryParts {
    #[wasm_bindgen(getter)]
    pub fn fraction(&self) -> JsResult<Float> {
        Float::wrap(self.0.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn exponent(&self) -> i32 {
        self.1
    }
}

/// Nearest remainder and signed low 31 bits of the quotient.
#[wasm_bindgen]
pub struct Remainder(F, i32);
#[wasm_bindgen]
impl Remainder {
    #[wasm_bindgen(getter)]
    pub fn remainder(&self) -> JsResult<Float> {
        Float::wrap(self.0.clone())
    }
    #[wasm_bindgen(getter, js_name=quotientBits)]
    pub fn quotient_bits(&self) -> i32 {
        self.1
    }
}

#[wasm_bindgen]
impl Float {
    pub fn frexp(&self) -> JsResult<BinaryParts> {
        let (f, e) = self.0.frexp();
        Ok(BinaryParts(
            f,
            i32::try_from(e).map_err(|_| JsError::new("exponent out of range"))?,
        ))
    }
    /// Scale exactly by a power of two.
    pub fn ldexp(&self, shift: f64) -> JsResult<Float> {
        bounded(shift.abs(), 0, i32::MAX as u32, "absolute shift")?;
        Self::wrap(self.0.checked_ldexp(shift as i32)?)
    }
    pub fn remquo(
        &self,
        other: &Float,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Remainder> {
        let p = match precision {
            Some(p) => bits(p)?,
            None => self.0.precision().max(other.0.precision()),
        };
        let (r, q) = self.0.checked_remquo(&other.0, p, rounding(mode)?)?;
        Ok(Remainder(Self::wrap(r)?.0, q))
    }
    /// Sum followed by difference, each with the requested precision.
    #[wasm_bindgen(js_name=addSub)]
    pub fn add_sub(
        &self,
        other: &Float,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<FloatVector> {
        let p = match precision {
            Some(p) => bits(p)?,
            None => self.0.precision().max(other.0.precision()),
        };
        let (s, d) = self.0.checked_add_sub(&other.0, p, rounding(mode)?)?;
        Ok(FloatVector(vec![Self::wrap(s)?.0, Self::wrap(d)?.0]))
    }
    /// Two entries, Si(x) and Ci(x) for positive x.
    #[wasm_bindgen(js_name=siCi)]
    pub fn si_ci(&self, precision: Option<f64>, mode: Option<String>) -> JsResult<FloatVector> {
        let (s, c) = self.0.checked_si_ci(self.p(precision)?, rounding(mode)?)?;
        Ok(FloatVector(vec![Self::wrap(s)?.0, Self::wrap(c)?.0]))
    }
    /// Two entries, Shi(x) and Chi(x) for positive x.
    #[wasm_bindgen(js_name=shiChi)]
    pub fn shi_chi(&self, precision: Option<f64>, mode: Option<String>) -> JsResult<FloatVector> {
        let (s, c) = self
            .0
            .checked_shi_chi(self.p(precision)?, rounding(mode)?)?;
        Ok(FloatVector(vec![Self::wrap(s)?.0, Self::wrap(c)?.0]))
    }
    /// Two entries, hyperbolic sine followed by hyperbolic cosine.
    #[wasm_bindgen(js_name=sinhCosh)]
    pub fn sinh_cosh(&self, precision: Option<f64>, mode: Option<String>) -> JsResult<FloatVector> {
        let (s, c) = self
            .0
            .checked_sinh_cosh(self.p(precision)?, rounding(mode)?)?;
        Ok(FloatVector(vec![Self::wrap(s)?.0, Self::wrap(c)?.0]))
    }
    /// Two entries, sine followed by cosine of πx.
    #[wasm_bindgen(js_name=sinCospi)]
    pub fn sin_cospi(&self, precision: Option<f64>, mode: Option<String>) -> JsResult<FloatVector> {
        let (s, c) = self
            .0
            .checked_sin_cospi(self.p(precision)?, rounding(mode)?)?;
        Ok(FloatVector(vec![Self::wrap(s)?.0, Self::wrap(c)?.0]))
    }
}

#[wasm_bindgen]
impl FloatVector {
    /// A single final rounding of the Euclidean length.
    pub fn norm(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::checked_norm(&self.0, bits(precision)?, rounding(mode)?)?)
    }
    /// Arithmetic mean of a nonempty vector with one final rounding.
    pub fn mean(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::checked_mean(&self.0, bits(precision)?, rounding(mode)?)?)
    }
    /// Mean square of a nonempty vector with one final rounding.
    #[wasm_bindgen(js_name=meanSquare)]
    pub fn mean_square(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::checked_mean_square(
            &self.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    /// Root mean square of a nonempty vector with one final rounding.
    #[wasm_bindgen(js_name=rootMeanSquare)]
    pub fn root_mean_square(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::checked_root_mean_square(
            &self.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    /// Logarithm of the sum of exponentials, for a nonempty vector.
    pub fn logsumexp(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::checked_logsumexp(
            &self.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[wasm_bindgen(js_name=weightedSum)]
    pub fn weighted_sum(
        &self,
        weights: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<Float> {
        self.dot(weights, precision, mode)
    }
}

/// Log magnitude and sign of a nonzero weighted sum of exponentials.
#[wasm_bindgen]
pub struct SignedLog(Float, i8);

#[wasm_bindgen]
impl SignedLog {
    #[wasm_bindgen(getter, js_name=logAbs)]
    pub fn log_abs(&self) -> Float {
        self.0.copy()
    }

    /// Either +1 or −1, the sign before taking the logarithm.
    #[wasm_bindgen(getter)]
    pub fn sign(&self) -> i8 {
        self.1
    }
}

#[wasm_bindgen]
impl FloatVector {
    /// Log of a positive weighted sum of exponentials.
    #[wasm_bindgen(js_name=weightedLogsumexp)]
    pub fn weighted_logsumexp(
        &self,
        weights: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Float::wrap(F::checked_weighted_logsumexp(
            &self.0,
            &weights.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// Return undefined only for exact cancellation or empty input.
    #[wasm_bindgen(js_name=signedLogsumexp)]
    pub fn signed_logsumexp(
        &self,
        weights: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<Option<SignedLog>> {
        F::checked_signed_logsumexp(&self.0, &weights.0, bits(precision)?, rounding(mode)?)?
            .map(|(v, s)| Ok(SignedLog(Float::wrap(v)?, s)))
            .transpose()
    }
}

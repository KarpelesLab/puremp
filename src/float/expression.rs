//! Bounded real arithmetic expression evaluation without host-language execution.

use super::{Float, Int, Rational, RoundingMode};
use crate::{Error, Result};

impl Float {
    /// Evaluates a real expression with rounding **at each literal, constant
    /// and operation**. For example, `sin(pi)` uses a rounded π. Unary signs
    /// apply after rounding the operand. To evaluate a small difference, use
    /// more working bits and then round the answer.
    ///
    /// The ASCII grammar accepts decimal literals with optional scientific
    /// exponents, parentheses, unary `+` and `-`, binary `+`, `-`, `*`, `/` and
    /// right-associative `^`. Exponentiation binds more tightly than unary
    /// signs, so `-2^2` is −4. Multiplication always requires `*`.
    ///
    /// - Constants are `pi`, `e`, `ln2`, `euler_gamma` and `catalan`.
    /// - Unary functions are `abs`, `sqrt`, `cbrt`, `recip_sqrt`, `exp`, `exp2`, `exp10`,
    ///   `expm1`, `exp2m1`, `exp10m1`, `exprel`, `ln`, `log2`, `log10`, `log1p`, `log2p1`,
    ///   `log10p1`, `log1pmx`, `sin`, `cos`, `tan`, `sinpi`, `cospi`, `sinc`, `sincpi`,
    ///   `cosm1`, `cospi_m1`, `asin`, `acos`, `atan`,
    ///   `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`,
    ///   `coshm1`, `sinhc`, `tanhc`, `asinhc`, `erf`, `erfc`, `gamma`,
    ///   `si`, `ci`, `cin`, `shi`, `chi`, `ei`, `e1`, `fresnel_c`, `fresnel_s`,
    ///   `ln_gamma`, `zeta`, `tanpi`, `asinpi`, `acospi`, `atanpi`, `erfcx`, `log1mexp`,
    ///   `sigmoid`, `softplus`, `log_sigmoid` and `logit`.
    ///   Circular functions use radians except for names
    ///   ending in `pi` and `cospi_m1`, which use half turns.
    /// - Also accepts `agm(x,y)`, `atan2(y,x)`, `atan2pi(y,x)`, `logaddexp(x,y)`,
    ///   `fmod(x,y)`, `remainder(x,y)`, `hypot(x,y)`, `pow(x,y)` and `fma(x,y,z)`.
    ///
    /// Malformed expressions and unknown names yield [`Error::Parse`].
    /// Zero precision yields [`Error::Domain`]. Errors from checked arithmetic
    /// propagate, including division by zero and operations outside the real
    /// domain. Input beyond 16,384 bytes, more than 64 recursive expression
    /// levels, precision above 65,536 bits and decimal exponent magnitudes
    /// above 65,536 yield [`Error::ResourceLimit`]. These limits bound parser
    /// inputs, without guaranteeing a particular memory or time budget.
    ///
    /// ```
    /// use puremp::{Float, RoundingMode::Nearest};
    /// let x = Float::eval("sqrt(2)^2 + sinpi(1/2)", 128, Nearest)?;
    /// assert_eq!(x.to_f64(), 3.0);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn eval(expression: &str, precision: u64, mode: RoundingMode) -> Result<Self> {
        if precision == 0 {
            return Err(Error::Domain);
        }
        if precision > 65536 || expression.len() > 16384 {
            return Err(Error::ResourceLimit);
        }
        if !expression.is_ascii() {
            return Err(Error::Parse);
        }
        let mut parser = Parser {
            s: expression,
            p: precision,
            mode,
        };
        let value = parser.expr(0, 0)?;
        if parser.peek().is_some() {
            return Err(Error::Parse);
        }
        Ok(value)
    }
}

struct Parser<'a> {
    s: &'a str,
    p: u64,
    mode: RoundingMode,
}

impl<'a> Parser<'a> {
    fn peek(&mut self) -> Option<u8> {
        self.s = self.s.trim_ascii_start();
        self.s.as_bytes().first().copied()
    }

    fn require(&mut self, wanted: u8) -> Result<()> {
        if self.peek() != Some(wanted) {
            return Err(Error::Parse);
        }
        self.s = &self.s[1..];
        Ok(())
    }

    fn take(&mut self, accept: impl Fn(u8) -> bool) -> &'a str {
        let n = self.s.bytes().take_while(|&c| accept(c)).count();
        let (token, rest) = self.s.split_at(n);
        self.s = rest;
        token
    }

    fn number(&mut self) -> Result<Float> {
        let high = self.take(|c| c.is_ascii_digit());
        let low = if let Some(rest) = self.s.strip_prefix('.') {
            self.s = rest;
            self.take(|c| c.is_ascii_digit())
        } else {
            ""
        };
        let n = Int::from_decimal_parts(false, high.as_bytes(), low.as_bytes())?;
        let mut exponent = 0i64;
        if let Some(rest) = self.s.strip_prefix(['e', 'E']) {
            self.s = rest;
            let neg = self.s.starts_with('-');
            if neg || self.s.starts_with('+') {
                self.s = &self.s[1..];
            }
            let digits = self.take(|c| c.is_ascii_digit());
            if digits.is_empty() {
                return Err(Error::Parse);
            }
            for d in digits.bytes() {
                exponent = exponent * 10 + i64::from(d - b'0');
                if exponent > 65536 {
                    return Err(Error::ResourceLimit);
                }
            }
            if neg {
                exponent = -exponent;
            }
        }
        if n.is_zero() {
            return Ok(Float::zero(self.p));
        }
        exponent -= low.len() as i64;
        if exponent >= 0 {
            Ok(Float::from_int(
                &n.mul_pow10(exponent as u64),
                self.p,
                self.mode,
            ))
        } else {
            let r = Rational::new(n, Int::pow10(exponent.unsigned_abs()));
            Ok(Float::from_rational(&r, self.p, self.mode))
        }
    }

    fn named(&mut self, depth: usize) -> Result<Float> {
        let name = self.take(|c| c.is_ascii_alphanumeric() || c == b'_');
        let (p, m) = (self.p, self.mode);
        match name {
            "pi" => return Float::checked_pi(p, m),
            "e" => return Float::checked_e(p, m),
            "ln2" => return Float::checked_ln2(p, m),
            "euler_gamma" => return Float::checked_euler_gamma(p, m),
            "catalan" => return Float::checked_catalan(p, m),
            _ => {}
        }
        self.require(b'(')?;
        let x = self.expr(0, depth + 1)?;
        if matches!(
            name,
            "agm"
                | "remainder"
                | "fmod"
                | "logaddexp"
                | "atan2pi"
                | "atan2"
                | "hypot"
                | "pow"
                | "fma"
        ) {
            self.require(b',')?;
            let y = self.expr(0, depth + 1)?;
            if name == "fma" {
                self.require(b',')?;
                let z = self.expr(0, depth + 1)?;
                self.require(b')')?;
                return x.checked_fma(&y, &z, p, m);
            }
            self.require(b')')?;
            return match name {
                "atan2pi" => x.checked_atan2pi(&y, p, m),
                "logaddexp" => x.checked_logaddexp(&y, p, m),
                "fmod" => x.checked_fmod(&y, p, m),
                "remainder" => x.checked_remainder(&y, p, m),
                "agm" => x.checked_agm(&y, p, m),
                "atan2" => x.checked_atan2(&y, p, m),
                "hypot" => x.checked_hypot(&y, p, m),
                _ => x.checked_pow(&y, p, m),
            };
        }
        self.require(b')')?;
        match name {
            "abs" => Ok(x.abs()),
            "cbrt" => x.checked_cbrt(p, m),
            "recip_sqrt" => x.checked_recip_sqrt(p, m),
            "exp10" => x.checked_exp10(p, m),
            "log10" => x.checked_log10(p, m),
            "sqrt" => x.checked_sqrt(p, m),
            "exp" => x.checked_exp(p, m),
            "exp2" => x.checked_exp2(p, m),
            "expm1" => x.checked_expm1(p, m),
            "exp2m1" => x.checked_exp2m1(p, m),
            "exp10m1" => x.checked_exp10m1(p, m),
            "exprel" => x.checked_exprel(p, m),
            "ln" => x.checked_ln(p, m),
            "log2" => x.checked_log2(p, m),
            "log1p" => x.checked_log1p(p, m),
            "log2p1" => x.checked_log2p1(p, m),
            "log10p1" => x.checked_log10p1(p, m),
            "log1pmx" => x.checked_log1pmx(p, m),
            "sigmoid" => x.checked_sigmoid(p, m),
            "softplus" => x.checked_softplus(p, m),
            "log_sigmoid" => x.checked_log_sigmoid(p, m),
            "logit" => x.checked_logit(p, m),
            "sin" => x.checked_sin(p, m),
            "cos" => x.checked_cos(p, m),
            "cosm1" => x.checked_cosm1(p, m),
            "tan" => x.checked_tan(p, m),
            "tanpi" => x.checked_tanpi(p, m),
            "asinpi" => x.checked_asinpi(p, m),
            "acospi" => x.checked_acospi(p, m),
            "atanpi" => x.checked_atanpi(p, m),
            "erfcx" => x.checked_erfcx(p, m),
            "log1mexp" => x.checked_log1mexp(p, m),
            "sinpi" => x.checked_sinpi(p, m),
            "sinc" => x.checked_sinc(p, m),
            "sincpi" => x.checked_sincpi(p, m),
            "cospi" => x.checked_cospi(p, m),
            "cospi_m1" => x.checked_cospi_m1(p, m),
            "asin" => x.checked_asin(p, m),
            "acos" => x.checked_acos(p, m),
            "atan" => x.checked_atan(p, m),
            "si" => x.checked_si(p, m),
            "ci" => x.checked_ci(p, m),
            "cin" => x.checked_cin(p, m),
            "shi" => x.checked_shi(p, m),
            "chi" => x.checked_chi(p, m),
            "ei" => x.checked_ei(p, m),
            "e1" => x.checked_e1(p, m),
            "fresnel_c" => x.checked_fresnel_c(p, m),
            "fresnel_s" => x.checked_fresnel_s(p, m),
            "coshm1" => x.checked_coshm1(p, m),
            "sinhc" => x.checked_sinhc(p, m),
            "tanhc" => x.checked_tanhc(p, m),
            "asinhc" => x.checked_asinhc(p, m),
            "sinh" => x.checked_sinh(p, m),
            "cosh" => x.checked_cosh(p, m),
            "tanh" => x.checked_tanh(p, m),
            "asinh" => x.checked_asinh(p, m),
            "acosh" => x.checked_acosh(p, m),
            "atanh" => x.checked_atanh(p, m),
            "erf" => x.checked_erf(p, m),
            "erfc" => x.checked_erfc(p, m),
            "gamma" => x.checked_gamma(p, m),
            "ln_gamma" => x.checked_ln_gamma(p, m),
            "zeta" => x.checked_riemann_zeta(p, m),
            _ => Err(Error::Parse),
        }
    }

    // Precedence climbing. A left-associative operator raises the minimum
    // precedence of its right operand. A power accepts another power.
    fn expr(&mut self, min: u8, depth: usize) -> Result<Float> {
        if depth > 64 {
            return Err(Error::ResourceLimit);
        }
        let mut value = match self.peek().ok_or(Error::Parse)? {
            b'(' => {
                self.s = &self.s[1..];
                let v = self.expr(0, depth + 1)?;
                self.require(b')')?;
                v
            }
            sign @ (b'+' | b'-') => {
                self.s = &self.s[1..];
                let v = self.expr(3, depth + 1)?;
                if sign == b'-' { v.neg() } else { v }
            }
            b'0'..=b'9' | b'.' => self.number()?,
            b'a'..=b'z' => self.named(depth)?,
            _ => return Err(Error::Parse),
        };
        while let Some(op) = self.peek() {
            let precedence = match op {
                b'+' | b'-' => 1,
                b'*' | b'/' => 2,
                b'^' => 4,
                _ => break,
            };
            if precedence < min {
                break;
            }
            self.s = &self.s[1..];
            let rhs = self.expr(precedence + u8::from(op != b'^'), depth + 1)?;
            let (p, m) = (self.p, self.mode);
            value = match op {
                b'+' => value.checked_add(&rhs, p, m)?,
                b'-' => value.checked_sub(&rhs, p, m)?,
                b'*' => value.checked_mul(&rhs, p, m)?,
                b'/' => value.checked_div(&rhs, p, m)?,
                _ => value.checked_pow(&rhs, p, m)?,
            };
        }
        Ok(value)
    }
}

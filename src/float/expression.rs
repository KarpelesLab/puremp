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
    /// Constants are `pi`, `e`, `ln2`, `euler_gamma` and `catalan`. Write
    /// their names without parentheses. See [`crate::RealFunction::ALL`]
    /// for the available functions and their parameter order. For example,
    /// `atan2(y, x)`, `polygamma(n, x)`, `hurwitz_zeta(s, a)` and
    /// `hypergeometric_2f1(a, b, c, x)`. Circular functions use radians
    /// except for names ending in `pi` and `cospi_m1`, which use half turns.
    /// Integer orders and discriminants must be integral after evaluation.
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
        let f = super::RealFunction::get(name).ok_or(Error::Parse)?;
        let n = f.parameters().len();
        if n == 0 {
            return f.evaluate(&[], self.p, self.mode);
        }
        self.require(b'(')?;
        let (p, m) = (self.p, self.mode);
        let x = self.expr(0, depth + 1)?;
        let mut next = || {
            self.require(b',')?;
            self.expr(0, depth + 1)
        };
        // Every supported arity fits on the stack. Check the closing
        // parenthesis before dispatching a potentially expensive call.
        match n {
            1 => {
                self.require(b')')?;
                f.evaluate(&[x], p, m)
            }
            2 => {
                let y = next()?;
                self.require(b')')?;
                f.evaluate(&[x, y], p, m)
            }
            3 => {
                let args = [x, next()?, next()?];
                self.require(b')')?;
                f.evaluate(&args, p, m)
            }
            4 => {
                let args = [x, next()?, next()?, next()?];
                self.require(b')')?;
                f.evaluate(&args, p, m)
            }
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

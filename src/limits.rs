//! Opt-in size limits for parsing and arithmetic.
//!
//! Set the input byte limit to bound parser work, including temporary digits
//! before cancellation. The bit limit applies to each integer magnitude,
//! including rational components and decimal coefficients. The precision
//! limit applies to binary precision in bits, and to decimal digits and the
//! absolute decimal exponent. All three bounds are inclusive.
//!
//! Arithmetic checks growth before large shifts, products or scale alignment.
//! A product or sum may use one extra bit to decide a boundary case. Algorithms
//! also need temporary storage, so these logical limits do not enforce a cap on
//! process memory or elapsed time. Ordinary operators bypass the limits.
//!
//! ```
//! use puremp::{Error, Int, Limits};
//! let limits = Limits::new(64, 256, 128);
//! let n = limits.parse_int("2")?;
//! assert_eq!(limits.pow(&n, 255)?, Int::ONE.mul_2k(255));
//! assert_eq!(limits.pow(&n, u64::MAX), Err(Error::ResourceLimit));
//! # Ok::<(), Error>(())
//! ```
#[cfg(feature = "decimal")]
use crate::{Decimal, Rounding};
use crate::{Error, Int, Result};

/// Per-call input, magnitude and precision budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Maximum length of an input string in bytes, including signs and separators.
    pub max_input_bytes: usize,
    /// Maximum number of magnitude bits in a single integer component.
    pub max_bits: u64,
    /// Maximum requested precision, decimal digit count or absolute decimal exponent.
    pub max_precision: u64,
}

fn require(ok: bool) -> Result<()> {
    ok.then_some(()).ok_or(Error::ResourceLimit)
}

fn bits(n: &Int) -> u64 {
    // Int::bit_len returns u32, which can wrap on very large inputs.
    let limbs = n.limbs();
    limbs.last().map_or(0, |top| {
        limbs.len() as u64 * 64 - u64::from(top.leading_zeros())
    })
}

impl Limits {
    /// Creates independent inclusive limits. Zero is a real limit in each field.
    pub const fn new(max_input_bytes: usize, max_bits: u64, max_precision: u64) -> Self {
        Self {
            max_input_bytes,
            max_bits,
            max_precision,
        }
    }

    /// Checks an output precision before starting a calculation. A precision of
    /// zero is treated as one, matching the arithmetic APIs.
    pub fn check_precision(&self, precision: u64) -> Result<()> {
        require(precision.max(1) <= self.max_precision)
    }

    /// Checks the magnitude of an existing integer.
    pub fn check_int(&self, n: &Int) -> Result<()> {
        require(bits(n) <= self.max_bits)
    }

    /// Parses a signed decimal integer.
    pub fn parse_int(&self, text: &str) -> Result<Int> {
        require(text.len() <= self.max_input_bytes)?;
        let n = text.parse()?;
        self.check_int(&n)?;
        Ok(n)
    }

    /// Parses a decimal, integer or fraction and checks both reduced components.
    #[cfg(feature = "rational")]
    pub fn parse_rational(&self, text: &str) -> Result<crate::Rational> {
        require(text.len() <= self.max_input_bytes)?;
        let r: crate::Rational = text.parse()?;
        self.check_int(r.numerator())?;
        self.check_int(r.denominator())?;
        Ok(r)
    }

    /// Parses [`crate::Float::to_exact_string`] output. Checks precision before
    /// normalization can allocate padding bits. The absolute normalized binary
    /// exponent must also fit within `max_bits`.
    #[cfg(feature = "float")]
    pub fn parse_float(&self, text: &str) -> Result<crate::Float> {
        require(text.len() <= self.max_input_bytes)?;
        let (_, precision) = text.rsplit_once('@').ok_or(Error::Parse)?;
        let p = precision.parse::<u64>().map_err(|_| Error::Parse)?.max(1);
        self.check_precision(p)?;
        require(p <= self.max_bits)?;
        let f = crate::Float::from_exact_string(text)?;
        if let Some(e) = f.exponent() {
            require(e.unsigned_abs() <= self.max_bits)?;
        }
        Ok(f)
    }

    /// Multiplies two bounded integers. At most one extra bit is needed
    /// to decide whether the exact product fits.
    pub fn mul(&self, a: &Int, b: &Int) -> Result<Int> {
        let (x, y) = (bits(a), bits(b));
        require(x <= self.max_bits && y <= self.max_bits)?;
        if x == 0 || y == 0 {
            return Ok(Int::ZERO);
        }
        require(x - 1 <= self.max_bits - y)?;
        let product = a.mul(b);
        self.check_int(&product)?;
        Ok(product)
    }

    /// Raises an integer to a nonnegative power, bounding intermediate products.
    pub fn pow(&self, base: &Int, mut exponent: u64) -> Result<Int> {
        self.check_int(base)?;
        if exponent == 0 {
            self.check_int(&Int::ONE)?;
            return Ok(Int::ONE);
        }
        if base.is_zero() {
            return Ok(Int::ZERO);
        }
        // Lower bound on the bit length, expressed without multiplication.
        require(bits(base) - 1 <= (self.max_bits - 1) / exponent)?;
        let mut result = Int::ONE;
        let mut power = base.clone();
        loop {
            if exponent & 1 != 0 {
                result = self.mul(&result, &power)?;
            }
            exponent >>= 1;
            if exponent == 0 {
                return Ok(result);
            }
            power = self.mul(&power, &power)?;
        }
    }

    /// Shifts left only if the shifted magnitude fits.
    pub fn shl(&self, n: &Int, shift: u64) -> Result<Int> {
        if n.is_zero() {
            return Ok(Int::ZERO);
        }
        require(shift <= self.max_bits && bits(n) <= self.max_bits - shift)?;
        Ok(n.mul_2k(shift))
    }
}

#[cfg(feature = "decimal")]
impl Limits {
    /// Checks a coefficient, its digit count and its exponent.
    pub fn check_decimal(&self, n: &Decimal) -> Result<()> {
        require(n.exponent().unsigned_abs() <= self.max_precision)?;
        self.check_int(n.coefficient())?;
        self.check_precision(n.precision())
    }

    /// Parses a decimal and rejects scales that exceed the precision budget.
    pub fn parse_decimal(&self, text: &str) -> Result<Decimal> {
        require(text.len() <= self.max_input_bytes)?;
        let d = text.parse()?;
        self.check_decimal(&d)?;
        Ok(d)
    }

    fn align(&self, n: &Decimal, exponent: i64) -> Result<Int> {
        self.check_decimal(n)?;
        if exponent >= n.exponent() || n.is_zero() {
            return Ok(n.coefficient().clone());
        }
        let gap = n.exponent().abs_diff(exponent);
        require(gap <= self.max_precision - n.precision())?;
        let scale = self.pow(&Int::from(10), gap)?;
        self.mul(n.coefficient(), &scale)
    }

    /// Adds decimals exactly, bounding both aligned coefficients before cancellation.
    pub fn add_decimal(&self, a: &Decimal, b: &Decimal) -> Result<Decimal> {
        let e = a.exponent().min(b.exponent());
        let n = self.align(a, e)?.add(&self.align(b, e)?);
        let result = Decimal::new(n, e);
        self.check_decimal(&result)?;
        Ok(result)
    }

    /// Rounds a decimal to a fixed exponent, limiting zero padding in advance.
    pub fn quantize(&self, n: &Decimal, exponent: i64, mode: Rounding) -> Result<Decimal> {
        require(exponent.unsigned_abs() <= self.max_precision)?;
        if exponent <= n.exponent() {
            return Ok(Decimal::new(self.align(n, exponent)?, exponent));
        }
        self.check_decimal(n)?;
        let result = n.checked_quantize(exponent, mode)?;
        self.check_decimal(&result)?;
        Ok(result)
    }
}

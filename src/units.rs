//! Exact quantities and dimensional analysis in the seven SI base dimensions.
//!
//! A [`Unit`] is a positive rational scale relative to the coherent SI unit.
//! A [`Quantity`] stores the value in SI, so equality and arithmetic do not
//! depend on the units chosen at input. Temperature units represent differences.
//! Absolute temperatures with an offset and conversions involving irrational
//! scales require an explicit conversion outside this module.
//!
//! ```
//! use puremp::{Error, Quantity, Rational, Unit};
//! let speed = Quantity::new(90, &"km/h".parse()?);
//! assert_eq!(speed.in_unit(&"m/s".parse()?)?, Rational::from(25));
//! let duration = Quantity::new(2, &"min".parse()?);
//! let distance = speed.checked_mul(&duration)?;
//! assert_eq!(distance.in_unit(&"km".parse()?)?, Rational::from(3));
//! assert_eq!(distance.checked_add(&duration), Err(Error::Domain));
//! # Ok::<(), Error>(())
//! ```
use crate::{Error, Rational, Result};
use core::{fmt, str::FromStr};

/// Integer powers of metre, kilogram, second, ampere, kelvin, mole and candela,
/// in that order. The all-zero vector is dimensionless.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Dimension(pub [i16; 7]);

impl Dimension {
    /// The identity of dimensional multiplication.
    pub const SCALAR: Self = Self([0; 7]);

    fn combine(self, other: Self, op: fn(i16, i16) -> Option<i16>) -> Result<Self> {
        let mut powers = self.0;
        for (power, b) in powers.iter_mut().zip(other.0) {
            *power = op(*power, b).ok_or(Error::Overflow)?;
        }
        Ok(Self(powers))
    }

    /// Adds the dimensional exponents of two factors.
    pub fn checked_mul(self, rhs: Self) -> Result<Self> {
        self.combine(rhs, i16::checked_add)
    }

    /// Subtracts the divisor's exponents.
    pub fn checked_div(self, rhs: Self) -> Result<Self> {
        self.combine(rhs, i16::checked_sub)
    }

    /// Raises a dimension to an integer power, checking each component.
    pub fn checked_pow(self, power: i16) -> Result<Self> {
        self.combine(Self([power; 7]), i16::checked_mul)
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for (name, power) in ["m", "kg", "s", "A", "K", "mol", "cd"]
            .into_iter()
            .zip(self.0)
        {
            if power == 0 {
                continue;
            }
            if !first {
                f.write_str("*")?;
            }
            first = false;
            f.write_str(name)?;
            if power != 1 {
                write!(f, "^{power}")?;
            }
        }
        if first { f.write_str("1") } else { Ok(()) }
    }
}

/// A multiplicative unit with an exact conversion to SI.
///
/// Parse products and quotients left to right, e.g. `"kg*m/s^2"` or
/// `"m*s^-1"`. Symbols are case-sensitive. An exponent applies to the
/// preceding unit. Whitespace is allowed around operators.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    dimension: Dimension,
    scale: Rational,
}

impl Unit {
    /// The dimensionless unit with scale one.
    pub const ONE: Self = Self::si(Dimension::SCALAR);

    /// The coherent unit of a dimension, with scale one.
    pub const fn si(dimension: Dimension) -> Self {
        Self {
            dimension,
            scale: Rational::ONE,
        }
    }

    /// Defines a unit with a positive scale in SI. Zero and negative scales
    /// give [`Error::Domain`].
    pub fn new(dimension: Dimension, scale: Rational) -> Result<Self> {
        if scale.signum() <= 0 {
            return Err(Error::Domain);
        }
        Ok(Self { dimension, scale })
    }

    /// Returns the physical dimension.
    pub fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Returns the SI value of one unit.
    pub fn scale(&self) -> &Rational {
        &self.scale
    }

    /// Multiplies unit scales and adds dimensional exponents.
    pub fn checked_mul(&self, rhs: &Self) -> Result<Self> {
        Ok(Self {
            dimension: self.dimension.checked_mul(rhs.dimension)?,
            scale: self.scale.mul(&rhs.scale),
        })
    }

    /// Divides unit scales and subtracts dimensional exponents.
    pub fn checked_div(&self, rhs: &Self) -> Result<Self> {
        Ok(Self {
            dimension: self.dimension.checked_div(rhs.dimension)?,
            scale: self.scale.div(&rhs.scale),
        })
    }

    /// Raises a unit to a signed power.
    pub fn checked_pow(&self, power: i16) -> Result<Self> {
        Ok(Self {
            dimension: self.dimension.checked_pow(power)?,
            scale: self.scale.pow(i32::from(power)),
        })
    }

    fn symbol(name: &str) -> Result<Self> {
        let (d, scale) = match name {
            "1" | "rad" => ([0; 7], "1"),
            "%" => ([0; 7], "1/100"),
            "m" => ([1, 0, 0, 0, 0, 0, 0], "1"),
            "cm" => ([1, 0, 0, 0, 0, 0, 0], "1/100"),
            "mm" => ([1, 0, 0, 0, 0, 0, 0], "1/1000"),
            "km" => ([1, 0, 0, 0, 0, 0, 0], "1000"),
            "in" => ([1, 0, 0, 0, 0, 0, 0], "127/5000"),
            "ft" => ([1, 0, 0, 0, 0, 0, 0], "381/1250"),
            "mi" => ([1, 0, 0, 0, 0, 0, 0], "201168/125"),
            "kg" => ([0, 1, 0, 0, 0, 0, 0], "1"),
            "g" => ([0, 1, 0, 0, 0, 0, 0], "1/1000"),
            "s" => ([0, 0, 1, 0, 0, 0, 0], "1"),
            "ms" => ([0, 0, 1, 0, 0, 0, 0], "1/1000"),
            "min" => ([0, 0, 1, 0, 0, 0, 0], "60"),
            "h" => ([0, 0, 1, 0, 0, 0, 0], "3600"),
            "A" => ([0, 0, 0, 1, 0, 0, 0], "1"),
            "K" => ([0, 0, 0, 0, 1, 0, 0], "1"),
            "mol" => ([0, 0, 0, 0, 0, 1, 0], "1"),
            "cd" => ([0, 0, 0, 0, 0, 0, 1], "1"),
            "Hz" => ([0, 0, -1, 0, 0, 0, 0], "1"),
            "N" => ([1, 1, -2, 0, 0, 0, 0], "1"),
            "Pa" => ([-1, 1, -2, 0, 0, 0, 0], "1"),
            "J" => ([2, 1, -2, 0, 0, 0, 0], "1"),
            "W" => ([2, 1, -3, 0, 0, 0, 0], "1"),
            "C" => ([0, 0, 1, 1, 0, 0, 0], "1"),
            "V" => ([2, 1, -3, -1, 0, 0, 0], "1"),
            "L" => ([3, 0, 0, 0, 0, 0, 0], "1/1000"),
            _ => return Err(Error::Parse),
        };
        Ok(Self {
            dimension: Dimension(d),
            scale: scale.parse()?,
        })
    }
}

impl FromStr for Unit {
    type Err = Error;
    fn from_str(mut s: &str) -> Result<Self> {
        let mut unit = Self::ONE;
        let mut divide = false;
        loop {
            let end = s.find(['*', '/']).unwrap_or(s.len());
            let factor = s[..end].trim();
            let value = if let Some((name, power)) = factor.split_once('^') {
                let n = power.trim().parse::<i16>().map_err(|_| Error::Parse)?;
                Self::symbol(name.trim())?.checked_pow(n)?
            } else {
                Self::symbol(factor)?
            };
            unit = if divide {
                unit.checked_div(&value)?
            } else {
                unit.checked_mul(&value)?
            };
            if end == s.len() {
                return Ok(unit);
            }
            divide = s.as_bytes()[end] == b'/';
            s = &s[end + 1..];
        }
    }
}

/// A rational value with a dimension. Arithmetic reports incompatible
/// dimensions as [`Error::Domain`] and exponent overflow as [`Error::Overflow`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantity {
    dimension: Dimension,
    value: Rational,
}

impl Quantity {
    /// Converts the input value to coherent SI exactly.
    pub fn new(value: impl Into<Rational>, unit: &Unit) -> Self {
        Self {
            dimension: unit.dimension,
            value: value.into().mul(&unit.scale),
        }
    }

    /// Returns the physical dimension.
    pub fn dimension(&self) -> Dimension {
        self.dimension
    }

    /// Returns the exact value in coherent SI.
    pub fn si_value(&self) -> &Rational {
        &self.value
    }

    fn compatible(&self, dimension: Dimension) -> Result<()> {
        if self.dimension == dimension {
            Ok(())
        } else {
            Err(Error::Domain)
        }
    }

    /// Converts to a unit of the same dimension.
    pub fn in_unit(&self, unit: &Unit) -> Result<Rational> {
        self.compatible(unit.dimension)?;
        Ok(self.value.div(&unit.scale))
    }

    /// Adds commensurate quantities.
    pub fn checked_add(&self, rhs: &Self) -> Result<Self> {
        self.compatible(rhs.dimension)?;
        Ok(Self {
            dimension: self.dimension,
            value: self.value.add(&rhs.value),
        })
    }

    /// Subtracts commensurate quantities.
    pub fn checked_sub(&self, rhs: &Self) -> Result<Self> {
        self.compatible(rhs.dimension)?;
        Ok(Self {
            dimension: self.dimension,
            value: self.value.sub(&rhs.value),
        })
    }

    /// Multiplies the values and combines their dimensions.
    pub fn checked_mul(&self, rhs: &Self) -> Result<Self> {
        Ok(Self {
            dimension: self.dimension.checked_mul(rhs.dimension)?,
            value: self.value.mul(&rhs.value),
        })
    }

    /// Divides by a nonzero quantity and combines dimensions.
    pub fn checked_div(&self, rhs: &Self) -> Result<Self> {
        Ok(Self {
            dimension: self.dimension.checked_div(rhs.dimension)?,
            value: self.value.checked_div(&rhs.value)?,
        })
    }

    /// Raises the value and unit to a signed integer power.
    pub fn checked_pow(&self, power: i16) -> Result<Self> {
        Ok(Self {
            dimension: self.dimension.checked_pow(power)?,
            value: self.value.checked_pow(i32::from(power))?,
        })
    }
}

impl fmt::Display for Quantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.value.fmt(f)?;
        if self.dimension != Dimension::SCALAR {
            write!(f, " {}", self.dimension)?;
        }
        Ok(())
    }
}

//! Compact decimal notation without expanding the stored exponent.

use super::{Decimal, Rounding};
use alloc::string::String;
use core::fmt::{self, Write};

impl Decimal {
    /// Scientific notation with one digit before the point and a lowercase
    /// `e`. The coefficient's trailing zeros are preserved.
    ///
    /// ```
    /// use puremp::Decimal;
    /// let x: Decimal = "-0.0012300".parse().unwrap();
    /// assert_eq!(x.to_scientific_string(), "-1.2300e-3");
    /// assert_eq!(format!("{x:.2E}"), "-1.23E-3");
    /// ```
    pub fn to_scientific_string(&self) -> String {
        alloc::format!("{self:e}")
    }

    /// Engineering notation, with an exponent divisible by three. The
    /// mantissa has one to three integer digits and may need extra zeros.
    ///
    /// ```
    /// use puremp::Decimal;
    /// let x: Decimal = "0.00012".parse().unwrap();
    /// assert_eq!(x.to_engineering_string(), "120e-6");
    /// ```
    pub fn to_engineering_string(&self) -> String {
        if self.is_zero() {
            // Choose the multiple of three above the stored exponent to
            // express the scale with fractional zeros, e.g. 0.00e0.
            let exp = i128::from(self.exp);
            let places = (-exp).rem_euclid(3);
            let zero = ["0", "0.0", "0.00"][places as usize];
            return alloc::format!("{zero}e{}", exp + places);
        }
        let mut text = self.exponential(true, 'e', None);
        if self.coeff.is_negative() {
            text.insert(0, '-');
        }
        text
    }

    // Format only the magnitude. Work at exponent zero while rounding so a
    // carry out of a coefficient at i64::MAX does not overflow.
    fn exponential(&self, engineering: bool, marker: char, places: Option<usize>) -> String {
        let mut exp = i128::from(self.exp);
        let mut digits = if let Some(n) = places.and_then(|p| u32::try_from(p).ok()) {
            let rounded = Self::from_int(self.coeff.abs())
                .round_to_digits(n.saturating_add(1), Rounding::HalfEven);
            exp += i128::from(rounded.exp);
            rounded.coeff.decimal_digits(&mut [0; 20]).into_owned()
        } else {
            self.coeff.decimal_digits(&mut [0; 20]).into_owned()
        };
        exp += digits.len() as i128 - 1;
        let offset = if engineering { exp.rem_euclid(3) } else { 0 };
        let point = 1 + offset as usize;
        exp -= offset;
        if point < digits.len() {
            digits.insert(point, '.');
        } else {
            for _ in digits.len()..point {
                digits.push('0');
            }
            if places.is_some_and(|n| n > 0) {
                digits.push('.');
            }
        }
        if let Some(n) = places {
            let fractional = digits.len().saturating_sub(point + 1);
            for _ in fractional..n {
                digits.push('0');
            }
        }
        write!(digits, "{marker}{exp}").expect("writing to a string");
        digits
    }
}

/// Scientific notation. An explicit precision gives the number of digits
/// after the point, rounded to nearest with ties to even.
impl fmt::LowerExp for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let magnitude = self.exponential(false, 'e', f.precision());
        f.pad_integral(!self.coeff.is_negative(), "", &magnitude)
    }
}

impl fmt::UpperExp for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let magnitude = self.exponential(false, 'E', f.precision());
        f.pad_integral(!self.coeff.is_negative(), "", &magnitude)
    }
}

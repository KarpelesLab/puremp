//! Truncated decimal and hexadecimal expansions of π.

use super::{Float, RoundingMode::TowardNegative};
use crate::{Error, Nat, Result};
use alloc::string::String;

mod bbp;

impl Float {
    /// The decimal expansion of π, truncated after exactly `places`
    /// fractional digits. Returns `"3"` at zero places. The result includes
    /// the decimal point for every positive count. The last digit is certified.
    ///
    /// Returns [`Error::ResourceLimit`] above 2²⁴ places or if 4096
    /// additional binary digits cannot resolve a decimal boundary.
    ///
    /// ```
    /// use puremp::Float;
    /// assert_eq!(Float::pi_digits(6)?, "3.141592");
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn pi_digits(places: u32) -> Result<String> {
        decimal(places, |p| Self::checked_pi(p, TowardNegative))
    }

    /// Like [`Self::pi_digits`], using parallel π evaluation for large inputs.
    #[cfg(feature = "parallel")]
    pub fn pi_digits_parallel(places: u32) -> Result<String> {
        decimal(places, |p| Self::checked_pi_parallel(p, TowardNegative))
    }

    /// The lowercase hexadecimal expansion of π, truncated after exactly
    /// `places` fractional digits. Accepts zero through 2²⁴ places.
    ///
    /// ```
    /// use puremp::Float;
    /// assert_eq!(Float::pi_hex_digits(8)?, "3.243f6a88");
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn pi_hex_digits(places: u32) -> Result<String> {
        check_places(places)?;
        // π is in [2, 4). Its downward-rounded (2 + 4n)-bit
        // significand is exactly floor(π * 16^n).
        let lo = Self::checked_pi(2 + 4 * u64::from(places), TowardNegative)?;
        Ok(render(lo.significand().unwrap(), 16, places))
    }
}

fn check_places(places: u32) -> Result<()> {
    if places > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

fn render(n: &Nat, radix: u32, places: u32) -> String {
    let mut out = n.to_radix_string(radix);
    debug_assert_eq!(out.len(), places as usize + 1);
    if places != 0 {
        out.insert(1, '.');
    }
    out
}

fn decimal(places: u32, pi_down: impl Fn(u64) -> Result<Float>) -> Result<String> {
    check_places(places)?;
    let n = u64::from(places);
    let scale = Nat::from_u64(5).pow(n);
    // 3.32193 > log₂(10). The estimate just chooses the starting
    // precision. Correctness depends only on agreement of the two floors.
    let bits = (332193 * n).div_ceil(100000);
    let mut extra = 24;
    loop {
        let x = pi_down(2 + bits + extra)?;
        // s ≤ π 2^(bits+extra) < s+1. Multiply the endpoints by
        // 5^n once and absorb the other factor of 10^n into a shift.
        let product = x.significand().unwrap().mul(&scale);
        let shift = bits + extra - n;
        let lo = product.shr(shift);
        if lo == product.add(&scale).shr(shift) {
            return Ok(render(&lo, 10, places));
        }
        if extra == 4096 {
            return Err(Error::ResourceLimit);
        }
        extra = (extra * 2).min(4096);
    }
}

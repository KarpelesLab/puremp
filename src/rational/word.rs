//! Form and reduce small products in u128. Addition can also accommodate
//! two-limb numerators when the scaled terms and sum still fit in u128.

use super::{Int, Rational};
use crate::nat::u64_gcd;

// For positive x and y return (x/g, y/g, g), where g = gcd(x,y).
#[inline]
fn cancel(x: u64, y: u64) -> (u64, u64, u64) {
    if x == y {
        return (1, 1, x);
    }
    if x == 1 || y == 1 {
        return (x, y, 1);
    }
    if x.is_power_of_two() || y.is_power_of_two() {
        let k = (x | y).trailing_zeros();
        return (x >> k, y >> k, 1 << k);
    }
    let g = gcd(x, y);
    if g == 1 { (x, y, 1) } else { (x / g, y / g, g) }
}

// Shorten a very unbalanced binary gcd with one remainder.
#[inline]
pub(super) fn gcd(x: u64, y: u64) -> u64 {
    if x == 0 || y == 0 {
        x | y
    } else if x >> 16 > y {
        u64_gcd(x % y, y)
    } else if y >> 16 > x {
        u64_gcd(x, y % x)
    } else {
        u64_gcd(x, y)
    }
}

impl Rational {
    #[inline]
    fn words(&self) -> Option<(u64, u64)> {
        match (self.num.limbs(), self.den.limbs()) {
            ([n], [d]) => Some((*n, *d)),
            _ => None,
        }
    }

    #[inline]
    fn from_reduced_words(negative: bool, n: u128, d: u128) -> Self {
        let num = Int::from_u128(n);
        Self {
            num: if negative { -num } else { num },
            den: Int::from_u128(d),
        }
    }

    #[inline]
    pub(super) fn sum_words(&self, rhs: &Self, sub: bool) -> Option<Self> {
        let (&[b], &[d]) = (self.den.limbs(), rhs.den.limbs()) else {
            return None;
        };
        let (a, c) = (self.num.limbs(), rhs.num.limbs());
        if a.len() > 2 || c.len() > 2 {
            return None;
        }
        let cross = |n: &[u64], factor: u64| match *n {
            [word] => Some(u128::from(word) * u128::from(factor)),
            [lo, hi] => ((u128::from(hi) << 64) | u128::from(lo)).checked_mul(u128::from(factor)),
            _ => None,
        };
        let (b1, d1, g) = cancel(b, d);
        let ad = cross(a, d1)?;
        let cb = cross(c, b1)?;
        let neg = self.is_negative();
        let (n, negative) = if neg == (rhs.is_negative() ^ sub) {
            // Two full products can need a 129th bit. Fall back to Int then.
            (ad.checked_add(cb)?, neg)
        } else if ad >= cb {
            (ad - cb, neg)
        } else {
            (cb - ad, !neg)
        };
        let d = u128::from(b) * u128::from(d1);
        // As for the general sum, only factors of g can still cancel.
        if g == 1 {
            return Some(Self::from_reduced_words(negative, n, d));
        }
        if g.is_power_of_two() {
            let k = g.trailing_zeros().min(n.trailing_zeros());
            return Some(Self::from_reduced_words(negative, n >> k, d >> k));
        }
        let word = u64::try_from(n).unwrap_or_else(|_| (n % u128::from(g)) as u64);
        let h = u128::from(gcd(word, g));
        Some(if h == 1 {
            Self::from_reduced_words(negative, n, d)
        } else {
            Self::from_reduced_words(negative, n / h, d / h)
        })
    }

    #[inline]
    pub(super) fn product_words(&self, rhs: &Self, div: bool) -> Option<Self> {
        let (a, b) = self.words()?;
        let (c, d) = rhs.words()?;
        let (c, d) = if div { (d, c) } else { (c, d) };
        let (a, d, _) = cancel(a, d);
        let (c, b, _) = cancel(c, b);
        Some(Self::from_reduced_words(
            self.is_negative() ^ rhs.is_negative(),
            u128::from(a) * u128::from(c),
            u128::from(b) * u128::from(d),
        ))
    }
}

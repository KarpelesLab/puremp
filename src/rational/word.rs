//! Arithmetic over single-limb denominators. Keep scaled terms in u128
//! when possible and use word divisors for larger numerators.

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

#[inline]
fn scaled_magnitude(n: &[u64], factor: u64) -> Option<u128> {
    match *n {
        [word] => Some(u128::from(word) * u128::from(factor)),
        [lo, hi] => ((u128::from(hi) << 64) | u128::from(lo)).checked_mul(u128::from(factor)),
        _ => None,
    }
}

// Reduce short magnitudes without dividing one limb at a time.
#[inline]
fn gcd_limb(x: &Int, d: u64) -> u64 {
    let r = match *x.limbs() {
        [a] => return gcd(a, d),
        [lo, hi] => (((u128::from(hi) << 64) | u128::from(lo)) % u128::from(d)) as u64,
        [a, b, c, ref rest @ ..] if rest.len() <= 2 && d <= 1 << 31 => {
            // With r = 2^64 mod d and s = r² mod d, the limb weights
            // 1, r, r², rs, s² sum to less than 3d² <= 2^64. Their dot
            // product with five words fits in u128.
            let r = d.wrapping_neg() % d;
            let r2 = r * r;
            let mut acc =
                u128::from(a) + u128::from(b) * u128::from(r) + u128::from(c) * u128::from(r2);
            if let &[e, ref tail @ ..] = rest {
                let s = r2 % d;
                acc += u128::from(e) * u128::from(r * s);
                if let &[f] = tail {
                    acc += u128::from(f) * u128::from(s * s);
                }
            }
            (acc % u128::from(d)) as u64
        }
        _ => x.magnitude_ref().rem_small(d),
    };
    u64_gcd(r, d)
}

impl Rational {
    // g is the complete common divisor and divides the word denominator.
    #[inline]
    fn reduce_limb(num: Int, den: u64, g: u64) -> Self {
        if g == 1 {
            Self {
                num,
                den: Int::from_u64(den),
            }
        } else {
            Self {
                num: num.div_exact(&Int::from_u64(g)),
                den: Int::from_u64(den / g),
            }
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
            // A common denominator remains small even when accumulating
            // products with large numerators. Keep dyadic sums on their
            // existing shift path.
            if b == d && !b.is_power_of_two() {
                let num = if sub {
                    self.num.sub(&rhs.num)
                } else {
                    self.num.add(&rhs.num)
                };
                if num.is_zero() {
                    return Some(Self::ZERO);
                }
                let g = gcd_limb(&num, b);
                return Some(Self::reduce_limb(num, b, g));
            }
            return None;
        }
        let (b1, d1, g) = cancel(b, d);
        let ad = scaled_magnitude(a, d1)?;
        let cb = scaled_magnitude(c, b1)?;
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
        let (&[b], &[d]) = (self.den.limbs(), rhs.den.limbs()) else {
            return None;
        };
        let (a, c) = (self.num.limbs(), rhs.num.limbs());
        if let (&[a], &[c]) = (a, c) {
            let (c, d) = if div { (d, c) } else { (c, d) };
            let (a, d, _) = cancel(a, d);
            let (c, b, _) = cancel(c, b);
            return Some(Self::from_reduced_words(
                self.is_negative() ^ rhs.is_negative(),
                u128::from(a) * u128::from(c),
                u128::from(b) * u128::from(d),
            ));
        }
        if b == d || b == 1 || d == 1 || (b.is_power_of_two() && d.is_power_of_two()) {
            return None;
        }
        let wide = a.len() > 2 || c.len() > 2;
        if div {
            if wide {
                return None;
            }
            // After cancelling b against d, only factors shared by a and
            // c can cancel. Avoid materializing either scaled product.
            let (b, d, _) = cancel(b, d);
            let ad = scaled_magnitude(a, d)?;
            let cb = scaled_magnitude(c, b)?;
            let g = self.num.gcd(&rhs.num).to_u128()?;
            return Some(Self::from_reduced_words(
                self.is_negative() ^ rhs.is_negative(),
                ad / g,
                cb / g,
            ));
        }

        // For reduced inputs gcd(ac, bd) = gcd(a, d) · gcd(c, b).
        // Both divisors and their product fit whenever bd fits.
        let den = b.checked_mul(d)?;
        let g1 = gcd_limb(&self.num, d);
        let g2 = gcd_limb(&rhs.num, b);
        let g = g1 * g2;
        if g == 1 || !wide {
            return Some(Self::reduce_limb(self.num.mul(&rhs.num), den, g));
        }
        // Preserve cross-cancellation before multiplying wide operands.
        let num = Self::div_by_gcd(&self.num, &Int::from_u64(g1))
            .mul(&Self::div_by_gcd(&rhs.num, &Int::from_u64(g2)));
        Some(Self {
            num,
            den: Int::from_u64(den / g),
        })
    }
}

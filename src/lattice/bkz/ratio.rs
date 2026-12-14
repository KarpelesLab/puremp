//! Convert a Gram ratio from the leading limbs when they determine
//! the same rounded quotient as the full integer calculation.
use crate::Int;

// The exact magnitude is (word + tail) * 2^(bits-64), 0 <= tail < 1
// for an integer, or < 5 for a product. The word always has its top bit set.
struct Head {
    word: u64,
    bits: i64,
}

impl Head {
    fn new(x: &Int) -> Self {
        let limbs = x.limbs();
        let n = limbs.len();
        let high = limbs[n - 1];
        let shift = high.leading_zeros();
        let mut word = high << shift;
        if shift != 0 && n > 1 {
            word |= limbs[n - 2] >> (64 - shift);
        }
        Self {
            word,
            bits: n as i64 * 64 - i64::from(shift),
        }
    }

    fn product(a: &Int, b: &Int) -> Option<Self> {
        let a = Self::new(a);
        let b = Self::new(b);
        let p = u128::from(a.word) * u128::from(b.word);
        let short = i64::from(p >> 127 == 0);
        let word = (p >> (64 - short)) as u64;
        // Missing cross terms contribute < 2^65 before a shift by at
        // least 63. Truncation costs < 1 more. Retry if the true product
        // might have an extra bit, changing the quotient's scale.
        word.checked_add(5)?;
        Some(Self {
            word,
            bits: a.bits + b.bits - short,
        })
    }

    fn ratio(&self, den: &Self, error: u64) -> Option<f64> {
        let q = ((u128::from(self.word) << 63) / u128::from(den.word)) as u64;
        // In units of 2^-63, a missing numerator tail contributes less
        // than its size. A missing denominator tail contributes less than
        // twice its size, with opposite sign. Allow another unit for
        // truncating the quotient. The reference uses two more bits.
        let lo = (q - error) as f64;
        let hi = q.checked_add(error)? as f64;
        (lo == hi).then(|| ldexp(lo * 4.0, self.bits - den.bits - 65))
    }
}

/// `num/den` (`den > 0`) as an `f64`, with relative error ≲ 2^-52 and no
/// intermediate overflow; `±∞`/`0` only when the true value is out of range.
pub(in crate::lattice) fn ratio_f64(num: &Int, den: &Int) -> f64 {
    if num.is_zero() {
        return 0.0;
    }
    if let Some(value) = Head::new(num).ratio(&Head::new(den), 3) {
        return if num.is_negative() { -value } else { value };
    }
    full(num, den)
}

/// All four inputs are strictly positive Gram determinants.
pub(super) fn product_ratio(a: &Int, b: &Int, c: &Int, d: &Int) -> f64 {
    if let Some(num) = Head::product(a, b)
        && let Some(den) = Head::product(c, d)
        && let Some(value) = num.ratio(&den, 11)
    {
        return value;
    }
    full(&a.mul(b), &c.mul(d))
}

fn full(num: &Int, den: &Int) -> f64 {
    let e = i64::from(num.bit_len()) - i64::from(den.bit_len());
    let s = 65 - e; // quotient lands in [2^64, 2^66)
    let q = if s >= 0 {
        num.mul_2k(s as u64).div_trunc(den)
    } else {
        num.div_trunc(&den.mul_2k(s.unsigned_abs()))
    };
    ldexp(q.to_f64(), -s)
}

/// `x·2^e` without `f64::powi` (unavailable in `core`).
fn ldexp(mut x: f64, mut e: i64) -> f64 {
    let pow2 = |k: i64| f64::from_bits(((k + 1023) as u64) << 52); // −1022 ≤ k ≤ 1023
    while e > 1000 && x.is_finite() && x != 0.0 {
        x *= pow2(1000);
        e -= 1000;
    }
    while e < -1000 && x != 0.0 {
        x *= pow2(-1000);
        e += 1000;
    }
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    x * pow2(e.clamp(-1000, 1000))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Nat, SeedRng};

    #[test]
    fn same_bits_as_full_quotients() {
        let mut rng = SeedRng::new(0x315fa);
        let mut draw = |n| Int::from(Nat::random_bits(n, &mut rng)).add_u64(1);
        for i in 0..1500u64 {
            let a = draw(i * 3);
            let b = draw(i * 2 + 1);
            let c = draw(i * 7 % 2511);
            let d = draw(i * 11 % 3139);
            let want = full(&a, &c);
            assert_eq!(ratio_f64(&a, &c).to_bits(), want.to_bits());
            assert_eq!(ratio_f64(&a.neg(), &c).to_bits(), (-want).to_bits());
            assert_eq!(
                product_ratio(&a, &b, &c, &d).to_bits(),
                full(&a.mul(&b), &c.mul(&d)).to_bits()
            );
        }
    }

    #[test]
    fn rounding_boundaries_and_uncertain_product_width() {
        for n in [64, 65, 128, 1024, 4096] {
            let den = Int::ONE.mul_2k(n);
            let mid = den.add(&Int::ONE.mul_2k(n - 53));
            let near = den.sub(&Int::ONE);
            for base in [mid, near.clone(), den.clone()] {
                for i in -8..=8 {
                    let v = base.add(&Int::from(i));
                    assert_eq!(ratio_f64(&v, &den), full(&v, &den));
                    assert_eq!(
                        product_ratio(&near, &v, &den, &den),
                        full(&near.mul(&v), &den.square())
                    );
                }
            }
        }
    }
}

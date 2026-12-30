//! Classical level-one Hecke operators and the eigenvalues of Δ.

use super::{
    MAX_LIMBS, MAX_ORDER, MAX_WEIGHT, QExpansion, charge_rational, check_order, check_range,
};
use crate::{Error, Int, Rational, Result, lfunctions::EulerFactor};
use alloc::{vec, vec::Vec};

pub(super) fn index(m: usize) -> Result<i32> {
    if m == 0 {
        return Err(Error::Domain);
    }
    check_order(m)?;
    Ok(m as i32)
}

fn exponent(x: i64) -> Result<i32> {
    if x.unsigned_abs() > MAX_ORDER as u64 {
        return Err(Error::ResourceLimit);
    }
    Ok(x as i32)
}

fn ceil(x: i32, d: i32) -> i32 {
    -(-x).div_euclid(d)
}

impl QExpansion {
    /// The Uₘ operator, which takes the coefficient at m·n to exponent n.
    /// Requires 1 ≤ m ≤ 65,536.
    pub fn u_operator(&self, m: usize) -> Result<Self> {
        let m = index(m)?;
        let through = self.through().div_euclid(m);
        let first = ceil(self.first, m).min(through);
        Self::tabulate(first, through, |n| {
            self.coefficient(n * m).cloned().unwrap_or(Rational::ZERO)
        })
    }

    /// The Vₘ operator, substituting qᵐ for q. The known zeros before the
    /// next multiple of m are included. Requires 1 ≤ m ≤ 65,536.
    pub fn v_operator(&self, m: usize) -> Result<Self> {
        let m = index(m)?;
        let first = exponent(i64::from(self.first) * i64::from(m))?;
        let through = exponent(i64::from(self.through() + 1) * i64::from(m) - 1)?;
        Self::tabulate(first, through, |n| {
            if n % m == 0 {
                self.coefficients[(n / m - self.first) as usize].clone()
            } else {
                Rational::ZERO
            }
        })
    }

    /// Normalized level-one Hecke operator Tₘ at weight k. The coefficient
    /// at n is `∑_{d | gcd(m,n)} d^(k−1) a(mn/d²)`, including n = 0 and
    /// negative n. At weight zero the normalization uses exact fractions.
    ///
    /// This applies the formal coefficient formula without testing
    /// modularity. Requires 1 ≤ m ≤ 65,536 and 0 ≤ k ≤ 512.
    pub fn hecke(&self, weight: u32, m: usize) -> Result<Self> {
        let m = index(m)?;
        if weight > MAX_WEIGHT {
            return Err(Error::ResourceLimit);
        }
        // Each summand is d^(k−1) V_d U_{m/d}. A pole of order r grows
        // to order m·r. The first unknown term is governed by d = 1 on
        // the nonnegative side and by d = m for a negative upper bound.
        let through = if self.through() < 0 {
            exponent(i64::from(self.through() + 1) * i64::from(m) - 1)?
        } else {
            self.through() / m
        };
        let first = if self.first < 0 {
            exponent(i64::from(self.first) * i64::from(m))?
        } else {
            ceil(self.first, m).min(through)
        };
        check_range(first, through)?;
        let mut coefficients = vec![Rational::ZERO; (through - first + 1) as usize];
        let mut remaining = MAX_LIMBS - coefficients.len();
        for d in 1..=m {
            if m % d != 0 {
                continue;
            }
            let stride = m / d;
            let lo = ceil(self.first, stride).max(ceil(first, d));
            let hi = self.through().div_euclid(stride).min(through.div_euclid(d));
            if lo > hi {
                continue;
            }
            let scale = Rational::from(i64::from(d)).pow(weight as i32 - 1);
            for j in lo..=hi {
                let a = &self.coefficients[(j * stride - self.first) as usize];
                if a.is_zero() {
                    continue;
                }
                let b = &mut coefficients[(j * d - first) as usize];
                remaining += b.numerator().limbs().len() + b.denominator().limbs().len();
                if d == 1 {
                    *b = a.clone();
                } else {
                    b.addmul(a, &scale);
                }
                charge_rational(&mut remaining, b)?;
            }
        }
        Ok(Self {
            first,
            coefficients,
        })
    }
}

impl EulerFactor {
    /// Local factor of a normalized level-one eigenform at a prime p,
    /// with denominator `1 − a_p X + p^(k−1) X²`. The supplied eigenvalue
    /// is integral. Requires a positive weight k ≤ 512.
    pub fn hecke(weight: u32, p: usize, eigenvalue: Int) -> Result<Self> {
        if weight == 0 || !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        if weight > MAX_WEIGHT {
            return Err(Error::ResourceLimit);
        }
        eigenfactor(weight, p, eigenvalue)
    }

    /// Ramanujan's local factor at a prime p up to 65,536. For many primes,
    /// compute [`crate::lfunctions::DirichletSeries::ramanujan_tau`] once and pass each
    /// prime coefficient to [`Self::hecke`] with weight 12.
    pub fn ramanujan(p: usize) -> Result<Self> {
        check_order(p)?;
        if !Int::from(p).is_prime_bpsw() {
            return Err(Error::Domain);
        }
        eigenfactor(12, p, tau_prime(p))
    }
}

fn eigenfactor(weight: u32, p: usize, a: Int) -> Result<EulerFactor> {
    let quadratic = Int::from(p).pow(u64::from(weight - 1));
    EulerFactor::new(vec![Int::ONE, -a, quadratic])
}

// At very small indices, even constructing the trace formula dominates
// the work. Compute q ∏(1−q^m)^24 modulo q^17 once at compile time.
const INITIAL_TAU: [i64; 17] = {
    let mut values = [0; 17];
    values[1] = 1;
    let mut m = 1;
    while m < 16 {
        let mut power = 0;
        while power < 24 {
            let mut n = 16;
            while n > m {
                values[n] -= values[n - m];
                n -= 1;
            }
            power += 1;
        }
        m += 1;
    }
    values
};

// Δ spans the weight-12 cusp space, so τ(p) = Tr(T_p).
fn tau_prime(p: usize) -> Int {
    INITIAL_TAU
        .get(p)
        .copied()
        .map(Int::from)
        .unwrap_or_else(|| super::cusp::trace_at(12, p))
}

/// Coefficient τ(n) of the modular discriminant, including τ(0) = 0.
/// Uses multiplicativity and Hecke recurrences, so n can exceed the
/// table bound when all of its prime divisors are at most 65,536.
/// A larger prime divisor gives [`Error::ResourceLimit`].
pub fn ramanujan_tau(n: usize) -> Result<Int> {
    if let Some(&value) = INITIAL_TAU.get(n) {
        return Ok(Int::from(value));
    }
    let factors = prime_powers(n)?;
    let mut value = Int::ONE;
    for (p, e) in factors {
        let prime = tau_prime(p);
        let term = if e == 1 {
            prime
        } else {
            // Only two consecutive prime powers are needed at a time.
            let q = Int::from(p).pow(11);
            let (mut prev, mut curr) = (Int::ONE, prime.clone());
            for _ in 1..e {
                let mut next = prime.mul(&curr);
                next.submul(&q, &prev);
                (prev, curr) = (curr, next);
            }
            curr
        };
        value = if value.is_one() {
            term
        } else {
            value.mul(&term)
        };
    }
    Ok(value)
}

// Split off powers of small primes. The remaining cofactor may be
// composite if all its prime factors are larger than MAX_ORDER.
pub(super) fn split_prime_powers(mut n: usize) -> (Vec<(usize, usize)>, usize) {
    let mut factors = Vec::new();
    for p in 2..=MAX_ORDER {
        if p > n / p {
            break;
        }
        let mut e = 0;
        while n.is_multiple_of(p) {
            n /= p;
            e += 1;
        }
        if e != 0 {
            factors.push((p, e));
        }
    }
    (factors, n)
}

pub(super) fn prime_powers(n: usize) -> Result<Vec<(usize, usize)>> {
    let (mut factors, n) = split_prime_powers(n);
    check_order(n)?;
    if n > 1 {
        factors.push((n, 1));
    }
    Ok(factors)
}

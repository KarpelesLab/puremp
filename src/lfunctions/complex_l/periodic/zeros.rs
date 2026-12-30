//! Recognize exact zeros at integers when a coefficient depends only
//! on gcd(n,q). Treat the real and imaginary sequences separately.
use super::{Int, PeriodicDirichletSeries, Rational, primes};
use crate::{Float, RoundingMode};
use alloc::vec::Vec;

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn valuation(mut d: usize, p: usize) -> i64 {
    let mut v = 0;
    while d.is_multiple_of(p) {
        d /= p;
        v += 1;
    }
    v
}

// By divisor inversion a(n)=Σ_{d|gcd(n,q)} b(d). It follows that
// F(s)=ζ(s)P(s), with P(s)=Σ_{d|q} b(d)d^(−s). Detect the vanishing
// of P and its derivatives by collecting coefficients of ln p or
// ln p ln r. For the quadratic terms this is only a sufficient test.
fn zeros(q: usize, a: impl Fn(usize) -> Rational, k: i64) -> [bool; 2] {
    let mut coefficients: Vec<(usize, Rational)> = Vec::new();
    let mut budget = 65536u64;
    for j in 1..=q {
        if !q.is_multiple_of(j) {
            if a(j) != a(gcd(j, q)) {
                return [false; 2];
            }
            continue;
        }
        let mut c = a(j);
        let size = u64::from(c.numerator().bit_len()) + u64::from(c.denominator().bit_len());
        if size > budget {
            return [false; 2];
        }
        budget -= size;
        for (d, b) in &coefficients {
            if j.is_multiple_of(*d) {
                c = c.sub(b);
            }
        }
        if !c.is_zero() {
            coefficients.push((j, c));
        }
    }
    if coefficients.is_empty() {
        return [true; 2];
    }
    for (d, b) in &mut coefficients {
        let n = Rational::from(Int::from(*d).pow(k.unsigned_abs()));
        *b = if k >= 0 { b.div(&n) } else { b.mul(&n) };
    }
    let moment = |p: Option<usize>, r: Option<usize>| {
        let mut total = Rational::ZERO;
        for (d, c) in &coefficients {
            let w = p.map_or(1, |p| valuation(*d, p)) * r.map_or(1, |r| valuation(*d, r));
            if w != 0 {
                total = total.add(&c.mul(&Rational::from(w)));
            }
        }
        total.is_zero()
    };
    if !moment(None, None) {
        return [false; 2];
    }
    if k < 0 && k % 2 == 0 {
        return [true; 2];
    } // ζ has its own zero.
    let prime = primes(q);
    let first = prime.iter().all(|&p| moment(Some(p), None));
    if k != 1 {
        return [true, first];
    }
    // At 1, multiplying by ζ removes one order of vanishing.
    let second = first
        && prime
            .iter()
            .enumerate()
            .all(|(i, &p)| prime[..=i].iter().all(|&r| moment(Some(p), Some(r))));
    [first, second]
}

impl PeriodicDirichletSeries {
    pub(super) fn exact_zeros(
        &self,
        k: i64,
        regular: bool,
        p: u64,
        mode: RoundingMode,
    ) -> [[Option<Float>; 2]; 2] {
        let mut exact = [[None, None], [None, None]];
        for imaginary in [false, true] {
            let coord = |j: usize| {
                let c = &self.coefficients[j - 1];
                if imaginary {
                    c.im.clone()
                } else {
                    c.re.clone()
                }
            };
            let residue = if imaginary {
                &self.residue.im
            } else {
                &self.residue.re
            };
            let [value, slope] = zeros(self.period(), coord, k);
            if !value {
                continue;
            }
            let x = Rational::from(k - 1);
            let ordinary = !regular || residue.is_zero();
            let a = if ordinary {
                Rational::ZERO
            } else {
                residue.div(&x).neg()
            };
            exact[0][usize::from(imaginary)] = Some(Float::from_rational(&a, p, mode));
            if slope {
                let b = if ordinary {
                    Rational::ZERO
                } else {
                    a.div(&x).neg()
                };
                exact[1][usize::from(imaginary)] = Some(Float::from_rational(&b, p, mode));
            }
        }
        exact
    }
}

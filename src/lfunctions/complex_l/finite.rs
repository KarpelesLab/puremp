//! Evaluation of finite Dirichlet polynomials. The ordinary sum takes
//! powers of primes and caches those through √N. Tiny arguments can
//! use a separate expansion in logarithmic moments.
use super::{
    B, C, Down, Error, Float, Int, Nearest, Pair, Rational, Result, RoundingMode, Up, add, mul,
    real_power, work, zero,
};
use crate::{int_roots::primes_up_to, lfunctions::DirichletSeries};
use alloc::{vec, vec::Vec};

mod derivative;
#[cfg(feature = "interval")]
mod enclosure;
mod tiny;
mod tree;
use tree::Tree;

// Combine fractions of comparable size. A linear sum repeatedly runs
// gcd on the entire accumulated denominator.
fn rational_sum(a: &[Int], first: usize, s: u64) -> Rational {
    match a {
        [] => Rational::ZERO,
        [x] if x.is_zero() => Rational::ZERO,
        [x] => Rational::new(x.clone(), Int::from(first).pow(s)),
        _ => {
            let mid = a.len() / 2;
            let l = rational_sum(&a[..mid], first, s);
            let r = rational_sum(&a[mid..], first + mid, s);
            l.add(&r)
        }
    }
}

impl DirichletSeries {
    /// Evaluate the finite sum ∑ a(n) n^(−s) exactly at an integer s.
    /// For positive s the result may have a large denominator. The
    /// total of |s| times the bit lengths of all active indices n > 1
    /// must be at most 2²⁴. Zero coefficients do not consume this budget.
    pub fn partial_sum_at_integer(&self, s: i32) -> Result<Rational> {
        if s == 0 {
            return Ok(Rational::from(self.summatory(self.through())?));
        }
        let k = u64::from(s.unsigned_abs());
        let a = self.coefficients();
        let mut remaining = 1u64 << 24;
        for (i, x) in a.iter().enumerate().skip(1) {
            if !x.is_zero() {
                let bits = u64::from((i + 1).ilog2() + 1);
                remaining = remaining
                    .checked_sub(bits * k)
                    .ok_or(Error::ResourceLimit)?;
            }
        }
        if s > 0 {
            return Ok(rational_sum(a, 1, k));
        }
        let mut total = a.first().cloned().unwrap_or(Int::ZERO);
        for (i, x) in a.iter().enumerate().skip(1) {
            if !x.is_zero() {
                total.addmul(x, &Int::from(i + 1).pow(k));
            }
        }
        Ok(Rational::from(total))
    }
}

struct Evaluation<'a> {
    a: &'a [Int],
    tree: Tree,
    small: Vec<Pair>,
    logs: Vec<B>,
    exponent: C,
    w: u64,
}

// When differentiating, reuse the logarithm in the complex exponential.
fn weight(b: usize, exponent: &C, log: Option<&B>, w: u64) -> Result<Pair> {
    if let Some(t) = log
        && !exponent.im.is_zero()
    {
        return super::exp_bounds(
            &t.mul(&B::point(&exponent.re))?,
            &t.mul(&B::point(&exponent.im))?,
        );
    }
    real_power(b, exponent, w)
}

fn logarithm(j: u64, w: u64) -> Result<B> {
    let n = B::integer(j, w).lo;
    B::at(|m| n.checked_ln(w, m))
}

impl Evaluation<'_> {
    fn evaluate<const DERIVATIVE: bool>(a: &[Int], s: &C, w: u64) -> Result<Pair> {
        if w > 8192 {
            return Err(Error::ResourceLimit);
        }
        let Some(last) = a.iter().rposition(|x| !x.is_zero()) else {
            return Ok(zero(w));
        };
        let a = &a[..=last];
        Self::with_tree::<DERIVATIVE>(a, s, w, Tree::new(a))
    }

    fn with_tree<const DERIVATIVE: bool>(a: &[Int], s: &C, w: u64, tree: Tree) -> Result<Pair> {
        let exponent = C::new(s.re.neg(), s.im.neg());
        let mut small = Vec::new();
        let mut logs = Vec::new();
        for &p in &tree.primes {
            if p * p > a.len() as u64 {
                break;
            }
            if DERIVATIVE {
                logs.push(logarithm(p, w)?);
            }
            small.push(weight(p as usize, &exponent, logs.last(), w)?);
        }
        let len = tree.primes.len();
        let plan = Evaluation {
            a,
            tree,
            small,
            logs,
            exponent,
            w,
        };
        let log = DERIVATIVE.then(|| B::integer(0, w));
        let mut value = plan
            .subtree::<DERIVATIVE>(1, len, log.as_ref())?
            .unwrap_or_else(|| zero(w));
        if s.im.is_zero() {
            value.1 = B::point(&s.im.round(w, Nearest));
        }
        Ok(value)
    }

    // Every n has a unique nonincreasing prime factorization. At node m
    // the branch for p contains all multiples mp with remaining prime
    // factors ≤ p. Its weight is p^(−s) times the corresponding subtree.
    // Only the root can use a prime > √N and recursion depth is ≤ 20.
    // For the derivative carry -ln(m) along the edges of the same tree.
    fn subtree<const DERIVATIVE: bool>(
        &self,
        m: usize,
        limit: usize,
        log: Option<&B>,
    ) -> Result<Option<Pair>> {
        let w = self.w;
        let x = &self.a[m - 1];
        let real = self.exponent.im.is_zero();
        let mut sum = if x.is_zero() || (DERIVATIVE && m == 1) {
            None
        } else {
            let mut v = B {
                lo: Float::from_int(x, w, Down),
                hi: Float::from_int(x, w, Up),
            };
            if let Some(log) = log {
                v = v.mul(log)?;
            }
            Some((v, B::integer(0, w)))
        };
        for (i, &prime) in self.tree.primes[..limit].iter().enumerate() {
            let p = prime as usize;
            if p > self.a.len() / m {
                break;
            }
            let j = m * p;
            if j > self.a.len() / 2 {
                if self.a[j - 1].is_zero() {
                    continue;
                }
            } else if !self.tree.includes(j) {
                continue;
            }
            let large_log;
            let prime_log = if !DERIVATIVE {
                None
            } else if let Some(v) = self.logs.get(i) {
                Some(v)
            } else {
                large_log = logarithm(prime, w)?;
                Some(&large_log)
            };
            let child_log = log.zip(prime_log).map(|(u, v)| u.sub(v));
            let Some(child) = self.subtree::<DERIVATIVE>(j, i + 1, child_log.as_ref())? else {
                continue;
            };
            let large;
            let weight = if let Some(v) = self.small.get(i) {
                v
            } else {
                large = weight(p, &self.exponent, prime_log, w)?;
                &large
            };
            let term = if real {
                (weight.0.mul(&child.0)?, child.1)
            } else {
                mul(weight, &child)?
            };
            sum = Some(match sum {
                None => term,
                Some(prev) if real => (prev.0.add(&term.0), prev.1),
                Some(prev) => add(&prev, &term),
            });
        }
        Ok(sum)
    }
}

fn rounded(v: B, p: u64, mode: RoundingMode) -> Option<Float> {
    if v.lo.is_zero() && v.hi.is_zero() {
        return Some(Float::zero(p));
    }
    let a = v.lo.round(p, mode);
    let b = v.hi.round(p, mode);
    (a == b && a.is_sign_negative() == b.is_sign_negative()).then_some(a)
}

impl DirichletSeries {
    /// Correctly rounded finite sum ∑ a(n) n^(−s) at a real argument.
    /// The sum includes every known coefficient, with no tail estimate.
    /// See [`Self::checked_complex_partial_sum`] for input and precision
    /// limits and the rounding method near zero.
    pub fn checked_partial_sum(&self, s: &Float, p: u64, mode: RoundingMode) -> Result<Float> {
        let s = C::new(s.clone(), Float::zero(1));
        Ok(self.checked_complex_partial_sum(&s, p, mode)?.re)
    }

    /// Correctly rounded finite Dirichlet polynomial, component by component.
    /// Supports |Re(s)| ≤ 256, |Im(s)| ≤ 65536 and at most 8192 working
    /// bits, including 32 guard bits above the largest input or output
    /// precision. Each nonzero component of `s` needs a stored exponent
    /// of at least −65536. Exceeding these limits or failing to certify
    /// the rounding gives [`Error::ResourceLimit`].
    #[doc = include_str!("../../../docs/finite_rounding.md")]
    pub fn checked_complex_partial_sum(&self, s: &C, p: u64, mode: RoundingMode) -> Result<C> {
        let base = work(s, p)?;
        if let Some(value) = tiny::evaluate(self.coefficients(), s, base, p, mode, false)? {
            return Ok(value);
        }
        let exact_first = s.im.is_zero() && s.re <= Float::zero(1) && denominator_bits(&s.re) == 0;
        for extra in [0, 64, 256, 1024, 4096] {
            // At exact cancellations, midpoints and directed-rounding
            // boundaries the two interval endpoints may never agree.
            if s.im.is_zero()
                && extra == if exact_first { 0 } else { 64 }
                && let Some(value) = self.exact_real(&s.re)
            {
                return Ok(C::new(
                    Float::from_rational(&value, p, mode),
                    s.im.round(p, mode),
                ));
            }
            let (x, y) = Evaluation::evaluate::<false>(self.coefficients(), s, base + extra)?;
            if let (Some(re), Some(im)) = (rounded(x, p, mode), rounded(y, p, mode)) {
                return Ok(C::new(
                    re,
                    if s.im.is_zero() {
                        s.im.round(p, mode)
                    } else {
                        im
                    },
                ));
            }
        }
        Err(Error::ResourceLimit)
    }
}

// s is a finite dyadic within the numerical work limits.
fn denominator_bits(s: &Float) -> u64 {
    if s.is_zero() {
        return 0;
    }
    let exp = s.exponent().unwrap() + s.significand().unwrap().trailing_zeros() as i64;
    exp.min(0).unsigned_abs()
}

impl DirichletSeries {
    // For s=k/d, write each n uniquely as r m^d with d-th-power-free r.
    // The coefficient of r^(-s) is rational. If all groups except the
    // first cancel, we can round a single exact rational even when
    // individual powers are irrational. d is a power of two. For d>16,
    // 2^d exceeds the maximum length, so there are no nontrivial groups.
    fn exact_real(&self, s: &Float) -> Option<Rational> {
        let bits = denominator_bits(s);
        if bits > 4 {
            return None;
        }
        let k = s.checked_ldexp(bits as i64).ok()?.trunc()?.to_i64()? as i32;
        if bits == 0 {
            return self.partial_sum_at_integer(k).ok();
        }
        let n = self.through();
        let d = 1 << bits;
        let mut powers = Vec::new();
        for m in 2usize.. {
            let Some(index) = m.checked_pow(d).filter(|&i| i <= n) else {
                break;
            };
            powers.push((index, Rational::from(Int::from(m)).pow(-k)));
        }
        let mut used = vec![false; n + 1];
        let mut value = Rational::ZERO;
        for r in 1..=n {
            if used[r] {
                continue;
            }
            let mut c = Rational::from(self.coefficients()[r - 1].clone());
            for (index, weight) in &powers {
                if *index > n / r {
                    break;
                }
                let j = r * index;
                used[j] = true;
                let a = &self.coefficients()[j - 1];
                if !a.is_zero() {
                    c.addmul(&Rational::from(a.clone()), weight);
                }
            }
            if r == 1 {
                value = c;
            } else if !c.is_zero() {
                return None;
            }
        }
        Some(value)
    }
}

#[cfg(all(test, feature = "std"))]
#[test]
#[ignore = "paired release timings for finite Dirichlet polynomials"]
fn dirichlet_polynomial_timings() {
    use std::{hint::black_box, time::Instant};
    let s = C::new(
        Float::from_f64(0.5, 53, Nearest),
        Float::from_f64(3., 53, Nearest),
    );
    let exponent = C::new(s.re.neg(), s.im.neg());
    let p = 128;
    let w = work(&s, p).unwrap();
    for n in [256, 4096] {
        let a = DirichletSeries::zeta(n).unwrap();
        let evaluate = |fast: bool| {
            if fast {
                return a.checked_complex_partial_sum(&s, p, Nearest).unwrap();
            }
            let mut v = (B::integer(1, w), B::integer(0, w));
            for j in 2..=n {
                v = add(&v, &real_power(j, &exponent, w).unwrap());
            }
            C::new(
                rounded(v.0, p, Nearest).unwrap(),
                rounded(v.1, p, Nearest).unwrap(),
            )
        };
        assert_eq!(evaluate(true), evaluate(false));
        let mut samples = [Vec::with_capacity(9), Vec::with_capacity(9)];
        for i in 0..9 {
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                black_box(evaluate(j == 1));
                samples[j].push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        for v in &mut samples {
            v.sort_by(f64::total_cmp);
        }
        std::eprintln!(
            "N={n} direct {:.3} ms, factored {:.3} ms",
            samples[0][4],
            samples[1][4]
        );
    }
}

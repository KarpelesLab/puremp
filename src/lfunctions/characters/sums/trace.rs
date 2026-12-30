//! Exact rationality test in a cyclotomic field.
//!
//! Write X = S + conj(S), Y = (S − conj(S))/i, G = 2√scale. For
//! A = X or Y, the desired component is A/G. The trace pairing
//! ⟨u,v⟩ = Tr(u conj(v)) is positive definite. Thus A/G is rational
//! exactly when ⟨A,A⟩⟨G,G⟩ = ⟨A,G⟩². In that case A/G = ⟨A,G⟩/⟨G,G⟩.
//! This detects a zero component even if thousands of irrational
//! summands cancel, without evaluating a floating-point argument.

use super::Sum;
use crate::{Int, Rational};
use alloc::{vec, vec::Vec};

type Triple = [i64; 3];
type Term = (u64, Triple);

// List the nonzero weights d μ(N/d) in the Ramanujan sum, with their
// corresponding divisors d. The order N can exceed 32 bits.
fn divisors(n: u64) -> Vec<(u64, i64)> {
    let mut out = vec![(n, n as i64)];
    let mut rest = n;
    let mut p = 2;
    while rest > 1 {
        if p * p > rest {
            p = rest;
        }
        if rest.is_multiple_of(p) {
            while rest.is_multiple_of(p) {
                rest /= p;
            }
            for i in 0..out.len() {
                let (d, w) = out[i];
                out.push((d / p, -w / p as i64));
            }
        }
        p += 1;
    }
    out
}

fn accumulate(dst: &mut Triple, src: Triple) {
    for i in 0..3 {
        dst[i] += src[i];
    }
}

// Group the coefficients of X, Y, G by exponent modulo d and compute
// the five dot products needed from the three grouped vectors. Each
// vector has ℓ¹ norm at most 2q ≤ 2^17, so the sums fit i64.
fn products(terms: &[Term], d: u64, scratch: &mut Vec<Term>) -> [i64; 5] {
    let mut sums = [0i64; 5];
    let mut add = |[x, y, g]: Triple| {
        sums[0] += x * x;
        sums[1] += y * y;
        sums[2] += x * g;
        sums[3] += y * g;
        sums[4] += g * g;
    };
    if d <= terms.len() as u64 {
        let mut dense = vec![[0; 3]; d as usize];
        for &(e, c) in terms {
            accumulate(&mut dense[(e % d) as usize], c);
        }
        for c in dense {
            add(c);
        }
    } else {
        // Keep storage linear in the period even when the order
        // is nearly the product of two coprime periods.
        scratch.clear();
        scratch.extend(terms.iter().map(|&(e, c)| (e % d, c)));
        scratch.sort_unstable_by_key(|t| t.0);
        for group in scratch.chunk_by(|x, y| x.0 == y.0) {
            let mut c = [0; 3];
            for &(_, v) in group {
                accumulate(&mut c, v);
            }
            add(c);
        }
    }
    sums
}

impl Sum {
    pub(super) fn rational_components(&self) -> [Option<Rational>; 2] {
        let n = self.order;
        let quarter = n / 4;
        let mut terms = Vec::with_capacity(4 * self.terms.len() + 2 * self.scale as usize);
        for &(e, c) in &self.terms {
            terms.push((e, [c, 0, 0]));
            terms.push((n - e, [c, 0, 0]));
            terms.push((e + 3 * quarter, [0, c, 0]));
            terms.push((n - e + 3 * quarter, [0, -c, 0]));
        }
        // For a root number, represent √q in the very same field. The
        // quadratic Gauss sum ∑ exp(2πi a²/q) equals √q, i√q or
        // (1+i)√q for q ≡ 1,3,0 (mod 4) respectively. A primitive
        // conductor is never 2 modulo 4. For scale one this gives G=2.
        let q = self.scale;
        debug_assert_ne!(q % 4, 2);
        debug_assert!(n.is_multiple_of(q));
        for a in 0..q {
            let e = ((a * a) % q) * (n / q);
            if q % 4 == 3 {
                terms.push((e + 3 * quarter, [0, 0, 1]));
                terms.push((n - e + 3 * quarter, [0, 0, -1]));
            } else {
                terms.push((e, [0, 0, 1]));
                terms.push((n - e, [0, 0, 1]));
            }
        }

        // Tr(ζ_N^(e−f)) = ∑_{d | gcd(N,e−f)} d μ(N/d).
        // Only squarefree N/d contribute. N ≤ 2^34, with at most
        // ten distinct primes, so each trace fits comfortably in i128.
        let mut traces = [0i128; 5];
        let mut scratch = Vec::new();
        for (d, weight) in divisors(n) {
            let sums = products(&terms, d, &mut scratch);
            for (tr, v) in traces.iter_mut().zip(sums) {
                *tr += i128::from(v) * i128::from(weight);
            }
        }
        let g = Int::from_i128(traces[4]);
        debug_assert!(g.is_positive());
        [0, 1].map(|i| {
            let a = Int::from_i128(traces[i]);
            let v = Int::from_i128(traces[i + 2]);
            (a.mul(&g) == v.square()).then(|| Rational::new(v, g.clone()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Float, RoundingMode::TowardPositive};

    #[test]
    fn rational_projections_including_normalized_sums() {
        // ζ₈/√8 = (1+i)/4, Re(ζ₁₂/√3) = 1/2.
        let s = Sum {
            order: 8,
            terms: vec![(1, 1)],
            scale: 8,
        };
        let quarter = Some("1/4".parse().unwrap());
        assert_eq!(s.rational_components(), [quarter.clone(), quarter]);
        let s = Sum {
            order: 12,
            terms: vec![(1, 1)],
            scale: 3,
        };
        assert_eq!(
            s.rational_components(),
            [Some("1/2".parse().unwrap()), None]
        );
        // A quadratic Gauss sum divided by √5.
        let s = Sum {
            order: 20,
            terms: vec![(4, 1), (8, -1), (12, -1), (16, 1)],
            scale: 5,
        };
        assert_eq!(
            s.rational_components(),
            [Some(Rational::ONE), Some(Rational::ZERO)]
        );
    }

    #[test]
    fn sparse_large_order_and_exact_cancellation() {
        // 2 cos(2π/N) + 3i, with N above the 32-bit indexing range.
        let n = 4u64 * 65521 * 65519;
        let s = Sum {
            order: n,
            terms: vec![(1, 1), (n - 1, 1), (n / 4, 3)],
            scale: 1,
        };
        assert_eq!(s.rational_components(), [None, Some(Rational::from(3))]);
        // ∑ ζ₂₅₇^k for 1≤k≤256 is exactly −1. In directed modes
        // neither component can be recovered by refinement alone.
        let s = Sum {
            order: 4 * 257,
            terms: (1..257).map(|k| (4 * k, 1)).collect(),
            scale: 1,
        };
        let z = s.rounded(32, TowardPositive, 64).unwrap();
        assert_eq!(z.re, Float::from_f64(-1., 32, TowardPositive));
        assert!(z.im.is_zero() && !z.im.is_sign_negative());
    }
}

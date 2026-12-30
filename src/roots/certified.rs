//! Real root isolation by exact Sturm counts and dyadic bisection.

use crate::{Error, Float, Poly, Rational, Result, SturmSequence};
use alloc::{vec, vec::Vec};

type P = Poly<Rational>;

/// A certified enclosure for one distinct real polynomial root.
///
/// The closed rational interval contains exactly one distinct real root.
/// All fields are exact, including the bound on the midpoint's absolute error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertifiedRoot {
    /// Lower endpoint, inclusive.
    pub lower: Rational,
    /// Upper endpoint, inclusive.
    pub upper: Rational,
    /// Arithmetic mean of the endpoints.
    pub midpoint: Rational,
    /// Half the width. The exact root differs from `midpoint` by at most this value.
    pub error: Rational,
    /// Algebraic multiplicity of this root in the input polynomial.
    pub multiplicity: usize,
}

// Yun's algorithm separates the squarefree factors by multiplicity.
// Their product is the monic polynomial with the same distinct roots.
fn decompose(f: &P, sf: &P) -> Vec<(usize, P)> {
    if f.degree() == sf.degree() {
        return vec![(1, sf.clone())];
    }
    let mut g = f.div_rem(sf).0.monic();
    let mut a = sf.clone();
    let mut parts = Vec::new();
    let mut m = 1;
    while a.degree().unwrap_or(0) > 0 {
        let b = a.subresultant_gcd(&g);
        let part = a.div_rem(&b).0;
        if part.degree().unwrap_or(0) > 0 {
            parts.push((m, part));
        }
        g = g.div_rem(&b).0;
        a = b;
        m += 1;
    }
    parts
}

// The polynomial is monic. Pick a power of two > 1 + max |a_i|
// so the radius at depth d is exactly 2^(exponent-d).
fn bound_exponent(f: &P) -> Result<i32> {
    let mut exponent = 1;
    for x in &f.coeffs()[..f.coeffs().len() - 1] {
        let bits = i64::from(x.numerator().bit_len()) - i64::from(x.denominator().bit_len());
        exponent = exponent.max(bits + 2);
    }
    if exponent >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    Ok(exponent as i32)
}

fn bisect(lo: &Rational, hi: &Rational, remaining: &mut usize) -> Result<Rational> {
    *remaining = remaining.checked_sub(1).ok_or(Error::ResourceLimit)?;
    Ok(lo.add(hi).mul(&Rational::power_of_two(-1)))
}

fn enclosure(lower: Rational, upper: Rational, parts: &[(usize, P)]) -> Result<CertifiedRoot> {
    let half = Rational::power_of_two(-1);
    let midpoint = lower.add(&upper).mul(&half);
    let error = upper.sub(&lower).mul(&half);
    // Exactly one squarefree factor changes sign or vanishes at an endpoint.
    let multiplicity = if let [(m, _)] = parts {
        *m
    } else {
        parts
            .iter()
            .find(|(_, p)| {
                let sign = p.eval(&lower).signum();
                sign == 0 || sign != p.eval(&upper).signum()
            })
            .ok_or(Error::NoConvergence)?
            .0
    };
    Ok(CertifiedRoot {
        lower,
        upper,
        midpoint,
        error,
        multiplicity,
    })
}

/// Isolates every distinct real root in increasing order. Returns disjoint
/// **closed** intervals and rational midpoints with absolute errors at most
/// `2^(-bits)`. A linear squarefree part is solved exactly. A root encountered
/// at a dyadic split point also has a zero-width interval.
///
/// The initial Sturm counts and all bisections use exact rational arithmetic.
/// Each split consumes one unit of the shared `max_bisections` budget.
/// A Newton prediction can skip directly to a finer dyadic cell
/// after verifying its endpoint signs. This charges the same number
/// of splits as ordinary bisection, including exact midpoint hits.
/// The budget bounds the number of splits, excluding polynomial GCDs and
/// evaluations. No partial results are returned when the budget is exhausted.
///
/// A zero polynomial or zero bit count gives [`Error::Domain`]. A constant
/// nonzero polynomial has no roots. [`Error::ResourceLimit`] covers budget
/// exhaustion, bit counts or initial bound exponents of at least `2^30`.
///
/// ```
/// use puremp::{Poly, Rational, roots::isolate_real_roots};
/// let p = Poly::new([-2, 0, 1].map(Rational::from).to_vec());
/// let bounds = isolate_real_roots(&p, 80, 200)?;
/// assert_eq!(bounds.len(), 2);
/// assert!(bounds[0].upper < bounds[1].lower);
/// assert!(bounds[1].error <= Rational::power_of_two(-80));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn isolate_real_roots(
    poly: &P,
    bits: u64,
    max_bisections: usize,
) -> Result<Vec<CertifiedRoot>> {
    isolate(poly, None, bits, max_bisections)
}

/// Isolates the distinct roots of a rational polynomial in the closed
/// interval `[lo, hi]`. Precision, multiplicity and budget rules are as
/// for [`isolate_real_roots`]. Bisections start at the supplied endpoints.
/// A root at either endpoint has an exact singleton enclosure. Equal
/// endpoints are allowed, reversed endpoints give [`Error::Domain`].
///
/// ```
/// use puremp::{Poly, Rational as R, isolate_real_roots_in};
/// let f = Poly::new([-2, 0, 1].map(R::from).to_vec());
/// let roots = isolate_real_roots_in(&f, &R::ONE, &R::from(2), 80, 79)?;
/// assert_eq!(roots.len(), 1);
/// assert!(roots[0].error <= R::power_of_two(-80));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn isolate_real_roots_in(
    poly: &P,
    lo: &Rational,
    hi: &Rational,
    bits: u64,
    max_bisections: usize,
) -> Result<Vec<CertifiedRoot>> {
    isolate(poly, Some((lo, hi)), bits, max_bisections)
}

fn isolate(
    poly: &P,
    interval: Option<(&Rational, &Rational)>,
    bits: u64,
    max_bisections: usize,
) -> Result<Vec<CertifiedRoot>> {
    if poly.is_zero() || bits == 0 || interval.is_some_and(|(lo, hi)| lo > hi) {
        return Err(Error::Domain);
    }
    if bits >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    if poly.degree() == Some(0) {
        return Ok(Vec::new());
    }
    let chain = SturmSequence::new(poly);
    let sf = chain.squarefree_part();
    let parts = decompose(poly, &sf);
    if sf.degree() == Some(1) {
        let root = sf.coeffs()[0].neg();
        if interval.is_some_and(|(lo, hi)| root < *lo || root > *hi) {
            return Ok(Vec::new());
        }
        return Ok(vec![enclosure(root.clone(), root, &parts)?]);
    }
    let mut out: Vec<CertifiedRoot> = Vec::new();
    let (initial, target, grid, outer) = if let Some((lo, hi)) = interval {
        // Sturm counts describe (lo, hi]. Include the left endpoint once.
        if chain.sign_at(lo) == 0 {
            out.push(enclosure(lo.clone(), lo.clone(), &parts)?);
        }
        let left = chain.count_real_roots_greater_than(lo);
        let right = chain.count_real_roots_greater_than(hi);
        if left == right {
            return Ok(out);
        }
        // A cell of width d after k splits has radius d * 2^(-1-k).
        // Newton jumps require adjacent points on a binary grid. Ordinary
        // bisection also works for arbitrary rational starting intervals.
        let width = hi - lo;
        let e = i64::from(width.numerator().bit_len()) - i64::from(width.denominator().bit_len());
        if e.unsigned_abs() >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        let unit = Rational::power_of_two(e as i32);
        let target = (bits as i64 + e + i64::from(width > unit) - 1).max(0) as u64;
        let grid = (width == unit && (lo / &unit).is_integer()).then_some(e);
        (
            (lo.clone(), hi.clone(), left, right, 0u64),
            target,
            grid,
            None,
        )
    } else {
        let exp = bound_exponent(&sf)?;
        let bound = Rational::power_of_two(exp);
        let inner_exp = chain.dyadic_bound_exponent().max(1).min(i64::from(exp)) as i32;
        (
            (bound.neg(), bound, chain.real_root_count(), 0, 0),
            bits + exp as u64,
            Some(i64::from(exp) + 1),
            (inner_exp < exp).then_some((inner_exp, (exp - inner_exp) as usize)),
        )
    };
    let mut stack = vec![initial];
    let mut remaining = max_bisections;
    while let Some((mut lo, mut hi, left, right, mut depth)) = stack.pop() {
        // The difference of the two right-hand counts includes
        // a root exactly at the split only in the left subinterval.
        let count = left.checked_sub(right).ok_or(Error::NoConvergence)?;
        if let Some((inner_exp, skipped)) = outer
            && depth == 1
            && count != 0
            && !(count == 1 && hi.is_zero() && chain.sign_at(&hi) == 0)
        {
            // Just after splitting at zero, skip the empty outer
            // halves certified by the stricter Fujiwara bound. Every
            // skipped split is still charged. A singleton root at
            // zero was already found and needs no such splits.
            remaining = remaining.checked_sub(skipped).ok_or(Error::ResourceLimit)?;
            depth += skipped as u64;
            if hi.is_zero() {
                lo = Rational::power_of_two(inner_exp).neg();
            } else {
                hi = Rational::power_of_two(inner_exp);
            }
        }
        match count {
            0 => continue,
            1 => {}
            _ => {
                let mid = bisect(&lo, &hi, &mut remaining)?;
                let center = chain.count_real_roots_greater_than(&mid);
                stack.push((mid.clone(), hi, center, right, depth + 1));
                stack.push((lo, mid, left, center, depth + 1));
                continue;
            }
        }
        // Within a singleton interval the simple root changes sign. Use
        // only one polynomial per step. Also move off any shared lower
        // endpoint before treating this interval as closed.
        let sign = chain.sign_at(&hi);
        if sign == 0 {
            lo = hi.clone();
        } else {
            let mut retry = depth;
            while depth < target || out.last().is_some_and(|r| r.upper >= lo) {
                let steps = target.saturating_sub(depth).min(remaining as u64);
                if let Some(width_exp) = grid
                    && depth >= retry
                    && steps >= 40
                {
                    let e = width_exp - depth as i64;
                    if let Some((a, b, used)) = chain.refine_grid(&lo, &hi, sign, e, steps) {
                        remaining -= used as usize;
                        depth += used;
                        lo = a;
                        hi = b;
                        if lo == hi {
                            break;
                        }
                        continue;
                    }
                    retry = depth + 8;
                }
                let mid = bisect(&lo, &hi, &mut remaining)?;
                let s = chain.sign_at(&mid);
                if s == 0 {
                    lo = mid.clone();
                    hi = mid;
                    break;
                }
                if s == sign {
                    hi = mid;
                } else {
                    lo = mid;
                }
                depth += 1;
            }
        }
        out.push(enclosure(lo, hi, &parts)?);
    }
    Ok(out)
}

/// As [`isolate_real_roots`], treating each finite floating-point
/// coefficient as an exact binary rational. The certificate applies to
/// the represented polynomial, without any input uncertainty.
/// Nonfinite coefficients give [`Error::Domain`]. A stored binary
/// exponent with magnitude above `2^20` gives [`Error::ResourceLimit`]
/// before expanding a compact exponent into a large rational.
pub fn isolate_float_roots(
    poly: &Poly<Float>,
    bits: u64,
    max_bisections: usize,
) -> Result<Vec<CertifiedRoot>> {
    isolate_real_roots(&rational_poly(poly)?, bits, max_bisections)
}

/// As [`isolate_real_roots_in`], interpreting finite binary floating-point
/// coefficients exactly. The limits of [`isolate_float_roots`] apply.
pub fn isolate_float_roots_in(
    poly: &Poly<Float>,
    lo: &Rational,
    hi: &Rational,
    bits: u64,
    max_bisections: usize,
) -> Result<Vec<CertifiedRoot>> {
    isolate_real_roots_in(&rational_poly(poly)?, lo, hi, bits, max_bisections)
}

fn rational_poly(poly: &Poly<Float>) -> Result<P> {
    let coeffs = poly
        .coeffs()
        .iter()
        .map(|x| {
            if x.exponent().is_some_and(|e| e.unsigned_abs() > 1 << 20) {
                return Err(Error::ResourceLimit);
            }
            x.to_rational().ok_or(Error::Domain)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Poly::new(coeffs))
}

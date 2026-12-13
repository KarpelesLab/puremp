//! Real root isolation by exact Sturm counts and dyadic bisection.

use crate::{Error, Float, Poly, Rational, Result, poly::sturm_variations};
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
fn decompose(f: &P) -> (P, Vec<(usize, P)>) {
    let mut g = f.subresultant_gcd(&f.derivative());
    let sf = f.div_rem(&g).0.monic();
    if g.degree() == Some(0) {
        return (sf.clone(), vec![(1, sf)]);
    }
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
    (sf, parts)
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
    let multiplicity = parts
        .iter()
        .find(|(_, p)| {
            let sign = p.eval(&lower).signum();
            sign == 0 || sign != p.eval(&upper).signum()
        })
        .ok_or(Error::NoConvergence)?
        .0;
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
    if poly.is_zero() || bits == 0 {
        return Err(Error::Domain);
    }
    if bits >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    if poly.degree() == Some(0) {
        return Ok(Vec::new());
    }
    let (sf, parts) = decompose(poly);
    if sf.degree() == Some(1) {
        let root = sf.coeffs()[0].neg();
        return Ok(vec![enclosure(root.clone(), root, &parts)?]);
    }
    let exp = bound_exponent(&sf)?;
    let target = bits + exp as u64;
    let bound = Rational::power_of_two(exp);
    let chain = sf.sturm_chain();
    let left = sturm_variations(&chain, &bound.neg());
    let right = sturm_variations(&chain, &bound);
    let mut stack = vec![(bound.neg(), bound, left, right, 0u64)];
    let mut out: Vec<CertifiedRoot> = Vec::new();
    let mut remaining = max_bisections;
    while let Some((mut lo, mut hi, left, right, mut depth)) = stack.pop() {
        // Sturm variations count roots in (lo,hi], including any root
        // exactly at the split once, in the left subinterval.
        match left.checked_sub(right).ok_or(Error::NoConvergence)? {
            0 => continue,
            1 => {}
            _ => {
                let mid = bisect(&lo, &hi, &mut remaining)?;
                let center = sturm_variations(&chain, &mid);
                stack.push((mid.clone(), hi, center, right, depth + 1));
                stack.push((lo, mid, left, center, depth + 1));
                continue;
            }
        }
        // Within a singleton interval the simple root changes sign. Use
        // only one polynomial per step. Also move off any shared lower
        // endpoint before treating this interval as closed.
        let sign = sf.eval(&hi).signum();
        if sign == 0 {
            lo = hi.clone();
        } else {
            while depth < target || out.last().is_some_and(|r| r.upper >= lo) {
                let mid = bisect(&lo, &hi, &mut remaining)?;
                let s = sf.eval(&mid).signum();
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
    isolate_real_roots(&Poly::new(coeffs), bits, max_bisections)
}

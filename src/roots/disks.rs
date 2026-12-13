//! Complex isolation by exact logarithmic-derivative bounds.

use super::{C, Q, exact, exact_factors, exact_polynomial, rounded_coeffs, simple};
use crate::{Error, Int, Poly, Rational, Result};
use alloc::vec::Vec;

/// A closed disk containing one distinct complex root. The distance to its
/// [center](Self::center) is at most its exact [radius](Self::radius).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CertifiedComplexRoot {
    /// Center in the Gaussian rationals.
    pub center: Q,
    /// Nonnegative absolute error bound in the Euclidean norm.
    pub radius: Rational,
    /// Algebraic multiplicity in the original polynomial.
    pub multiplicity: usize,
}

impl CertifiedComplexRoot {
    /// Whether the closed disk contains the exact point `z`.
    pub fn contains(&self, z: &Q) -> bool {
        self.center.sub(z).norm_sqr() <= self.radius.mul(&self.radius)
    }

    /// Whether the closed disks have empty intersection. Tangency counts
    /// as intersection.
    pub fn disjoint(&self, other: &Self) -> bool {
        let sum = self.radius.add(&other.radius);
        self.center.sub(&other.center).norm_sqr() > sum.mul(&sum)
    }
}

// F'/F = sum 1/(z-root). Hence |F'/F| <= n / min_distance. Use the
// 1-norm to round up n |F/F'| without taking a square root.
fn radius(f: &Poly<Q>, df: &Poly<Q>, z: &Q, tol: &Rational) -> Result<Rational> {
    let value = f.eval(z);
    if value.is_zero() {
        return Ok(Rational::ZERO);
    }
    let slope = df.eval(z);
    if slope.is_zero() {
        return Err(Error::NoConvergence);
    }
    let correction = value.div(&slope);
    let degree = Rational::from_integer(Int::from(f.coeffs().len() - 1));
    let bound = degree.mul(&correction.re.abs().add(&correction.im.abs()));
    if &bound > tol {
        return Err(Error::NoConvergence);
    }
    // Keep the certificate compact, including for very high degree factors.
    let e = i64::from(bound.numerator().bit_len()) - i64::from(bound.denominator().bit_len());
    Ok(Rational::power_of_two((e + 1).max(-(1 << 20)) as i32).min(tol.clone()))
}

/// Isolates all distinct roots of a nonzero polynomial over the Gaussian
/// rationals. Radii are at most `2^(-bits)`. The roots are ordered by
/// increasing real and then imaginary part of the **centers**.
///
/// Exact squarefree factorization determines the multiplicities. Each
/// nonlinear factor uses up to `max_iterations` Ehrlich–Aberth steps to
/// propose centers. For a degree `n` factor `F`, the identity
/// `F'(z)/F(z) = Σ 1/(z−α)` places some root within `n |F(z)/F'(z)|`
/// of the center. The test uses exact rational arithmetic. Pairwise strict
/// separation and the degree count then certify a full set of distinct roots.
/// Zero roots and linear factors are solved exactly.
///
/// Returns [`Error::Domain`] for a zero polynomial or zero bits and
/// [`Error::NoConvergence`] if iteration, radius or separation checks fail.
/// Increasing `bits` can help separate closely spaced roots. [`Error::ResourceLimit`]
/// covers bit counts above `2^20`, working precision above `2^22`, or
/// numerical centers with stored exponents outside `[-2^20, 2^20]`. The
/// iteration budget excludes the exact GCD and certificate arithmetic.
///
/// ```
/// use puremp::{Complex, Poly, Rational, roots::isolate_gaussian_roots};
/// let p = Poly::new([1, 0, 1].map(|x| Complex::from_real(Rational::from(x))).to_vec());
/// let roots = isolate_gaussian_roots(&p, 80, 48)?;
/// assert_eq!(roots.len(), 2);
/// let i = Complex::imaginary(Rational::ONE);
/// assert!(roots.iter().any(|disk| disk.contains(&i)));
/// assert!(roots[0].disjoint(&roots[1]));
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn isolate_gaussian_roots(
    poly: &Poly<Q>,
    bits: u64,
    max_iterations: usize,
) -> Result<Vec<CertifiedComplexRoot>> {
    if poly.is_zero() || bits == 0 {
        return Err(Error::Domain);
    }
    if bits > 1 << 20 {
        return Err(Error::ResourceLimit);
    }
    let mut out = Vec::new();
    let zeros = poly.coeffs().iter().take_while(|z| z.is_zero()).count();
    if zeros != 0 {
        out.push(CertifiedComplexRoot {
            center: Q::default(),
            radius: Rational::ZERO,
            multiplicity: zeros,
        });
    }
    let tol = Rational::power_of_two(-(bits as i32));
    let reduced = Poly::new(poly.coeffs()[zeros..].to_vec());
    for (f, multiplicity) in exact_factors(&reduced) {
        if f.degree() == Some(1) {
            let center = f.coeffs()[0].neg().div(&f.coeffs()[1]);
            out.push(CertifiedComplexRoot {
                center,
                radius: Rational::ZERO,
                multiplicity,
            });
            continue;
        }
        // The simultaneous iteration controls relative corrections. Allow
        // extra absolute digits for large roots using the monic Cauchy bound.
        let monic = f.monic();
        let scale = monic
            .coeffs()
            .iter()
            .flat_map(|z| [&z.re, &z.im])
            .map(|x| {
                x.numerator()
                    .bit_len()
                    .saturating_sub(x.denominator().bit_len())
            })
            .max()
            .unwrap_or(0);
        let p = bits + u64::from(scale) + 16;
        let w = 2 * p + 64;
        if w > 1 << 22 {
            return Err(Error::ResourceLimit);
        }
        let df = f.derivative();
        let candidates = simple(&rounded_coeffs(&monic, w), p, w, max_iterations)?;
        for approx in candidates {
            let center = exact(&approx)?;
            let radius = radius(&f, &df, &center, &tol)?;
            out.push(CertifiedComplexRoot {
                center,
                radius,
                multiplicity,
            });
        }
    }
    for (i, disk) in out.iter().enumerate() {
        if !out[..i].iter().all(|other| disk.disjoint(other)) {
            return Err(Error::NoConvergence);
        }
    }
    out.sort_by(|x, y| {
        x.center
            .re
            .cmp(&y.center.re)
            .then_with(|| x.center.im.cmp(&y.center.im))
    });
    Ok(out)
}

/// As [`isolate_gaussian_roots`], for exact binary complex coefficients.
/// Nonfinite components give [`Error::Domain`]. Stored exponents of
/// magnitude above `2^20` give [`Error::ResourceLimit`] before expanding
/// an exponent into a large rational.
pub fn isolate_complex_roots(
    poly: &Poly<C>,
    bits: u64,
    max_iterations: usize,
) -> Result<Vec<CertifiedComplexRoot>> {
    isolate_gaussian_roots(&exact_polynomial(poly.coeffs())?, bits, max_iterations)
}

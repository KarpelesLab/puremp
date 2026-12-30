//! Numerical and certified real and complex roots of polynomials.
//!
//! [`isolate_complex_roots`] and [`isolate_gaussian_roots`] certify all complex
//! roots in disjoint closed disks with exact radii and multiplicities.
//!
//! [`isolate_real_roots`] and [`isolate_float_roots`] isolate distinct real
//! roots in disjoint closed rational intervals with certified error bounds.
//!
//! [`polynomial_roots`] accepts real coefficients and [`complex_roots`]
//! accepts complex coefficients. Both return all roots, with multiplicity,
//! sorted by real part and then imaginary part. They treat the input floats
//! as exact binary numbers. Small coefficient errors can split a repeated
//! root or move ill-conditioned roots substantially.
//!
//! The solver uses simultaneous Ehrlich–Aberth iterations, with starting
//! radii from the upper convex hull of the coefficient magnitudes on a
//! binary logarithmic scale. Exact squarefree decomposition separates
//! multiple roots before iteration. A modular coprimality test usually
//! avoids the more costly rational arithmetic.
//!
//! Results of the two numerical solvers are approximations. Small corrections and residuals
//! do not prove a forward error bound. Increase the precision to check
//! sensitive roots. A mathematically real root may have a small imaginary
//! residue, and the order of roots with nearly equal real parts may change.
//!
//! ```
//! use puremp::{Float, Int, Poly, RoundingMode::Nearest, roots::polynomial_roots};
//! let num = |n: i64| Float::from_int(&Int::from(n), 100, Nearest);
//! let p = Poly::new(vec![num(1), num(0), num(1)]); // 1 + x²
//! let z = polynomial_roots(&p, 100, 32)?;
//! assert_eq!(z.len(), 2);
//! assert!(z.iter().all(|v| v.im.abs() == num(1)));
//! # Ok::<(), puremp::Error>(())
//! ```

use crate::{
    Complex, Error, Float, Int, ModInt, Poly, Rational, Result, Ring, RoundingMode::Nearest,
};
use alloc::vec::Vec;

type C = Complex<Float>;
type Q = Complex<Rational>;

fn real(x: Float) -> C {
    let p = x.precision();
    C::new(x, Float::zero(p))
}
fn one(w: u64) -> Float {
    Float::from_int(&Int::ONE, w, Nearest)
}
fn round(z: &C, w: u64) -> C {
    C::new(z.re.round(w, Nearest), z.im.round(w, Nearest))
}
fn leading(x: &Float) -> Option<i128> {
    x.exponent()
        .map(|e| i128::from(e) + i128::from(x.precision()) - 1)
}

// Use a prime congruent to 3 mod 4 so the Gaussian residues are a field.
// A nonzero resultant modulo this prime proves coprimality over Q(i).
fn is_squarefree(a: &[C]) -> bool {
    const PRIME: i64 = 2_147_483_647;
    let residue = |n: Int| ModInt::new(n, Int::from(PRIME));
    let two = residue(Int::from(2));
    let reduce = |x: &Float| {
        let Some(e) = x.exponent() else {
            return residue(Int::ZERO);
        };
        let mant = residue(Int::from(x.significand().unwrap().clone()));
        let y = mant * two.pow(&Int::from(e.rem_euclid(PRIME - 1)));
        if x.is_sign_negative() { -y } else { y }
    };
    let f = Poly::new(
        a.iter()
            .map(|z| Complex::new(reduce(&z.re), reduce(&z.im)))
            .collect(),
    );
    if f.coeffs().len() != a.len() {
        return false;
    }
    f.gcd(&f.derivative()).degree() == Some(0)
}

// Yun's squarefree decomposition in characteristic zero. The exact fallback
// must not expand a tiny exponent field into an unbounded integer.
fn factors(a: &[C], w: u64) -> Result<Vec<(Vec<C>, usize)>> {
    if a.len() <= 2 || is_squarefree(a) {
        return Ok(alloc::vec![(a.iter().map(|c| round(c, w)).collect(), 1)]);
    }
    let f = exact_polynomial(a)?;
    Ok(exact_factors(&f)
        .into_iter()
        .map(|(part, m)| (rounded_coeffs(&part, w), m))
        .collect())
}

fn exact(z: &C) -> Result<Q> {
    let scalar = |x: &Float| {
        if x.exponent().is_some_and(|e| e.unsigned_abs() > 1 << 20) {
            return Err(Error::ResourceLimit);
        }
        x.to_rational().ok_or(Error::Domain)
    };
    Ok(Q::new(scalar(&z.re)?, scalar(&z.im)?))
}

fn exact_polynomial(a: &[C]) -> Result<Poly<Q>> {
    Ok(Poly::new(a.iter().map(exact).collect::<Result<_>>()?))
}

fn rounded_coeffs(part: &Poly<Q>, w: u64) -> Vec<C> {
    part.coeffs()
        .iter()
        .map(|z| {
            C::new(
                Float::from_rational(&z.re, w, Nearest),
                Float::from_rational(&z.im, w, Nearest),
            )
        })
        .collect()
}

fn exact_factors(f: &Poly<Q>) -> Vec<(Poly<Q>, usize)> {
    let mut repeated = f.gcd(&f.derivative());
    let mut distinct = f.div_rem(&repeated).0;
    let mut parts = Vec::new();
    let mut multiplicity = 1;
    while distinct.degree().unwrap_or(0) > 0 {
        let next = distinct.gcd(&repeated);
        let part = distinct.div_rem(&next).0;
        if part.degree().unwrap_or(0) > 0 {
            parts.push((part, multiplicity));
        }
        repeated = repeated.div_rem(&next).0;
        distinct = next;
        multiplicity += 1;
    }
    parts
}

fn initial(a: &[C], w: u64) -> Result<Vec<C>> {
    let n = a.len() - 1;
    let mut hull: Vec<(i128, i128)> = Vec::new();
    for (i, c) in a.iter().enumerate() {
        let Some(h) = leading(&c.re).max(leading(&c.im)) else {
            continue;
        };
        let i = i as i128;
        while hull.len() >= 2 {
            let (x, y) = hull[hull.len() - 2];
            let (u, v) = hull[hull.len() - 1];
            if (v - y) * (i - u) > (h - v) * (u - x) {
                break;
            }
            hull.pop();
        }
        hull.push((i, h));
    }
    let step = Float::pi(w, Nearest) * Float::from_int(&Int::from(2), w, Nearest)
        / Float::from_int(&Int::from(n), w, Nearest);
    let unit = |theta: &Float| -> Result<C> {
        let (sin, cos) = theta.checked_sin_cos(w, Nearest)?;
        Ok(C::new(cos, sin))
    };
    let rotation = unit(&step)?;
    // An asymmetric angular shift avoids forcing conjugate or real iterates
    // when the roots do not have the corresponding symmetry.
    let mut phase = unit(&(step * Float::from_int_exp(&Int::from(3), -3, w, Nearest)))?;
    let mut roots = Vec::with_capacity(n);
    for edge in hull.windows(2) {
        let count = edge[1].0 - edge[0].0;
        let exp = (edge[0].1 - edge[1].1).div_euclid(count);
        let radius = Float::checked_from_int_exp(
            &Int::ONE,
            i64::try_from(exp).map_err(|_| Error::Overflow)?,
            w,
            Nearest,
        )?;
        for _ in 0..count {
            roots.push(C::new(&radius * &phase.re, &radius * &phase.im));
            phase = phase.mul(&rotation);
        }
    }
    Ok(roots)
}

fn max_norm(z: &C) -> Float {
    let (x, y) = (z.re.abs(), z.im.abs());
    if x > y { x } else { y }
}

// Check the roots as a set as well as individually. A duplicate converging
// to the wrong root may pass every individual residual test. Compute both
// a_n ∏(x-z_j) and the corresponding coefficientwise absolute majorant.
fn reconstructs(a: &[C], roots: &[C], eps: &Float) -> bool {
    let top = a.last().unwrap();
    let mut coeff = alloc::vec![top.clone()];
    let mut scale = alloc::vec![top.abs()];
    for z in roots {
        let r = z.abs();
        coeff.push(coeff.last().unwrap().clone());
        scale.push(scale.last().unwrap().clone());
        for i in (1..coeff.len() - 1).rev() {
            coeff[i] = coeff[i - 1].sub(&coeff[i].mul(z));
            scale[i] = &scale[i - 1] + &(&scale[i] * &r);
        }
        coeff[0] = coeff[0].mul(z).neg();
        scale[0] = &scale[0] * &r;
    }
    a.iter()
        .zip(coeff)
        .zip(scale)
        .all(|((x, y), s)| max_norm(&x.sub(&y)) <= eps * &s)
}

fn simple(a: &[C], p: u64, w: u64, max_iterations: usize) -> Result<Vec<C>> {
    let n = a.len() - 1;
    if n == 1 {
        // In -a0*conj(a1) either component can nearly cancel. Preserve
        // both products exactly before that addition or subtraction.
        if a.iter().all(|c| !c.re.is_zero() && !c.im.is_zero()) {
            let wide = 2 * w;
            if wide >= 1 << 30 {
                return Err(Error::ResourceLimit);
            }
            return Ok(alloc::vec![
                round(&a[0], wide).neg().div(&round(&a[1], wide))
            ]);
        }
        return Ok(alloc::vec![a[0].neg().div(&a[1])]);
    }
    if max_iterations == 0 {
        return Err(Error::NoConvergence);
    }
    let mut roots = initial(a, w)?;
    let mut next = Vec::with_capacity(n);
    let eps = Float::from_int_exp(&Int::ONE, -(p as i64) - 12, w, Nearest);
    let check = Float::from_int_exp(&Int::ONE, -(p as i64) - 4, w, Nearest);
    let unit = real(one(w));
    let zero = real(Float::zero(w));
    let magnitudes: Vec<_> = a.iter().map(C::abs).collect();
    for _ in 0..max_iterations {
        let mut converged = true;
        next.clear();
        for (i, z) in roots.iter().enumerate() {
            let radius = z.abs();
            let mut f = a[n].clone();
            let mut df = zero.clone();
            let mut scale = magnitudes[n].clone();
            for k in (0..n).rev() {
                df = df.mul(z).add(&f);
                f = f.mul(z).add(&a[k]);
                scale = &(&scale * &radius) + &magnitudes[k];
            }
            let mut sum = zero.clone();
            for (j, y) in roots.iter().enumerate() {
                if i != j {
                    let distance = z.sub(y);
                    if distance.is_zero() {
                        return Err(Error::NoConvergence);
                    }
                    sum = sum.add(&unit.div(&distance));
                }
            }
            let denominator = df.sub(&f.mul(&sum));
            if denominator.is_zero() {
                return Err(Error::NoConvergence);
            }
            let delta = f.div(&denominator);
            if max_norm(&delta) > &eps * &radius || max_norm(&f) > &eps * &scale {
                converged = false;
            }
            next.push(z.sub(&delta));
        }
        core::mem::swap(&mut roots, &mut next);
        if converged {
            if reconstructs(a, &roots, &check) {
                return Ok(roots);
            }
            return Err(Error::NoConvergence);
        }
    }
    Err(Error::NoConvergence)
}

/// Finds all complex roots of a real polynomial. Arguments, precision and
/// convergence criteria are as for [`complex_roots`].
pub fn polynomial_roots(
    poly: &Poly<Float>,
    precision: u64,
    max_iterations: usize,
) -> Result<Vec<Complex<Float>>> {
    let a = Poly::new(poly.coeffs().iter().cloned().map(real).collect());
    complex_roots(&a, precision, max_iterations)
}

/// Finds the roots of a complex polynomial, sorted lexicographically with
/// repeated roots listed according to their exact multiplicity. Components
/// are rounded to `precision` bits. A nonzero constant has no roots.
///
/// Each squarefree factor gets at most `max_iterations` simultaneous updates,
/// each quadratic in its degree. Linear factors and zero roots are solved
/// directly. The iteration checks relative corrections, scaled Horner
/// residuals and a coefficientwise reconstruction of the factor.
///
/// Returns [`Error::Domain`] for the zero polynomial, nonfinite coefficients
/// or zero precision. [`Error::NoConvergence`] covers collisions, degenerate
/// corrections, failed reconstruction and iteration exhaustion. Complex
/// linear factors may double the working precision to preserve small
/// components when multiplying by the conjugate. Guarded
/// precision at or above `2^30` bits, or a stored exponent of magnitude
/// above `2^20` during exact squarefree decomposition, returns
/// [`Error::ResourceLimit`]. [`Error::Overflow`] covers size arithmetic or
/// input leading exponents of magnitude at least `2^56 / (degree + 1)`.
pub fn complex_roots(
    poly: &Poly<Complex<Float>>,
    precision: u64,
    max_iterations: usize,
) -> Result<Vec<Complex<Float>>> {
    let a = poly.coeffs();
    if precision == 0 || a.is_empty() {
        return Err(Error::Domain);
    }
    let mut w = precision.checked_mul(2).ok_or(Error::Overflow)?;
    for x in a.iter().flat_map(|c| [&c.re, &c.im]) {
        if !x.is_finite() {
            return Err(Error::Domain);
        }
        if leading(x).is_some_and(|e| e.abs() >= (1i128 << 56) / a.len() as i128) {
            return Err(Error::Overflow);
        }
        w = w.max(x.precision());
    }
    w = w
        .checked_add(32 + u64::from(usize::BITS - a.len().leading_zeros()))
        .ok_or(Error::Overflow)?;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    let zeros = a.iter().take_while(|z| z.is_zero()).count();
    let mut output = alloc::vec![real(Float::zero(precision));zeros];
    if zeros + 1 < a.len() {
        for (factor, multiplicity) in factors(&a[zeros..], w)? {
            for z in simple(&factor, precision, w, max_iterations)? {
                output.extend(core::iter::repeat_n(round(&z, precision), multiplicity));
            }
        }
    }
    output.sort_by(|x, y| {
        x.re.partial_cmp(&y.re)
            .unwrap()
            .then_with(|| x.im.partial_cmp(&y.im).unwrap())
    });
    Ok(output)
}

mod certified;
pub use certified::{
    CertifiedRoot, isolate_float_roots, isolate_float_roots_in, isolate_real_roots,
    isolate_real_roots_in,
};

mod disks;
pub use disks::{CertifiedComplexRoot, isolate_complex_roots, isolate_gaussian_roots};

//! Functions of a complex matrix by scaling and triangular recurrences.
use super::{
    Error, Float, Int, Matrix, Nearest, Result,
    complex::{C, divide, embed, hermitian, real, rounded, work, zero},
    complex_schur,
    direct::require_nonsingular,
    one, tolerance,
};

type M = Matrix<C>;

fn precision(a: &M, p: u64) -> Result<u64> {
    if !a.is_square() {
        return Err(Error::Domain);
    }
    work(a.as_slice().iter(), a.rows(), p)
}

fn is_zero(x: &C) -> bool {
    x.re.is_zero() && x.im.is_zero()
}
fn diagonal(a: &M) -> bool {
    (0..a.rows()).all(|i| (0..a.cols()).all(|j| i == j || is_zero(a.get(i, j))))
}

fn map(a: &M, mut f: impl FnMut(&C) -> Result<C>) -> Result<M> {
    let data = a.as_slice().iter().map(&mut f).collect::<Result<_>>()?;
    Ok(M::new(a.rows(), a.cols(), data))
}

fn product(a: &M, b: &M, w: u64) -> Result<M> {
    // Triangular and banded series can spend most of their time on
    // zero terms. Build one nonzero column at a time. These internal
    // products use nearest rounding and omit exact zeros as before.
    let n = a.rows();
    if n < 6 || b.as_slice().iter().filter(|z| is_zero(z)).count() < n * n / 4 {
        return a.checked_complex_mul(b, w, Nearest);
    }
    let mut out = M::filled(zero(w), n, n);
    let mut column = alloc::vec::Vec::with_capacity(n);
    for j in 0..n {
        column.clear();
        column.extend(
            (0..n)
                .map(|k| (k, b.get(k, j)))
                .filter(|(_, z)| !is_zero(z)),
        );
        if column.is_empty() {
            continue;
        }
        for i in 0..n {
            let pairs = column.iter().filter_map(|&(k, y)| {
                let x = a.get(i, k);
                (!is_zero(x)).then_some((x, y))
            });
            out.set(i, j, C::dot_pairs::<false>(pairs, w, Nearest)?);
        }
    }
    Ok(out)
}

// The row sum with |Re| + |Im| bounds the complex infinity norm.
fn norm(a: &M, w: u64) -> Result<Float> {
    let mut largest = Float::zero(w);
    for i in 0..a.rows() {
        let mut sum = Float::zero(w);
        for j in 0..a.cols() {
            let z = a.get(i, j);
            sum = sum
                .checked_add(&z.re.abs(), w, Nearest)?
                .checked_add(&z.im.abs(), w, Nearest)?;
        }
        if sum > largest {
            largest = sum;
        }
    }
    Ok(largest)
}

// A tiny imaginary Schur error can move a negative eigenvalue off
// the branch cut. On Hermitian input the domain check is exactly the
// positive-definiteness test, including its exact pivot fallback.
fn require_domain(a: &M, w: u64) -> Result<()> {
    let b = embed(a, w)?;
    if hermitian(a) {
        super::cholesky(&b, w).map(drop)
    } else {
        require_nonsingular(&b)
    }
}

// These analytic functions preserve Hermitian symmetry on their domains.
// Reuse one computed triangle so the output passes exact symmetry checks.
fn finish(a: &M, value: &M, p: u64) -> Result<M> {
    if !hermitian(a) {
        return rounded(value, p);
    }
    let mut result = M::filled(zero(p), a.rows(), a.rows());
    for i in 0..a.rows() {
        result.set(i, i, real(value.get(i, i).re.checked_round(p, Nearest)?));
        for j in 0..i {
            let z = super::complex::round(value.get(i, j), p)?;
            result.set(j, i, z.conj());
            result.set(i, j, z);
        }
    }
    Ok(result)
}

fn transform(a: &M, q: &M, t: &M, w: u64, p: u64) -> Result<M> {
    finish(a, &product(&product(q, t, w)?, &q.adjoint(), w)?, p)
}

fn scale(z: &C, n: i128) -> Result<C> {
    Ok(C::new(z.re.checked_ldexp(n)?, z.im.checked_ldexp(n)?))
}

/// Exponential of a complex square matrix by scaling and squaring.
/// The Taylor series uses complex fused multiply-adds on the scaled
/// matrix. Diagonal entries of a diagonal input use scalar exponentials.
/// At most 4096 squarings are supported. One guard bit per squaring
/// compensates for error amplification. See [`super`] for general limits.
/// The approximation is normwise and can lose accuracy on nonnormal inputs.
/// Hermitian input gives an exactly Hermitian result.
pub fn complex_matrix_exp(a: &M, p: u64) -> Result<M> {
    let base = precision(a, p)?;
    let n = a.rows();
    if diagonal(a) {
        let mut out = M::filled(zero(p), n, n);
        for i in 0..n {
            out.set(i, i, a.get(i, i).checked_exp(p, Nearest)?);
        }
        return Ok(out);
    }
    let size = norm(a, base)?;
    let s = (size.exponent().unwrap() + base as i64 + 1).max(0);
    let w = base + s as u64;
    if s > 4096 || w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    let b = map(&rounded(a, w)?, |z| scale(z, -i128::from(s)))?;
    let mut sum = M::identity_like(&real(one(w)), n);
    let mut term = sum.clone();
    let eps = tolerance(w);
    for k in 1..=w {
        let d = Float::from_int(&Int::from(k), w, Nearest);
        term = map(&product(&term, &b, w)?, |z| divide(z, &d, w))?;
        sum = sum.add(&term);
        let length = norm(&term, w)?;
        if length.is_zero() || (length <= eps && k + 1 >= n as u64) {
            break;
        }
    }
    for _ in 0..s {
        sum = product(&sum, &sum, w)?;
    }
    finish(a, &sum, p)
}

// R²=T. On the diagonal take principal roots. Each off-diagonal
// element solves a scalar Sylvester equation with coefficient Rii+Rjj.
fn triangular_root(t: &M, w: u64) -> Result<M> {
    let mut r = M::filled(zero(w), t.rows(), t.rows());
    for j in 0..t.rows() {
        let z = t.get(j, j);
        if z.im.is_zero() && (z.re.is_zero() || z.re.is_sign_negative()) {
            return Err(Error::Domain);
        }
        r.set(j, j, z.checked_sqrt(w, Nearest)?);
        for i in (0..j).rev() {
            let rhs = t
                .get(i, j)
                .residual_pairs::<false>((i + 1..j).map(|k| (r.get(i, k), r.get(k, j))), w)?;
            let d = r.get(i, i).add(r.get(j, j));
            if is_zero(&d) {
                return Err(Error::NoConvergence);
            }
            r.set(i, j, rhs.checked_div(&d, w, Nearest)?);
        }
    }
    Ok(r)
}

/// Principal complex matrix square root by Schur reduction and triangular
/// substitution. Requires the spectrum to avoid the nonpositive real axis.
/// Diagonal matrices additionally accept zeros and negative reals using
/// scalar square roots with the sign of the imaginary zero.
///
/// `max_steps` limits QR iteration. For nondiagonal Hermitian inputs,
/// Cholesky checks positive definiteness and the result is Hermitian.
/// This check and the general nonsingularity check use the real
/// representation of order 2n. See [`super::matrix_sqrt`] for resource
/// limits. General branch classification is numerical and accuracy
/// degrades near the cut or for severely nonnormal inputs.
pub fn complex_matrix_sqrt(a: &M, p: u64, max_steps: usize) -> Result<M> {
    let w = precision(a, p)?;
    if diagonal(a) {
        let mut out = M::filled(zero(p), a.rows(), a.rows());
        for i in 0..a.rows() {
            out.set(i, i, a.get(i, i).checked_sqrt(p, Nearest)?);
        }
        return Ok(out);
    }
    require_domain(a, w)?;
    let s = complex_schur(a, w, max_steps)?;
    transform(a, &s.q, &triangular_root(&s.t, w)?, w, p)
}

/// Principal complex matrix logarithm by inverse scaling and squaring.
/// Repeated triangular square roots reduce the argument to within ¼
/// of the identity, where the log(1 + X) series converges geometrically.
/// Near the identity the method bypasses Schur reduction.
///
/// Requires the spectrum to avoid the nonpositive real axis. A diagonal
/// input additionally accepts negative real entries with scalar branch
/// selection by signed zero. `max_steps` limits the QR steps and the
/// number of roots separately. See [`complex_matrix_sqrt`] for limitations.
pub fn complex_matrix_log(a: &M, p: u64, max_steps: usize) -> Result<M> {
    let w = precision(a, p)?;
    let n = a.rows();
    if diagonal(a) {
        let mut out = M::filled(zero(p), n, n);
        for i in 0..n {
            out.set(i, i, a.get(i, i).checked_ln(p, Nearest)?);
        }
        return Ok(out);
    }
    let id = M::identity_like(&real(one(w)), n);
    let quarter = one(w).checked_ldexp(-2)?;
    let mut delta = rounded(a, w)?.sub(&id);
    let mut roots = 0usize;
    let mut q = None;
    if norm(&delta, w)? > quarter {
        require_domain(a, w)?;
        let s = complex_schur(a, w, max_steps)?;
        q = Some(s.q);
        let mut t = s.t;
        delta = t.sub(&id);
        while norm(&delta, w)? > quarter {
            if roots == max_steps {
                return Err(Error::NoConvergence);
            }
            t = triangular_root(&t, w)?;
            roots += 1;
            delta = t.sub(&id);
        }
    }
    let eps = tolerance(w) * norm(&delta, w)?;
    let mut sum = delta.clone();
    let mut power = delta.clone();
    for k in 2..=w {
        power = product(&power, &delta, w)?;
        let d = Float::from_int(&Int::from(k), w, Nearest);
        let term = map(&power, |z| divide(z, &d, w))?;
        sum = if k % 2 == 0 {
            sum.sub(&term)
        } else {
            sum.add(&term)
        };
        let size = norm(&term, w)?;
        if size.is_zero() || (size <= eps && k + 1 >= n as u64) {
            break;
        }
    }
    if let Some(q) = q {
        let scaled = map(&sum, |z| scale(z, roots as i128))?;
        transform(a, &q, &scaled, w, p)
    } else {
        finish(a, &sum, p)
    }
}

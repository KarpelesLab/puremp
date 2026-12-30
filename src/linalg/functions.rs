//! Real matrix functions by scaling and inverse scaling.

use super::{
    Error, Float, Int, Matrix, Nearest, Result, Vec, extreme_exponent, lu, one, rounded, schur,
    tolerance, working_precision,
};

type M = Matrix<Float>;

pub(super) fn work(a: &M, p: u64) -> Result<u64> {
    if !a.is_square() || p == 0 {
        return Err(Error::Domain);
    }
    let precision = a.as_slice().iter().map(Float::precision).max().unwrap_or(0);
    working_precision(a, p.max(precision))
}

pub(super) fn diagonal(a: &M) -> bool {
    (0..a.rows()).all(|i| (0..a.cols()).all(|j| i == j || a.get(i, j).is_zero()))
}

fn row_norm(a: &M, w: u64) -> Float {
    (0..a.rows())
        .map(|i| (0..a.cols()).fold(Float::zero(w), |s, j| s + a.get(i, j).abs()))
        .max_by(|x, y| x.partial_cmp(y).unwrap())
        .unwrap_or_else(|| Float::zero(w))
}

fn product(a: &M, b: &M, w: u64) -> Result<M> {
    debug_assert_eq!(a.cols(), b.rows());
    let mut out = Matrix::zeros_with_precision(a.rows(), b.cols(), w);
    for i in 0..a.rows() {
        for k in 0..a.cols() {
            let x = a.get(i, k);
            if x.is_zero() {
                continue;
            }
            for j in 0..b.cols() {
                let y = b.get(k, j);
                if !y.is_zero() {
                    out.set(i, j, x.checked_fma(y, out.get(i, j), w, Nearest)?);
                }
            }
        }
    }
    Ok(out)
}

fn scaled(a: &M, scale: &Float, w: u64) -> Result<M> {
    let entries = a
        .as_slice()
        .iter()
        .map(|x| x.checked_mul(scale, w, Nearest))
        .collect::<Result<Vec<_>>>()?;
    Ok(Matrix::new(a.rows(), a.cols(), entries))
}

fn reciprocal(k: u64, w: u64) -> Float {
    one(w) / Float::from_int(&Int::from(k), w, Nearest)
}

fn pow2(k: i64, w: u64) -> Float {
    Float::from_int_exp(&Int::ONE, k, w, Nearest)
}

/// Matrix exponential of a real square matrix. Scales by a power of two
/// until the maximum absolute row sum is at most ½, sums a Taylor series,
/// then squares back. Guards include one extra bit per squaring. Diagonal
/// matrices use scalar exponentials directly.
///
/// Returns [`Error::ResourceLimit`] if a nondiagonal input needs over
/// 4096 squarings or the working precision reaches `2^30` bits.
/// [`Error::Overflow`] covers unrepresentable intermediate or output
/// exponents. The approximation targets normwise accuracy, so a small
/// entry can have large relative error. Nonnormal inputs can be ill-conditioned.
pub fn matrix_exp(a: &M, precision: u64) -> Result<M> {
    let p = work(a, precision)?;
    let n = a.rows();
    if diagonal(a) {
        let mut out = Matrix::zeros_with_precision(n, n, precision);
        for i in 0..n {
            out.set(i, i, a.get(i, i).checked_exp(precision, Nearest)?);
        }
        return Ok(out);
    }
    let size = row_norm(a, p);
    let scale = (size.exponent().unwrap() + p as i64 + 1).max(0);
    if scale > 4096 || p + scale as u64 >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    let w = p + scale as u64;
    let b = rounded(a, w).scalar_mul(&pow2(-scale, w));
    let mut sum = Matrix::identity_like(&one(w), n);
    let mut term = sum.clone();
    let eps = tolerance(w);
    for k in 1..=w {
        term = scaled(&product(&term, &b, w)?, &reciprocal(k, w), w)?;
        sum = sum.add(&term);
        let size = row_norm(&term, w);
        if size.is_zero() || (size <= eps && k + 1 >= n as u64) {
            break;
        }
    }
    for _ in 0..scale {
        sum = product(&sum, &sum, w)?;
    }
    scaled(&sum, &one(precision), precision)
}

pub(super) fn blocks(t: &M) -> Vec<(usize, usize)> {
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < t.rows() {
        let width = if i + 1 < t.rows() && !t.get(i + 1, i).is_zero() {
            2
        } else {
            1
        };
        blocks.push((i, width));
        i += width;
    }
    blocks
}

// The principal root R of a real Schur form has the same block structure.
// Diagonal 2×2 blocks contain a complex conjugate pair. Their real square
// root has diagonal midpoint α, where α² = (sqrt(det T) + trace(T)/2) / 2.
fn schur_root(t: &M, w: u64) -> Result<M> {
    let n = t.rows();
    let mut r = Matrix::zeros_with_precision(n, n, w);
    let blocks = blocks(t);
    for &(i, width) in &blocks {
        if width == 1 {
            let x = t.get(i, i);
            if x.is_zero() || x.is_sign_negative() {
                return Err(Error::Domain);
            }
            r.set(i, i, x.checked_sqrt(w, Nearest)?);
        } else {
            let [a, b, c, d] = super::schur::block(t, i, w);
            let high = a.precision();
            let half = pow2(-1, high);
            let mid = (&a + &d) * &half;
            let delta = (&a - &d) * &half;
            let bc = &b * &c;
            let imag2 = -(&delta * &delta + &bc);
            if imag2.is_sign_negative() || imag2.is_zero() {
                return Err(Error::NoConvergence);
            }
            let modulus = (a * d - bc).checked_sqrt(high, Nearest)?;
            let alpha2 = if mid.is_sign_negative() {
                // Rationalize the small difference near the negative axis.
                imag2 / (modulus - &mid) * half
            } else {
                (modulus + mid) * half
            };
            let alpha = alpha2.checked_sqrt(high, Nearest)?;
            let twice = &alpha + &alpha;
            let offset = delta / &twice;
            r.set(i, i, (&alpha + &offset).round(w, Nearest));
            r.set(i + 1, i + 1, (&alpha - &offset).round(w, Nearest));
            r.set(i, i + 1, b.checked_div(&twice, w, Nearest)?);
            r.set(i + 1, i, c.checked_div(&twice, w, Nearest)?);
        }
    }
    for j in 1..blocks.len() {
        let (b, cols) = blocks[j];
        for &(a, rows) in blocks[..j].iter().rev() {
            // Raa X + X Rbb = Tab − Σ Rak Rkb. At most four unknowns.
            let rhs = block_rhs(t, (&r, &r, &r), (a, rows), (b, cols), w, true)?;
            let solution = solve_block(&r, &r, (a, rows), (b, cols), &rhs, w)?;
            for (k, x) in solution.into_iter().enumerate() {
                r.set(a + k / cols, b + k % cols, x);
            }
        }
    }
    if r.as_slice().iter().any(extreme_exponent) {
        return Err(Error::Overflow);
    }
    Ok(r)
}

pub(super) fn solve(a: &M, b: &M, w: u64) -> Result<M> {
    let f = lu(a, w)?;
    let mut out = Matrix::zeros_with_precision(a.rows(), b.cols(), w);
    for j in 0..b.cols() {
        let col = (0..b.rows())
            .map(|i| b.get(i, j).clone())
            .collect::<Vec<_>>();
        for (i, x) in f.solve(&col, w)?.into_iter().enumerate() {
            out.set(i, j, x);
        }
    }
    Ok(out)
}

/// Principal real matrix logarithm of a square matrix with no eigenvalues
/// on the nonpositive real axis. Uses real Schur reduction and repeated
/// principal block square roots until `‖T − I‖∞ ≤ ½`, then evaluates
/// `2 atanh((T − I)/(T + I))` as an odd series. Inputs already near the
/// identity bypass Schur reduction. Diagonal entries of a diagonal matrix
/// are handled by scalar logarithms.
///
/// `max_steps` limits QR steps and, separately, square roots. Exhausting
/// either budget yields [`Error::NoConvergence`]. A singular input or a
/// detected negative real eigenvalue yields [`Error::Domain`]. A failed
/// modular nonsingularity test invokes exact elimination under the same
/// resource limits as [`lu`]. Ill-conditioning
/// near the branch cut and nonnormality can cause substantial loss of
/// accuracy. Neither spectral classification nor output rounding is certified.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::{matrix_exp,matrix_log}};
/// let f=|x| Float::from_f64(x,96,Nearest);
/// let a=Matrix::new(2,2,[0.,2.,0.,0.].map(f).to_vec());
/// let exp=matrix_exp(&a,96)?;
/// assert_eq!(exp.get(0,1), &f(2.));
/// assert_eq!(matrix_log(&exp,96,16)?,a);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn matrix_log(a: &M, precision: u64, max_steps: usize) -> Result<M> {
    let w = work(a, precision)?;
    let n = a.rows();
    if diagonal(a) {
        let mut result = Matrix::zeros_with_precision(n, n, precision);
        for i in 0..n {
            result.set(i, i, a.get(i, i).checked_ln(precision, Nearest)?);
        }
        return Ok(result);
    }
    let id = Matrix::identity_like(&one(w), n);
    let half = pow2(-1, w);
    let mut t = rounded(a, w);
    let mut delta = t.sub(&id);
    let mut q = None;
    let mut roots = 0;
    if row_norm(&delta, w) > half {
        super::direct::require_nonsingular(a)?;
        let s = schur(&t, w, max_steps)?;
        q = Some(s.q);
        t = s.t;
        delta = t.sub(&id);
        while row_norm(&delta, w) > half {
            if roots == max_steps {
                return Err(Error::NoConvergence);
            }
            t = schur_root(&t, w)?;
            roots += 1;
            delta = t.sub(&id);
        }
    }
    let z = solve(&t.add(&id), &delta, w)?;
    let z2 = product(&z, &z, w)?;
    let mut power = z.clone();
    let mut sum = z;
    let eps = tolerance(w) * row_norm(&sum, w);
    for k in 1..=w {
        power = product(&power, &z2, w)?;
        let term = scaled(&power, &reciprocal(2 * k + 1, w), w)?;
        sum = sum.add(&term);
        let size = row_norm(&term, w);
        if size.is_zero() || (size <= eps && 2 * k + 2 >= n as u64) {
            break;
        }
    }
    let mut result = sum.scalar_mul(&pow2(roots as i64 + 1, w));
    if let Some(q) = q {
        result = product(&product(&q, &result, w)?, &q.transpose(), w)?;
    }
    Ok(rounded(&result, precision))
}

// The known part of AX + XB is a sum over two off-diagonal block
// strips. In R² the two strips coincide, so count the inner terms once.
fn block_rhs(
    c: &M,
    (a, x, b): (&M, &M, &M),
    (row, rows): (usize, usize),
    (col, cols): (usize, usize),
    w: u64,
    square: bool,
) -> Result<Vec<Float>> {
    let mut rhs = Vec::with_capacity(rows * cols);
    for i in row..row + rows {
        for j in col..col + cols {
            let mut z = c.get(i, j).clone();
            for l in row + rows..if square { col } else { a.cols() } {
                z = a.get(i, l).neg().checked_fma(x.get(l, j), &z, w, Nearest)?;
            }
            if !square {
                for l in 0..col {
                    z = b.get(l, j).neg().checked_fma(x.get(i, l), &z, w, Nearest)?;
                }
            }
            rhs.push(z);
        }
    }
    Ok(rhs)
}

// Solve a single block equation with between one and four unknowns.
// The rows of X are stacked consecutively in the local coordinate vector.
fn solve_block(
    a: &M,
    b: &M,
    (row, rows): (usize, usize),
    (col, cols): (usize, usize),
    rhs: &[Float],
    w: u64,
) -> Result<Vec<Float>> {
    let size = rows * cols;
    let mut coeff = Matrix::zeros_with_precision(size, size, w);
    for i in 0..rows {
        for j in 0..cols {
            let ix = i * cols + j;
            for l in 0..rows {
                coeff.set(ix, l * cols + j, a.get(row + i, row + l).clone());
            }
            for l in 0..cols {
                let iy = i * cols + l;
                coeff.set(ix, iy, coeff.get(ix, iy) + b.get(col + l, col + j));
            }
        }
    }
    if size == 1 {
        let d = coeff.get(0, 0);
        if d.is_zero() {
            return Err(Error::Domain);
        }
        Ok(alloc::vec![rhs[0].checked_div(d, w, Nearest)?])
    } else {
        lu(&coeff, w)?.solve(rhs, w)
    }
}

/// Solves the real Sylvester equation `A X + X B = C` by the Bartels–Stewart
/// algorithm. For square `A` and `B` of orders `m` and `n`, respectively,
/// `C` and the solution are `m × n`. Reduces each coefficient matrix to
/// real Schur form and solves for blocks of at most four entries at a time.
/// Storage is quadratic in `m + n`. Each Schur reduction has its own
/// `max_steps` budget.
///
/// The solution is unique when the spectra of `A` and `−B` are disjoint.
/// A detected singular block or incompatible shape gives [`Error::Domain`].
/// Spectral separation is numerical. Nearly coincident spectra can lead
/// to large errors or an undetected singularity. See [`schur`] and [`lu`]
/// for precision limits and other errors.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::solve_sylvester};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let a = Matrix::new(2, 2, [1., 1., 0., 2.].map(f).to_vec());
/// let b = Matrix::new(1, 1, vec![f(3.)]);
/// let c = Matrix::new(2, 1, vec![f(6.), f(10.)]);
/// let x = solve_sylvester(&a, &b, &c, 96, 0)?;
/// assert_eq!(a.mul(&x).add(&x.mul(&b)), c);
/// # Ok::<(),puremp::Error>(())
/// ```
pub fn solve_sylvester(a: &M, b: &M, c: &M, precision: u64, max_steps: usize) -> Result<M> {
    if c.rows() != a.rows() || c.cols() != b.rows() {
        return Err(Error::Domain);
    }
    let cp = c.as_slice().iter().map(Float::precision).max().unwrap_or(0);
    let w = work(a, precision)?
        .max(work(b, precision)?)
        .max(working_precision(c, precision.max(cp))?);
    if c.as_slice().is_empty() {
        return Ok(rounded(c, precision));
    }
    let l = schur(a, w, max_steps)?;
    let r = schur(b, w, max_steps)?;
    let d = product(&product(&l.q.transpose(), c, w)?, &r.q, w)?;
    let mut y = Matrix::zeros_with_precision(c.rows(), c.cols(), w);
    let left = blocks(&l.t);
    for col in blocks(&r.t) {
        for &row in left.iter().rev() {
            let rhs = block_rhs(&d, (&l.t, &y, &r.t), row, col, w, false)?;
            let sol = solve_block(&l.t, &r.t, row, col, &rhs, w)?;
            for (k, z) in sol.into_iter().enumerate() {
                y.set(row.0 + k / col.1, col.0 + k % col.1, z);
            }
        }
    }
    Ok(rounded(
        &product(&product(&l.q, &y, w)?, &r.q.transpose(), w)?,
        precision,
    ))
}

/// Principal real matrix square root via the real Schur form and block
/// substitution. Requires a square matrix whose spectrum avoids the
/// nonpositive real axis. Also accepts nonnegative diagonal matrices
/// with zero entries. A detected domain violation yields [`Error::Domain`].
/// The branch test is numerical. Accuracy can degrade near the negative
/// real axis and for highly nonnormal inputs.
///
/// `max_steps` limits the Schur iteration. See [`matrix_log`] for the
/// nonsingularity check and [`schur`] for iteration and precision limits.
pub fn matrix_sqrt(a: &M, precision: u64, max_steps: usize) -> Result<M> {
    let w = work(a, precision)?;
    if diagonal(a) {
        let mut r = Matrix::zeros_with_precision(a.rows(), a.rows(), precision);
        for i in 0..a.rows() {
            r.set(i, i, a.get(i, i).checked_sqrt(precision, Nearest)?);
        }
        return Ok(r);
    }
    super::direct::require_nonsingular(a)?;
    let s = schur(a, w, max_steps)?;
    let r = schur_root(&s.t, w)?;
    Ok(rounded(
        &product(&product(&s.q, &r, w)?, &s.q.transpose(), w)?,
        precision,
    ))
}

/// Raises a real square matrix to an integer power by repeated squaring.
/// Exponent zero gives the identity, including for singular matrices.
/// Negative powers use a pivoted LU solve and require a nonsingular matrix.
/// See [`lu`] for limits on the exact singularity check.
///
/// Guard precision grows with the bit length of the exponent. This is a
/// numerical approximation, with possible loss of accuracy under cancellation.
/// Intermediate and output exponents must fit in `i64`.
pub fn matrix_powi(a: &M, exponent: i64, precision: u64) -> Result<M> {
    let mut e = exponent.unsigned_abs();
    let extra = u64::from(u64::BITS - e.leading_zeros());
    let w = work(a, precision)?;
    if e == 0 {
        return Ok(Matrix::identity_like(&one(precision), a.rows()));
    }
    let w = w + extra;
    if w >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    let mut base = if exponent < 0 {
        super::direct::require_nonsingular(a)?;
        solve(a, &Matrix::identity_like(&one(w), a.rows()), w)?
    } else {
        rounded(a, w)
    };
    let mut out = None;
    loop {
        if e & 1 != 0 {
            out = Some(match out {
                None => base.clone(),
                Some(x) => product(&x, &base, w)?,
            });
        }
        e >>= 1;
        if e == 0 {
            break;
        }
        base = product(&base, &base, w)?;
    }
    scaled(&out.unwrap(), &one(precision), precision)
}

/// Real powers of a square matrix. Integral exponents use [`matrix_powi`]
/// and must fit in `i64`. Other exponents use `exp(exponent · log(A))`
/// with the principal [`matrix_log`] and its domain and step budget.
/// Diagonal matrices use the scalar power for each entry and also admit
/// zero entries raised to positive powers.
///
/// Returns [`Error::Domain`] for nonfinite exponents. An integer exponent
/// outside the supported range yields [`Error::ResourceLimit`]. For
/// ill-conditioned inputs or very large powers, recompute at higher
/// precision to check stability.
pub fn matrix_pow(a: &M, exponent: &Float, precision: u64, max_steps: usize) -> Result<M> {
    if !exponent.is_finite() || precision == 0 {
        return Err(Error::Domain);
    }
    let Some(e) = exponent.exponent() else {
        return matrix_powi(a, 0, precision);
    };
    if e >= 0 || exponent.significand().unwrap().trailing_zeros() >= e.unsigned_abs() {
        if i128::from(e) + i128::from(exponent.precision()) > 64 {
            return Err(Error::ResourceLimit);
        }
        let k = exponent
            .trunc()
            .and_then(|x| x.to_i64())
            .ok_or(Error::ResourceLimit)?;
        return matrix_powi(a, k, precision);
    }
    if extreme_exponent(exponent) {
        return Err(Error::Overflow);
    }
    let w = work(a, precision.max(exponent.precision()))?;
    if diagonal(a) {
        let mut out = Matrix::zeros_with_precision(a.rows(), a.rows(), precision);
        for i in 0..a.rows() {
            let d = a.get(i, i);
            if d.is_zero() && exponent.is_sign_negative() {
                return Err(Error::Domain);
            }
            out.set(i, i, d.checked_pow(exponent, precision, Nearest)?);
        }
        return Ok(out);
    }
    let l = matrix_log(a, w, max_steps)?;
    let b = scaled(&l, exponent, w)?;
    Ok(rounded(&matrix_exp(&b, w)?, precision))
}

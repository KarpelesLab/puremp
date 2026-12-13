//! Real matrix functions by scaling and inverse scaling.

use super::{
    Error, Float, Int, Matrix, Nearest, Result, Vec, extreme_exponent, lu, one, rounded, schur,
    tolerance, working_precision,
};

type M = Matrix<Float>;

fn work(a: &M, p: u64) -> Result<u64> {
    if !a.is_square() || p == 0 {
        return Err(Error::Domain);
    }
    let precision = a.as_slice().iter().map(Float::precision).max().unwrap_or(0);
    working_precision(a, p.max(precision))
}

fn diagonal(a: &M) -> bool {
    (0..a.rows()).all(|i| (0..a.cols()).all(|j| i == j || a.get(i, j).is_zero()))
}

fn row_norm(a: &M, w: u64) -> Float {
    (0..a.rows())
        .map(|i| (0..a.cols()).fold(Float::zero(w), |s, j| s + a.get(i, j).abs()))
        .max_by(|x, y| x.partial_cmp(y).unwrap())
        .unwrap_or_else(|| Float::zero(w))
}

fn product(a: &M, b: &M, w: u64) -> Result<M> {
    let n = a.rows();
    let mut out = Matrix::filled(Float::zero(w), n, n);
    for i in 0..n {
        for k in 0..n {
            let x = a.get(i, k);
            if x.is_zero() {
                continue;
            }
            for j in 0..n {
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
        let mut out = Matrix::filled(Float::zero(precision), n, n);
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

fn blocks(t: &M) -> Vec<(usize, usize)> {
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
    let mut r = Matrix::filled(Float::zero(w), n, n);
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
            let size = rows * cols;
            let mut coeff = Matrix::filled(Float::zero(w), size, size);
            let mut rhs = Vec::with_capacity(size);
            for i in 0..rows {
                for k in 0..cols {
                    let ix = i * cols + k;
                    let mut z = t.get(a + i, b + k).clone();
                    for l in a + rows..b {
                        z = r
                            .get(a + i, l)
                            .neg()
                            .checked_fma(r.get(l, b + k), &z, w, Nearest)?;
                    }
                    rhs.push(z);
                    for l in 0..rows {
                        coeff.set(ix, l * cols + k, r.get(a + i, a + l).clone());
                    }
                    for l in 0..cols {
                        let iy = i * cols + l;
                        coeff.set(ix, iy, coeff.get(ix, iy) + r.get(b + l, b + k));
                    }
                }
            }
            let solution = if size == 1 {
                alloc::vec![rhs[0].checked_div(coeff.get(0, 0), w, Nearest)?]
            } else {
                lu(&coeff, w)?.solve(&rhs, w)?
            };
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

fn solve(a: &M, b: &M, w: u64) -> Result<M> {
    let f = lu(a, w)?;
    let mut out = Matrix::filled(Float::zero(w), a.rows(), b.cols());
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
        let mut result = Matrix::filled(Float::zero(precision), n, n);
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

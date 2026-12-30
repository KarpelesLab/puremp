//! Thin complex singular value decomposition.
use super::{
    Error, Float, Matrix, Nearest, Result, Rotation, Vec,
    complex::{C, accumulate, divide, normalize, real, round, rounded, work, zero},
    one, tolerance,
};

type M = Matrix<C>;

/// Thin decomposition `A ≈ U Σ V*` of an `m × n` complex matrix with
/// `k = min(m,n)`. Here `*` denotes conjugate transpose.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexSvd {
    /// `m × k` orthonormal left singular vectors as columns.
    pub u: M,
    /// The k nonnegative singular values, largest first.
    pub singular_values: Vec<Float>,
    /// `k × n` conjugate transposes of right singular vectors as rows.
    pub vh: M,
}

fn column_norm(a: &M, j: usize, w: u64, root: bool) -> Result<Float> {
    C::norm_iter((0..a.rows()).map(|i| a.get(i, j)), w, Nearest, root)
}

// Return the magnitude only if the pair needs a rotation. At the same
// precision the exponents have a common offset of 1-w. Factoring it
// out, |z| lies in [2^e, 2^(e+2)] and eps sqrt(aa bb) lies in
// [2^t, 2^(t+2)]. Rounding preserves these power-of-two bounds.
// Evaluate the full comparison only where the intervals overlap.
fn rotation_magnitude(z: &C, aa: &Float, bb: &Float, eps: &Float) -> Result<Option<Float>> {
    let w = eps.precision();
    // A nonzero inner product implies two nonzero squared lengths.
    let e = i128::from(z.re.exponent().max(z.im.exponent()).unwrap());
    let t = (i128::from(aa.exponent().unwrap()) + i128::from(bb.exponent().unwrap())).div_euclid(2)
        + 24
        - i128::from(w);
    if e + 2 <= t {
        return Ok(None);
    }
    let mag = z.re.checked_hypot(&z.im, w, Nearest)?;
    if e <= t + 2 && mag <= eps * &(aa * bb).sqrt(w, Nearest) {
        return Ok(None);
    }
    Ok(Some(mag))
}

// Rotate x and y·conj(phase), whose inner product is positive real.
// Restoring phase in the second output gives the unitary plane rotation
// [c, s·phase; -s·conj(phase), c]. Apply the same transform to V.
pub(super) fn rotate(
    a: &mut M,
    i: usize,
    j: usize,
    rot: &Rotation,
    phase: &C,
    deflate: Option<u64>,
) -> Result<()> {
    let w = rot.cos.precision();
    let c = real(rot.cos.clone());
    let s = accumulate(&zero(w), phase, &real(rot.sin.clone()), w)?;
    let minus = s.conj().neg();
    let mut drop = [deflate.is_some(); 2];
    let cancels = |old: &C, new: &C| {
        let exponent = |z: &C| z.re.exponent().max(z.im.exponent());
        match (exponent(old), exponent(new)) {
            (_, None) => true,
            (Some(x), Some(y)) => x.saturating_sub(y) > deflate.unwrap_or(0) as i64 + 24,
            _ => false,
        }
    };
    for k in 0..a.rows() {
        let x = a.get(k, i);
        let y = a.get(k, j);
        let u = C::dot_pairs::<false>([(&c, x), (&minus, y)].into_iter(), w, Nearest)?;
        let v = C::dot_pairs::<false>([(&c, y), (&s, x)].into_iter(), w, Nearest)?;
        drop[0] = drop[0] && cancels(x, &u);
        drop[1] = drop[1] && cancels(y, &v);
        a.set(k, i, u);
        a.set(k, j, v);
    }
    for (idx, col) in [i, j].into_iter().enumerate() {
        if drop[idx] {
            for r in 0..a.rows() {
                a.set(r, col, zero(w));
            }
        }
    }
    Ok(())
}

// Choose the coordinate axis furthest from the span of previous columns
// and project twice to complete a left null basis.
fn complete(u: &mut M, j: usize, w: u64) -> Result<()> {
    let mut axis = 0;
    let mut best = one(w);
    for i in 0..u.rows() {
        let mut used = Float::zero(w);
        for k in 0..j {
            let z = u.get(i, k);
            used = used + z.norm_sqr();
        }
        if used < best {
            axis = i;
            best = used;
        }
    }
    let mut col = alloc::vec![zero(w);u.rows()];
    col[axis] = real(one(w));
    for _ in 0..2 {
        for k in 0..j {
            let proj = C::dot_pairs::<true>(
                col.iter().enumerate().map(|(r, z)| (u.get(r, k), z)),
                w,
                Nearest,
            )?;
            let scale = proj.neg();
            for (r, z) in col.iter_mut().enumerate() {
                *z = accumulate(z, u.get(r, k), &scale, w)?;
            }
        }
    }
    normalize(&mut col, w)?;
    for (r, z) in col.into_iter().enumerate() {
        u.set(r, j, z);
    }
    Ok(())
}

// Round and conjugate in one pass, keeping a tall working matrix even
// for wide input. Empty matrices are handled before reaching this point.
fn tall(a: &M, w: u64) -> Result<M> {
    if a.rows() >= a.cols() {
        return rounded(a, w);
    }
    let mut data = Vec::with_capacity(a.as_slice().len());
    for j in 0..a.cols() {
        for x in a.as_slice()[j..].iter().step_by(a.cols()) {
            let mut z = round(x, w)?;
            z.im.neg_assign();
            data.push(z);
        }
    }
    Ok(M::new(a.cols(), a.rows(), data))
}

fn sweep(
    b: &mut M,
    mut v: Option<&mut M>,
    precision: u64,
    w: u64,
    max_sweeps: usize,
) -> Result<Vec<(usize, Float)>> {
    let (m, n) = (b.rows(), b.cols());
    // Disjoint column supports imply orthogonality. This also avoids a
    // cubic sweep on diagonal, permutation and all-zero input.
    let disjoint = b.as_slice().chunks_exact(n).all(|row| {
        row.iter()
            .filter(|z| !z.re.is_zero() || !z.im.is_zero())
            .nth(1)
            .is_none()
    });
    if disjoint {
        return column_order(b, w);
    }
    let eps = tolerance(w);
    let floor = super::svd_noise_floor(
        b.as_slice().iter().flat_map(|z| [&z.re, &z.im]),
        n,
        precision,
    );
    // Late sweeps skip many pairs. An unchanged column retains its
    // exact sum of squares rounded at the common working precision.
    let mut energy = alloc::vec![None; n];
    for sweep in 0..=max_sweeps {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let z =
                    C::dot_pairs::<true>((0..m).map(|r| (b.get(r, i), b.get(r, j))), w, Nearest)?;
                if z.re.is_zero() && z.im.is_zero() {
                    continue;
                }
                for k in [i, j] {
                    if energy[k].is_none() {
                        energy[k] = Some(column_norm(b, k, w, false)?);
                    }
                }
                let aa = energy[i].as_ref().unwrap();
                let bb = energy[j].as_ref().unwrap();
                let Some(mag) = rotation_magnitude(&z, aa, bb, &eps)? else {
                    continue;
                };
                if sweep == max_sweeps {
                    return Err(Error::NoConvergence);
                }
                let rot = Rotation::new(aa, bb, &mag);
                let phase = divide(&z, &mag, w)?;
                rotate(b, i, j, &rot, &phase, Some(precision))?;
                if let Some(v) = v.as_deref_mut() {
                    rotate(v, i, j, &rot, &phase, None)?;
                }
                energy[i] = None;
                energy[j] = None;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        for (j, squared) in energy.iter_mut().enumerate() {
            let mut exponents = b.as_slice()[j..]
                .iter()
                .step_by(n)
                .filter_map(|z| z.re.exponent().max(z.im.exponent()))
                .peekable();
            if exponents.peek().is_some()
                && exponents.all(|e| i128::from(e) + i128::from(w) - 1 < floor)
            {
                for r in 0..m {
                    b.set(r, j, zero(w));
                }
                *squared = None;
            }
        }
    }
    column_order(b, w)
}

fn column_order(b: &M, w: u64) -> Result<Vec<(usize, Float)>> {
    let n = b.cols();
    let mut order = Vec::with_capacity(n);
    for j in 0..n {
        order.push((j, column_norm(b, j, w, true)?));
    }
    order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    Ok(order)
}

/// Singular values of a complex matrix, sorted from largest to smallest.
/// Follows the same sweeps and rounding as [`complex_svd`] while skipping
/// the right rotations and the construction of singular vectors. An empty
/// dimension gives an empty list. See [`complex_svd`] for convergence limits.
///
/// ```
/// use puremp::{Complex, Float, Matrix, RoundingMode::Nearest, linalg::complex_singular_values};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let a = Matrix::new(1, 2, vec![Complex::new(f(3.), f(0.)), Complex::new(f(0.), f(4.))]);
/// assert_eq!(complex_singular_values(&a, 96, 0)?, [f(5.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn complex_singular_values(a: &M, precision: u64, max_sweeps: usize) -> Result<Vec<Float>> {
    let w = work(a.as_slice().iter(), a.rows().max(a.cols()), precision)?;
    if a.as_slice().is_empty() {
        return Ok(Vec::new());
    }
    let mut b = tall(a, w)?;
    sweep(&mut b, None, precision, w, max_sweeps)?
        .into_iter()
        .map(|(_, s)| s.checked_round(precision, Nearest))
        .collect()
}

/// Computes a thin complex SVD by one-sided unitary Jacobi rotations.
/// Uses the conjugate transpose for a wide input. Each sweep takes
/// `O(m n min(m,n))` operations. A final check of the relative column
/// inner products costs no sweep from the budget.
///
/// As in [`super::svd`], numerical cancellation in every component of
/// a column can deflate it to zero. Sweeps also check for residuals
/// far below the dyadic lower bound for nonzero singular values.
/// Independent small columns survive.
/// A nonconverged sweep or failed orthonormal completion returns
/// [`Error::NoConvergence`]. See [`super`] for general precision limits.
pub fn complex_svd(a: &M, precision: u64, max_sweeps: usize) -> Result<ComplexSvd> {
    let w = work(a.as_slice().iter(), a.rows().max(a.cols()), precision)?;
    if a.as_slice().is_empty() {
        return Ok(ComplexSvd {
            u: M::new(a.rows(), 0, Vec::new()),
            singular_values: Vec::new(),
            vh: M::new(0, a.cols(), Vec::new()),
        });
    }
    let wide = a.rows() < a.cols();
    let mut b = tall(a, w)?;
    let (m, n) = (b.rows(), b.cols());
    let mut v = M::identity_like(&real(one(w)), n);
    let order = sweep(&mut b, Some(&mut v), precision, w, max_sweeps)?;
    let mut u = M::filled(zero(w), m, n);
    let mut vh = Vec::with_capacity(n * n);
    let mut singular_values = Vec::with_capacity(n);
    for (k, (j, s)) in order.into_iter().enumerate() {
        if s.is_zero() {
            complete(&mut u, k, w)?;
        } else {
            for i in 0..m {
                u.set(i, k, divide(b.get(i, j), &s, w)?);
            }
        }
        singular_values.push(s.checked_round(precision, Nearest)?);
        for i in 0..n {
            vh.push(round(&v.get(i, j).conj(), precision)?);
        }
    }
    let u = rounded(&u, precision)?;
    let vh = M::new(n, n, vh);
    let (u, vh) = if wide {
        (vh.adjoint(), u.adjoint())
    } else {
        (u, vh)
    };
    Ok(ComplexSvd {
        u,
        singular_values,
        vh,
    })
}

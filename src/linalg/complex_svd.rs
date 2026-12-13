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

pub(super) fn adjoint(a: &M) -> M {
    let mut data = Vec::with_capacity(a.as_slice().len());
    for i in 0..a.cols() {
        data.extend((0..a.rows()).map(|j| a.get(j, i).conj()));
    }
    M::new(a.cols(), a.rows(), data)
}

fn dot(a: &M, i: usize, j: usize, w: u64) -> Result<C> {
    (0..a.rows()).try_fold(zero(w), |s, r| {
        accumulate(&s, &a.get(r, i).conj(), a.get(r, j), w)
    })
}

fn magnitude(z: &C, w: u64) -> Result<Float> {
    z.re.checked_hypot(&z.im, w, Nearest)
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
        let u = accumulate(&accumulate(&zero(w), &c, x, w)?, &minus, y, w)?;
        let v = accumulate(&accumulate(&zero(w), &c, y, w)?, &s, x, w)?;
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
            let mut proj = zero(w);
            for (r, z) in col.iter().enumerate() {
                proj = accumulate(&proj, &u.get(r, k).conj(), z, w)?;
            }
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

/// Computes a thin complex SVD by one-sided unitary Jacobi rotations.
/// Uses the conjugate transpose for a wide input. Each sweep takes
/// `O(m n min(m,n))` operations. A final check of the relative column
/// inner products costs no sweep from the budget.
///
/// As in [`super::svd`], numerical cancellation in every component of
/// a column can deflate it to zero. Independent small columns survive.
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
    let mut b = if wide {
        rounded(&adjoint(a), w)?
    } else {
        rounded(a, w)?
    };
    let (m, n) = (b.rows(), b.cols());
    let mut v = M::identity_like(&real(one(w)), n);
    let eps = tolerance(w);
    for sweep in 0..=max_sweeps {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let z = dot(&b, i, j, w)?;
                let mag = magnitude(&z, w)?;
                if mag.is_zero() {
                    continue;
                }
                let aa = dot(&b, i, i, w)?.re;
                let bb = dot(&b, j, j, w)?.re;
                if mag <= &eps * &(&aa * &bb).sqrt(w, Nearest) {
                    continue;
                }
                if sweep == max_sweeps {
                    return Err(Error::NoConvergence);
                }
                let rot = Rotation::new(&aa, &bb, &mag);
                let phase = divide(&z, &mag, w)?;
                rotate(&mut b, i, j, &rot, &phase, Some(precision))?;
                rotate(&mut v, i, j, &rot, &phase, None)?;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut order = Vec::with_capacity(n);
    for j in 0..n {
        order.push((j, dot(&b, j, j, w)?.re.checked_sqrt(w, Nearest)?));
    }
    order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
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
        (adjoint(&vh), adjoint(&u))
    } else {
        (u, vh)
    };
    Ok(ComplexSvd {
        u,
        singular_values,
        vh,
    })
}

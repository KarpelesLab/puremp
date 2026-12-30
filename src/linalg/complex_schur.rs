//! Implicit single-shift QR for general complex eigenproblems.
use super::{
    Eigen, Error, Float, Int, Matrix, Nearest, Result, Vec,
    complex::{C, accumulate, divide, normalize, real, round, rounded, work, zero},
    one, tolerance,
};

type M = Matrix<C>;

/// Complex Schur factorization `A ≈ Q T Q*`. Here `*` is conjugate transpose.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexSchur {
    /// Unitary Schur basis.
    pub q: M,
    /// Upper triangular Schur form with eigenvalues on the diagonal.
    pub t: M,
}

fn is_zero(z: &C) -> bool {
    z.re.is_zero() && z.im.is_zero()
}

pub(super) fn mag(z: &C, w: u64) -> Result<Float> {
    z.re.checked_hypot(&z.im, w, Nearest)
}

fn combine(x: &C, u: &C, y: &C, v: &C, w: u64) -> Result<C> {
    C::dot_pairs::<false>([(u, x), (v, y)].into_iter(), w, Nearest)
}

// G = [u, -conj(v); v, conj(u)] takes e₁ to the normalized
// vector (x,y). QR uses a similarity and QZ uses independent rotations.
pub(super) struct Plane {
    u: C,
    v: C,
    uc: C,
    vc: C,
    w: u64,
}

impl Plane {
    pub(super) fn new(x: &C, y: &C, w: u64) -> Result<Option<Self>> {
        if is_zero(y) {
            return Ok(None);
        }
        let norm = mag(x, w)?.checked_hypot(&mag(y, w)?, w, Nearest)?;
        let u = divide(x, &norm, w)?;
        let v = divide(y, &norm, w)?;
        Ok(Some(Self {
            uc: u.conj(),
            vc: v.conj(),
            u,
            v,
            w,
        }))
    }
    pub(super) fn left(&self, t: &mut M, i: usize, col: usize) -> Result<()> {
        let minus_v = self.v.neg();
        for j in col..t.cols() {
            let a = t.get(i, j);
            let b = t.get(i + 1, j);
            let r = combine(a, &self.uc, b, &self.vc, self.w)?;
            let s = combine(a, &minus_v, b, &self.u, self.w)?;
            t.set(i, j, r);
            t.set(i + 1, j, s);
        }
        Ok(())
    }
    pub(super) fn right(&self, t: &mut M, i: usize) -> Result<()> {
        let minus_vc = self.vc.neg();
        for j in 0..t.rows() {
            let a = t.get(j, i);
            let b = t.get(j, i + 1);
            let r = combine(a, &self.u, b, &self.v, self.w)?;
            let s = combine(a, &minus_vc, b, &self.uc, self.w)?;
            t.set(j, i, r);
            t.set(j, i + 1, s);
        }
        Ok(())
    }
}

fn rotate(t: &mut M, q: &mut M, i: usize, col: usize, x: &C, y: &C, w: u64) -> Result<()> {
    if let Some(g) = Plane::new(x, y, w)? {
        g.left(t, i, col)?;
        g.right(t, i)?;
        g.right(q, i)?;
    }
    Ok(())
}

// Eigenvalue nearest d in the trailing 2×2 block. Rationalizing the
// smaller correction to d avoids cancellation in delta ± sqrt(delta²+bc).
pub(super) fn shift(t: &M, i: usize, w: u64, exceptional: bool) -> Result<C> {
    let d = t.get(i, i);
    let c = t.get(i, i - 1);
    if exceptional {
        return Ok(d.add(&real(mag(c, w)?)));
    }
    let bc = accumulate(&zero(w), t.get(i - 1, i), c, w)?;
    if is_zero(&bc) {
        return Ok(d.clone());
    }
    let two = Float::from_int_exp(&Int::ONE, 1, w, Nearest);
    let delta = divide(&t.get(i - 1, i - 1).sub(d), &two, w)?;
    let z = accumulate(&bc, &delta, &delta, w)?;
    // The larger component uses an addition of like signs, the smaller
    // follows from twice their product equalling Im(z).
    let large = ((mag(&z, w)? + z.re.abs()) / two).checked_sqrt(w, Nearest)?;
    let root = if large.is_zero() {
        zero(w)
    } else {
        let small = z.im.checked_div(&(&large + &large), w, Nearest)?;
        if z.re.is_sign_negative() {
            C::new(small, large)
        } else {
            C::new(large, small)
        }
    };
    let (plus, minus) = (delta.add(&root), delta.sub(&root));
    let den = if mag(&plus, w)? > mag(&minus, w)? {
        plus
    } else {
        minus
    };
    Ok(d.sub(&bc.checked_div(&den, w, Nearest)?))
}

pub(super) fn negligible(t: &M, i: usize, eps: &Float, w: u64) -> Result<bool> {
    let c = mag(t.get(i, i - 1), w)?;
    if c.is_zero() {
        return Ok(true);
    }
    let scale = mag(t.get(i - 1, i - 1), w)? + mag(t.get(i, i), w)?;
    let threshold = &scale * eps;
    // Even a tiny subdiagonal can couple a block through a large
    // superdiagonal. Require their product to be negligible as well.
    Ok(c <= threshold && c * mag(t.get(i - 1, i), w)? <= threshold * scale)
}

fn compute(a: &M, precision: u64, max_steps: usize, basis: bool) -> Result<(ComplexSchur, u64)> {
    if !a.is_square() {
        return Err(Error::Domain);
    }
    let n = a.rows();
    let w = work(a.as_slice().iter(), n, precision)?;
    let mut t = rounded(a, w)?;
    let mut q = if basis {
        M::identity_like(&real(one(w)), n)
    } else {
        M::new(0, 0, Vec::new())
    };
    // Reduce to upper Hessenberg form by successive rotations from below.
    for j in 0..n.saturating_sub(2) {
        for i in (j + 1..n - 1).rev() {
            let x = t.get(i, j).clone();
            let y = t.get(i + 1, j).clone();
            rotate(&mut t, &mut q, i, j, &x, &y, w)?;
            t.set(i + 1, j, zero(w));
        }
    }
    let eps = tolerance(w);
    let (mut steps, mut streak, mut end) = (0usize, 0usize, n);
    while end > 1 {
        let mut start = end - 1;
        while start > 0 && !negligible(&t, start, &eps, w)? {
            start -= 1;
        }
        if start > 0 {
            t.set(start, start - 1, zero(w));
        }
        if start == end - 1 {
            end -= 1;
            streak = 0;
            continue;
        }
        if steps == max_steps {
            return Err(Error::NoConvergence);
        }
        steps += 1;
        streak += 1;
        let mu = shift(&t, end - 1, w, streak.is_multiple_of(12))?;
        for i in start..end - 1 {
            let col = if i == start { i } else { i - 1 };
            let x = if i == start {
                t.get(i, i).sub(&mu)
            } else {
                t.get(i, col).clone()
            };
            let y = t.get(i + 1, col).clone();
            rotate(&mut t, &mut q, i, col, &x, &y, w)?;
            if i > start {
                t.set(i + 1, col, zero(w));
            }
        }
    }
    Ok((ComplexSchur { q, t }, w))
}

/// Complex Schur decomposition by upper Hessenberg reduction and
/// implicit single-shift QR with complex Wilkinson shifts. `max_steps`
/// limits the total QR steps, excluding Hessenberg reduction. Triangular
/// inputs require zero steps. Returns [`Error::NoConvergence`] on budget
/// exhaustion. See [`super`] for precision limits. Requires `complex` and
/// `linalg`. Results are numerical and sensitive to nonnormality.
pub fn complex_schur(a: &M, precision: u64, max_steps: usize) -> Result<ComplexSchur> {
    let (s, _) = compute(a, precision, max_steps, true)?;
    Ok(ComplexSchur {
        q: rounded(&s.q, precision)?,
        t: rounded(&s.t, precision)?,
    })
}

/// Eigenvalues of a square complex matrix in Schur order. Omits
/// accumulation of the unitary basis. See [`complex_schur`] for limits.
pub fn complex_eigenvalues(a: &M, precision: u64, max_steps: usize) -> Result<Vec<C>> {
    let (s, _) = compute(a, precision, max_steps, false)?;
    (0..a.rows())
        .map(|i| round(s.t.get(i, i), precision))
        .collect()
}

/// Eigenvalues and unit right eigenvectors of a square complex matrix.
/// Uses [`complex_schur`], triangular back substitution and a normwise
/// residual check at working precision. Returns [`Error::NoConvergence`]
/// if back substitution breaks down or a residual is too large. Repeated
/// eigenvalues can yield dependent vectors. See [`complex_eigenvalues`]
/// to obtain only the spectrum, including for defective matrices.
pub fn complex_eigen(a: &M, precision: u64, max_steps: usize) -> Result<Eigen> {
    let (s, w) = compute(a, precision, max_steps, true)?;
    let n = a.rows();
    let mut vectors = M::filled(zero(precision), n, n);
    let mut values = Vec::with_capacity(n);
    let mut scale = Float::zero(w);
    for z in a.as_slice() {
        let v = mag(z, w)?;
        if v > scale {
            scale = v;
        }
    }
    let limit = scale * Float::from_int(&Int::from(n as u64), w, Nearest) * tolerance(w);
    for k in 0..n {
        let lambda = s.t.get(k, k);
        let mut x = alloc::vec![zero(w);k+1];
        x[k] = real(one(w));
        for i in (0..k).rev() {
            let rhs = C::dot_pairs::<false>(
                x.iter()
                    .enumerate()
                    .skip(i + 1)
                    .map(|(j, z)| (s.t.get(i, j), z)),
                w,
                Nearest,
            )?;
            if !is_zero(&rhs) {
                let den = lambda.sub(s.t.get(i, i));
                if is_zero(&den) {
                    return Err(Error::NoConvergence);
                }
                x[i] = rhs.checked_div(&den, w, Nearest)?;
            }
        }
        normalize(&mut x, w)?;
        let mut v = alloc::vec![zero(w);n];
        for (i, y) in v.iter_mut().enumerate() {
            *y = C::dot_pairs::<false>(
                x.iter().enumerate().map(|(j, z)| (s.q.get(i, j), z)),
                w,
                Nearest,
            )?;
        }
        normalize(&mut v, w)?;
        for (i, y) in v.iter().enumerate() {
            let r = C::dot_pairs::<false>(
                v.iter()
                    .enumerate()
                    .map(|(j, z)| (a.get(i, j), z))
                    .chain(core::iter::once((&lambda.neg(), y))),
                w,
                Nearest,
            )?;
            if mag(&r, w)? > limit {
                return Err(Error::NoConvergence);
            }
            vectors.set(i, k, round(y, precision)?);
        }
        values.push(round(lambda, precision)?);
    }
    Ok(Eigen { values, vectors })
}

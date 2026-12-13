//! Unitary generalized Schur reduction of a square pencil by implicit QZ.
use super::{
    Error, Float, Matrix, Nearest, Result,
    complex::{C, accumulate, real, rounded, work, zero},
    complex_schur::{Plane, mag, negligible, shift},
    one, tolerance,
};

type M = Matrix<C>;

/// Complex generalized Schur form `A ≈ Q S Z*`, `B ≈ Q T Z*`.
/// The diagonal pairs `(Sᵢᵢ,Tᵢᵢ)` represent generalized eigenvalues
/// homogeneously. For a regular pencil a nonzero numerator and zero
/// denominator indicate an infinite eigenvalue. A zero pair is indeterminate.
/// Tiny denominators are sensitive to perturbations in the input.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneralizedSchur {
    /// Unitary basis on the left.
    pub q: M,
    /// Upper triangular first factor.
    pub s: M,
    /// Upper triangular second factor.
    pub t: M,
    /// Unitary basis on the right.
    pub z: M,
    /// Number of QZ sweeps, including infinite eigenvalue deflations.
    pub steps: usize,
}

impl GeneralizedSchur {
    fn left(&mut self, i: usize, x: C, y: C, w: u64) -> Result<()> {
        if let Some(g) = Plane::new(&x, &y, w)? {
            g.left(&mut self.s, i, 0)?;
            g.left(&mut self.t, i, 0)?;
            g.right(&mut self.q, i)?;
        }
        Ok(())
    }
    // The first column (b,-a) annihilates the left entry of row (a,b).
    fn right(&mut self, i: usize, a: C, b: C, w: u64) -> Result<()> {
        if let Some(g) = Plane::new(&b, &a.neg(), w)? {
            g.right(&mut self.s, i)?;
            g.right(&mut self.t, i)?;
            g.right(&mut self.z, i)?;
        }
        Ok(())
    }
    fn restore(&mut self, i: usize, w: u64) -> Result<()> {
        self.right(
            i,
            self.t.get(i + 1, i).clone(),
            self.t.get(i + 1, i + 1).clone(),
            w,
        )?;
        self.t.set(i + 1, i, zero(w));
        Ok(())
    }
    fn reduce(&mut self, w: u64) -> Result<()> {
        let n = self.s.rows();
        // Triangularize the second member. Then every left rotation
        // on S creates at most one subdiagonal entry in T.
        for j in 0..n {
            for i in (j + 1..n).rev() {
                self.left(
                    i - 1,
                    self.t.get(i - 1, j).clone(),
                    self.t.get(i, j).clone(),
                    w,
                )?;
                self.t.set(i, j, zero(w));
            }
        }
        for j in 0..n {
            for i in (j + 2..n).rev() {
                self.left(
                    i - 1,
                    self.s.get(i - 1, j).clone(),
                    self.s.get(i, j).clone(),
                    w,
                )?;
                self.s.set(i, j, zero(w));
                self.restore(i - 1, w)?;
            }
        }
        Ok(())
    }

    // Compute a Wilkinson shift from the trailing 2×2 pencil via a
    // local triangular solve. Never invert the full second matrix.
    fn trailing_shift(&self, end: usize, w: u64, exceptional: bool) -> Result<C> {
        let mut block = M::filled(zero(w), 2, 2);
        for row in 0..2 {
            let i = end - 1 + row;
            let left =
                self.s
                    .get(i, end - 1)
                    .checked_div(self.t.get(end - 1, end - 1), w, Nearest)?;
            let right = accumulate(self.s.get(i, end), &left.neg(), self.t.get(end - 1, end), w)?
                .checked_div(self.t.get(end, end), w, Nearest)?;
            block.set(row, 0, left);
            block.set(row, 1, right);
        }
        shift(&block, 1, w, exceptional)
    }

    fn sweep(&mut self, start: usize, end: usize, mu: &C, w: u64) -> Result<()> {
        for i in start..end {
            let (x, y) = if i == start {
                (
                    accumulate(self.s.get(i, i), &mu.neg(), self.t.get(i, i), w)?,
                    self.s.get(i + 1, i).clone(),
                )
            } else {
                (
                    self.s.get(i, i - 1).clone(),
                    self.s.get(i + 1, i - 1).clone(),
                )
            };
            self.left(i, x, y, w)?;
            if i > start {
                self.s.set(i + 1, i - 1, zero(w));
            }
            self.restore(i, w)?;
        }
        Ok(())
    }

    // A zero diagonal of T can be chased to the bottom without a
    // division. Both entries of its column are zero in each active
    // 2×2 block, so eliminating the bottom right entry is a left
    // rotation. Undo the resulting Hessenberg bulge with a right one.
    fn deflate_zero(&mut self, start: usize, k: usize, end: usize, w: u64) -> Result<()> {
        self.t.set(k, k, zero(w));
        for i in k..end {
            self.left(
                i,
                self.t.get(i, i + 1).clone(),
                self.t.get(i + 1, i + 1).clone(),
                w,
            )?;
            self.t.set(i + 1, i + 1, zero(w));
            if i > start {
                self.right(
                    i - 1,
                    self.s.get(i + 1, i - 1).clone(),
                    self.s.get(i + 1, i).clone(),
                    w,
                )?;
                self.s.set(i + 1, i - 1, zero(w));
            }
        }
        self.right(
            end - 1,
            self.s.get(end, end - 1).clone(),
            self.s.get(end, end).clone(),
            w,
        )?;
        self.s.set(end, end - 1, zero(w));
        Ok(())
    }
}

/// Generalized Schur decomposition of two equally sized complex square
/// matrices. Unitary reductions give a Hessenberg-triangular pencil.
/// Implicit single-shift QZ sweeps then chase the bulge to the trailing
/// end of each unreduced block. An already triangular pair needs no sweeps.
///
/// The second matrix may be singular. In an active block a diagonal of T
/// negligible at working precision relative to the norm of B is treated
/// as zero. Numerical rank and the distinction between a very large and
/// an infinite eigenvalue are approximate. No regularity test is made.
/// Returns [`Error::NoConvergence`] on exceeding the total sweep budget.
/// See [`super`] for input requirements. Requires `linalg,complex`.
pub fn complex_generalized_schur(
    a: &M,
    b: &M,
    precision: u64,
    max_steps: usize,
) -> Result<GeneralizedSchur> {
    if !a.is_square() || !b.is_square() || a.rows() != b.rows() {
        return Err(Error::Domain);
    }
    let n = a.rows();
    let w = work(a.as_slice().iter().chain(b.as_slice()), n, precision)?;
    let id = M::identity_like(&real(one(w)), n);
    let mut f = GeneralizedSchur {
        q: id.clone(),
        z: id,
        s: rounded(a, w)?,
        t: rounded(b, w)?,
        steps: 0,
    };
    let mut largest = Float::zero(w);
    for z in b.as_slice() {
        let scale = mag(z, w)?;
        if scale > largest {
            largest = scale;
        }
    }
    let eps = tolerance(w);
    let tiny = &largest * &eps;
    f.reduce(w)?;
    let mut end = n;
    let mut streak = 0usize;
    while end > 1 {
        let last = end - 1;
        let mut start = last;
        while start > 0 && !negligible(&f.s, start, &eps, w)? {
            start -= 1;
        }
        if start > 0 {
            f.s.set(start, start - 1, zero(w));
        }
        if start == last {
            end -= 1;
            streak = 0;
            continue;
        }
        if f.steps >= max_steps {
            return Err(Error::NoConvergence);
        }
        f.steps += 1;
        streak += 1;
        let mut singular = None;
        for i in (start..end).rev() {
            if mag(f.t.get(i, i), w)? <= tiny {
                singular = Some(i);
                break;
            }
        }
        if let Some(k) = singular {
            f.deflate_zero(start, k, last, w)?;
            end -= 1;
            streak = 0;
        } else {
            let mu = f.trailing_shift(last, w, streak.is_multiple_of(12))?;
            f.sweep(start, last, &mu, w)?;
        }
    }
    Ok(GeneralizedSchur {
        q: rounded(&f.q, precision)?,
        s: rounded(&f.s, precision)?,
        t: rounded(&f.t, precision)?,
        z: rounded(&f.z, precision)?,
        steps: f.steps,
    })
}

/// Generalized Schur decomposition of a real pencil. The factors are
/// complex so conjugate roots appear on the diagonal of the two triangular
/// factors. See [`complex_generalized_schur`] for errors and conventions.
pub fn generalized_schur(
    a: &Matrix<Float>,
    b: &Matrix<Float>,
    precision: u64,
    max_steps: usize,
) -> Result<GeneralizedSchur> {
    if !a.is_square() || !b.is_square() || a.rows() != b.rows() {
        return Err(Error::Domain);
    }
    let promote = |m: &Matrix<Float>| {
        M::new(
            m.rows(),
            m.cols(),
            m.as_slice().iter().cloned().map(real).collect(),
        )
    };
    complex_generalized_schur(&promote(a), &promote(b), precision, max_steps)
}

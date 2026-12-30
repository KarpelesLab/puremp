//! Real Schur form by implicit double-shift QR.

use super::{
    Error, Float, Int, Matrix, Nearest, Result, Vec, norm, one, reflect, rounded, tolerance,
    working_precision,
};

/// Real Schur factorization of a square matrix, `A ≈ Q T Qᵀ`.
#[derive(Clone, Debug, PartialEq)]
pub struct Schur {
    /// Orthogonal basis.
    pub q: Matrix<Float>,
    /// Upper quasi-triangular matrix. Each diagonal block has size one
    /// (a real eigenvalue) or two (a complex conjugate pair).
    pub t: Matrix<Float>,
}

fn reflect_right(a: &mut Matrix<Float>, v: &[Float], start: usize) {
    let w = v[0].precision();
    for row in 0..a.rows() {
        let mut dot = Float::zero(w);
        for (k, x) in v.iter().enumerate() {
            dot = dot + x * a.get(row, start + k);
        }
        let scale = &dot + &dot;
        for (k, x) in v.iter().enumerate() {
            let y = a.get(row, start + k) - &(x * &scale);
            a.set(row, start + k, y);
        }
    }
}

impl Schur {
    // Orthogonal similarity with a reflector taking v to a multiple of e₁.
    fn transform(&mut self, mut v: Vec<Float>, start: usize, first_col: usize) {
        if v[1..].iter().all(Float::is_zero) {
            return;
        }
        let w = v[0].precision();
        let length = norm(v.iter(), w);
        v[0] = if v[0].is_sign_negative() {
            &v[0] - length
        } else {
            &v[0] + length
        };
        let scale = one(w) / norm(v.iter(), w);
        for x in &mut v {
            *x = &*x * &scale;
        }
        reflect(&mut self.t, &v, start, first_col);
        reflect_right(&mut self.t, &v, start);
        reflect_right(&mut self.q, &v, start);
    }

    fn eliminate(&mut self, col: usize, end: usize, w: u64) {
        let v = (col + 1..end).map(|i| self.t.get(i, col).clone()).collect();
        self.transform(v, col + 1, col);
        for i in col + 2..end {
            self.t.set(i, col, Float::zero(w));
        }
    }

    // One Francis step on an unreduced Hessenberg block [lo, hi).
    // Form only the leading three entries of p(H)e₁ for the double shift.
    fn step(&mut self, lo: usize, hi: usize, w: u64, exceptional: bool) {
        let h = &self.t;
        let k = hi - 2;
        let d = h.get(k + 1, k + 1);
        let c = h.get(k + 1, k);
        let (a, d, bc) = if exceptional {
            // A repeated real shift breaks cycles on companion matrices
            // whose trailing block keeps supplying the same shifts.
            let shift = d + c.abs() + h.get(k, k - 1).abs();
            (shift.clone(), shift, Float::zero(w))
        } else {
            (h.get(k, k).clone(), d.clone(), h.get(k, k + 1) * c)
        };
        let x = h.get(lo, lo);
        let y = h.get(lo + 1, lo);
        let first = (x - &a) * (x - &d) - bc + h.get(lo, lo + 1) * y;
        let second = ((x - &a) + (h.get(lo + 1, lo + 1) - &d)) * y;
        let third = h.get(lo + 2, lo + 1) * y;
        self.transform(alloc::vec![first, second, third], lo, lo);
        for j in lo..hi - 2 {
            self.eliminate(j, (j + 4).min(hi), w);
        }
    }

    // Split a real pair by mapping an eigenvector onto e₁. Choose the
    // root that avoids cancellation in the eigenvector's first entry.
    fn finish_pair(&mut self, i: usize, w: u64) {
        let [a, b, c, d] = block(&self.t, i, w);
        let half = Float::from_int_exp(&Int::ONE, -1, a.precision(), Nearest);
        let delta = (&a - &d) * &half;
        let disc = &delta * &delta + &b * &c;
        if disc.is_sign_negative() && !disc.is_zero() {
            return;
        }
        let root = disc.sqrt(a.precision(), Nearest);
        let root = if delta.is_sign_negative() {
            -root
        } else {
            root
        };
        let first = &delta + &root;
        self.transform(
            alloc::vec![first.round(w, Nearest), c.round(w, Nearest)],
            i,
            i,
        );
        // Compute the smaller eigenvalue from the determinant, preserving
        // small values that the orthogonal similarity could cancel.
        let mid = (&a + &d) * half;
        let (mut left, mut right) = (&mid + &root, &mid - &root);
        let det = a * d - b * c;
        if left.cmp_abs(&right).is_some_and(|v| v.is_gt()) {
            right = det / &left;
        } else if !right.is_zero() {
            left = det / &right;
        }
        self.t.set(i, i, left.round(w, Nearest));
        self.t.set(i + 1, i + 1, right.round(w, Nearest));
        self.t.set(i + 1, i, Float::zero(w));
    }
}

pub(super) fn block(t: &Matrix<Float>, i: usize, w: u64) -> [Float; 4] {
    // Products of two input significands fit exactly here.
    [(i, i), (i, i + 1), (i + 1, i), (i + 1, i + 1)]
        .map(|(r, c)| t.get(r, c).round(2 * w + 8, Nearest))
}

fn negligible(t: &Matrix<Float>, i: usize, eps: &Float) -> bool {
    let c = t.get(i, i - 1).abs();
    if c.is_zero() {
        return true;
    }
    let scale = t.get(i - 1, i - 1).abs() + t.get(i, i).abs();
    let threshold = &scale * eps;
    // A tiny lower entry can still couple a block strongly if its upper
    // partner is large. Test their product before deflation.
    c <= threshold && c * t.get(i - 1, i).abs() <= threshold * scale
}

pub(super) fn compute(
    a: &Matrix<Float>,
    precision: u64,
    max_steps: usize,
    vectors: bool,
) -> Result<Schur> {
    if !a.is_square() {
        return Err(Error::Domain);
    }
    let p = a.as_slice().iter().map(Float::precision).max().unwrap_or(0);
    if precision == 0 {
        return Err(Error::Domain);
    }
    let w = working_precision(a, precision.max(p))?;
    if 2 * w + 8 >= 1 << 30 {
        return Err(Error::ResourceLimit);
    }
    let eps = tolerance(w);
    let n = a.rows();
    let mut f = Schur {
        // Transforming an empty set of basis rows skips all Q updates
        // during eigenvalue-only calls and saves a dense workspace.
        q: if vectors {
            Matrix::identity_like(&one(w), n)
        } else {
            Matrix::zeros_with_precision(0, n, w)
        },
        t: rounded(a, w),
    };
    for col in 0..n.saturating_sub(2) {
        f.eliminate(col, n, w);
    }
    let mut hi = n;
    let mut steps = 0;
    let mut stalled = 0usize;
    while hi > 1 {
        let mut lo = hi - 1;
        // An isolated pair is cheap to resolve directly. Dropping even
        // a very small subdiagonal could alter the smaller root materially.
        if !f.t.get(lo, lo - 1).is_zero() && (lo == 1 || f.t.get(lo - 1, lo - 2).is_zero()) {
            lo -= 1;
        }
        while lo > 0 && !negligible(&f.t, lo, &eps) {
            lo -= 1;
        }
        if lo > 0 {
            f.t.set(lo, lo - 1, Float::zero(w));
        }
        if hi - lo <= 2 {
            if hi - lo == 2 {
                f.finish_pair(lo, w);
            }
            hi = lo;
            stalled = 0;
        } else {
            if steps == max_steps {
                return Err(Error::NoConvergence);
            }
            steps += 1;
            stalled += 1;
            f.step(lo, hi, w, stalled.is_multiple_of(16));
        }
    }
    Ok(f)
}

/// Reduces a real square matrix to Schur form by orthogonal similarities.
/// Householder reduction to upper Hessenberg form costs `O(n³)`. Each
/// implicit double-shift QR step costs `O(n²)`. The limit `max_steps`
/// counts steps across the whole matrix. One- and two-dimensional blocks
/// are resolved directly, even for a zero budget.
///
/// Returns [`Error::NoConvergence`] on step exhaustion and [`Error::Domain`]
/// on nonsquare input. Input and output precision plus guards must fit
/// in half the module's working precision limit. Deflation is numerical.
/// Almost defective matrices can have very sensitive eigenvalues.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::schur};
/// let f = |v| Float::from_f64(v, 100, Nearest);
/// let a = Matrix::new(2, 2, [0., -1., 1., 0.].map(f).to_vec());
/// let s = schur(&a, 100, 0)?;
/// assert_eq!(s.q.mul(&s.t).mul(&s.q.transpose()), a);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn schur(a: &Matrix<Float>, precision: u64, max_steps: usize) -> Result<Schur> {
    let f = compute(a, precision, max_steps, true)?;
    Ok(Schur {
        q: rounded(&f.q, precision),
        t: rounded(&f.t, precision),
    })
}

/// Computes all complex eigenvalues of a real square matrix by real Schur
/// reduction. The order is unspecified. Conjugate pairs are consecutive,
/// with the positive imaginary part first. Computation uses guard bits
/// through the final extraction of eigenvalues from the diagonal blocks.
/// The orthogonal basis is omitted. See [`schur`] for the step budget
/// and errors. Requires `complex`.
#[cfg(feature = "complex")]
pub fn eigenvalues(
    a: &Matrix<Float>,
    precision: u64,
    max_steps: usize,
) -> Result<Vec<crate::Complex<Float>>> {
    let f = compute(a, precision, max_steps, false)?;
    extract(&f.t, precision)
}

#[cfg(feature = "complex")]
pub(super) fn extract(t: &Matrix<Float>, precision: u64) -> Result<Vec<crate::Complex<Float>>> {
    let mut out = Vec::with_capacity(t.rows());
    let mut i = 0;
    while i < t.rows() {
        if i + 1 < t.rows() && !t.get(i + 1, i).is_zero() {
            let [a, b, c, d] = block(t, i, t.get(i, i).precision());
            let half = Float::from_int_exp(&Int::ONE, -1, a.precision(), Nearest);
            let delta = (&a - &d) * &half;
            let re = ((a + d) * half).round(precision, Nearest);
            let im = (-(b * c + &delta * &delta)).checked_sqrt(precision, Nearest)?;
            out.push(crate::Complex::new(re.clone(), im.clone()));
            out.push(crate::Complex::new(re, -im));
            i += 2;
        } else {
            out.push(crate::Complex::new(
                t.get(i, i).round(precision, Nearest),
                Float::zero(precision),
            ));
            i += 1;
        }
    }
    Ok(out)
}

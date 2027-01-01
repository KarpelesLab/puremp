//! Exact projections and minimum-norm fits over the rationals.
use super::{Matrix, echelon::full_rank_minor};
use crate::Rational as Q;
use alloc::{vec, vec::Vec};

type M = Matrix<Q>;

// A missing right side represents the identity. This avoids quadratic
// storage in the height of tall designs when forming a pseudoinverse.
// The weights, if present, are strictly positive. Alpha is λ².
fn full_fit(a: &M, b: Option<&M>, weights: Option<&[Q]>, alpha: &Q) -> Option<M> {
    let mut at = a.transpose();
    if a.rows >= a.cols {
        // Normal equations (Aᵀ W A + α I) X = Aᵀ W B.
        if let Some(weights) = weights {
            for row in at.data.chunks_exact_mut(a.rows) {
                for (x, w) in row.iter_mut().zip(weights) {
                    *x = x.mul(w);
                }
            }
        }
        let mut g = at.mul(a);
        if !alpha.is_zero() {
            for i in 0..g.rows {
                g.set(i, i, g.get(i, i).add(alpha));
            }
        }
        match b {
            Some(b) => g.solve_columns(&at.mul(b)),
            None => g.solve_columns(&at),
        }
    } else {
        // The dual system is smaller. For α=0 and full row rank,
        // every right side is attainable and the weights drop out.
        let mut g = a.mul(&at);
        if !alpha.is_zero() {
            for i in 0..g.rows {
                let d = weights.map_or_else(|| alpha.clone(), |w| alpha.div(&w[i]));
                g.set(i, i, g.get(i, i).add(&d));
            }
        }
        match b {
            Some(b) => Some(at.mul(&g.solve_columns(b)?)),
            None => Some(g.solve_columns(a)?.into_transpose()),
        }
    }
}

fn fit(a: &M, b: Option<&M>, weights: Option<&[Q]>, alpha: &Q) -> M {
    let outputs = b.map_or(a.rows, |b| b.cols);
    if a.data.is_empty() || outputs == 0 {
        return M::zeros(a.cols, outputs);
    }
    if alpha.is_zero() && a.is_square() {
        if let Some(x) = b.map_or_else(|| a.inverse(), |b| a.solve_columns(b)) {
            return x;
        }
    } else if (!alpha.is_zero() || a.rows.min(a.cols) < 6 || full_rank_minor(a))
        && let Some(x) = full_fit(a, b, weights, alpha)
    {
        return x;
    }

    // Choose independent columns C and rows R of A, crossing at U.
    // A = C U⁻¹ R. First find the unique weighted least-squares fit
    // C Y ≈ B. Then solve R X = U Y with minimum norm. Using original
    // rows here avoids forming dense fractions from a reduced basis.
    debug_assert!(alpha.is_zero());
    let (rows, cols) = a.skeleton_indices();
    let r = rows.len();
    if r == 0 {
        return M::zeros(a.cols, outputs);
    }
    if r == a.rows.min(a.cols) {
        // A modular rank test may be inconclusive.
        return full_fit(a, b, weights, alpha).expect("full rank");
    }
    let c = M::from_fn(a.rows, r, |i, j| a.get(i, cols[j]).clone());
    let u = M::from_fn(r, r, |i, j| c.get(rows[i], j).clone());
    let right = M::from_fn(r, a.cols, |i, j| a.get(rows[i], j).clone());
    let y = full_fit(&c, b, weights, alpha).expect("independent columns");
    full_fit(&right, Some(&u.mul(&y)), None, alpha).expect("independent rows")
}

impl Matrix<Q> {
    /// Exact Moore–Penrose inverse. An m × n matrix of any rank gives an
    /// n × m result. No rank threshold is used. For fitting one or several
    /// right sides directly, use [`Self::least_squares`].
    ///
    /// ```
    /// use puremp::{Matrix, Rational as Q};
    /// let a = Matrix::new(2, 2, [1, 1, 2, 2].map(Q::from).to_vec());
    /// let p = a.pseudoinverse();
    /// assert_eq!(p.get(0, 1).to_string(), "1/5");
    /// assert_eq!(a.mul(&p).mul(&a), a);
    /// assert_eq!(p.mul(&a).mul(&p), p);
    /// ```
    #[doc = include_str!("../../docs/exact_linear_algebra.md")]
    pub fn pseudoinverse(&self) -> Self {
        fit(self, None, None, &Q::ZERO)
    }

    /// Minimize ‖A X − B‖² over all X, selecting the minimizer of
    /// smallest Frobenius norm. Handles rank deficiency and multiple
    /// observation columns. Returns `None` if the row counts differ.
    pub fn least_squares(&self, b: &Self) -> Option<Self> {
        (self.rows == b.rows).then(|| fit(self, Some(b), None, &Q::ZERO))
    }

    /// Minimize ‖A X − B‖² + λ² ‖X‖² with the Frobenius norm.
    /// Zero λ gives [`Self::least_squares`]. Returns `None` for negative
    /// λ or a row count mismatch. All coefficient rows are penalized.
    pub fn ridge_least_squares(&self, b: &Self, lambda: &Q) -> Option<Self> {
        (self.rows == b.rows && !lambda.is_negative())
            .then(|| fit(self, Some(b), None, &lambda.square()))
    }

    /// As [`Self::least_squares`], with one nonnegative weight per row
    /// multiplying its squared residual. A zero weight drops that row.
    /// If all weights are zero the minimum-norm answer is zero.
    pub fn weighted_least_squares(&self, b: &Self, weights: &[Q]) -> Option<Self> {
        self.weighted_ridge_least_squares(b, weights, &Q::ZERO)
    }

    /// Minimize Σᵢ wᵢ ‖(A X − B)ᵢ‖² + λ² ‖X‖². With zero λ choose
    /// the minimum-norm solution. Returns `None` for negative weights,
    /// negative λ, or mismatched row counts or weight length.
    pub fn weighted_ridge_least_squares(
        &self,
        b: &Self,
        weights: &[Q],
        lambda: &Q,
    ) -> Option<Self> {
        if self.rows != b.rows
            || weights.len() != self.rows
            || lambda.is_negative()
            || weights.iter().any(Q::is_negative)
        {
            return None;
        }
        let alpha = lambda.square();
        if !weights.iter().any(Q::is_zero) {
            return Some(fit(self, Some(b), Some(weights), &alpha));
        }
        let keep: Vec<_> = (0..self.rows).filter(|&i| !weights[i].is_zero()).collect();
        let select = |m: &Self| Self::from_fn(keep.len(), m.cols, |i, j| m.get(keep[i], j).clone());
        let w: Vec<_> = keep.iter().map(|&i| weights[i].clone()).collect();
        Some(fit(&select(self), Some(&select(b)), Some(&w), &alpha))
    }

    /// Orthogonal projector onto the column space. Returns the symmetric
    /// m × m matrix A A⁺. For just the diagonal use [`Self::leverage_scores`].
    pub fn column_projector(&self) -> Self {
        let c = self.image_basis();
        if c.cols == self.rows {
            return Self::identity(self.rows);
        }
        if c.cols == 0 {
            return Self::zeros(self.rows, self.rows);
        }
        let p = full_fit(&c, None, None, &Q::ZERO).expect("independent columns");
        c.mul(&p)
    }

    /// Orthogonal projector onto the row space, the symmetric n × n
    /// matrix A⁺ A. Its complement is the right kernel projector.
    pub fn row_projector(&self) -> Self {
        self.transpose().column_projector()
    }

    /// Diagonal of A A⁺, computed without allocating the m × m projector.
    /// Entries lie in `[0,1]` and their sum is the exact rank.
    pub fn leverage_scores(&self) -> Vec<Q> {
        let c = self.image_basis();
        if c.cols == self.rows {
            return vec![Q::ONE; self.rows];
        }
        if c.cols == 0 {
            return vec![Q::ZERO; self.rows];
        }
        let p = full_fit(&c, None, None, &Q::ZERO).expect("independent columns");
        (0..self.rows)
            .map(|i| {
                let mut sum = Q::ZERO;
                for j in 0..c.cols {
                    sum.addmul(c.get(i, j), p.get(j, i));
                }
                sum
            })
            .collect()
    }
}

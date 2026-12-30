//! Direct factorizations and triangular solves.

use super::{
    Error, Float, Matrix, Nearest, Result, Vec, extreme_exponent, guarded_precision, one, rounded,
};
use crate::{FloatScratch, Int, Rational};
use core::mem::swap;

/// LU factors with partial row pivoting, satisfying `P A ≈ L U`.
#[derive(Clone, Debug, PartialEq)]
pub struct Lu {
    /// Unit lower triangular matrix.
    pub l: Matrix<Float>,
    /// Upper triangular matrix.
    pub u: Matrix<Float>,
    /// Row `i` of `P A` is row `permutation[i]` of `A`.
    pub permutation: Vec<usize>,
}

/// Cholesky factor of a symmetric positive definite matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Cholesky {
    /// Lower triangular matrix with positive diagonal, `A ≈ L Lᵀ`.
    pub l: Matrix<Float>,
}

fn work(a: &Matrix<Float>, p: u64) -> Result<u64> {
    if p == 0 || !a.is_square() {
        return Err(Error::Domain);
    }
    // Validate the entries and determine the widest input in a single pass.
    // Keep nonfinite data and precision errors ahead of exponent errors.
    let mut max = p;
    let mut extreme = false;
    for v in a.as_slice() {
        if !v.is_finite() {
            return Err(Error::Domain);
        }
        max = max.max(v.precision());
        extreme |= extreme_exponent(v);
    }
    let w = guarded_precision(a.rows(), max)?;
    if extreme {
        return Err(Error::Overflow);
    }
    Ok(w)
}

fn swap_rows<T>(a: &mut Matrix<T>, i: usize, j: usize, cols: core::ops::Range<usize>) {
    let width = a.cols();
    let entries = a.as_mut_slice();
    for col in cols {
        entries.swap(i * width + col, j * width + col);
    }
}

// A rounded multiplier such as 1/3 can leave a residual pivot after
// elimination, even if the rows were exactly dependent. Significant loss
// relative to the same original entry triggers exact verification.
fn unresolved(pivot: &Float, original: &Float, p: u64) -> bool {
    let Some(e) = pivot.exponent() else {
        return true;
    };
    original.exponent().is_some_and(|old| {
        let loss = i128::from(old) + i128::from(original.precision())
            - i128::from(e)
            - i128::from(pivot.precision());
        loss > i128::from(pivot.precision() - p) - 8
    })
}

// Rare fallback for an unresolved pivot. Pack U on and above the diagonal
// and L below it. Positive row scalings preserve the signs of the LDLᵀ
// pivots and avoid expanding a large common binary exponent.
struct Exact {
    packed: Matrix<Rational>,
    permutation: Vec<usize>,
    shifts: Vec<i64>,
}

fn scaled(q: &Rational, shift: i64, p: u64) -> Result<Float> {
    let y = Float::from_rational(q, p, Nearest);
    let scale = Float::checked_from_int_exp(&Int::ONE, shift, p, Nearest)?;
    y.checked_mul(&scale, p, Nearest)
}

// Compare |a| 2^ea and |b| 2^eb without allocating across large exponent gaps.
fn larger(a: &Rational, ea: i64, b: &Rational, eb: i64) -> bool {
    if a.is_zero() || b.is_zero() {
        return !a.is_zero();
    }
    let x = a.numerator().abs().mul(b.denominator());
    let y = b.numerator().abs().mul(a.denominator());
    let (tx, ty) = (ea + i64::from(x.bit_len()), eb + i64::from(y.bit_len()));
    if tx != ty {
        return tx > ty;
    }
    // For equal leading exponents the shift is bounded by the bit lengths.
    let base = ea.min(eb);
    x.mul_2k((ea - base) as u64) > y.mul_2k((eb - base) as u64)
}

impl Exact {
    fn factor(a: &Matrix<Float>, pivoting: bool) -> Result<Self> {
        let n = a.rows();
        let mut m = Matrix::zeros(n, n);
        let mut shifts = Vec::with_capacity(n);
        for i in 0..n {
            let base = (0..n)
                .filter_map(|j| a.get(i, j).exponent())
                .min()
                .ok_or(Error::Domain)?;
            shifts.push(base);
            for j in 0..n {
                let x = a.get(i, j);
                if let Some(e) = x.exponent() {
                    let gap = (e - base) as u64;
                    if gap > 1 << 20 {
                        return Err(Error::ResourceLimit);
                    }
                    let v = Int::from_sign_magnitude(x.sign(), x.significand().unwrap().clone());
                    m.set(i, j, Rational::from(v.mul_2k(gap)));
                }
            }
        }
        let mut permutation: Vec<usize> = (0..n).collect();
        for k in 0..n {
            if pivoting {
                // Any exact nonzero pivot works. Keep partial pivoting on
                // the original scale, including the row permutation.
                let mut pivot = k;
                for i in k + 1..n {
                    if larger(m.get(i, k), shifts[i], m.get(pivot, k), shifts[pivot]) {
                        pivot = i;
                    }
                }
                if pivot != k {
                    swap_rows(&mut m, k, pivot, 0..n);
                    shifts.swap(k, pivot);
                    permutation.swap(k, pivot);
                }
            }
            if m.get(k, k).is_zero() || (!pivoting && m.get(k, k).is_negative()) {
                return Err(Error::Domain);
            }
            for i in k + 1..n {
                if m.get(i, k).is_zero() {
                    continue;
                }
                let factor = m.get(i, k).div(m.get(k, k));
                for j in k + 1..n {
                    let y = m.get(i, j).sub(&factor.mul(m.get(k, j)));
                    m.set(i, j, y);
                }
                m.set(i, k, factor);
            }
        }
        Ok(Self {
            packed: m,
            permutation,
            shifts,
        })
    }
    // If the input is S A = L' U', then A = (S⁻¹ L' S) (S⁻¹ U').
    fn entry(&self, i: usize, j: usize, p: u64) -> Result<Float> {
        let shift = if i > j {
            self.shifts[i] - self.shifts[j]
        } else {
            self.shifts[i]
        };
        scaled(self.packed.get(i, j), shift, p)
    }

    fn lu(self, p: u64) -> Result<Lu> {
        let n = self.packed.rows();
        let mut l = Matrix::identity_like(&one(p), n);
        let mut u = Matrix::zeros_with_precision(n, n, p);
        for i in 0..n {
            for j in 0..n {
                let target = if i > j { &mut l } else { &mut u };
                target.set(i, j, self.entry(i, j, p)?);
            }
        }
        Ok(Lu {
            l,
            u,
            permutation: self.permutation,
        })
    }

    fn cholesky(self, p: u64, w: u64) -> Result<Cholesky> {
        let n = self.packed.rows();
        let mut l = Matrix::zeros_with_precision(n, n, p);
        for j in 0..n {
            let diag = self.entry(j, j, w)?.checked_sqrt(w, Nearest)?;
            l.set(j, j, diag.round(p, Nearest));
            for i in j + 1..n {
                l.set(i, j, self.entry(i, j, w)?.checked_mul(&diag, p, Nearest)?);
            }
        }
        Ok(Cholesky { l })
    }
}

// Reject exact singularities before a similarity transform can perturb
// zero eigenvalues. Full rank modulo an odd prime proves nonsingularity
// for dyadic inputs. Modulo 2³¹−1, exponents reduce modulo 31 even for
// negative powers, so this does not align widely separated exponents.
pub(super) fn require_nonsingular(a: &Matrix<Float>) -> Result<()> {
    const PRIME: u64 = (1 << 31) - 1;
    let n = a.rows();
    let mut v: Vec<u64> = a
        .as_slice()
        .iter()
        .map(|x| {
            let Some(e) = x.exponent() else { return 0 };
            let r = (x.significand().unwrap().rem_small(PRIME) << e.rem_euclid(31)) % PRIME;
            if x.is_sign_negative() && r != 0 {
                PRIME - r
            } else {
                r
            }
        })
        .collect();
    for k in 0..n {
        let Some(pivot) = (k..n).find(|&i| v[i * n + k] != 0) else {
            // A nonzero determinant may itself be divisible by PRIME.
            return Exact::factor(a, true).map(|_| ());
        };
        if pivot != k {
            for j in k..n {
                v.swap(k * n + j, pivot * n + j);
            }
        }
        let d = v[k * n + k];
        for i in k + 1..n {
            let x = v[i * n + k];
            if x == 0 {
                continue;
            }
            // Division-free elimination, with products strictly below 2⁶².
            for j in k + 1..n {
                v[i * n + j] = (d * v[i * n + j] + PRIME * PRIME - x * v[k * n + j]) % PRIME;
            }
        }
    }
    Ok(())
}

/// Factors a square matrix with partial row pivoting in cubic time.
///
/// Selects the largest absolute entry remaining in the pivot column.
/// A nonsquare matrix or zero computed pivot gives [`Error::Domain`].
/// When pivot cancellation consumes the guard bits, the factorization
/// is recomputed with exact rational elimination. This fallback can be
/// expensive and returns [`Error::ResourceLimit`] for a stored exponent
/// spread above `2^20` in any row. Very small independent pivots are
/// retained. Use [`super::svd`] for numerical rank decisions.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, linalg::lu};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let a = Matrix::new(2, 2, [0., 1., 2., 3.].map(f).to_vec());
/// let factors = lu(&a, 96)?;
/// assert_eq!(factors.permutation, [1, 0]);
/// assert_eq!(factors.solve(&[f(1.), f(7.)], 96)?, [f(2.), f(1.)]);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn lu(a: &Matrix<Float>, precision: u64) -> Result<Lu> {
    lu_impl::<false>(a, precision)
}

/// As [`lu`], updating independent rows in parallel after each pivot.
/// The pivot order, rounding and exact fallback are unchanged.
#[cfg(feature = "parallel")]
pub fn lu_parallel(a: &Matrix<Float>, precision: u64) -> Result<Lu> {
    lu_impl::<true>(a, precision)
}

// One destination and scratch space per block. Retain the working
// precision and single rounding of each Schur complement update.
fn update_row(
    row: &mut [Float],
    pivot: &[Float],
    negative: &Float,
    scratch: &mut FloatScratch,
    next: &mut Float,
) -> Result<()> {
    for (x, y) in row.iter_mut().zip(pivot) {
        // A zero product can affect a negative zero's sign.
        if y.is_zero() && !(x.is_zero() && x.is_sign_negative()) {
            continue;
        }
        scratch.fma_into(next, negative, y, x, Nearest)?;
        swap(x, next);
    }
    Ok(())
}

fn lu_impl<const PAR: bool>(a: &Matrix<Float>, precision: u64) -> Result<Lu> {
    let w = work(a, precision)?;
    let n = a.rows();
    // Keep earlier multipliers below the diagonal. A row swap moves
    // its L prefix and U suffix together, without copying significands.
    let mut u = rounded(a, w);
    let mut permutation: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut pivot = k;
        for i in k + 1..n {
            if u.get(i, k)
                .cmp_abs(u.get(pivot, k))
                .is_some_and(|v| v.is_gt())
            {
                pivot = i;
            }
        }
        if k > 0 {
            let mut reference = a.get(permutation[pivot], k);
            // A structural zero can fill during elimination, then cancel
            // into a spurious pivot. Compare to the original column scale.
            if reference.is_zero() {
                for i in 0..n {
                    let x = a.get(i, k);
                    if x.cmp_abs(reference).is_some_and(|v| v.is_gt()) {
                        reference = x;
                    }
                }
            }
            if unresolved(u.get(pivot, k), reference, precision) {
                return Exact::factor(a, true)?.lu(precision);
            }
        }
        if u.get(pivot, k).is_zero() {
            return Err(Error::Domain);
        }
        if k != pivot {
            swap_rows(&mut u, k, pivot, 0..n);
            permutation.swap(k, pivot);
        }
        let (head, tail) = u.as_mut_slice().split_at_mut((k + 1) * n);
        let pivot_row = &head[k * n..];
        super::update_blocks::<PAR, _>(
            tail,
            n,
            super::RowCost::Uniform(n - k),
            1024,
            |_, block| {
                let mut scratch = FloatScratch::new();
                let mut next = Float::zero(w);
                for row in block.chunks_exact_mut(n) {
                    if row[k].is_zero() {
                        continue;
                    }
                    let mut factor = -row[k].checked_div(&pivot_row[k], w, Nearest)?;
                    update_row(
                        &mut row[k + 1..],
                        &pivot_row[k + 1..],
                        &factor,
                        &mut scratch,
                        &mut next,
                    )?;
                    factor.neg_assign();
                    row[k] = factor;
                }
                Ok(())
            },
        )?;
    }
    let mut l = Matrix::identity_like(&one(precision), n);
    for (i, row) in u.as_mut_slice().chunks_mut(n.max(1)).enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            x.round_assign(precision, Nearest)?;
            if i > j && !x.is_zero() {
                l.set(i, j, core::mem::replace(x, Float::zero(precision)));
            }
        }
    }
    Ok(Lu { l, u, permutation })
}

/// Factors an exactly symmetric positive definite real matrix in cubic time.
///
/// Uses lower-triangular updates to form the Schur complements, then scales
/// each column by the square root of its pivot. Checks symmetry at the
/// original input precision. A nonsquare, nonsymmetric input or a nonpositive
/// computed pivot gives [`Error::Domain`]. Unresolved pivots trigger
/// exact rational elimination with the same limits as [`lu`].
pub fn cholesky(a: &Matrix<Float>, precision: u64) -> Result<Cholesky> {
    cholesky_impl::<false>(a, precision)
}

/// As [`cholesky`], distributing lower-triangular row updates over
/// workers while preserving the serial order of the Schur complements.
#[cfg(feature = "parallel")]
pub fn cholesky_parallel(a: &Matrix<Float>, precision: u64) -> Result<Cholesky> {
    cholesky_impl::<true>(a, precision)
}

fn cholesky_impl<const PAR: bool>(a: &Matrix<Float>, precision: u64) -> Result<Cholesky> {
    let w = work(a, precision)?;
    let n = a.rows();
    if (0..n).any(|i| (0..i).any(|j| a.get(i, j) != a.get(j, i))) {
        return Err(Error::Domain);
    }
    let mut l = rounded(a, w);
    let mut column = Vec::with_capacity(n);
    for k in 0..n {
        let d = l.get(k, k).clone();
        if k > 0 && unresolved(&d, a.get(k, k), precision) {
            return Exact::factor(a, false)?.cholesky(precision, w);
        }
        if d.is_sign_negative() || d.is_zero() {
            return Err(Error::Domain);
        }
        let diag = d.checked_sqrt(w, Nearest)?;
        l.set(k, k, diag.round(precision, Nearest));
        // The column must remain available while its entries are
        // replaced by L. Move it into contiguous, shared storage.
        column.clear();
        let tail = &mut l.as_mut_slice()[(k + 1) * n..];
        for row in tail.chunks_exact_mut(n) {
            column.push(core::mem::replace(&mut row[k], Float::zero(precision)));
        }
        super::update_blocks::<PAR, _>(
            tail,
            n,
            super::RowCost::Increasing((n - k).div_ceil(2)),
            1024,
            |start, block| {
                let mut scratch = FloatScratch::new();
                let mut next = Float::zero(w);
                for (i, row) in (start..).zip(block.chunks_exact_mut(n)) {
                    if column[i].is_zero() {
                        continue;
                    }
                    let factor = column[i].checked_div(&d, w, Nearest)?;
                    row[k] = factor
                        .checked_mul(&diag, w, Nearest)?
                        .round(precision, Nearest);
                    update_row(
                        &mut row[k + 1..],
                        &column[..=i],
                        &-factor,
                        &mut scratch,
                        &mut next,
                    )?;
                }
                Ok(())
            },
        )?;
    }
    for (i, row) in l.as_mut_slice().chunks_mut(n.max(1)).enumerate() {
        row[i + 1..].fill(Float::zero(precision));
    }
    Ok(Cholesky { l })
}

/// Inverts a square real matrix by solving for the columns of the
/// identity with one pivoted LU factorization. Guard bits are retained
/// in the factors. The input and pivot checks are those of [`lu`].
/// To apply the inverse to a few vectors, use [`Lu::solve`] directly.
pub fn inverse(a: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    let w = work(a, precision)?;
    lu(a, w)?.solve_matrix(&Matrix::identity_like(&one(w), a.rows()), precision)
}

/// As [`inverse`], parallelizing both factorization and independent
/// triangular solves using the current thread budget.
#[cfg(feature = "parallel")]
pub fn inverse_parallel(a: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    let w = work(a, precision)?;
    lu_parallel(a, w)?.solve_matrix_parallel(&Matrix::identity_like(&one(w), a.rows()), precision)
}

// Keep solved entries negated while they contribute to other rows.
// a·(-x) and (-a)·x have identical signs even for zero, and the same
// single FMA rounding. This avoids cloning every matrix coefficient.
fn solve_row<'a>(
    y: &mut Float,
    products: impl Iterator<Item = (&'a Float, &'a Float)>,
    diag: &Float,
    unit: &Float,
    scratch: &mut FloatScratch,
    next: &mut Float,
) -> Result<()> {
    for (a, neg_x) in products {
        // Adding a zero product under nearest rounding can only
        // change the accumulator when it is negative zero.
        if (a.is_zero() || neg_x.is_zero()) && !(y.is_zero() && y.is_sign_negative()) {
            continue;
        }
        scratch.fma_into(next, a, neg_x, y, Nearest)?;
        swap(y, next);
    }
    if diag != unit {
        scratch.div_into(next, y, diag, Nearest)?;
        swap(y, next);
    }
    y.neg_assign();
    Ok(())
}

// Validate the shared, public factor fields once per batch. The lower
// triangle is always L. The upper triangle is U or Lᵀ.
struct Substitution<'a> {
    l: &'a Matrix<Float>,
    u: Option<&'a Matrix<Float>>,
    permutation: Option<&'a [usize]>,
    p: u64,
    w: u64,
}

impl Substitution<'_> {
    fn solve(&self, b: &[Float]) -> Result<Vec<Float>> {
        let Self {
            l,
            u,
            permutation,
            p,
            w,
        } = *self;
        if b.len() != l.rows() || b.iter().any(|v| !v.is_finite()) {
            return Err(Error::Domain);
        }
        if b.iter().any(extreme_exponent) {
            return Err(Error::Overflow);
        }
        let mut x = Vec::with_capacity(b.len());
        let mut scratch = FloatScratch::new();
        let mut next = Float::zero(w);
        let unit = one(1);
        for i in 0..b.len() {
            let diag = l.get(i, i);
            if diag.is_zero() || diag.is_sign_negative() || u.is_some_and(|u| u.get(i, i).is_zero())
            {
                return Err(Error::Domain);
            }
            let mut y = b[permutation.map_or(i, |order| order[i])].checked_round(w, Nearest)?;
            let row = &l.as_slice()[i * b.len()..i * b.len() + i];
            solve_row(
                &mut y,
                row.iter().zip(&x),
                diag,
                &unit,
                &mut scratch,
                &mut next,
            )?;
            x.push(y);
        }
        for i in (0..x.len()).rev() {
            let (pending, solved) = x.split_at_mut(i + 1);
            let y = &mut pending[i];
            y.neg_assign(); // Restore the right-hand side for this row.
            let products = (i + 1..)
                .zip(solved.iter())
                .map(|(j, v)| (u.map_or_else(|| l.get(j, i), |u| u.get(i, j)), v));
            let diag = u.unwrap_or(l).get(i, i);
            solve_row(y, products, diag, &unit, &mut scratch, &mut next)?;
        }
        for v in &mut x {
            v.neg_assign();
            v.round_assign(p, Nearest)?;
        }
        Ok(x)
    }
}
impl Lu {
    fn substitution(&self, p: u64) -> Result<Substitution<'_>> {
        let n = self.l.rows();
        if self.permutation.len() != n || self.u.rows() != n {
            return Err(Error::Domain);
        }
        let w = work(&self.l, p)?.max(work(&self.u, p)?);
        let mut seen = alloc::vec![false;n];
        for &i in &self.permutation {
            if i >= n || seen[i] {
                return Err(Error::Domain);
            }
            seen[i] = true;
        }
        Ok(Substitution {
            l: &self.l,
            u: Some(&self.u),
            permutation: Some(&self.permutation),
            p,
            w,
        })
    }

    /// Solves `A x = b` using the stored factors in quadratic time.
    /// Returns [`Error::Domain`] on a length mismatch, nonfinite data,
    /// invalid permutation, malformed factor dimensions or zero diagonal.
    /// Factor precision can limit accuracy even when requesting more bits.
    pub fn solve(&self, b: &[Float], precision: u64) -> Result<Vec<Float>> {
        self.substitution(precision)?.solve(b)
    }
}

impl Cholesky {
    fn substitution(&self, p: u64) -> Result<Substitution<'_>> {
        Ok(Substitution {
            l: &self.l,
            u: None,
            permutation: None,
            p,
            w: work(&self.l, p)?,
        })
    }

    /// Solves `A x = b` with two triangular substitutions in quadratic time.
    /// Returns [`Error::Domain`] for inconsistent dimensions, nonfinite data
    /// or nonpositive factor diagonal. Accuracy depends on factor precision.
    pub fn solve(&self, b: &[Float], precision: u64) -> Result<Vec<Float>> {
        self.substitution(precision)?.solve(b)
    }
}

macro_rules! matrix_solve {
    ($factor:ty) => {
        impl $factor {
            /// Solve for each column of a dense right-hand side. Each
            /// column uses [`Self::solve`] at the requested precision.
            pub fn solve_matrix(
                &self,
                rhs: &Matrix<Float>,
                precision: u64,
            ) -> Result<Matrix<Float>> {
                if rhs.rows() != self.l.rows() {
                    return Err(Error::Domain);
                }
                let solver = self.substitution(precision)?;
                let (n, m) = (rhs.rows(), rhs.cols());
                if rhs.as_slice().is_empty() {
                    return Ok(Matrix::new(n, m, Vec::new()));
                }
                let mut out = Matrix::zeros_with_precision(n, m, precision);
                let mut column = Vec::with_capacity(n);
                for j in 0..m {
                    column.clear();
                    column.extend((0..n).map(|i| rhs.get(i, j).clone()));
                    for (i, x) in solver.solve(&column)?.into_iter().enumerate() {
                        out.set(i, j, x);
                    }
                }
                Ok(out)
            }
            /// As [`Self::solve_matrix`], solving independent columns in
            /// parallel and preserving the serial rounding order within each.
            #[cfg(feature = "parallel")]
            pub fn solve_matrix_parallel(
                &self,
                rhs: &Matrix<Float>,
                precision: u64,
            ) -> Result<Matrix<Float>> {
                if rhs.rows() != self.l.rows() {
                    return Err(Error::Domain);
                }
                let solver = self.substitution(precision)?;
                crate::parallel::solve::columns(rhs, self.l.as_slice().len(), |column| {
                    solver.solve(column)
                })
            }
        }
    };
}
matrix_solve!(Lu);
matrix_solve!(Cholesky);

//! Lattice basis reduction.
//!
//! [`lll_reduce`] applies the Lenstra–Lenstra–Lovász algorithm to an integer
//! lattice basis, returning a reduced basis of short, nearly-orthogonal vectors
//! spanning the *same* lattice (the change of basis is unimodular). The
//! Gram–Schmidt bookkeeping is carried in **bounded integers** — the integral
//! (de Weger / Cohen §2.6.3) formulation — rather than exploding rationals, so
//! the reduction is exact with no coefficient blow-up, matching the rest of the
//! crate.
//!
//! The state is the sequence of integer Gram determinants
//! `d_i = ∏_{j<i} ‖b*_j‖²` (with `d_0 = 1`, so `‖b*_i‖² = d_{i+1}/d_i`) and the
//! integers `λ_{i,j} = d_{j+1}·μ_{i,j}` for `j < i`. Bareiss/subresultant-style
//! exact division keeps every `d_i` and `λ_{i,j}` an integer bounded by a Gram
//! determinant (Hadamard), so no rational normalization or GCD work is needed.
//!
//! On top of LLL, [`bkz_reduce`] provides block Korkine–Zolotarev reduction,
//! and [`shortest_vector`] / [`closest_vector`] solve SVP / CVP exactly by
//! Schnorr–Euchner enumeration. Use [`bkz_reduce_transform`] to recover
//! the change of basis and [`bkz_reduce_with_stats`] to measure search work.
//! [`BkzState`] runs one tour at a time and supports changing the block size.
//!
//! For repeated queries, [`CvpPlan`] caches the basis and exact projection.
//! [`babai_nearest_plane`] offers a quick approximation. [`lattice_coordinates`]
//! recovers exact coefficients on the original generators. [`vectors_within`]
//! includes all points in a closed ball. [`EnumerationLimits`] bounds the
//! search for one optimum or many nearby points.
//!
//! LLL underpins integer-relation detection, minimal-polynomial recovery for
//! algebraic numbers, Diophantine approximation, and polynomial factorization.
//!
//! References: A. K. Lenstra, H. W. Lenstra, L. Lovász, *Factoring Polynomials
//! with Rational Coefficients*, Mathematische Annalen 261 (1982); H. Cohen,
//! *A Course in Computational Algebraic Number Theory*, §2.6.3 (Integral LLL);
//! B. M. M. de Weger, *Solving Exponential Diophantine Equations Using Lattice
//! Basis Reduction Algorithms*, J. Number Theory 26 (1987).

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::int::Int;
use crate::rational::Rational;

#[cfg(feature = "parallel")]
mod batch;
#[cfg(feature = "parallel")]
pub use batch::{
    bkz_reduce_batch_parallel, bkz_reduce_with_batch_parallel, lll_reduce_fp_batch_parallel,
    lll_reduce_fp_with_batch_parallel,
};
mod bkz;
pub use bkz::{
    BkzParams, BkzState, BkzStats, CvpPlan, EnumerationLimits, EnumerationResult,
    EnumerationStatus, EnumerationSummary, VectorSearchResult, babai_nearest_plane, bkz_reduce,
    bkz_reduce_transform, bkz_reduce_transform_with, bkz_reduce_with, bkz_reduce_with_stats,
    closest_vector, closest_vector_with_limits, lattice_contains, lattice_coordinates,
    shortest_vector, shortest_vector_with_limits, vectors_within, vectors_within_with,
};
#[cfg(feature = "parallel")]
pub use bkz::{
    bkz_reduce_parallel, bkz_reduce_transform_parallel, bkz_reduce_transform_with_parallel,
    bkz_reduce_with_parallel, bkz_reduce_with_stats_parallel, closest_vector_parallel,
    shortest_vector_parallel,
};
mod fplll;
mod gram;
mod leading;
pub use fplll::{
    lll_reduce_fp, lll_reduce_fp_transform, lll_reduce_fp_transform_with, lll_reduce_fp_with,
};
#[cfg(feature = "parallel")]
pub use fplll::{
    lll_reduce_fp_parallel, lll_reduce_fp_transform_parallel,
    lll_reduce_fp_transform_with_parallel, lll_reduce_fp_with_parallel,
};
mod sieve;
pub use sieve::{
    SieveParams, certified_shortest_vector, certified_shortest_vector_with, sieve_bkz,
    sieve_bkz_with, sieve_shortest_vector, sieve_shortest_vector_with,
};

/// LLL-reduces `basis` with the classic reduction parameter `δ = 3/4`.
///
/// See [`lll_reduce_delta`] for the general form and the precise contract.
pub fn lll_reduce(basis: &[Vec<Int>]) -> Vec<Vec<Int>> {
    lll_reduce_delta(basis, &classic_delta())
}

/// LLL-reduces `basis` (rows = basis vectors, all of equal dimension) with
/// reduction parameter `delta`, which must lie in `(1/4, 1]` — larger values
/// give a better-reduced basis but more work (`3/4` is the classic choice, and
/// values up to `0.99` are common). The vectors must be linearly independent;
/// if a degenerate (zero-length Gram–Schmidt) vector is encountered the input is
/// returned unchanged.
///
/// The returned basis spans the same lattice as the input and is LLL-reduced:
/// its Gram–Schmidt coefficients satisfy `|μ_{i,j}| ≤ 1/2` and the Lovász
/// condition `‖b*_k‖² ≥ (δ − μ_{k,k-1}²)‖b*_{k-1}‖²` holds for every `k`.
///
/// The reduction is carried out in the integral (Cohen §2.6.3) formulation: the
/// Gram–Schmidt data lives in the bounded integers `d_i` and `λ_{i,j}` (see the
/// module docs), so the deterministic reduced basis is produced without any
/// rational-coefficient explosion.
///
/// # Panics
///
/// If `delta` is outside `(1/4, 1]` or the input rows have unequal lengths.
pub fn lll_reduce_delta(basis: &[Vec<Int>], delta: &Rational) -> Vec<Vec<Int>> {
    exact_reduction(basis, delta, false, false).0
}

/// Exact [`lll_reduce`] with the unimodular change of basis.
/// See [`lll_reduce_transform_delta`] for the dependent input convention.
pub fn lll_reduce_transform(basis: &[Vec<Int>]) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    lll_reduce_transform_delta(basis, &classic_delta())
}

/// Returns `(reduced, U)` for [`lll_reduce_delta`], with `U · basis = reduced`.
/// The square integer matrix U has determinant ±1. For dependent rows the
/// exact reducer leaves the input unchanged and U is the identity. To
/// remove relations and retain an independent basis, use
/// [`lll_reduce_fp_transform`].
///
/// # Panics
///
/// If `delta` is outside `(1/4, 1]` or the input rows have unequal lengths.
///
/// # Examples
///
/// ```
/// use puremp::{Int, lattice::lll_reduce_transform};
/// let r = |x: i32, y: i32| vec![Int::from(x), Int::from(y)];
/// let (reduced, u) = lll_reduce_transform(&[r(1, 0), r(3, 2)]);
/// assert_eq!(reduced, [r(1, 0), r(0, 2)]);
/// assert_eq!(u, [r(1, 0), r(-3, 1)]);
/// ```
pub fn lll_reduce_transform_delta(
    basis: &[Vec<Int>],
    delta: &Rational,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    exact_reduction(basis, delta, true, false)
}

/// Parallel [`lll_reduce`] with the same exact reduction order.
#[cfg(feature = "parallel")]
pub fn lll_reduce_parallel(basis: &[Vec<Int>]) -> Vec<Vec<Int>> {
    lll_reduce_delta_parallel(basis, &classic_delta())
}

/// Parallel [`lll_reduce_delta`]. Independent Gram products, fraction-free
/// updates and swap tails use the [thread budget](crate::parallel).
/// Small inputs can run entirely on the caller.
#[cfg(feature = "parallel")]
pub fn lll_reduce_delta_parallel(basis: &[Vec<Int>], delta: &Rational) -> Vec<Vec<Int>> {
    exact_reduction(basis, delta, false, true).0
}

/// Parallel [`lll_reduce_transform`] with the same transformation.
#[cfg(feature = "parallel")]
pub fn lll_reduce_transform_parallel(basis: &[Vec<Int>]) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    lll_reduce_transform_delta_parallel(basis, &classic_delta())
}

/// Parallel [`lll_reduce_transform_delta`] with the same transformation.
#[cfg(feature = "parallel")]
pub fn lll_reduce_transform_delta_parallel(
    basis: &[Vec<Int>],
    delta: &Rational,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    exact_reduction(basis, delta, true, true)
}

fn classic_delta() -> Rational {
    Rational::new(Int::from_i64(3), Int::from_i64(4))
}

fn exact_reduction(
    basis: &[Vec<Int>],
    delta: &Rational,
    track: bool,
    parallel: bool,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    // With δ > 1 even an orthonormal pair can swap back and forth forever.
    let (num, den) = (delta.numerator(), delta.denominator());
    assert!(
        num <= den && num.mul_2k(2) > *den,
        "lll_reduce: delta must lie in (1/4, 1]"
    );
    let dim = basis.first().map_or(0, Vec::len);
    assert!(
        basis.iter().all(|v| v.len() == dim),
        "lll_reduce: all basis vectors must share the same dimension"
    );
    let mut b = basis.to_vec();
    let mut u = track.then(|| fplll::identity(b.len()));
    // More generators than coordinates prove dependence without a Gram
    // matrix. Exact LLL leaves dependent inputs unchanged.
    if (2..=dim).contains(&b.len()) {
        lll_in_place(&mut b, u.as_deref_mut(), delta, &mut 0, parallel);
    }
    (b, u.unwrap_or_default())
}

/// The integral LLL loop of [`lll_reduce_delta`] on `b` in place (at least two
/// rows of equal dimension), applying every row operation to `u` as well when
/// given (so starting from the identity it accumulates the transformation).
/// Returns `false`, leaving everything untouched, on linearly dependent input.
fn lll_in_place(
    b: &mut [Vec<Int>],
    mut u: Option<&mut [Vec<Int>]>,
    delta: &Rational,
    swaps: &mut u64,
    parallel: bool,
) -> bool {
    let n = b.len();
    // Integral Gram–Schmidt: `d[0..=n]` (`d[0] = 1`) and `λ[i][j]` for `j < i`.
    #[cfg(feature = "parallel")]
    // Materializing a separate Gram triangle costs more than it saves on
    // small bases, even with a warm pool.
    let parallel = parallel && n >= 20 && crate::parallel::threads() > 1;
    let initial = if parallel {
        gram::gram_schmidt_columns(&gram::gram_lower(b, true), true)
    } else {
        integral_gram_schmidt(b)
    };
    let Some((mut d, mut lam)) = initial else {
        return false;
    };
    let mut k = 1;
    while k < n {
        int_size_reduce_tracked(b, u.as_deref_mut(), &mut lam, &d, k, k - 1);

        // Lovász condition ‖b*_k‖² ≥ (δ − μ_{k,k-1}²)·‖b*_{k-1}‖², cleared of
        // denominators: pass when den·(d_{k+1}·d_{k-1} + λ_{k,k-1}²) ≥ num·d_k².
        if leading::lovasz(
            &d[k - 1],
            &d[k],
            &d[k + 1],
            &lam[k][k - 1],
            delta.numerator(),
            delta.denominator(),
        ) {
            // Fully size-reduce b_k against the remaining earlier vectors.
            for l in (0..k - 1).rev() {
                int_size_reduce_tracked(b, u.as_deref_mut(), &mut lam, &d, k, l);
            }
            k += 1;
        } else {
            if let Some(u) = u.as_deref_mut() {
                u.swap(k, k - 1);
            }
            *swaps = swaps.saturating_add(1);
            int_swap(b, &mut lam, &mut d, k, n, parallel);
            k = if k > 1 { k - 1 } else { 1 };
        }
    }
    true
}

/// Integral Gram–Schmidt (Bareiss recurrence, Cohen §2.6.3). Returns the Gram
/// determinants `d[0..=n]` (`d[0] = 1`, `d[i] = ∏_{j<i} ‖b*_j‖²`) and the
/// integers `λ[i][j] = d[j+1]·μ_{i,j}` (only entries `j < i` are meaningful), or
/// `None` if the basis is linearly dependent (some `d[i+1]` vanishes).
///
/// Every intermediate value is an exact integer: the division by `d[i]` in the
/// recurrence is exact (subresultant PRS), so no rationals appear.
fn integral_gram_schmidt(b: &[Vec<Int>]) -> Option<(Vec<Int>, Vec<Vec<Int>>)> {
    let n = b.len();
    let mut d = vec![Int::ONE; n + 1]; // d[0] = 1; d[i+1] filled as row i is processed
    let mut lam = vec![vec![Int::ZERO; n]; n];

    for k in 0..n {
        for j in 0..=k {
            let u = gram::bareiss(gram::dot(&b[k], &b[j]), &d, &lam[k][..j], &lam[j][..j]);
            if j < k {
                lam[k][j] = u;
            } else {
                if u.is_zero() {
                    return None; // dependent vector: ‖b*_k‖² = 0
                }
                d[k + 1] = u;
            }
        }
    }
    Some((d, lam))
}

// Compare 2|x| with a positive Gram determinant, starting at the
// most significant limb. The common no-reduction case needs no allocation.
fn twice_abs_cmp(x: &Int, det: &Int) -> Ordering {
    let a = x.limbs();
    let b = det.limbs();
    let Some(&top) = a.last() else {
        return Ordering::Less;
    };
    let carry = (top >> 63) as usize;
    let order = (a.len() + carry).cmp(&b.len());
    if order != Ordering::Equal {
        return order;
    }
    if carry != 0 && b[a.len()] > 1 {
        return Ordering::Less;
    }
    for i in (1..a.len()).rev() {
        let order = ((a[i] << 1) | (a[i - 1] >> 63)).cmp(&b[i]);
        if order != Ordering::Equal {
            return order;
        }
    }
    (a[0] << 1).cmp(&b[0])
}

fn subtract_multiple(dst: &mut [Int], q: &Int, src: &[Int]) {
    if q.is_one() {
        for (x, y) in dst.iter_mut().zip(src) {
            *x -= y;
        }
    } else if q == &Int::from_i64(-1) {
        for (x, y) in dst.iter_mut().zip(src) {
            *x += y;
        }
    } else {
        for (x, y) in dst.iter_mut().zip(src) {
            x.submul(q, y);
        }
    }
}

/// Integral size-reduction (`RED`, Cohen §2.6.3): if `|μ_{k,l}| > 1/2` — i.e.
/// `2·|λ[k][l]| > d[l+1]` — subtract `round(μ_{k,l})·b_l` from `b_k`, updating
/// `b` and the affected `λ[k][·]` entries integrally. `d` is unchanged.
/// Returns whether `b_k` changed.
/// Also apply the row operation to the transformation when given.
fn int_size_reduce_tracked(
    b: &mut [Vec<Int>],
    u: Option<&mut [Vec<Int>]>,
    lam: &mut [Vec<Int>],
    d: &[Int],
    k: usize,
    l: usize,
) -> bool {
    let dl1 = &d[l + 1];
    // μ_{k,l} = λ[k][l]/d[l+1]; skip unless |μ_{k,l}| > 1/2, i.e. 2|λ| > d[l+1].
    if twice_abs_cmp(&lam[k][l], dl1) != Ordering::Greater {
        return false;
    }
    // The centered remainder is the new λ entry. Treat an exact half
    // as a round up even for a negative numerator.
    let (mut q, mut rem) = lam[k][l].div_rem_floor(dl1);
    if twice_abs_cmp(&rem, dl1) != Ordering::Less {
        q.add_assign_u64(1);
        rem -= dl1;
    }
    for matrix in core::iter::once(b).chain(u) {
        let (prefix, rows) = matrix.split_at_mut(k);
        subtract_multiple(&mut rows[0], &q, &prefix[l]);
    }
    let (prefix, rows) = lam.split_at_mut(k);
    subtract_multiple(&mut rows[0][..l], &q, &prefix[l]);
    rows[0][l] = rem;
    true
}

/// Integral swap (`SWAP`, Cohen §2.6.3). Only `d[k]` changes, and the
/// trailing λ rows can all use the old determinants independently.
fn int_swap(
    b: &mut [Vec<Int>],
    lam: &mut [Vec<Int>],
    d: &mut [Int],
    k: usize,
    n: usize,
    _parallel: bool,
) {
    b.swap(k, k - 1);
    let (prefix, rows) = lam[..n].split_at_mut(k);
    let (pivot, tail) = rows.split_first_mut().unwrap();
    pivot[..k - 1].swap_with_slice(&mut prefix[k - 1][..k - 1]);
    let lambda = &pivot[k - 1]; // invariant under the swap

    // Write A, B, C for d[k−1], d[k], d[k+1]. Since B′ = (AC + λ²)/B
    // and y′ = (Cx − λy)/B, substituting both into x′ = (B′y + λy′)/C
    // gives x′ = (Ay + λx)/B. Neither new entry needs the other.
    let mut next = d[k - 1].mul(&d[k + 1]);
    next.addmul(lambda, lambda);
    let next = next.div_exact(&d[k]);
    let update = |part: &mut [Vec<Int>]| {
        // Each worker reuses the two product buffers across its tail rows.
        // A single-limb λ cannot take the multi-limb Bareiss fast path.
        if part.len() > 1 && lambda.limbs().len() > 1 {
            let minus_lambda = -lambda;
            let mut work = crate::int::Bareiss::default();
            for row in part {
                let (left, right) = row.split_at_mut(k);
                let (x, y) = (&mut left[k - 1], &mut right[0]);
                // Save x, then use its buffer for y′ and y's for x′.
                let old_x = x.clone();
                work.step(x, &d[k + 1], lambda, y, &d[k]);
                work.step(y, &d[k - 1], &minus_lambda, &old_x, &d[k]);
                core::mem::swap(x, y);
            }
            return;
        }
        for row in part {
            let (x, y) = (&row[k - 1], &row[k]);
            let mut left = d[k - 1].mul(y);
            left.addmul(lambda, x);
            let mut right = d[k + 1].mul(x);
            right.submul(lambda, y);
            row[k - 1] = left.div_exact(&d[k]);
            row[k] = right.div_exact(&d[k]);
        }
    };
    #[cfg(feature = "parallel")]
    if _parallel && tail.len() >= 2 {
        // Each row performs four products and two exact divisions on
        // integers about as wide as d[k]. Amortize each worker launch.
        let limbs = d[k].limbs().len();
        let grain: usize = if crate::parallel::pooled() {
            4096
        } else {
            131_072
        };
        let count =
            crate::parallel::workers(tail.len(), grain.div_ceil(limbs.saturating_mul(limbs)));
        if count > 1 {
            let size = tail.len().div_ceil(count);
            crate::parallel::for_each_chunk_mut(tail, size, |_, rows| update(rows));
            d[k] = next;
            return;
        }
    }
    update(tail);
    d[k] = next;
}

/// Nearest integer to a rational (ties round up), via `⌊(2p + q) / 2q⌋` with the
/// denominator `q > 0` (guaranteed by `Rational` normalization).
#[cfg(any(feature = "float", test))]
fn round_to_int(r: &Rational) -> Int {
    let two = Int::from_i64(2);
    let num2 = r.numerator().mul(&two);
    let den = r.denominator();
    num2.add(den).div_floor(&den.mul(&two))
}

#[cfg(feature = "float")]
pub use relations::{find_integer_relation, minimal_polynomial, pslq, pslq_with};

/// Integer-relation detection and minimal-polynomial recovery, built on LLL.
#[cfg(feature = "float")]
mod relations {
    use super::{Int, Rational, Vec, lll_reduce, round_to_int};
    use crate::float::{Float, RoundingMode};

    /// Searches for a small nonzero **integer relation** among the real numbers
    /// `xs`: a vector of integers `a`, not all zero, with `Σ aᵢ·xᵢ ≈ 0`. Returns
    /// `None` if no relation is found at the requested precision (e.g. the values
    /// are rationally independent, like `[1, π]`).
    ///
    /// `scale_bits` controls detection precision: the search weights the values by
    /// `2^scale_bits`, so it should be comfortably below the accuracy of the input
    /// `Float`s (a common choice is ~70–90% of their precision). Larger values
    /// detect finer relations but demand more accurate inputs and reject spurious
    /// ones more strictly. The returned relation is sign-normalized (first nonzero
    /// entry positive) and, for a genuine relation, its entries are the small
    /// integers you'd expect (e.g. `[2, -1]` for `[ln 2, ln 4]`).
    pub fn find_integer_relation(xs: &[Float], scale_bits: u64) -> Option<Vec<Int>> {
        let n = xs.len();
        if n == 0 {
            return None;
        }
        if n == 1 {
            return xs[0].is_zero().then(|| alloc::vec![Int::ONE]);
        }
        // Lattice rows: row i = eᵢ (weight 1, keeps coefficients small) augmented
        // with round(2^scale · xᵢ) (weight 2^scale, drives the combination to 0).
        let pow2 = Rational::from_integer(Int::ONE.mul_2k(scale_bits));
        let mut basis: Vec<Vec<Int>> = Vec::with_capacity(n);
        for (i, x) in xs.iter().enumerate() {
            let r = x.to_rational()?; // non-finite input → give up
            let mut row = alloc::vec![Int::ZERO; n + 1];
            row[i] = Int::ONE;
            row[n] = round_to_int(&Rational::mul(&r, &pow2));
            basis.push(row);
        }
        let reduced = lll_reduce(&basis);

        // The shortest reduced vector's identity part is the candidate relation.
        // For a lattice of determinant ~2^scale in n dimensions, a *generic*
        // (relation-free) shortest vector has entries ~2^(scale/n). A genuine
        // relation makes the shortest vector far shorter — small coefficients and a
        // near-zero last coordinate (2^scale·Σaᵢxᵢ up to rounding). So accept only
        // when every entry, including the last, sits well below that generic bound.
        let short = &reduced[0];
        let cand = &short[..n];
        if cand.iter().all(Int::is_zero) {
            return None;
        }
        let threshold_bits = scale_bits / (2 * n as u64);
        if short
            .iter()
            .any(|e| u64::from(e.bit_len()) > threshold_bits)
        {
            return None;
        }
        Some(normalize_sign(cand.to_vec()))
    }

    /// Recovers the **minimal polynomial** of the real algebraic number
    /// approximated by `alpha`, as integer coefficients `[a₀, a₁, …, a_d]` (lowest
    /// degree first, so `a₀ + a₁·α + … + a_d·αᵈ = 0`), searching degrees
    /// `1..=max_degree`. Returns the least-degree relation found, or `None`.
    ///
    /// `alpha` must be accurate to well beyond `scale_bits` bits for the answer to
    /// be trustworthy; recovered polynomials should be checked by the caller (e.g.
    /// evaluate at a sharper approximation, or confirm irreducibility).
    pub fn minimal_polynomial(
        alpha: &Float,
        max_degree: usize,
        scale_bits: u64,
    ) -> Option<Vec<Int>> {
        let prec = alpha.precision();
        let m = RoundingMode::Nearest;
        // Powers 1, α, α², …, α^max_degree.
        let mut powers = Vec::with_capacity(max_degree + 1);
        powers.push(Float::from_int(&Int::ONE, prec, m));
        for _ in 1..=max_degree {
            powers.push(powers.last().unwrap().mul(alpha, prec, m));
        }
        (1..=max_degree).find_map(|d| find_integer_relation(&powers[..=d], scale_bits))
    }

    /// Searches for a small nonzero **integer relation** among the real numbers
    /// `xs` using the **PSLQ** algorithm: an integer vector `a`, not all zero,
    /// with `Σ aᵢ·xᵢ ≈ 0`. Returns `None` if no relation is found within the
    /// precision/iteration budget (e.g. the values are rationally independent,
    /// like `[1, √2, π]`).
    ///
    /// This is the one-level PSLQ of Ferguson, Bailey & Arno (*Analysis of the
    /// PSLQ Integer Relation Algorithm*, Math. Comp. 68 (1999)), using the
    /// standard reduction parameter `γ = 2/√3`. The internal linear algebra runs
    /// in [`Float`] at a working precision above the input's noise floor, while
    /// the change-of-basis matrices — and hence the returned relation — are kept
    /// as exact [`Int`]s.
    ///
    /// The `xs` must all be finite and computed to `precision` bits. A relation
    /// is accepted once the smallest transformed coordinate falls below
    /// `2^-(precision − precision/4)`; see [`pslq_with`] for full control over the
    /// iteration cap and detection threshold. The returned relation is
    /// sign-normalized (first nonzero entry positive).
    ///
    /// # Examples
    ///
    /// ```
    /// use puremp::{Float, Int, RoundingMode};
    /// use puremp::lattice::pslq;
    ///
    /// let p = 256;
    /// let m = RoundingMode::Nearest;
    /// // φ = (1+√5)/2 satisfies φ² − φ − 1 = 0, so {1, φ, φ²} has relation (−1,−1,1).
    /// let phi = Float::from_int(&Int::from(5), p, m)
    ///     .sqrt(p, m)
    ///     .add(&Float::from_int(&Int::ONE, p, m), p, m)
    ///     .div(&Float::from_int(&Int::from(2), p, m), p, m);
    /// let xs = [
    ///     Float::from_int(&Int::ONE, p, m),
    ///     phi.clone(),
    ///     phi.mul(&phi, p, m),
    /// ];
    /// // Sign-normalized (first nonzero entry positive): −φ²+φ+1 = 0.
    /// let rel = pslq(&xs, p).unwrap();
    /// assert_eq!(rel, [Int::from(1), Int::from(1), Int::from(-1)]);
    /// ```
    pub fn pslq(xs: &[Float], precision: u64) -> Option<Vec<Int>> {
        let n = xs.len();
        let detect_bits = precision - precision / 4;
        // O(n²·precision) iterations comfortably bounds the tiny relations this
        // targets while keeping the "no relation" case terminating quickly.
        let max_iters = (precision as usize + 20) * n.max(1) * n.max(1);
        pslq_with(xs, precision, max_iters, detect_bits)
    }

    /// [`pslq`] with explicit control over the search budget.
    ///
    /// `max_iters` caps the number of PSLQ iterations (returning `None` on
    /// exhaustion), and `detect_bits` sets the detection threshold: a relation is
    /// reported once the smallest transformed coordinate drops below
    /// `2^-detect_bits`. `detect_bits` should sit comfortably below `precision`
    /// (the input's accuracy) yet well above the size of any spurious short
    /// combination — `precision − precision/4` is the default and works for
    /// small-coefficient relations.
    pub fn pslq_with(
        xs: &[Float],
        precision: u64,
        max_iters: usize,
        detect_bits: u64,
    ) -> Option<Vec<Int>> {
        let n = xs.len();
        if n == 0 {
            return None;
        }
        if xs.iter().any(|v| !v.is_finite()) {
            return None;
        }
        if n == 1 {
            return xs[0].is_zero().then(|| alloc::vec![Int::ONE]);
        }

        let m = RoundingMode::Nearest;
        // Work above the input's noise floor so the linear-algebra rounding does
        // not dominate the ~2^-precision residual of a genuine relation.
        let wp = precision + 64;
        let x: Vec<Float> = xs.iter().map(|v| v.round(wp, m)).collect();

        // Partial norms s_k = ‖(x_k, …, x_{n-1})‖.
        let mut s = alloc::vec![Float::zero(wp); n];
        let mut acc = Float::zero(wp);
        for k in (0..n).rev() {
            acc = acc.add(&x[k].mul(&x[k], wp, m), wp, m);
            s[k] = acc.sqrt(wp, m);
        }
        if s[0].is_zero() {
            // All inputs are zero: e₀ is a relation.
            let mut a = alloc::vec![Int::ZERO; n];
            a[0] = Int::ONE;
            return Some(a);
        }

        // Normalize so ‖y‖ = 1 (t = 1/s₀); y stays proportional to x·B throughout.
        let one = Float::from_int(&Int::ONE, wp, m);
        let t0 = one.div(&s[0], wp, m);
        let mut y: Vec<Float> = x.iter().map(|xi| t0.mul(xi, wp, m)).collect();
        for sk in &mut s {
            *sk = t0.mul(sk, wp, m);
        }

        // Initial lower-trapezoidal H (n×(n−1)).
        let mut h = alloc::vec![alloc::vec![Float::zero(wp); n - 1]; n];
        for j in 0..n - 1 {
            h[j][j] = s[j + 1].div(&s[j], wp, m);
            let sj = s[j].mul(&s[j + 1], wp, m);
            for i in j + 1..n {
                h[i][j] = y[i].mul(&y[j], wp, m).div(&sj, wp, m).neg();
            }
        }

        // Exact change-of-basis matrices (A = B⁻¹), both starting as identity.
        let mut a_mat = alloc::vec![alloc::vec![Int::ZERO; n]; n];
        let mut b_mat = alloc::vec![alloc::vec![Int::ZERO; n]; n];
        for i in 0..n {
            a_mat[i][i] = Int::ONE;
            b_mat[i][i] = Int::ONE;
        }

        // γ = 2/√3 and its powers γ^(k+1) used in the row-selection weight.
        let gamma = Float::from_int(&Int::from_i64(2), wp, m).div(
            &Float::from_int(&Int::from_i64(3), wp, m).sqrt(wp, m),
            wp,
            m,
        );
        let mut gpow = Vec::with_capacity(n - 1);
        let mut g = gamma.clone();
        for _ in 0..n - 1 {
            gpow.push(g.clone());
            g = g.mul(&gamma, wp, m);
        }

        // Any spurious near-zero combination reaching ε has coefficients larger
        // than ~2^(detect_bits/(n−1)); a genuine small relation stays far below
        // this, so reject candidates whose entries exceed half that exponent.
        let coeff_bits = detect_bits / (2 * (n as u64 - 1));

        // Detection threshold ε = 2^-detect_bits.
        let eps = Float::from_rational(
            &Rational::new(Int::ONE, Int::ONE.mul_2k(detect_bits)),
            wp,
            m,
        );

        hermite_reduce(n, wp, m, &mut y, &mut h, &mut a_mat, &mut b_mat);

        for _ in 0..max_iters {
            // Select the row maximizing γ^(k+1)·|H_kk|.
            let mut sel = 0;
            let mut best = gpow[0].mul(&h[0][0].abs(), wp, m);
            for k in 1..n - 1 {
                let v = gpow[k].mul(&h[k][k].abs(), wp, m);
                if v > best {
                    best = v;
                    sel = k;
                }
            }

            // Swap rows sel, sel+1 of y/H/A and the matching columns of B.
            y.swap(sel, sel + 1);
            h.swap(sel, sel + 1);
            a_mat.swap(sel, sel + 1);
            for row in &mut b_mat {
                row.swap(sel, sel + 1);
            }

            // Corner (Givens) update to restore the trapezoidal shape of H.
            if sel < n - 2 {
                let hmm = h[sel][sel].clone();
                let hmm1 = h[sel][sel + 1].clone();
                let t = hmm
                    .mul(&hmm, wp, m)
                    .add(&hmm1.mul(&hmm1, wp, m), wp, m)
                    .sqrt(wp, m);
                let t1 = hmm.div(&t, wp, m);
                let t2 = hmm1.div(&t, wp, m);
                for row in h.iter_mut().take(n).skip(sel) {
                    let t3 = row[sel].clone();
                    let t4 = row[sel + 1].clone();
                    row[sel] = t1.mul(&t3, wp, m).add(&t2.mul(&t4, wp, m), wp, m);
                    row[sel + 1] = t1.mul(&t4, wp, m).sub(&t2.mul(&t3, wp, m), wp, m);
                }
            }

            hermite_reduce(n, wp, m, &mut y, &mut h, &mut a_mat, &mut b_mat);

            // A near-zero coordinate y_k means column k of B is the relation.
            let mut kmin = 0;
            let mut ymin = y[0].abs();
            for (k, yk) in y.iter().enumerate().skip(1) {
                let ak = yk.abs();
                if ak < ymin {
                    ymin = ak;
                    kmin = k;
                }
            }
            if ymin < eps {
                let rel: Vec<Int> = (0..n).map(|j| b_mat[j][kmin].clone()).collect();
                // A genuine relation drives the residual to the input's noise
                // floor with *small* coefficients. Any near-zero combination of
                // rationally independent reals instead needs huge coefficients
                // (|a·x| ≳ ‖a‖^-(n-1) by Dirichlet), so an oversized candidate
                // means no small relation is certifiable at this precision.
                if rel.iter().any(|c| u64::from(c.bit_len()) > coeff_bits) {
                    return None;
                }
                if rel.iter().any(|c| !c.is_zero()) {
                    return Some(normalize_sign(rel));
                }
            }
        }
        None
    }

    /// One Hermite (size-) reduction sweep of PSLQ: makes `|H_ij| ≤ ½|H_jj|` for
    /// `j < i`, applying the matching integer updates to `y`, `A` and `B`.
    #[allow(clippy::too_many_arguments)]
    fn hermite_reduce(
        n: usize,
        wp: u64,
        m: RoundingMode,
        y: &mut [Float],
        h: &mut [Vec<Float>],
        a: &mut [Vec<Int>],
        b: &mut [Vec<Int>],
    ) {
        for i in 1..n {
            for j in (0..i).rev() {
                let q = match h[i][j].div(&h[j][j], wp, m).round_to_int() {
                    Some(q) if !q.is_zero() => q,
                    _ => continue,
                };
                let qf = Float::from_int(&q, wp, m);
                // y_j += q·y_i.
                let dy = qf.mul(&y[i], wp, m);
                y[j] = y[j].add(&dy, wp, m);
                // H_ik -= q·H_jk for k ≤ j.
                let hj = h[j].clone();
                for k in 0..=j {
                    let d = qf.mul(&hj[k], wp, m);
                    h[i][k] = h[i][k].sub(&d, wp, m);
                }
                // A_ik -= q·A_jk.
                let aj = a[j].clone();
                for k in 0..n {
                    a[i][k] = a[i][k].sub(&q.mul(&aj[k]));
                }
                // B_kj += q·B_ki.
                for row in b.iter_mut() {
                    let bki = row[i].clone();
                    row[j] = row[j].add(&q.mul(&bki));
                }
            }
        }
    }

    /// Canonicalizes a relation so its first nonzero entry is positive.
    fn normalize_sign(mut v: Vec<Int>) -> Vec<Int> {
        if let Some(first) = v.iter().find(|c| !c.is_zero())
            && first.is_negative()
        {
            for c in &mut v {
                *c = c.neg();
            }
        }
        v
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    //! Differential reference: the original exact-**rational** Gram–Schmidt LLL,
    //! kept solely to prove the integral [`lll_reduce_delta`] returns a
    //! bit-identical basis, and to benchmark the two against each other.
    use super::{Int, Ordering, Rational, Vec, lll_reduce_delta, round_to_int, vec};

    #[test]
    fn magnitude_doubling_handles_limb_boundaries() {
        for k in [0, 1, 62, 63, 64, 65, 126, 127, 128, 129, 510, 511, 512] {
            let z = Int::ONE.mul_2k(k);
            for a in [z.sub_u64(1), z.clone(), z.add_u64(1)] {
                let twice = a.mul_2k(1);
                for b in [z.clone(), twice.sub_u64(1), twice.clone(), twice.add_u64(1)] {
                    if b.is_positive() {
                        assert_eq!(super::twice_abs_cmp(&a, &b), twice.cmp(&b));
                        assert_eq!(super::twice_abs_cmp(&a.neg(), &b), twice.cmp(&b));
                    }
                }
            }
        }
    }

    #[test]
    fn wide_swaps_match_rebuilt_signed_entries() {
        let n = 8;
        let mut rng = crate::SeedRng::new(0x58a9);
        let mut rows: Vec<Vec<_>> = (0..n)
            .map(|_| (0..n).map(|_| Int::random_bits(96, &mut rng)).collect())
            .collect();
        let (mut d, mut lam) = super::integral_gram_schmidt(&rows).unwrap();
        for k in 1..n {
            // Compare all columns as the tail shrinks through both paths.
            super::int_swap(&mut rows, &mut lam, &mut d, k, n, false);
            let (expected_d, expected_lam) = super::integral_gram_schmidt(&rows).unwrap();
            assert_eq!(d, expected_d);
            assert_eq!(lam, expected_lam);
        }
    }

    #[test]
    fn swap_tail_matches_rebuilt_gram_schmidt() {
        // d[4] has over 3,000 bits, enough for the pooled row split.
        let n = 9;
        let k = 4;
        let basis: Vec<Vec<_>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let entry = Int::from((i * 7 + j * 13) as i64 - 17);
                        if i == j {
                            Int::ONE.mul_2k(384).add(&entry)
                        } else {
                            entry
                        }
                    })
                    .collect()
            })
            .collect();
        let (d, lam) = super::integral_gram_schmidt(&basis).unwrap();
        let mut expected = basis.clone();
        expected.swap(k - 1, k);
        let rebuilt = super::integral_gram_schmidt(&expected).unwrap();
        let check = |parallel| {
            let (mut rows, mut d, mut lam) = (basis.clone(), d.clone(), lam.clone());
            super::int_swap(&mut rows, &mut lam, &mut d, k, n, parallel);
            assert_eq!(rows, expected);
            assert_eq!((d, lam), rebuilt);
        };
        check(false);
        #[cfg(feature = "parallel")]
        check(true);
        #[cfg(feature = "parallel-pool")]
        crate::parallel::ThreadPool::new(2)
            .unwrap()
            .install(|| check(true));
    }

    // ----- rational reference implementation (pre-integral) -----

    fn ref_lll_reduce_delta(basis: &[Vec<Int>], delta: &Rational) -> Vec<Vec<Int>> {
        let n = basis.len();
        if n <= 1 {
            return basis.to_vec();
        }
        let mut b: Vec<Vec<Int>> = basis.to_vec();
        let (mut mu, mut bstar_norm) = match ref_gram_schmidt(&b) {
            Some(gs) => gs,
            None => return basis.to_vec(),
        };
        let half = Rational::new(Int::ONE, Int::from_i64(2));
        let mut k = 1;
        while k < n {
            ref_size_reduce(&mut b, &mut mu, k, k - 1, &half);
            let mk = mu[k][k - 1].clone();
            let bound = Rational::mul(
                &Rational::sub(delta, &Rational::mul(&mk, &mk)),
                &bstar_norm[k - 1],
            );
            if bstar_norm[k].cmp(&bound) != Ordering::Less {
                for l in (0..k - 1).rev() {
                    ref_size_reduce(&mut b, &mut mu, k, l, &half);
                }
                k += 1;
            } else {
                ref_swap(&mut b, &mut mu, &mut bstar_norm, k, n);
                k = if k > 1 { k - 1 } else { 1 };
            }
        }
        b
    }

    fn ref_gram_schmidt(b: &[Vec<Int>]) -> Option<(Vec<Vec<Rational>>, Vec<Rational>)> {
        let n = b.len();
        let dim = b[0].len();
        let mut mu = vec![vec![Rational::ZERO; n]; n];
        let mut norm = vec![Rational::ZERO; n];
        let mut bstar: Vec<Vec<Rational>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut bi: Vec<Rational> = b[i]
                .iter()
                .map(|x| Rational::from_integer(x.clone()))
                .collect();
            for j in 0..i {
                let mut dot = Rational::ZERO;
                for (x, y) in b[i].iter().zip(&bstar[j]) {
                    dot.addmul(&Rational::from_integer(x.clone()), y);
                }
                mu[i][j] = Rational::div(&dot, &norm[j]);
                for t in 0..dim {
                    bi[t] = Rational::sub(&bi[t], &Rational::mul(&mu[i][j], &bstar[j][t]));
                }
            }
            let mut nn = Rational::ZERO;
            for x in &bi {
                nn.addmul(x, x);
            }
            norm[i] = nn;
            if norm[i].numerator().is_zero() {
                return None;
            }
            bstar.push(bi);
        }
        Some((mu, norm))
    }

    fn ref_size_reduce(
        b: &mut [Vec<Int>],
        mu: &mut [Vec<Rational>],
        k: usize,
        l: usize,
        half: &Rational,
    ) {
        if mu[k][l].abs().cmp(half) != Ordering::Greater {
            return;
        }
        let q = round_to_int(&mu[k][l]);
        if q.is_zero() {
            return;
        }
        let dim = b[k].len();
        let bl = b[l].clone();
        for t in 0..dim {
            b[k][t] = b[k][t].sub(&q.mul(&bl[t]));
        }
        let qr = Rational::from_integer(q);
        let mul = mu[l].clone();
        for j in 0..l {
            mu[k][j] = Rational::sub(&mu[k][j], &Rational::mul(&qr, &mul[j]));
        }
        mu[k][l] = Rational::sub(&mu[k][l], &qr);
    }

    fn ref_swap(
        b: &mut [Vec<Int>],
        mu: &mut [Vec<Rational>],
        norm: &mut [Rational],
        k: usize,
        n: usize,
    ) {
        let mu_old = mu[k][k - 1].clone();
        b.swap(k, k - 1);
        for j in 0..k - 1 {
            let tmp = mu[k][j].clone();
            mu[k][j] = mu[k - 1][j].clone();
            mu[k - 1][j] = tmp;
        }
        let bnew = Rational::add(
            &norm[k],
            &Rational::mul(&Rational::mul(&mu_old, &mu_old), &norm[k - 1]),
        );
        mu[k][k - 1] = Rational::div(&Rational::mul(&mu_old, &norm[k - 1]), &bnew);
        norm[k] = Rational::div(&Rational::mul(&norm[k - 1], &norm[k]), &bnew);
        norm[k - 1] = bnew;
        let mk = mu[k][k - 1].clone();
        for i in k + 1..n {
            let t = mu[i][k].clone();
            mu[i][k] = Rational::sub(&mu[i][k - 1], &Rational::mul(&mu_old, &t));
            mu[i][k - 1] = Rational::add(&t, &Rational::mul(&mk, &mu[i][k]));
        }
    }

    // ----- test helpers -----

    /// Small xorshift PRNG for reproducible pseudo-random bases.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        /// Signed integer in [-range, range].
        fn signed(&mut self, range: i64) -> i64 {
            let span = (2 * range + 1) as u64;
            (self.next() % span) as i64 - range
        }
    }

    fn iv(v: &[i64]) -> Vec<Int> {
        v.iter().map(|&x| Int::from_i64(x)).collect()
    }

    fn random_basis(rng: &mut Rng, n: usize, dim: usize, range: i64) -> Vec<Vec<Int>> {
        (0..n)
            .map(|_| (0..dim).map(|_| Int::from_i64(rng.signed(range))).collect())
            .collect()
    }

    /// A "hard" basis whose exact-rational Gram–Schmidt coefficients explode:
    /// a knapsack-style lattice [ I | w·aᵢ ] with a large multiplier column.
    fn knapsack_basis(rng: &mut Rng, n: usize, weight_bits: u32) -> Vec<Vec<Int>> {
        let w = Int::ONE.mul_2k(u64::from(weight_bits));
        (0..n)
            .map(|i| {
                let mut row = vec![Int::ZERO; n + 1];
                row[i] = Int::ONE;
                let a = Int::from_i64(rng.signed(1 << 20));
                row[n] = w.mul(&a);
                row
            })
            .collect()
    }

    fn deltas() -> Vec<Rational> {
        vec![
            Rational::new(Int::from_i64(3), Int::from_i64(4)),
            Rational::new(Int::from_i64(51), Int::from_i64(100)), // just above 1/4
            Rational::new(Int::from_i64(99), Int::from_i64(100)),
            Rational::ONE,
        ]
    }

    // ----- differential correctness -----

    #[test]
    fn integral_matches_rational_random() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for &range in &[3i64, 30, 3000, 1_000_000] {
            for n in 2..=6usize {
                for dim in n..=n + 2 {
                    for _ in 0..12 {
                        let basis = random_basis(&mut rng, n, dim, range);
                        for delta in &deltas() {
                            let got = lll_reduce_delta(&basis, delta);
                            let want = ref_lll_reduce_delta(&basis, delta);
                            assert_eq!(got, want, "n={n} dim={dim} range={range} delta={delta}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn integral_matches_rational_hard() {
        let mut rng = Rng(0xdead_beef_cafe_0001);
        for &wb in &[20u32, 60, 200] {
            for n in 2..=6usize {
                for _ in 0..8 {
                    let basis = knapsack_basis(&mut rng, n, wb);
                    for delta in &deltas() {
                        let got = lll_reduce_delta(&basis, delta);
                        let want = ref_lll_reduce_delta(&basis, delta);
                        assert_eq!(got, want, "knapsack n={n} weight_bits={wb} delta={delta}");
                    }
                }
            }
        }
    }

    #[test]
    fn integral_matches_rational_structured() {
        let delta = Rational::new(Int::from_i64(3), Int::from_i64(4));
        let cases: Vec<Vec<Vec<Int>>> = vec![
            vec![iv(&[1, 1, 1]), iv(&[-1, 0, 2]), iv(&[3, 5, 6])],
            vec![iv(&[1, 1_000_000]), iv(&[0, 1])],
            vec![iv(&[1, 0]), iv(&[0, 1])],
            // dependent input: both must return it unchanged
            vec![iv(&[2, 4]), iv(&[1, 2])],
            vec![iv(&[2, 4, 6]), iv(&[1, 2, 3]), iv(&[0, 1, 1])],
            // near-dependent
            vec![iv(&[1, 0, 0]), iv(&[1000, 1, 0]), iv(&[0, 1000, 1])],
        ];
        for basis in &cases {
            let got = lll_reduce_delta(basis, &delta);
            let want = ref_lll_reduce_delta(basis, &delta);
            assert_eq!(&got, &want, "structured case {basis:?}");
        }
    }

    // ----- benchmark (ignored; run with `cargo test --release -- --ignored`) -----

    #[test]
    #[ignore = "benchmark; run with --release -- --ignored"]
    fn bench_integral_vs_rational() {
        use std::time::Instant;
        let delta = Rational::new(Int::from_i64(3), Int::from_i64(4));

        let bench = |label: &str, bases: &[Vec<Vec<Int>>]| {
            let reps = 3;
            let t0 = Instant::now();
            for _ in 0..reps {
                for b in bases {
                    core::hint::black_box(lll_reduce_delta(b, &delta));
                }
            }
            let ti = t0.elapsed();
            let t0 = Instant::now();
            for _ in 0..reps {
                for b in bases {
                    core::hint::black_box(ref_lll_reduce_delta(b, &delta));
                }
            }
            let tr = t0.elapsed();
            std::println!(
                "{label:<34} integral {:>10.3}ms   rational {:>10.3}ms   speedup {:>6.2}x",
                ti.as_secs_f64() * 1e3 / reps as f64,
                tr.as_secs_f64() * 1e3 / reps as f64,
                tr.as_secs_f64() / ti.as_secs_f64().max(1e-12),
            );
        };

        let mut rng = Rng(0xabcd_0001);
        std::println!("--- random integer bases ---");
        for &(n, dim, range) in &[
            (4usize, 4usize, 100i64),
            (8, 8, 100),
            (12, 12, 100),
            (16, 16, 100),
            (8, 8, 1_000_000_000),
            (12, 12, 1_000_000_000),
        ] {
            let bases: Vec<_> = (0..10)
                .map(|_| random_basis(&mut rng, n, dim, range))
                .collect();
            bench(
                &std::format!("random n={n} dim={dim} range={range}"),
                &bases,
            );
        }

        std::println!("--- knapsack / coefficient-explosion bases ---");
        for &(n, wb) in &[(6usize, 200u32), (10, 400), (14, 600), (18, 800)] {
            let bases: Vec<_> = (0..10).map(|_| knapsack_basis(&mut rng, n, wb)).collect();
            bench(&std::format!("knapsack n={n} weight_bits={wb}"), &bases);
        }
    }
}

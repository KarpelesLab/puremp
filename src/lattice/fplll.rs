//! Floating-point LLL: the Nguyen–Stehlé **L²** algorithm (fplll-style).
//!
//! The exact integral LLL in the parent module carries every Gram–Schmidt
//! quantity as a big integer whose size grows with the lattice determinant,
//! which makes it slow on large or high-dimensional bases. L² instead keeps
//! only the **integer Gram matrix** `G = B·Bᵀ` exactly and recomputes the
//! Gram–Schmidt data (a Cholesky factorization `r_{i,j}`, `μ_{i,j}`) of the
//! current row in floating point, making all *decisions* (size-reduction
//! quotients, Lovász tests) from those approximations while applying every
//! basis change exactly to the integer basis and Gram matrix.
//!
//! Because the basis changes are integer row operations, the output always
//! spans exactly the input lattice regardless of the floating-point accuracy;
//! only the *reducedness* depends on precision. This module therefore runs a
//! ladder of increasingly robust arithmetics and certifies the result:
//!
//! 1. a fast tier — hardware `f64` when the Gram entries fit comfortably in
//!    its exponent range, otherwise an exponent-extended double ([`Dpe`]: an
//!    `f64` mantissa with an `i64` exponent, like fplll's `dpe_t`), which never
//!    overflows;
//! 2. with the `float` feature, multiprecision [`Float`](crate::float::Float)
//!    tiers at `≈ 1.6·d + 64` bits and then double that;
//! 3. the exact integral [`lll_reduce_delta`](super::lll_reduce_delta), started
//!    from the partially reduced basis, as the last resort.
//!
//! A tier gives up (and hands its partially reduced basis — still the same
//! lattice — to the next) when its arithmetic produces a non-finite or
//! non-positive squared Gram–Schmidt norm, when lazy size-reduction stops
//! making progress, or when the number of swaps exceeds the bound implied by
//! the LLL potential. A completed tier's result is then **certified**: the
//! Gram–Schmidt data of the exact integer Gram matrix is enclosed with
//! outward-rounded interval arithmetic (doubles, then — with `float` — a
//! multiprecision pass), and only if the enclosures cannot decide is the exact
//! integral Gram–Schmidt computed. Only a basis that provably passes the exact
//! `(δ, η)` test is returned.
//!
//! [`lll_reduce_fp_transform`] additionally returns the unimodular change of
//! basis, accumulated through every tier (including the exact one). Linearly
//! dependent input is accepted as a *generating set* (MLLL): independence is
//! first tested by a rank computation modulo a word-size prime, and dependent
//! rows are handled by reducing the independent embedding `[K·B | I]`, whose
//! reduced form separates the integer relations among the rows from a basis of
//! the generated lattice.
//!
//! Reference: P. Q. Nguyen, D. Stehlé, *An LLL Algorithm with Quadratic
//! Complexity*, SIAM J. Comput. 39(3) (2009); the fplll library's `lll.cpp`;
//! for generating sets, M. Pohst, *A modification of the LLL reduction
//! algorithm*, J. Symbolic Comput. 4 (1987), and H. Cohen, *A Course in
//! Computational Algebraic Number Theory*, §2.6–2.7.

use alloc::vec;
use alloc::vec::Vec;

use crate::int::Int;
use crate::rational::Rational;

/// Default Lovász parameter of [`lll_reduce_fp`].
const FP_DEFAULT_DELTA: f64 = 0.99;
/// Default size-reduction parameter of [`lll_reduce_fp`].
const FP_DEFAULT_ETA: f64 = 0.51;

/// LLL-reduces `basis` with floating-point arithmetic (L²) using the fplll
/// defaults `δ = 0.99`, `η = 0.51`.
///
/// See [`lll_reduce_fp_with`] for the precise contract.
pub fn lll_reduce_fp(basis: &[Vec<Int>]) -> Vec<Vec<Int>> {
    lll_reduce_fp_with(basis, FP_DEFAULT_DELTA, FP_DEFAULT_ETA)
}

/// LLL-reduces `basis` (rows = basis vectors, all of equal dimension) with the
/// floating-point L² algorithm of Nguyen and Stehlé, returning a
/// **`(δ, η)`-LLL-reduced** basis of the same lattice.
///
/// The parameters must satisfy `1/4 < δ < 1` and `1/2 ≤ η < √δ` (the fplll
/// defaults, used by [`lll_reduce_fp`], are `δ = 0.99`, `η = 0.51`). The
/// returned basis `b₀, …, b_{n−1}` is **guaranteed** — it is certified by
/// rigorous interval arithmetic on its exact integer Gram matrix (or, if that
/// is inconclusive, by exact integer arithmetic) before being returned — to
/// satisfy, with `b*ᵢ` its
/// Gram–Schmidt vectors and `μ_{i,j} = ⟨bᵢ, b*ⱼ⟩/‖b*ⱼ‖²`:
///
/// - size reduction: `|μ_{i,j}| ≤ η` for all `j < i`;
/// - the Lovász condition: `δ·‖b*_{k−1}‖² ≤ ‖b*_k‖² + μ_{k,k−1}²·‖b*_{k−1}‖²`
///   for all `k ≥ 1`;
///
/// where `δ` and `η` are the exact binary values of the given `f64`s. The
/// output is obtained from the input by a unimodular integer transformation,
/// so it spans exactly the same lattice. Consequently `‖b₀‖ ≤
/// (δ − η²)^{−(n−1)/4}·det(L)^{1/n}` and `‖b₀‖ ≤ (δ − η²)^{−(n−1)/2}·λ₁(L)`.
///
/// With `η > 1/2` this is the usual floating-point regime; with `η = 1/2` the
/// floating-point phase still does the bulk of the work but its result
/// usually needs the exact finishing pass (see below), so expect it to be
/// slower.
///
/// # Linearly dependent input (MLLL)
///
/// The rows may be linearly dependent (or zero, or more numerous than the
/// dimension): they are then treated as a *generating set*, and the result is
/// a `(δ, η)`-reduced **basis of the lattice they generate**, with
/// `rank ≤ basis.len()` rows — zero vectors and dependencies are eliminated
/// (for an empty or all-zero input the result is empty). This differs from
/// [`lll_reduce_delta`](super::lll_reduce_delta), which returns dependent
/// input unchanged. Linearly independent input always yields exactly as many
/// rows as it has. See [`lll_reduce_fp_transform_with`] for the change of
/// basis, which also exposes the integer relations among the generators.
///
/// Unlike [`lll_reduce_delta`](super::lll_reduce_delta), the reduced basis is
/// not canonical: it is *a* reduced basis, which may differ from the exact
/// algorithm's (and between versions of this crate).
///
/// # Implementation
///
/// The decisions are made in floating point (hardware `f64` or an
/// exponent-extended double, then multiprecision `Float` with the `float`
/// feature), with the exact integer Gram matrix as the source of truth; if a
/// tier detects loss of precision, or its result fails the exact check, the
/// next tier continues from the partially reduced basis, ending, if need be,
/// with the exact integral LLL. See the module documentation.
///
/// # Panics
///
/// If the rows do not all share the same dimension, or if `δ`, `η` are outside
/// the range above.
pub fn lll_reduce_fp_with(basis: &[Vec<Int>], delta: f64, eta: f64) -> Vec<Vec<Int>> {
    reduce_traced(basis, delta, eta).0
}

/// [`lll_reduce_fp`] that also returns the change of basis, with the fplll
/// defaults `δ = 0.99`, `η = 0.51`.
///
/// See [`lll_reduce_fp_transform_with`] for the precise contract.
pub fn lll_reduce_fp_transform(basis: &[Vec<Int>]) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    lll_reduce_fp_transform_with(basis, FP_DEFAULT_DELTA, FP_DEFAULT_ETA)
}

/// [`lll_reduce_fp_with`] that also returns the unimodular transformation:
/// `(reduced, u)` where `reduced` is exactly what [`lll_reduce_fp_with`]
/// returns for the same arguments and `u` is an `m × m` integer matrix
/// (`m = basis.len()`) with `det u = ±1` such that
///
/// ```text
/// u · basis = [ 0 (m − r rows) ]
///             [ reduced (r rows) ]
/// ```
///
/// i.e. the last `r = reduced.len()` rows of `u` express the reduced vectors
/// in terms of the input rows, and the first `m − r` rows (present only for
/// linearly dependent input) form a basis of the integer relations
/// `{x ∈ ℤᵐ : x·basis = 0}` among the input rows. For linearly independent
/// input `r = m` and `reduced = u · basis`.
///
/// # Panics
///
/// As [`lll_reduce_fp_with`].
pub fn lll_reduce_fp_transform_with(
    basis: &[Vec<Int>],
    delta: f64,
    eta: f64,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    let r = reduce(basis, delta, eta, Tier::Double, true, false);
    (r.b, r.u.expect("transform tracked"))
}

/// Parallel [`lll_reduce_fp`] with the same certified result.
///
/// The ordered size reductions and insertion decisions stay on the caller.
/// Independent integer and certification work uses the [current thread
/// budget](crate::parallel::with_threads). Small inputs can run serially.
///
/// ```
/// use puremp::{Int, lattice::{lll_reduce_fp, lll_reduce_fp_parallel}};
/// let b = vec![vec![Int::ONE, Int::from(10)], vec![Int::ZERO, Int::ONE]];
/// assert_eq!(lll_reduce_fp_parallel(&b), lll_reduce_fp(&b));
/// ```
#[cfg(feature = "parallel")]
pub fn lll_reduce_fp_parallel(basis: &[Vec<Int>]) -> Vec<Vec<Int>> {
    lll_reduce_fp_with_parallel(basis, FP_DEFAULT_DELTA, FP_DEFAULT_ETA)
}

/// Parallel [`lll_reduce_fp_with`] with identical parameter checks,
/// reduction order and certificate requirements.
#[cfg(feature = "parallel")]
pub fn lll_reduce_fp_with_parallel(basis: &[Vec<Int>], delta: f64, eta: f64) -> Vec<Vec<Int>> {
    reduce(basis, delta, eta, Tier::Double, false, true).b
}

/// Parallel [`lll_reduce_fp_transform`] with the same reduced basis and
/// unimodular transformation, including relations among dependent rows.
#[cfg(feature = "parallel")]
pub fn lll_reduce_fp_transform_parallel(basis: &[Vec<Int>]) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    lll_reduce_fp_transform_with_parallel(basis, FP_DEFAULT_DELTA, FP_DEFAULT_ETA)
}

/// Parallel [`lll_reduce_fp_transform_with`]. The same parameter and
/// dimension restrictions apply. Changing thread counts preserves both
/// the reduced basis and its transformation.
#[cfg(feature = "parallel")]
pub fn lll_reduce_fp_transform_with_parallel(
    basis: &[Vec<Int>],
    delta: f64,
    eta: f64,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    let r = reduce(basis, delta, eta, Tier::Double, true, true);
    (r.b, r.u.expect("transform tracked"))
}

/// Which arithmetic produced the certified result (for tests and benchmarks).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tier {
    /// Trivial input (fewer than two rows, or no nonzero row).
    None,
    /// Hardware `f64` or [`Dpe`].
    Double,
    /// Multiprecision `Float`.
    #[cfg_attr(not(feature = "float"), allow(dead_code))]
    Multi,
    /// The exact integral LLL finished the job.
    Exact,
}

/// [`lll_reduce_fp_with`], also reporting which tier produced the result.
fn reduce_traced(basis: &[Vec<Int>], delta: f64, eta: f64) -> (Vec<Vec<Int>>, Tier) {
    reduce_from(basis, delta, eta, Tier::Double)
}

/// The tier ladder, starting at `start` (tests use later starts to exercise
/// the fallbacks).
fn reduce_from(basis: &[Vec<Int>], delta: f64, eta: f64, start: Tier) -> (Vec<Vec<Int>>, Tier) {
    let r = reduce(basis, delta, eta, start, false, false);
    (r.b, r.tier)
}

/// A reduced basis, its transformation (when tracked) and the tier that
/// produced it.
struct Reduced {
    b: Vec<Vec<Int>>,
    /// `u·input = [0; b]` (see [`lll_reduce_fp_transform_with`]).
    u: Option<Vec<Vec<Int>>>,
    tier: Tier,
}

/// The `n × n` identity matrix.
fn identity(n: usize) -> Vec<Vec<Int>> {
    (0..n)
        .map(|i| {
            let mut row = vec![Int::ZERO; n];
            row[i] = Int::ONE;
            row
        })
        .collect()
}

/// Validates the arguments and dispatches between the independent case (the
/// tier ladder) and the generating-set case ([`mlll`]).
fn reduce(
    basis: &[Vec<Int>],
    delta: f64,
    eta: f64,
    start: Tier,
    track: bool,
    parallel: bool,
) -> Reduced {
    assert!(
        delta > 0.25 && delta < 1.0,
        "lll_reduce_fp: delta must lie in (1/4, 1)"
    );
    assert!(
        eta >= 0.5 && eta * eta < delta,
        "lll_reduce_fp: eta must lie in [1/2, sqrt(delta))"
    );
    if let Some(first) = basis.first() {
        let dim = first.len();
        assert!(
            basis.iter().all(|v| v.len() == dim),
            "lll_reduce_fp: all basis vectors must share the same dimension"
        );
    }
    // A full rank modulo a prime proves independence over ℚ; otherwise (a
    // genuine dependency, or very rarely an unlucky prime) the generating-set
    // algorithm handles independent input correctly too.
    if rank_mod_p_impl(basis, parallel) == basis.len()
        && let Some(r) = reduce_independent(basis, delta, eta, start, track, parallel)
    {
        return r;
    }
    mlll(basis, delta, eta, start, track, parallel)
}

/// The tier ladder on linearly independent rows (validated by the caller).
/// Returns `None` if the rows turn out to be linearly dependent.
fn reduce_independent(
    basis: &[Vec<Int>],
    delta: f64,
    eta: f64,
    start: Tier,
    track: bool,
    parallel: bool,
) -> Option<Reduced> {
    let n = basis.len();
    if n <= 1 {
        if basis.iter().flatten().all(Int::is_zero) && n == 1 {
            return None;
        }
        return Some(Reduced {
            b: basis.to_vec(),
            u: track.then(|| identity(n)),
            tier: Tier::None,
        });
    }
    if basis.iter().any(|v| v.iter().all(Int::is_zero)) {
        return None; // a zero row: linearly dependent
    }

    // Internal parameters a little stricter than the requested ones, so that
    // the floating-point decisions leave room for their rounding errors and the
    // exact check usually passes on the first try.
    let delta_fp = delta + (1.0 - delta) / 16.0;
    let eta_fp = eta - (eta - 0.5) / 4.0;

    let mut st = State::new(basis, track, parallel);
    let done = |st: State, tier: Tier| {
        Some(Reduced {
            b: st.b,
            u: st.u,
            tier,
        })
    };

    // Tier 1: hardware doubles if the Gram matrix fits comfortably in the f64
    // exponent range, otherwise exponent-extended doubles.
    if start == Tier::Double {
        let first = if st.max_norm_bits <= F64_GRAM_BITS {
            l2::<f64>(&mut st, delta_fp, eta_fp, ())
        } else {
            l2::<Dpe>(&mut st, delta_fp, eta_fp, ())
        };
        match certify(&mut st, first, delta, eta) {
            Verdict::Reduced => return done(st, Tier::Double),
            Verdict::Dependent => return None,
            Verdict::Retry => {}
        }
    }

    // Tier 2: multiprecision floats (needs `float`). With η = 1/2 exactly no
    // floating-point tier can guarantee the size-reduction bound, so go
    // straight to the exact finish.
    #[cfg(feature = "float")]
    if eta > 0.5 && start != Tier::Exact {
        let p1 = (8 * n as u64) / 5 + 64;
        for prec in [p1, 2 * p1] {
            let out = l2::<MpFloat>(&mut st, delta_fp, eta_fp, prec);
            match certify(&mut st, out, delta, eta) {
                Verdict::Reduced => return done(st, Tier::Multi),
                Verdict::Dependent => return None,
                Verdict::Retry => {}
            }
        }
    }

    // Last resort: the exact integral LLL from the (same-lattice) partially
    // reduced basis. Its output has |μ| ≤ 1/2 ≤ η and satisfies Lovász with δ.
    if !super::lll_in_place(&mut st.b, st.u.as_deref_mut(), &f64_to_rational(delta)) {
        return None;
    }
    done(st, Tier::Exact)
}

/// Floating-point L² on the row sub-range `[start, end)` of `b`, whose exact
/// lower-triangular Gram matrix `g` (all `b.len()` rows known) is updated in
/// place and stays exact.
///
/// The rows `[0, start)` must already be `(δ, η)`-reduced; the rows
/// `[start, end)` are reduced in the geometry projected orthogonally to them
/// (see [`l2_range`]), and the rows `[end, n)` keep their value. Returns the
/// range `(lowest, highest)` of rows that changed — every row outside it is
/// untouched — or `None` if the basis was left alone entirely. Whatever the
/// arithmetic does, `b` still spans the input lattice.
///
/// It escalates through the same arithmetic tiers as [`lll_reduce_fp_with`]
/// (hardware `f64`, exponent-extended [`Dpe`], multiprecision `Float`), and
/// `goal` says what it must achieve before it stops — see [`RangeGoal`].
#[allow(clippy::too_many_arguments)]
pub(super) fn lll_range_fp_impl(
    b: &mut Vec<Vec<Int>>,
    g: &mut Vec<Vec<Int>>,
    start: usize,
    end: usize,
    delta: f64,
    eta: f64,
    goal: RangeGoal,
    parallel: bool,
) -> Option<(usize, usize)> {
    let n = b.len();
    debug_assert!(start <= end && end <= n && g.len() == n);
    if start == end || end < 2 {
        return None;
    }
    // The size-reduction parameter is tightened as in `reduce_independent`, so
    // that the floating-point rounding leaves the result inside the requested
    // `η`. The Lovász parameter is tightened only when the result has to be
    // certified: a caller that finishes exactly reduces with the exact `δ`
    // afterwards, and deciding here with a *stricter* `δ` would make the two
    // passes undo each other's swaps on every call — the exact pass leaves the
    // basis `δ`-reduced, a stricter test finds that wanting, and each swap it
    // makes costs a re-derivation of the exact data.
    let eta_fp = eta - (eta - 0.5) / 4.0;
    let slack = (1.0 - delta) / 16.0;
    let delta_fp = match goal {
        RangeGoal::Certified => delta + slack,
        RangeGoal::BestEffort => delta - slack,
    };
    let max_norm_bits = (0..end)
        .map(|i| u64::from(g[i][i].bit_len()))
        .max()
        .unwrap_or(0);
    let mut st = State {
        b: core::mem::take(b),
        g: core::mem::take(g),
        known: n,
        parallel,
        max_norm_bits,
        u: None,
        lowest: usize::MAX,
        highest: 0,
    };
    let huge = max_norm_bits > F64_GRAM_BITS;
    let out = if huge {
        l2_range::<Dpe>(&mut st, delta_fp, eta_fp, (), start, end)
    } else {
        l2_range::<f64>(&mut st, delta_fp, eta_fp, (), start, end)
    };
    let mut ok = done_range(&st, out, end, delta, eta, goal);
    if !ok && !huge {
        // Hardware doubles ran out of range or precision: extended exponent.
        let out = l2_range::<Dpe>(&mut st, delta_fp, eta_fp, (), start, end);
        ok = done_range(&st, out, end, delta, eta, goal);
    }
    #[cfg(feature = "float")]
    if !ok && eta > 0.5 {
        let p1 = (8 * end as u64) / 5 + 64;
        for prec in [p1, 2 * p1] {
            let out = l2_range::<MpFloat>(&mut st, delta_fp, eta_fp, prec, start, end);
            ok = done_range(&st, out, end, delta, eta, goal);
            if ok {
                break;
            }
        }
    }
    let _ = ok; // no tier left: the caller's exact pass takes it from here
    *b = core::mem::take(&mut st.b);
    *g = core::mem::take(&mut st.g);
    (st.lowest != usize::MAX).then_some((st.lowest, st.highest))
}

/// Lower triangle of the exact Gram matrix of `b`.
pub(super) fn gram_lower_impl(b: &[Vec<Int>], parallel: bool) -> Vec<Vec<Int>> {
    let mut g = vec![Vec::new(); b.len()];
    gram_refresh_impl(&mut g, b, 0, b.len(), parallel);
    g
}

/// Recompute entries touching `[lo, hi)`. Later rows need only the
/// changed columns. Each worker writes disjoint rows of the lower triangle.
pub(super) fn gram_refresh_impl(
    g: &mut [Vec<Int>],
    b: &[Vec<Int>],
    lo: usize,
    hi: usize,
    parallel: bool,
) {
    if lo == hi {
        return;
    }
    let update = |start: usize, rows: &mut [Vec<Int>]| {
        for (i, row) in (start..).zip(rows) {
            if i < hi {
                row.clear();
                row.extend(b[..=i].iter().map(|v| dot(&b[i], v)));
            } else {
                for (entry, v) in row[lo..hi].iter_mut().zip(&b[lo..hi]) {
                    *entry = dot(&b[i], v);
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    if parallel {
        let grain: usize = if crate::parallel::pooled() {
            8192
        } else {
            65_536
        };
        let work = (hi - lo).saturating_mul(b[0].len()).max(1);
        let n = b.len() - lo;
        let count = crate::parallel::workers(n, grain.div_ceil(work));
        if count > 1 {
            let chunk = n.div_ceil(count);
            crate::parallel::for_each_chunk_mut(&mut g[lo..], chunk, |i, part| {
                update(lo + i * chunk, part)
            });
            return;
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    update(lo, &mut g[lo..]);
}

#[cfg(test)]
pub(super) fn gram_lower(b: &[Vec<Int>]) -> Vec<Vec<Int>> {
    gram_lower_impl(b, false)
}

#[cfg(test)]
pub(super) fn gram_refresh(g: &mut [Vec<Int>], b: &[Vec<Int>], lo: usize, hi: usize) {
    gram_refresh_impl(g, b, lo, hi, false);
}

/// What [`lll_range_fp_impl`] has to achieve before it stops escalating.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RangeGoal {
    /// Keep escalating until the rows `[0, end)` are *proved* `(δ, η)`-reduced
    /// by the rigorous interval certificate of [`interval_check`] (the
    /// guarantee [`lll_reduce_fp_with`] gives), or no tier is left.
    #[cfg_attr(not(test), allow(dead_code))]
    Certified,
    /// Stop as soon as a tier completes without detecting a precision problem.
    ///
    /// This is for a caller that finishes the reduction exactly afterwards,
    /// and whose exact pass therefore *verifies* every condition anyway — a
    /// stronger guarantee than the certificate, which the certificate cannot
    /// improve on. It also cannot replace it: at the ranks BKZ runs at, the
    /// interval enclosures of a Cholesky factorization are regularly too wide
    /// to decide, and escalating to the multiprecision tiers on that account
    /// costs far more than the whole exact pass.
    BestEffort,
}

/// Whether a [`lll_range_fp_impl`] tier has met `goal`.
fn done_range(st: &State, out: Outcome, end: usize, delta: f64, eta: f64, goal: RangeGoal) -> bool {
    out == Outcome::Done
        && (goal == RangeGoal::BestEffort
            || st.lowest == usize::MAX
            || matches!(
                interval_check(&st.g[..end], delta, eta, st.parallel),
                Some(Check::Reduced)
            ))
}

/// The Mersenne prime `2^61 − 1` used by [`rank_mod_p_impl`].
const RANK_PRIME: u64 = (1 << 61) - 1;

/// `a·b mod 2^61 − 1` for `a, b < 2^61 − 1`.
#[inline]
fn mul_mod_rank_prime(a: u64, b: u64) -> u64 {
    let x = u128::from(a) * u128::from(b);
    let s = (x as u64 & RANK_PRIME) + (x >> 61) as u64;
    if s >= RANK_PRIME { s - RANK_PRIME } else { s }
}

/// Reduce a signed coefficient without allocating a quotient or remainder.
/// Since 2^64 ≡ 8 (mod p), one limb adds three bits of rotation.
fn rank_residue(x: &Int) -> u64 {
    let mut r = 0;
    for &word in x.limbs().iter().rev() {
        // 8r and word each fold into a low part and at most three high
        // bits. The sum is at most 2p + 14, so one more fold suffices.
        let high = r << 3;
        let sum = (high & RANK_PRIME) + (high >> 61) + (word & RANK_PRIME) + (word >> 61);
        r = (sum & RANK_PRIME) + (sum >> 61);
        if r >= RANK_PRIME {
            r -= RANK_PRIME;
        }
    }
    if x.is_negative() && r != 0 {
        RANK_PRIME - r
    } else {
        r
    }
}

#[inline]
fn eliminate_rank_pivot(row: &mut [u64], pivot: &[u64], col: usize) {
    let f = row[col];
    if f != 0 {
        for (x, &y) in row[col..].iter_mut().zip(&pivot[col..]) {
            let t = mul_mod_rank_prime(f, y);
            *x = if *x >= t { *x - t } else { *x + RANK_PRIME - t };
        }
    }
}

/// Rank modulo `2^61 − 1` for bases with at most as many rows as
/// columns. Full row rank proves independence over ℚ. Return zero for
/// taller inputs where dependence is already certain.
pub(super) fn rank_mod_p_impl(rows: &[Vec<Int>], parallel: bool) -> usize {
    let n = rows.len();
    let Some(first) = rows.first() else {
        return 0;
    };
    let dim = first.len();
    if n > dim {
        return 0;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    let convert = |r: &Vec<Int>| r.iter().map(rank_residue).collect::<Vec<_>>();
    let serial = || rows.iter().map(convert).collect::<Vec<_>>();
    #[cfg(feature = "parallel")]
    let mut a = if parallel && n > 1 && n.saturating_mul(dim) >= 8192 {
        let grain = if crate::parallel::pooled() {
            4096usize
        } else {
            16384
        };
        crate::parallel::map_indices(n, grain.div_ceil(dim), |i| convert(&rows[i]))
    } else {
        serial()
    };
    #[cfg(not(feature = "parallel"))]
    let mut a = serial();
    // Factor a small panel before updating the trailing rows. If the
    // panel lacks a pivot, flush the previous ones and search all rows
    // again. Thus the next search always sees a fully reduced column.
    let (mut rank, mut col) = (0, 0);
    while rank < n && col < dim {
        let Some(first_pivot) = (rank..n).find(|&i| a[i][col] != 0) else {
            col += 1;
            continue;
        };
        a.swap(rank, first_pivot);
        let start = rank;
        let end = (start + 16).min(n);
        while rank < end && col < dim {
            let Some(pivot) = (rank..end).find(|&i| a[i][col] != 0) else {
                break;
            };
            a.swap(rank, pivot);
            let (top, rest) = a[..end].split_at_mut(rank + 1);
            let prow = &mut top[rank];
            if prow[col] != 1 {
                // Invert by Fermat's little theorem.
                let (mut inv, mut base, mut e) = (1u64, prow[col], RANK_PRIME - 2);
                while e > 0 {
                    if e & 1 == 1 {
                        inv = mul_mod_rank_prime(inv, base);
                    }
                    base = mul_mod_rank_prime(base, base);
                    e >>= 1;
                }
                for x in &mut prow[col..] {
                    *x = mul_mod_rank_prime(*x, inv);
                }
            }
            for row in rest {
                eliminate_rank_pivot(row, prow, col);
            }
            col += 1;
            rank += 1;
        }
        let (panel, rest) = a.split_at_mut(end);
        let first = col - (rank - start);
        let eliminate = |block: &mut [Vec<u64>]| {
            for row in block {
                for (j, prow) in (first..col).zip(&panel[start..rank]) {
                    eliminate_rank_pivot(row, prow, j);
                }
            }
        };
        #[cfg(feature = "parallel")]
        if parallel && rest.len() >= 2 {
            let grain = if crate::parallel::pooled() {
                65_536usize
            } else {
                524_288
            };
            let work = (dim - first).saturating_mul(rank - start);
            let workers = crate::parallel::workers(rest.len(), grain.div_ceil(work));
            if workers > 1 {
                crate::parallel::for_each_chunk_mut(
                    rest,
                    rest.len().div_ceil(workers),
                    |_, block| eliminate(block),
                );
                continue;
            }
        }
        eliminate(rest);
    }
    rank
}

/// LLL on a **generating set** (MLLL): returns a reduced basis of the lattice
/// generated by the rows, which may be linearly dependent.
///
/// Rather than run LLL through the degenerate (zero-length) Gram–Schmidt
/// vectors of a dependent set, this reduces the *independent* rows
/// `[K·bᵢ | eᵢ]` (the embedding used for integer-kernel computations, cf.
/// Cohen §2.7 and Pohst's MLLL): the unimodular transformations of this
/// lattice are exactly those of the generators, the tail records them, and for
/// `K` large the short vectors — those that LLL moves to the front — are the
/// integer relations `(0, x)`, `x·B = 0`. Whatever `K` is, the head parts of
/// the reduced rows generate the input lattice, so as soon as the nonzero ones
/// are linearly independent they form a basis; until then `K` is squared and
/// the reduction resumed. A final certified reduction of that basis gives the
/// `(δ, η)` guarantee in the original geometry.
fn mlll(
    basis: &[Vec<Int>],
    delta: f64,
    eta: f64,
    start: Tier,
    track: bool,
    parallel: bool,
) -> Reduced {
    let m = basis.len();
    let Some(first) = basis.first() else {
        return Reduced {
            b: Vec::new(),
            u: track.then(Vec::new),
            tier: Tier::None,
        };
    };
    let dim = first.len();
    let max_bits = basis.iter().flatten().map(Int::bit_len).max().unwrap_or(0);
    // A first guess generous for typical (small) relations; squared on demand.
    let mut kbits = u64::from(max_bits) + m as u64 / 2 + 16;
    let mut rows: Vec<Vec<Int>> = basis
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let mut row: Vec<Int> = v.iter().map(|x| x.mul_2k(kbits)).collect();
            row.extend((0..m).map(|j| if i == j { Int::ONE } else { Int::ZERO }));
            row
        })
        .collect();
    loop {
        // The identity tail keeps the rows independent.
        rows = reduce_independent(&rows, delta, eta, start, false, parallel)
            .expect("augmented rows are independent")
            .b;
        let (kernel, image): (Vec<&Vec<Int>>, Vec<&Vec<Int>>) =
            rows.iter().partition(|r| r[..dim].iter().all(Int::is_zero));
        let parts: Vec<Vec<Int>> = image
            .iter()
            .map(|r| r[..dim].iter().map(|x| x.div_2k_floor(kbits)).collect())
            .collect();
        let independent = parts.len() <= dim
            && (rank_mod_p_impl(&parts, parallel) == parts.len()
                || super::integral_gram_schmidt(&parts).is_some());
        if independent {
            let tail = |r: &Vec<Int>| r[dim..].to_vec();
            let fin = if parts.is_empty() {
                Reduced {
                    b: Vec::new(),
                    u: track.then(Vec::new),
                    tier: Tier::None,
                }
            } else {
                reduce_independent(&parts, delta, eta, start, track, parallel)
                    .expect("independent by the check above")
            };
            let u = fin.u.map(|u2| {
                let t_image: Vec<Vec<Int>> = image.iter().map(|r| tail(r)).collect();
                let mut u: Vec<Vec<Int>> = kernel.iter().map(|r| tail(r)).collect();
                u.extend(u2.iter().map(|c| {
                    let mut row = vec![Int::ZERO; m];
                    for (x, t) in c.iter().zip(&t_image) {
                        if x.is_zero() {
                            continue;
                        }
                        for (e, y) in row.iter_mut().zip(t) {
                            e.addmul(x, y);
                        }
                    }
                    row
                }));
                u
            });
            return Reduced {
                b: fin.b,
                u,
                tier: fin.tier,
            };
        }
        // K too small for the relations: square it and resume.
        for row in rows.iter_mut() {
            for x in row[..dim].iter_mut() {
                *x = x.mul_2k(kbits);
            }
        }
        kbits *= 2;
    }
}

/// Largest Gram-entry bit length for which the hardware-`f64` tier is used.
/// Leaves ample headroom below `2^1024` for intermediate values and keeps the
/// Gram–Schmidt norms (which can be as small as `1/d_{i}`) away from underflow
/// in practice; any overflow/underflow that does happen is detected and
/// escalated.
const F64_GRAM_BITS: u64 = 600;

/// Outcome of one floating-point L² run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
    /// The run completed: the basis is reduced as far as its arithmetic can tell.
    Done,
    /// An exact zero vector appeared: the input is linearly dependent.
    Dependent,
    /// Precision trouble was detected; the basis is valid but not reduced.
    Failed,
}

/// What to do after a tier.
enum Verdict {
    Reduced,
    Dependent,
    Retry,
}

/// Exact certification of a completed tier.
fn certify(st: &mut State, out: Outcome, delta: f64, eta: f64) -> Verdict {
    match out {
        Outcome::Dependent => Verdict::Dependent,
        Outcome::Failed => Verdict::Retry,
        Outcome::Done => {
            // Cheap rigorous certificate first; the exact integral check (whose
            // cost grows with the size of the lattice determinant) only when
            // the interval enclosures are too wide to decide.
            st.discover(st.b.len() - 1);
            let check = match interval_check(&st.g, delta, eta, st.parallel) {
                Some(c) => c,
                None => {
                    // Every exact dot product has already been maintained.
                    let gs = super::bkz::gram_schmidt_columns(&st.g, st.parallel);
                    check_integral(gs, delta, eta)
                }
            };
            match check {
                Check::Reduced => Verdict::Reduced,
                Check::Dependent => Verdict::Dependent,
                Check::NotReduced => Verdict::Retry,
            }
        }
    }
}

/// Rigorous `(δ, η)`-reducedness test by **interval arithmetic** on the exact
/// Gram matrix (lower triangle `g`): the Cholesky recurrence of [`l2`] is
/// evaluated on intervals whose endpoints are rounded outward, so each
/// computed interval provably contains the exact Gram–Schmidt quantity.
/// Hardware doubles are tried first when the Gram entries are far from the
/// `f64` range limits, exponent-extended doubles otherwise; with the `float`
/// feature, a multiprecision pass follows when the double-precision
/// enclosures are too wide (interval widths grow with the dimension).
/// Returns `Some(Reduced)` / `Some(NotReduced)` when the enclosures decide
/// every condition, and `None` when they cannot (then the exact check must
/// decide).
fn interval_check(g: &[Vec<Int>], delta: f64, eta: f64, parallel: bool) -> Option<Check> {
    let max_bits = (0..g.len()).map(|i| g[i][i].bit_len()).max().unwrap_or(0);
    let first = if u64::from(max_bits) <= F64_GRAM_BITS {
        interval_check_in::<f64>(g, delta, eta, (), parallel)
    } else {
        interval_check_in::<Dpe>(g, delta, eta, (), parallel)
    };
    #[cfg(feature = "float")]
    if first.is_none() {
        // The exact check works with integers of up to log₂ det(G) bits
        // (bounded by Hadamard: Σ log₂ G_ii); intervals at `prec` bits are
        // only worth it when that is much larger (e.g. random bases with
        // huge entries, but not knapsack-like lattices of small volume).
        let prec = 4 * g.len() as u64 + 64;
        let hadamard: u64 = (0..g.len()).map(|i| u64::from(g[i][i].bit_len())).sum();
        if hadamard > 8 * prec {
            return interval_check_in::<MpFloat>(g, delta, eta, prec, parallel);
        }
    }
    first
}

// After completing a panel of pivots, the corresponding prefixes of
// all remaining rows of r are independent. Each worker extends its row
// in the same column order as the serial recurrence. Divisions, checks
// and early exits remain in row order, including inconclusive results.
fn interval_check_in<B: Bound>(
    g: &[Vec<Int>],
    delta: f64,
    eta: f64,
    c: B::Ctx,
    parallel: bool,
) -> Option<Check> {
    let n = g.len();
    let eta_hi = B::exact(eta, c);
    let eta_lo = eta_hi.neg();
    let delta_iv = Iv::point(B::exact(delta, c));
    let zero = B::exact(0.0, c);
    // Row j stores μ_{j,0..j} followed by r_{j,j}. Earlier rows of r
    // themselves are no longer needed once their pivots are complete.
    let mut pivots: Vec<Vec<Iv<B>>> = Vec::with_capacity(n);
    let mut decided = true;
    let mut rows: Vec<Vec<Iv<B>>> = Vec::new();
    #[cfg(feature = "parallel")]
    let (panel, workers) = {
        let pooled = parallel && crate::parallel::pooled();
        let (min, panel) = if pooled {
            (B::PANEL_MIN.0, B::BLOCK)
        } else {
            (B::PANEL_MIN.1, B::BLOCK * 2)
        };
        let mut workers = 1;
        // Total work is cubic, while each barrier and thread
        // launch has a fixed cost. Bound concurrency for modest ranks.
        if parallel && n >= min {
            workers = crate::parallel::threads().min(n / (min / 4));
            if workers > 1 {
                rows.extend((0..n).map(Vec::with_capacity));
            }
        }
        (panel, workers)
    };
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;
    let mut r = Vec::with_capacity(n);
    for (i, gram) in g.iter().enumerate() {
        if !rows.is_empty() {
            r = core::mem::take(&mut rows[i]);
        }
        extend_row(&mut r, gram, &pivots, c);
        let mut mu = Vec::with_capacity(i + 1);
        for (j, column) in r.iter().enumerate() {
            let m = column.div_pos(&pivots[j][j], c);
            // |μ_{i,j}| ≤ η ? (conditions phrased so that NaN never certifies)
            if !(m.hi.le(&eta_hi) && eta_lo.le(&m.lo)) {
                if eta_hi.lt(&m.lo) || m.hi.lt(&eta_lo) {
                    return Some(Check::NotReduced);
                }
                decided = false;
            }
            mu.push(m);
        }
        let acc = B::sub_dot(Iv::from_int(&gram[i], c), &mu, &r, c);
        r.clear();
        if !zero.lt(&acc.lo) {
            return None; // cannot certify a positive ‖b*_i‖²
        }
        if i > 0 {
            // Lovász: r_ii + μ²·r_{i-1,i-1} − δ·r_{i-1,i-1} ≥ 0 ?
            let p = &pivots[i - 1][i - 1];
            let lov = acc
                .add(&mu[i - 1].sqr(c).mul(p, c), c)
                .sub(&delta_iv.mul(p, c), c);
            if !zero.le(&lov.lo) {
                if lov.hi.lt(&zero) {
                    return Some(Check::NotReduced);
                }
                decided = false;
            }
        }
        mu.push(acc);
        pivots.push(mu);

        #[cfg(feature = "parallel")]
        if workers > 1 && (i + 1).is_multiple_of(panel) && n - i > panel {
            let start = i + 1;
            let chunk = (n - start).div_ceil(workers);
            crate::parallel::for_each_chunk_mut(&mut rows[start..], chunk, |block, band| {
                for (r, gram) in band.iter_mut().zip(&g[start + block * chunk..]) {
                    extend_row(r, gram, &pivots, c);
                }
            });
        }
    }
    decided.then_some(Check::Reduced)
}

fn extend_row<B: Bound>(r: &mut Vec<Iv<B>>, gram: &[Int], pivots: &[Vec<Iv<B>>], c: B::Ctx) {
    for j in r.len()..pivots.len() {
        let acc = B::sub_dot(Iv::from_int(&gram[j], c), &pivots[j][..j], r, c);
        r.push(acc);
    }
}

#[cfg(all(test, feature = "parallel", feature = "float"))]
#[test]
fn certificate_checks_follow_row_order() {
    // A nonpositive pivot before a size violation must return inconclusive
    // even if a worker has already computed the violating coefficient.
    let n = 76;
    let mut g: Vec<Vec<Int>> = (0..n)
        .map(|i| {
            let mut row = vec![Int::ONE; i + 1];
            row[i] = Int::from_u64(1024);
            row
        })
        .collect();
    let check = |g: &[Vec<Int>], want| {
        let run = |par| interval_check_in::<MpFloat>(g, 0.99, 0.51, 128, par);
        assert_eq!(run(false), want);
        crate::parallel::with_threads(4, || assert_eq!(run(true), want));
        #[cfg(feature = "parallel-pool")]
        crate::parallel::ThreadPool::new(4)
            .unwrap()
            .install(|| assert_eq!(run(true), want));
    };
    check(&g, Some(Check::Reduced));
    g[n - 1][0] = Int::from_u64(600);
    check(&g, Some(Check::NotReduced));
    g[n - 2][n - 2] = Int::ZERO;
    check(&g, None);
}

/// Endpoint arithmetic for [`Iv`] with directed rounding: every `*_dn`
/// result is `≤` the exact value and every `*_up` result `≥` it.
trait Bound: Clone + Send + Sync {
    type Ctx: Copy + Sync;
    /// Minimum ranks for pooled and scoped execution, respectively.
    #[cfg(feature = "parallel")]
    const PANEL_MIN: (usize, usize);
    #[cfg(feature = "parallel")]
    const BLOCK: usize;
    /// Sign bit of a finite, nonzero endpoint.
    fn nonzero_sign(&self) -> Option<bool>;
    fn sub_dot(mut acc: Iv<Self>, x: &[Iv<Self>], y: &[Iv<Self>], c: Self::Ctx) -> Iv<Self> {
        for (a, b) in x.iter().zip(y) {
            acc = acc.sub(&a.mul(b, c), c);
        }
        acc
    }

    /// Exact conversion of an `f64` (only used for 0, δ and η).
    fn exact(x: f64, c: Self::Ctx) -> Self;
    /// An enclosure `[lo, hi]` of an integer.
    fn enclose_int(x: &Int, c: Self::Ctx) -> (Self, Self);
    fn add_dn(&self, o: &Self, c: Self::Ctx) -> Self;
    fn add_up(&self, o: &Self, c: Self::Ctx) -> Self;
    fn mul_dn(&self, o: &Self, c: Self::Ctx) -> Self;
    fn mul_up(&self, o: &Self, c: Self::Ctx) -> Self;
    fn div_dn(&self, o: &Self, c: Self::Ctx) -> Self;
    fn div_up(&self, o: &Self, c: Self::Ctx) -> Self;
    fn neg(&self) -> Self;
    fn is_nan(&self) -> bool;
    /// `self < o` (`false` with NaN).
    fn lt(&self, o: &Self) -> bool;
    /// `self ≤ o` (`false` with NaN).
    fn le(&self, o: &Self) -> bool;
}

/// One-ulp step below a round-to-nearest `f64` result: a lower bound for
/// every real that rounds to `x`.
#[inline]
fn f64_down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        x
    } else if x == 0.0 {
        -f64::from_bits(1) // round-to-nearest may have flushed a tiny value
    } else if x > 0.0 {
        f64::from_bits(x.to_bits() - 1) // +∞ ↦ f64::MAX, still a lower bound
    } else {
        f64::from_bits(x.to_bits() + 1)
    }
}

#[inline]
fn f64_up(x: f64) -> f64 {
    -f64_down(-x)
}

impl Bound for f64 {
    fn sub_dot(mut acc: Iv<Self>, x: &[Iv<Self>], y: &[Iv<Self>], _c: Self::Ctx) -> Iv<Self> {
        // The outward steps are monotone. Take extrema of the four
        // nearest products, then step out once per endpoint.
        for (a, b) in x.iter().zip(y) {
            let p = a.lo * b.lo;
            let q = a.lo * b.hi;
            let r = a.hi * b.lo;
            let s = a.hi * b.hi;
            if p.is_nan() || q.is_nan() || r.is_nan() || s.is_nan() {
                return Iv::point(f64::NAN);
            }
            let min = |x: f64, y: f64| if x < y { x } else { y };
            let max = |x: f64, y: f64| if x > y { x } else { y };
            let lo = min(min(p, q), min(r, s)).next_down();
            let hi = max(max(p, q), max(r, s)).next_up();
            acc.lo = (acc.lo - hi).next_down();
            acc.hi = (acc.hi - lo).next_up();
        }
        acc
    }

    #[cfg(feature = "parallel")]
    const PANEL_MIN: (usize, usize) = (96, 192);
    #[cfg(feature = "parallel")]
    const BLOCK: usize = 12;
    #[inline]
    fn nonzero_sign(&self) -> Option<bool> {
        (self.is_finite() && *self != 0.0).then_some(*self < 0.0)
    }

    type Ctx = ();
    fn exact(x: f64, _: ()) -> f64 {
        x
    }
    fn enclose_int(x: &Int, _: ()) -> (f64, f64) {
        let v = x.to_f64(); // round to nearest
        if x.bit_len() <= 53 {
            (v, v)
        } else {
            (f64_down(v), f64_up(v))
        }
    }
    #[inline]
    fn add_dn(&self, o: &f64, _: ()) -> f64 {
        f64_down(self + o)
    }
    #[inline]
    fn add_up(&self, o: &f64, _: ()) -> f64 {
        f64_up(self + o)
    }
    #[inline]
    fn mul_dn(&self, o: &f64, _: ()) -> f64 {
        f64_down(self * o)
    }
    #[inline]
    fn mul_up(&self, o: &f64, _: ()) -> f64 {
        f64_up(self * o)
    }
    #[inline]
    fn div_dn(&self, o: &f64, _: ()) -> f64 {
        f64_down(self / o)
    }
    #[inline]
    fn div_up(&self, o: &f64, _: ()) -> f64 {
        f64_up(self / o)
    }
    #[inline]
    fn neg(&self) -> f64 {
        -self
    }
    #[inline]
    fn is_nan(&self) -> bool {
        f64::is_nan(*self)
    }
    #[inline]
    fn lt(&self, o: &f64) -> bool {
        *self < *o
    }
    #[inline]
    fn le(&self, o: &f64) -> bool {
        *self <= *o
    }
}

impl Bound for Dpe {
    #[cfg(feature = "parallel")]
    const PANEL_MIN: (usize, usize) = (64, 128);
    #[cfg(feature = "parallel")]
    const BLOCK: usize = 10;
    #[inline]
    fn nonzero_sign(&self) -> Option<bool> {
        (self.m.is_finite() && self.m != 0.0).then_some(self.m < 0.0)
    }

    type Ctx = ();
    fn exact(x: f64, _: ()) -> Dpe {
        Dpe::from_f64(x, ())
    }
    fn enclose_int(x: &Int, _: ()) -> (Dpe, Dpe) {
        let v = Dpe::from_int(x, ());
        if x.bit_len() <= 53 {
            (v, v)
        } else {
            (v.next_down(), v.next_up())
        }
    }
    #[inline]
    fn add_dn(&self, o: &Dpe, _: ()) -> Dpe {
        Dpe::add_impl(self, o).next_down()
    }
    #[inline]
    fn add_up(&self, o: &Dpe, _: ()) -> Dpe {
        Dpe::add_impl(self, o).next_up()
    }
    #[inline]
    fn mul_dn(&self, o: &Dpe, _: ()) -> Dpe {
        Fp::mul(self, o, ()).next_down()
    }
    #[inline]
    fn mul_up(&self, o: &Dpe, _: ()) -> Dpe {
        Fp::mul(self, o, ()).next_up()
    }
    #[inline]
    fn div_dn(&self, o: &Dpe, _: ()) -> Dpe {
        Fp::div(self, o, ()).next_down()
    }
    #[inline]
    fn div_up(&self, o: &Dpe, _: ()) -> Dpe {
        Fp::div(self, o, ()).next_up()
    }
    #[inline]
    fn neg(&self) -> Dpe {
        Dpe::neg(self)
    }
    #[inline]
    fn is_nan(&self) -> bool {
        self.m.is_nan()
    }
    #[inline]
    fn lt(&self, o: &Dpe) -> bool {
        Fp::lt(self, o)
    }
    #[inline]
    fn le(&self, o: &Dpe) -> bool {
        !self.m.is_nan() && !o.m.is_nan() && !Fp::lt(o, self)
    }
}

#[cfg(feature = "float")]
impl Bound for MpFloat {
    fn sub_dot(mut acc: Iv<Self>, x: &[Iv<Self>], y: &[Iv<Self>], p: Self::Ctx) -> Iv<Self> {
        // Reuse product and difference buffers, keeping the two directed
        // roundings of the ordinary interval recurrence.
        let mut scratch = crate::float::FloatScratch::new();
        let mut prod = crate::float::Float::zero(p);
        let mut tmp = crate::float::Float::zero(p);
        for (a, b) in x.iter().zip(y) {
            if let Some([l, u, h, v]) = a.corners(b) {
                scratch
                    .mul_into(&mut prod, &h.0, &v.0, CEIL)
                    .expect("finite product");
                scratch
                    .sub_into(&mut tmp, &acc.lo.0, &prod, FLOOR)
                    .expect("finite difference");
                core::mem::swap(&mut acc.lo.0, &mut tmp);
                scratch
                    .mul_into(&mut prod, &l.0, &u.0, FLOOR)
                    .expect("finite product");
                scratch
                    .sub_into(&mut tmp, &acc.hi.0, &prod, CEIL)
                    .expect("finite difference");
                core::mem::swap(&mut acc.hi.0, &mut tmp);
            } else {
                acc = acc.sub(&a.mul(b, p), p);
            }
        }
        acc
    }

    #[cfg(feature = "parallel")]
    const PANEL_MIN: (usize, usize) = (40, 64);
    #[cfg(feature = "parallel")]
    const BLOCK: usize = 5;
    #[inline]
    fn nonzero_sign(&self) -> Option<bool> {
        (self.0.is_finite() && !self.0.is_zero()).then_some(self.0.is_sign_negative())
    }

    type Ctx = u64;
    fn exact(x: f64, p: u64) -> MpFloat {
        MpFloat(crate::float::Float::from_f64(x, p.max(64), NEAREST))
    }
    fn enclose_int(x: &Int, p: u64) -> (MpFloat, MpFloat) {
        use crate::float::Float;
        (
            MpFloat(Float::from_int(x, p, FLOOR)),
            MpFloat(Float::from_int(x, p, CEIL)),
        )
    }
    fn add_dn(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.add(&o.0, p, FLOOR))
    }
    fn add_up(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.add(&o.0, p, CEIL))
    }
    fn mul_dn(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.mul(&o.0, p, FLOOR))
    }
    fn mul_up(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.mul(&o.0, p, CEIL))
    }
    fn div_dn(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.div(&o.0, p, FLOOR))
    }
    fn div_up(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.div(&o.0, p, CEIL))
    }
    fn neg(&self) -> MpFloat {
        MpFloat(self.0.neg())
    }
    fn is_nan(&self) -> bool {
        self.0.is_nan()
    }
    fn lt(&self, o: &MpFloat) -> bool {
        self.0 < o.0
    }
    fn le(&self, o: &MpFloat) -> bool {
        self.0 <= o.0
    }
}

/// A closed interval `[lo, hi]` with outward rounding (NaN endpoints poison
/// every later test, so they never certify anything).
#[derive(Clone, Debug)]
struct Iv<B> {
    lo: B,
    hi: B,
}

impl<B: Bound> Iv<B> {
    fn point(x: B) -> Iv<B> {
        Iv {
            lo: x.clone(),
            hi: x,
        }
    }

    fn from_int(x: &Int, c: B::Ctx) -> Iv<B> {
        let (lo, hi) = B::enclose_int(x, c);
        Iv { lo, hi }
    }

    #[inline]
    fn add(&self, o: &Iv<B>, c: B::Ctx) -> Iv<B> {
        Iv {
            lo: self.lo.add_dn(&o.lo, c),
            hi: self.hi.add_up(&o.hi, c),
        }
    }

    #[inline]
    fn sub(&self, o: &Iv<B>, c: B::Ctx) -> Iv<B> {
        Iv {
            lo: self.lo.add_dn(&o.hi.neg(), c),
            hi: self.hi.add_up(&o.lo.neg(), c),
        }
    }

    /// Hull of four lower and four upper bounds; NaN anywhere poisons it.
    #[inline]
    fn hull(lo: [B; 4], hi: [B; 4]) -> Iv<B> {
        if let Some(nan) = lo.iter().chain(&hi).find(|x| x.is_nan()) {
            return Iv::point(nan.clone());
        }
        let [a, b, c, d] = lo;
        let min = |x: B, y: B| if y.lt(&x) { y } else { x };
        let [e, f, g, h] = hi;
        let max = |x: B, y: B| if x.lt(&y) { y } else { x };
        Iv {
            lo: min(min(a, b), min(c, d)),
            hi: max(max(e, f), max(g, h)),
        }
    }

    // When each interval has a strict sign, the product is monotone
    // in each argument. A zero, infinity or NaN keeps the full hull,
    // including its propagation of any indeterminate product.
    #[inline]
    fn corners<'a>(&'a self, o: &'a Iv<B>) -> Option<[&'a B; 4]> {
        let (a, b) = (&self.lo, &self.hi);
        let (x, y) = (&o.lo, &o.hi);
        let neg = a.nonzero_sign()?;
        let other = x.nonzero_sign()?;
        if b.nonzero_sign()? != neg || y.nonzero_sign()? != other {
            return None;
        }
        let (l, h) = if other { (b, a) } else { (a, b) };
        let (u, v) = if neg { (y, x) } else { (x, y) };
        Some([l, u, h, v])
    }

    #[inline]
    fn mul(&self, o: &Iv<B>, c: B::Ctx) -> Iv<B> {
        if let Some([l, u, h, v]) = self.corners(o) {
            return Iv {
                lo: l.mul_dn(u, c),
                hi: h.mul_up(v, c),
            };
        }
        let (a, b) = (&self.lo, &self.hi);
        let (x, y) = (&o.lo, &o.hi);
        Iv::hull(
            [
                a.mul_dn(x, c),
                a.mul_dn(y, c),
                b.mul_dn(x, c),
                b.mul_dn(y, c),
            ],
            [
                a.mul_up(x, c),
                a.mul_up(y, c),
                b.mul_up(x, c),
                b.mul_up(y, c),
            ],
        )
    }

    /// `self / o` for an interval `o` of strictly positive values.
    #[inline]
    fn div_pos(&self, o: &Iv<B>, c: B::Ctx) -> Iv<B> {
        let (a, b) = (&self.lo, &self.hi);
        let (x, y) = (&o.lo, &o.hi);
        if let (Some(neg_a), Some(neg_b)) = (a.nonzero_sign(), b.nonzero_sign())
            && !y.is_nan()
        {
            return Iv {
                lo: a.div_dn(if neg_a { x } else { y }, c),
                hi: b.div_up(if neg_b { y } else { x }, c),
            };
        }
        Iv::hull(
            [
                a.div_dn(x, c),
                a.div_dn(y, c),
                b.div_dn(x, c),
                b.div_dn(y, c),
            ],
            [
                a.div_up(x, c),
                a.div_up(y, c),
                b.div_up(x, c),
                b.div_up(y, c),
            ],
        )
    }

    /// `{x² : x ∈ self}`.
    fn sqr(&self, c: B::Ctx) -> Iv<B> {
        let zero = B::exact(0.0, c);
        let (a, b) = (&self.lo, &self.hi);
        if a.is_nan() || b.is_nan() {
            return Iv::point(if a.is_nan() { a.clone() } else { b.clone() });
        }
        if zero.le(a) {
            Iv {
                lo: a.mul_dn(a, c),
                hi: b.mul_up(b, c),
            }
        } else if b.le(&zero) {
            Iv {
                lo: b.mul_dn(b, c),
                hi: a.mul_up(a, c),
            }
        } else {
            let (aa, bb) = (a.mul_up(a, c), b.mul_up(b, c));
            Iv {
                lo: zero,
                hi: if aa.lt(&bb) { bb } else { aa },
            }
        }
    }
}

/// Result of the reducedness test.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Check {
    Reduced,
    NotReduced,
    Dependent,
}

#[cfg(test)]
fn exact_check(b: &[Vec<Int>], delta: f64, eta: f64) -> Check {
    check_integral(super::integral_gram_schmidt(b), delta, eta)
}

/// Exactly checks whether `b` is `(δ, η)`-LLL-reduced (with the exact binary
/// values of the `f64`s), via the integral Gram–Schmidt of the parent module:
/// `|λ_{i,j}| ≤ η·d_{j+1}` and `δ·d_k² ≤ d_{k+1}·d_{k−1} + λ_{k,k−1}²`.
fn check_integral(gs: Option<(Vec<Int>, Vec<Vec<Int>>)>, delta: f64, eta: f64) -> Check {
    let Some((d, lam)) = gs else {
        return Check::Dependent;
    };
    let (_, eta_m, eta_e) = f64_parts(eta);
    let (_, del_m, del_e) = f64_parts(delta);
    // η = eta_m·2^eta_e and δ = del_m·2^del_e with negative exponents here
    // (both lie in (1/4, 1)), so scale the other side by 2^-e instead.
    debug_assert!(eta_e < 0 && del_e < 0);
    let eta_m = Int::from_u64(eta_m);
    let del_m = Int::from_u64(del_m);
    let n = lam.len();
    for i in 1..n {
        for j in 0..i {
            let lhs = lam[i][j].abs().mul_2k((-eta_e) as u64);
            if lhs > eta_m.mul(&d[j + 1]) {
                return Check::NotReduced;
            }
        }
        let l = &lam[i][i - 1];
        let rhs = d[i + 1]
            .mul(&d[i - 1])
            .add(&l.mul(l))
            .mul_2k((-del_e) as u64);
        if del_m.mul(&d[i].mul(&d[i])) > rhs {
            return Check::NotReduced;
        }
    }
    Check::Reduced
}

// ---------------------------------------------------------------------------
// Exact state: integer basis and lower-triangular integer Gram matrix.
// ---------------------------------------------------------------------------

struct State {
    parallel: bool,
    /// Basis rows.
    b: Vec<Vec<Int>>,
    /// Lower triangle of the Gram matrix: `g[i][j] = ⟨b_i, b_j⟩` for
    /// `j ≤ i < known`. Until first reached, a row stores just its
    /// squared norm. The diagonal remains the last entry in either case.
    g: Vec<Vec<Int>>,
    /// Number of leading rows whose Gram entries are maintained.
    known: usize,
    /// `max_i bitlen(‖b_i‖²)` of the input.
    max_norm_bits: u64,
    /// The accumulated transformation (when tracked): every row operation on
    /// `b` is applied to it too.
    u: Option<Vec<Vec<Int>>>,
    /// Lowest row index any row operation has touched (`usize::MAX` while the
    /// basis is untouched), for callers that keep their own data per row.
    lowest: usize,
    /// One past the highest row index any row operation has touched.
    highest: usize,
}

impl State {
    fn new(basis: &[Vec<Int>], track: bool, parallel: bool) -> State {
        // Keep the norms for the swap bound and later Gram discovery.
        let g: Vec<_> = basis.iter().map(|v| vec![dot(v, v)]).collect();
        let max_norm_bits = g
            .iter()
            .map(|row| u64::from(row[0].bit_len()))
            .max()
            .unwrap_or(0);
        State {
            parallel,
            g,
            b: basis.to_vec(),
            known: 0,
            max_norm_bits,
            u: track.then(|| identity(basis.len())),
            lowest: usize::MAX,
            highest: 0,
        }
    }

    /// Makes the Gram rows `0..=i` known.
    fn discover(&mut self, i: usize) {
        while self.known <= i {
            let k = self.known;
            let row = &mut self.g[k];
            let norm = row.pop().expect("undiscovered row has a norm");
            row.reserve_exact(k + 1);
            row.resize(k, Int::ZERO);
            let v = &self.b[k];
            combine_chunks(
                self.parallel,
                row,
                || dot_work(v),
                |start, part| {
                    for (x, w) in part.iter_mut().zip(&self.b[start..]) {
                        *x = dot(v, w);
                    }
                },
            );
            row.push(norm);
            self.known += 1;
        }
    }

    /// Upper bound on the number of swaps of an LLL run with Lovász parameter
    /// `delta` from the current basis: each swap multiplies the potential
    /// `D = ∏ d_i` (a positive integer) by less than `δ`, and
    /// `log₂ D ≤ Σ_j (n − j)·log₂ ‖b_j‖²`. Generous slack covers the
    /// floating-point fuzz in the test.
    fn swap_bound(&self, delta: f64) -> u64 {
        let n = self.b.len() as u64;
        let log_d: u64 = self
            .g
            .iter()
            .enumerate()
            .map(|(j, row)| {
                (n - j as u64) * u64::from(row.last().expect("Gram diagonal").bit_len())
            })
            .sum();
        // −log₂ δ ≥ (1 − δ)/ln 2 > 1.44·(1 − δ); halve it for slack.
        let per_swap = 0.72 * (1.0 - delta);
        let bound = (log_d as f64) / per_swap;
        let cap = if bound >= 1.0e18 {
            u64::MAX / 4
        } else {
            bound as u64
        };
        cap.saturating_mul(2).saturating_add(4 * n + 64)
    }

    /// Applies `b_k ← b_k − Σ X_j·b_j` (for the listed `(j, X_j)`, all `j < k`,
    /// `k < known`) exactly to the basis and the known Gram rows.
    fn sub_combination(&mut self, k: usize, xs: &[(usize, Int)]) {
        if xs.is_empty() {
            return;
        }
        self.lowest = self.lowest.min(k);
        self.highest = self.highest.max(k + 1);

        // Write d = Σ X_j b_j. Off-diagonal entries depend only on
        // their own old value and unaffected rows. The diagonal follows
        // from ⟨b_k−d,b_k−d⟩ = G_kk − ⟨b_k,d⟩ − ⟨b_k−d,d⟩.
        let (earlier, rest) = self.g[..self.known].split_at_mut(k);
        let (row, later) = rest.split_first_mut().unwrap();
        let (prefix, diag) = row.split_at_mut(k);
        for (j, x) in xs {
            diag[0].submul(x, &prefix[*j]);
        }
        // One contribution per coefficient for each coordinate.
        let work = || xs.len().saturating_mul(6);
        combine_chunks(self.parallel, prefix, work, |start, block| {
            for &(j, ref x) in xs {
                for (i, value) in (start..).zip(&mut *block) {
                    let g = if i <= j {
                        &earlier[j][i]
                    } else {
                        &earlier[i][j]
                    };
                    sub_product(value, x, g);
                }
            }
        });
        for (j, x) in xs {
            diag[0].submul(x, &prefix[*j]);
        }

        combine_chunks(self.parallel, later, work, |_, rows| {
            for row in rows {
                let (source, dest) = row.split_at_mut(k);
                for (j, x) in xs {
                    sub_product(&mut dest[0], x, &source[*j]);
                }
            }
        });
        // Apply the same combination to each output coordinate, including
        // the accumulated transformation when requested.
        for matrix in core::iter::once(&mut self.b).chain(self.u.iter_mut()) {
            let (sources, rest) = matrix.split_at_mut(k);
            combine_chunks(self.parallel, &mut rest[0], work, |start, part| {
                for (j, x) in xs {
                    for (dest, src) in part.iter_mut().zip(&sources[*j][start..]) {
                        sub_product(dest, x, src);
                    }
                }
            });
        }
    }

    /// Moves `b_k` to position `kappa < k` (`k < known`), shifting
    /// `b_kappa..b_{k−1}` up by one, and permutes the known Gram rows to match.
    fn insert(&mut self, kappa: usize, k: usize) {
        self.lowest = self.lowest.min(kappa);
        self.highest = self.highest.max(k + 1);
        self.b[kappa..=k].rotate_right(1);
        if let Some(u) = &mut self.u {
            u[kappa..=k].rotate_right(1);
        }
        // Each row below the moving block permutes only its affected columns.
        for row in &mut self.g[k + 1..self.known] {
            row[kappa..=k].rotate_right(1);
        }
        // The old last row keeps its prefix and diagonal. Its other
        // entries move into the new column kappa of the shifted rows.
        self.g[kappa..=k].rotate_right(1);
        let (moved, rows) = self.g[kappa..=k].split_first_mut().unwrap();
        moved[kappa..].rotate_right(1);
        for (row, entry) in rows.iter_mut().zip(moved.drain(kappa + 1..)) {
            row.insert(kappa, entry);
        }
    }
}

// Each task owns a contiguous output range and applies the original
// ordered reductions to it. Amortize thread startup for scoped workers.
#[inline]
fn combine_chunks<T: Send>(
    parallel: bool,
    row: &mut [T],
    work: impl FnOnce() -> usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    #[cfg(feature = "parallel")]
    if parallel && row.len() >= 8 {
        // Target limb operations per worker. A scoped thread starts
        // afresh for each row, while a pool can reuse existing workers.
        let target: usize = if crate::parallel::pooled() {
            24_000
        } else {
            600_000
        };
        let grain = target.div_ceil(work().max(1)).max(4);
        let threads = crate::parallel::workers(row.len(), grain);
        if threads > 1 {
            let width = row.len().div_ceil(threads);
            crate::parallel::for_each_chunk_mut(row, width, |i, part| f(i * width, part));
            return;
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (parallel, work);
    f(0, row);
}

// Approximate the cost of one Gram entry from the active row. Count
// nonzero products so sparse knapsack inputs avoid unnecessary launches.
fn dot_work(row: &[Int]) -> usize {
    row.iter().fold(0usize, |work, x| {
        let words = x.limbs().len();
        if words == 0 {
            work
        } else {
            work.saturating_add(6)
                .saturating_add(words.saturating_mul(words))
        }
    })
}

#[inline]
fn sub_product(dest: &mut Int, x: &Int, src: &Int) {
    if src.is_zero() {
        return;
    }
    if x.is_one() {
        *dest -= src;
    } else if x.is_minus_one() {
        *dest += src;
    } else {
        dest.submul(x, src);
    }
}

fn dot(a: &[Int], b: &[Int]) -> Int {
    if a.len() >= 8
        && let Some(s) = dot_short(a, b)
    {
        return s;
    }
    let mut s = Int::ZERO;
    for (x, y) in a.iter().zip(b) {
        if !x.is_zero() && !y.is_zero() {
            s.addmul(x, y);
        }
    }
    s
}

// Accumulate short products directly into separate positive and negative
// sums. One extra limb covers the sum of any slice of terms (the length
// fits in a usize). Wider products use the ordinary adaptive multiplier.
fn dot_short(a: &[Int], b: &[Int]) -> Option<Int> {
    use crate::int::Sign;
    use crate::limb::{adc, mac, sbb};
    const WORDS: usize = 24;
    let mut pos = [0u64; WORDS + 1];
    let mut neg = [0u64; WORDS + 1];
    let mut len = 1;
    for (x, y) in a.iter().zip(b) {
        if x.is_zero() || y.is_zero() {
            continue;
        }
        let acc = if x.is_negative() == y.is_negative() {
            &mut pos
        } else {
            &mut neg
        };
        let (u, v) = (x.limbs(), y.limbs());
        let width = u.len() + v.len();
        if width > WORDS {
            return None;
        }
        len = len.max(width + 1);
        for (i, &digit) in u.iter().enumerate() {
            let (row, top) = acc[i..].split_at_mut(v.len());
            let mut carry = 0;
            for (dst, &factor) in row.iter_mut().zip(v) {
                (*dst, carry) = mac(*dst, digit, factor, carry);
            }
            for dst in top {
                (*dst, carry) = adc(*dst, carry, 0);
                if carry == 0 {
                    break;
                }
            }
            debug_assert_eq!(carry, 0);
        }
    }
    let (large, small, sign) = if crate::nat::cmp_limbs(&pos[..len], &neg[..len]).is_lt() {
        (&mut neg, &pos, Sign::Negative)
    } else {
        (&mut pos, &neg, Sign::Positive)
    };
    let mut borrow = 0;
    for (dst, &src) in large[..len].iter_mut().zip(small) {
        (*dst, borrow) = sbb(*dst, src, borrow);
    }
    debug_assert_eq!(borrow, 0);
    while len > 1 && large[len - 1] == 0 {
        len -= 1;
    }
    Some(if len == 1 {
        let v = i128::from(large[0]);
        Int::from_i128(if sign == Sign::Negative { -v } else { v })
    } else {
        Int::from_limbs(sign, &large[..len])
    })
}

// ---------------------------------------------------------------------------
// The L² main loop, generic over the floating-point arithmetic.
// ---------------------------------------------------------------------------

/// Floating-point arithmetic used for the Gram–Schmidt approximations.
trait Fp: Clone + Sized {
    /// Context (precision) shared by all operations.
    type Ctx: Copy;
    fn zero(c: Self::Ctx) -> Self;
    fn from_int(x: &Int, c: Self::Ctx) -> Self;
    fn from_f64(x: f64, c: Self::Ctx) -> Self;
    fn sub(&self, o: &Self, c: Self::Ctx) -> Self;
    fn mul(&self, o: &Self, c: Self::Ctx) -> Self;
    fn div(&self, o: &Self, c: Self::Ctx) -> Self;
    fn abs(&self) -> Self;
    /// `self < o`; `false` if either is NaN.
    fn lt(&self, o: &Self) -> bool;
    fn is_finite(&self) -> bool;
    fn is_zero(&self) -> bool;
    /// Finite, strictly positive and comfortably away from underflow.
    fn is_safe_positive(&self) -> bool;
    /// Nearest integer (ties away from zero), as a value of `Self`.
    fn rint(&self, c: Self::Ctx) -> Self;
    /// Exact conversion of an integral value.
    fn to_int(&self) -> Int;
    /// `acc − Σ aᵢ·bᵢ`.
    #[inline]
    fn sub_dot(acc: Self, a: &[Self], b: &[Self], c: Self::Ctx) -> Self {
        a.iter()
            .zip(b)
            .fold(acc, |acc, (x, y)| acc.sub(&x.mul(y, c), c))
    }
    /// `y ← y − α·x`.
    #[inline]
    fn sub_scaled(y: &mut [Self], alpha: &Self, x: &[Self], c: Self::Ctx) {
        for (yi, xi) in y.iter_mut().zip(x) {
            *yi = yi.sub(&alpha.mul(xi, c), c);
        }
    }
}

/// Runs L² on `st` with Lovász parameter `delta` and size-reduction parameter
/// `eta` in the arithmetic `F`. On every return path `st.b` is a basis of the
/// input lattice and `st.g` its exact Gram matrix.
fn l2<F: Fp>(st: &mut State, delta: f64, eta: f64, c: F::Ctx) -> Outcome {
    let n = st.b.len();
    l2_range::<F>(st, delta, eta, c, 0, n)
}

/// [`l2`] restricted to the rows `[start, end)`, which it reduces **in the
/// geometry projected orthogonally to the rows before them** — the natural
/// behaviour of the L² loop, whose row-`k` step size-reduces `b_k` against all
/// earlier rows and then moves it down past the rows it is shorter than. The
/// rows `[0, start)` are assumed reduced; their Cholesky factor is recomputed
/// from the exact Gram matrix on entry, which costs no exact arithmetic. Rows
/// `[end, n)` are left alone except that their Gram entries stay exact.
///
/// A swap cascade may still reach below `start` (as in the exact integral LLL,
/// which also walks back down); [`State::lowest`] records how far.
#[allow(clippy::needless_range_loop)] // parallel triangular arrays
fn l2_range<F: Fp>(
    st: &mut State,
    delta: f64,
    eta: f64,
    c: F::Ctx,
    start: usize,
    end: usize,
) -> Outcome {
    let delta_f = F::from_f64(delta, c);
    let eta_f = F::from_f64(eta, c);
    // Only the lower triangles of the active prefix are read. In
    // particular, the orthogonalization of a BKZ block ends at `end`.
    let mut r: Vec<_> = (1..=end).map(|len| vec![F::zero(c); len]).collect();
    let mut mu: Vec<_> = (0..end).map(|len| vec![F::zero(c); len]).collect();
    let mut s: Vec<F> = vec![F::zero(c); end];
    let mut xs: Vec<(usize, Int)> = Vec::new();

    st.discover(start.max(1));
    r[0][0] = F::from_int(&st.g[0][0], c);
    if !r[0][0].is_safe_positive() {
        return Outcome::Failed;
    }
    // Cholesky factor of the rows already reduced, from the exact Gram matrix.
    for i in 1..start {
        for j in 0..i {
            let acc = F::sub_dot(F::from_int(&st.g[i][j], c), &mu[j][..j], &r[i][..j], c);
            mu[i][j] = acc.div(&r[j][j], c);
            r[i][j] = acc;
        }
        let acc = F::sub_dot(F::from_int(&st.g[i][i], c), &mu[i][..i], &r[i][..i], c);
        if !acc.is_safe_positive() {
            return Outcome::Failed;
        }
        r[i][i] = acc;
    }
    let swap_cap = st.swap_bound(delta);
    // Each lazy size-reduction pass removes many bits of |μ| (roughly the
    // precision minus the conditioning loss); the strict-progress check below
    // is the real guard, this cap only bounds pathological slow progress.
    let max_entry_bits =
        st.b.iter()
            .flatten()
            .map(|x| x.bit_len())
            .max()
            .unwrap_or(0) as usize;
    let sr_cap = 64 + max_entry_bits;
    let mut swaps: u64 = 0;
    let mut k = start.max(1);
    while k < end {
        st.discover(k);
        // --- lazy size reduction of b_k against b_0..b_{k-1} ---
        let mut prev_max: Option<F> = None;
        let mut passes = 0usize;
        loop {
            // Row k of the Cholesky factor from the exact Gram matrix:
            // r_{k,j} = G_{k,j} − Σ_{i<j} μ_{j,i}·r_{k,i},  μ_{k,j} = r_{k,j}/r_{j,j}.
            for j in 0..k {
                let acc = F::sub_dot(F::from_int(&st.g[k][j], c), &mu[j][..j], &r[k][..j], c);
                mu[k][j] = acc.div(&r[j][j], c);
                r[k][j] = acc;
            }
            let mut max_mu = F::zero(c);
            for j in 0..k {
                let a = mu[k][j].abs();
                if !a.is_finite() {
                    return Outcome::Failed;
                }
                if max_mu.lt(&a) {
                    max_mu = a;
                }
            }
            if !eta_f.lt(&max_mu) {
                break; // size-reduced: max |μ_{k,j}| ≤ η
            }
            // Precision guard: every pass must strictly shrink max |μ|.
            if let Some(p) = &prev_max
                && !max_mu.lt(p)
            {
                return Outcome::Failed;
            }
            passes += 1;
            if passes > sr_cap {
                return Outcome::Failed;
            }
            prev_max = Some(max_mu);
            // Babai-style pass from the last coordinate down, updating the
            // approximate μ_{k,·} as we go; the exact update follows.
            xs.clear();
            for j in (0..k).rev() {
                let x = mu[k][j].rint(c);
                if x.is_zero() {
                    continue;
                }
                let (lo, hi) = mu.split_at_mut(k);
                F::sub_scaled(&mut hi[0][..j], &x, &lo[j][..j], c);
                xs.push((j, x.to_int()));
            }
            st.sub_combination(k, &xs);
        }
        if st.g[k][k].is_zero() {
            return Outcome::Dependent; // b_k reduced to the zero vector
        }

        // s_j = ‖π_j(b_k)‖² (projection orthogonal to b_0..b_{j-1}).
        s[0] = F::from_int(&st.g[k][k], c);
        for j in 1..=k {
            s[j] = s[j - 1].sub(&mu[k][j - 1].mul(&r[k][j - 1], c), c);
        }
        // Lovász: insert b_k at the lowest position kappa such that
        // δ·r_{j-1,j-1} ≤ s_{j-1} for every j in kappa+1..=k (fplll-style; it is
        // the sequence of swaps the textbook algorithm would make).
        let mut kappa = k;
        while kappa > 0 && s[kappa - 1].lt(&delta_f.mul(&r[kappa - 1][kappa - 1], c)) {
            kappa -= 1;
        }
        if !s[kappa].is_safe_positive() {
            return Outcome::Failed;
        }
        if kappa < k {
            swaps += (k - kappa) as u64;
            if swaps > swap_cap {
                return Outcome::Failed;
            }
            st.insert(kappa, k);
            // The old row k is overwritten before its next use, so
            // transfer the prefix without cloning multiprecision values.
            for table in [&mut mu, &mut r] {
                let (low, high) = table.split_at_mut(k);
                low[kappa][..kappa].swap_with_slice(&mut high[0][..kappa]);
            }
        }
        r[kappa][kappa] = s[kappa].clone();
        k = kappa + 1;
    }
    Outcome::Done
}

// ---------------------------------------------------------------------------
// f64 helpers usable without `std` (core has no `abs`/`round`/`frexp`).
// ---------------------------------------------------------------------------

/// `|x|`.
#[inline]
fn fabs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !(1u64 << 63))
}

/// `2^k` for `-1022 ≤ k ≤ 1023`.
#[inline]
fn pow2(k: i64) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// Splits a finite non-zero `x` as `x = m·2^e` with `m ∈ [1/2, 1)` in
/// magnitude. Returns `(x, 0)` for zero and non-finite values.
#[inline]
fn frexp(x: f64) -> (f64, i64) {
    let bits = x.to_bits();
    let ef = ((bits >> 52) & 0x7ff) as i64;
    if ef == 0x7ff || x == 0.0 {
        return (x, 0);
    }
    if ef == 0 {
        // Subnormal: scale into the normal range first.
        let (m, e) = frexp(x * pow2(64));
        return (m, e - 64);
    }
    let m = f64::from_bits((bits & !(0x7ffu64 << 52)) | (1022u64 << 52));
    (m, ef - 1022)
}

/// Exact decomposition of a finite `x` as `±mant·2^exp` (`mant < 2^53`).
#[inline]
fn f64_parts(x: f64) -> (bool, u64, i64) {
    let bits = x.to_bits();
    let neg = bits >> 63 == 1;
    let ef = ((bits >> 52) & 0x7ff) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    if ef == 0 {
        (neg, frac, -1074)
    } else {
        (neg, frac | (1u64 << 52), ef - 1075)
    }
}

/// The integer `±mant·2^exp`, truncated toward zero if `exp < 0`.
fn int_from_parts(neg: bool, mant: u64, exp: i64) -> Int {
    let mag = if exp >= 0 {
        Int::from_u64(mant).mul_2k(exp as u64)
    } else if exp > -64 {
        Int::from_u64(mant >> (-exp))
    } else {
        Int::ZERO
    };
    if neg { mag.neg() } else { mag }
}

/// Nearest integer to `x` (ties away from zero), for finite `x`.
#[inline]
fn round_f64(x: f64) -> f64 {
    if fabs(x) >= 4_503_599_627_370_496.0 {
        return x; // ≥ 2^52: already an integer
    }
    let t = x as i64; // truncation toward zero
    let f = x - t as f64;
    let r = if f >= 0.5 {
        t + 1
    } else if f <= -0.5 {
        t - 1
    } else {
        t
    };
    r as f64
}

/// The exact rational value of a finite `f64`.
fn f64_to_rational(x: f64) -> Rational {
    let (neg, m, e) = f64_parts(x);
    let num = Int::from_u64(m);
    let num = if neg { num.neg() } else { num };
    if e >= 0 {
        Rational::from_integer(num.mul_2k(e as u64))
    } else {
        Rational::new(num, Int::ONE.mul_2k((-e) as u64))
    }
}

/// Rounds the top bits of `|x|` to an `f64` mantissa and exponent:
/// `|x| ≈ m·2^e` with `m < 2^64` exactly representable after `as f64` rounding.
#[inline]
fn int_top(x: &Int) -> (f64, i64) {
    let limbs = x.limbs();
    let len = limbs.len();
    if len == 0 {
        return (0.0, 0);
    }
    let hi = limbs[len - 1];
    if len == 1 {
        return (hi as f64, 0);
    }
    // Top 64 significant bits, with a sticky bit for correct-enough rounding.
    let lz = hi.leading_zeros();
    let lo = limbs[len - 2];
    let mut top = if lz == 0 {
        hi
    } else {
        (hi << lz) | (lo >> (64 - lz))
    };
    let below_nonzero = (lz > 0 && lo << lz != 0) || limbs[..len - 2].iter().any(|&l| l != 0);
    if below_nonzero {
        top |= 1; // sticky (the f64 conversion only keeps 53 bits)
    }
    let shift = (len as i64 - 1) * 64 - i64::from(lz);
    (top as f64, shift)
}

// ---------------------------------------------------------------------------
// Arithmetics.
// ---------------------------------------------------------------------------

impl Fp for f64 {
    type Ctx = ();
    #[inline]
    fn zero(_: ()) -> f64 {
        0.0
    }
    #[inline]
    fn from_int(x: &Int, _: ()) -> f64 {
        x.to_f64()
    }
    #[inline]
    fn from_f64(x: f64, _: ()) -> f64 {
        x
    }
    #[inline]
    fn sub(&self, o: &f64, _: ()) -> f64 {
        self - o
    }
    #[inline]
    fn mul(&self, o: &f64, _: ()) -> f64 {
        self * o
    }
    #[inline]
    fn div(&self, o: &f64, _: ()) -> f64 {
        self / o
    }
    #[inline]
    fn abs(&self) -> f64 {
        fabs(*self)
    }
    #[inline]
    fn lt(&self, o: &f64) -> bool {
        *self < *o
    }
    #[inline]
    fn is_finite(&self) -> bool {
        f64::is_finite(*self)
    }
    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0.0
    }
    #[inline]
    fn is_safe_positive(&self) -> bool {
        // Well inside the normal range: an underflowing norm loses precision.
        f64::is_finite(*self) && *self > 1.0e-250
    }
    #[inline]
    fn rint(&self, _: ()) -> f64 {
        round_f64(*self)
    }
    #[inline]
    fn sub_dot(acc: f64, a: &[f64], b: &[f64], _: ()) -> f64 {
        acc - crate::simd_kernels::dot(a, b)
    }
    #[inline]
    fn sub_scaled(y: &mut [f64], alpha: &f64, x: &[f64], _: ()) {
        crate::simd_kernels::axpy(y, -alpha, x);
    }
    fn to_int(&self) -> Int {
        if fabs(*self) < 9.0e18 {
            Int::from_i64(*self as i64)
        } else {
            let (neg, m, e) = f64_parts(*self);
            int_from_parts(neg, m, e)
        }
    }
}

/// Exponent-extended double (fplll's `dpe_t`): the value `m·2^e` with
/// `|m| ∈ [1/2, 1)` (or `m = 0`, `e = 0`). Same 53-bit precision as `f64`,
/// but with a 64-bit exponent, so Gram matrices of huge vectors never overflow.
#[derive(Clone, Copy, Debug)]
struct Dpe {
    m: f64,
    e: i64,
}

impl Dpe {
    #[inline]
    fn norm(m: f64, e: i64) -> Dpe {
        if m == 0.0 {
            return Dpe { m: 0.0, e: 0 };
        }
        let (mm, de) = frexp(m);
        Dpe { m: mm, e: e + de }
    }

    #[inline]
    fn add_impl(a: &Dpe, b: &Dpe) -> Dpe {
        if b.m == 0.0 {
            return *a;
        }
        if a.m == 0.0 {
            return *b;
        }
        if a.e >= b.e {
            let d = a.e - b.e;
            if d > 64 {
                return *a;
            }
            Dpe::norm(a.m + b.m * pow2(-d), a.e)
        } else {
            let d = b.e - a.e;
            if d > 64 {
                return *b;
            }
            Dpe::norm(b.m + a.m * pow2(-d), b.e)
        }
    }

    #[inline]
    fn neg(&self) -> Dpe {
        Dpe {
            m: -self.m,
            e: self.e,
        }
    }

    /// A value strictly below `self` by at least the rounding error of one
    /// [`Dpe`] operation that produced `self` (one ulp of the mantissa; a
    /// tiny negative number for zero).
    #[inline]
    fn next_down(&self) -> Dpe {
        if self.m == 0.0 {
            return Dpe {
                m: -0.5,
                e: -(1 << 40),
            };
        }
        let bits = self.m.to_bits();
        let m = f64::from_bits(if self.m > 0.0 { bits - 1 } else { bits + 1 });
        Dpe::norm(m, self.e)
    }

    /// Mirror of [`Dpe::next_down`].
    #[inline]
    fn next_up(&self) -> Dpe {
        self.neg().next_down().neg()
    }

    /// The value as an `f64` (test helper; saturates to `±∞`/`0`).
    #[cfg(test)]
    fn to_f64(self) -> f64 {
        if self.m == 0.0 {
            0.0
        } else if self.e > 1023 {
            self.m * f64::INFINITY
        } else if self.e < -1000 {
            0.0
        } else {
            self.m * pow2(self.e)
        }
    }
}

impl Fp for Dpe {
    type Ctx = ();
    #[inline]
    fn zero(_: ()) -> Dpe {
        Dpe { m: 0.0, e: 0 }
    }
    #[inline]
    fn from_int(x: &Int, _: ()) -> Dpe {
        let (m, e) = int_top(x);
        let d = Dpe::norm(m, e);
        if x.is_negative() {
            Dpe { m: -d.m, e: d.e }
        } else {
            d
        }
    }
    #[inline]
    fn from_f64(x: f64, _: ()) -> Dpe {
        Dpe::norm(x, 0)
    }
    #[inline]
    fn sub(&self, o: &Dpe, _: ()) -> Dpe {
        Dpe::add_impl(self, &Dpe { m: -o.m, e: o.e })
    }
    #[inline]
    fn mul(&self, o: &Dpe, _: ()) -> Dpe {
        Dpe::norm(self.m * o.m, self.e + o.e)
    }
    #[inline]
    fn div(&self, o: &Dpe, _: ()) -> Dpe {
        Dpe::norm(self.m / o.m, self.e - o.e)
    }
    #[inline]
    fn abs(&self) -> Dpe {
        Dpe {
            m: fabs(self.m),
            e: self.e,
        }
    }
    #[inline]
    fn lt(&self, o: &Dpe) -> bool {
        // Sign of the difference (exact enough: a cancellation to zero means
        // the operands agree to all 53 bits).
        Dpe::add_impl(
            o,
            &Dpe {
                m: -self.m,
                e: self.e,
            },
        )
        .m > 0.0
    }
    #[inline]
    fn is_finite(&self) -> bool {
        self.m.is_finite()
    }
    #[inline]
    fn is_zero(&self) -> bool {
        self.m == 0.0
    }
    #[inline]
    fn is_safe_positive(&self) -> bool {
        self.m.is_finite() && self.m > 0.0
    }
    fn rint(&self, _: ()) -> Dpe {
        if self.m == 0.0 || self.e >= 53 {
            return *self; // zero, or already an integer
        }
        if self.e <= 0 {
            // |x| < 1: rounds to ±1 iff |x| ≥ 1/2, i.e. e = 0.
            return if self.e == 0 {
                Dpe {
                    m: if self.m > 0.0 { 0.5 } else { -0.5 },
                    e: 1,
                }
            } else {
                Dpe { m: 0.0, e: 0 }
            };
        }
        Dpe::norm(round_f64(self.m * pow2(self.e)), 0)
    }
    fn to_int(&self) -> Int {
        if self.m == 0.0 {
            return Int::ZERO;
        }
        let (neg, mant, e) = f64_parts(self.m);
        int_from_parts(neg, mant, e + self.e)
    }
}

/// Multiprecision tier: a [`Float`](crate::float::Float) at the context
/// precision, rounding to nearest.
#[cfg(feature = "float")]
#[derive(Clone)]
struct MpFloat(crate::float::Float);

#[cfg(feature = "float")]
impl Fp for MpFloat {
    type Ctx = u64;
    fn zero(p: u64) -> MpFloat {
        MpFloat(crate::float::Float::zero(p))
    }
    fn from_int(x: &Int, p: u64) -> MpFloat {
        MpFloat(crate::float::Float::from_int(x, p, NEAREST))
    }
    fn from_f64(x: f64, p: u64) -> MpFloat {
        MpFloat(crate::float::Float::from_f64(x, p, NEAREST))
    }
    fn sub(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.sub(&o.0, p, NEAREST))
    }
    fn mul(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.mul(&o.0, p, NEAREST))
    }
    fn div(&self, o: &MpFloat, p: u64) -> MpFloat {
        MpFloat(self.0.div(&o.0, p, NEAREST))
    }
    fn abs(&self) -> MpFloat {
        MpFloat(self.0.abs())
    }
    fn lt(&self, o: &MpFloat) -> bool {
        self.0 < o.0
    }
    fn is_finite(&self) -> bool {
        self.0.is_finite()
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
    fn is_safe_positive(&self) -> bool {
        self.0.is_finite() && !self.0.is_zero() && !self.0.is_sign_negative()
    }
    fn rint(&self, p: u64) -> MpFloat {
        // Nearest integer; exact for the magnitudes arising here because the
        // integer is re-rounded at no less than its own bit length.
        let q = self.0.round_to_int().unwrap_or(Int::ZERO);
        let bits = u64::from(q.bit_len()).max(p);
        MpFloat(crate::float::Float::from_int(&q, bits, NEAREST))
    }
    fn to_int(&self) -> Int {
        self.0.round_to_int().unwrap_or(Int::ZERO)
    }
}

#[cfg(feature = "float")]
const NEAREST: crate::float::RoundingMode = crate::float::RoundingMode::Nearest;
#[cfg(feature = "float")]
const FLOOR: crate::float::RoundingMode = crate::float::RoundingMode::TowardNegative;
#[cfg(feature = "float")]
const CEIL: crate::float::RoundingMode = crate::float::RoundingMode::TowardPositive;

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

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
        fn signed(&mut self, range: i64) -> i64 {
            let span = (2 * range + 1) as u64;
            (self.next() % span) as i64 - range
        }
        /// A random signed integer of up to `bits` bits.
        fn big(&mut self, bits: u32) -> Int {
            let limbs: Vec<u64> = (0..bits.div_ceil(64)).map(|_| self.next()).collect();
            let x = Int::from_limbs(crate::int::Sign::Positive, &limbs);
            let x = x.mod_2k(u64::from(bits));
            if self.next() & 1 == 1 { x.neg() } else { x }
        }
    }

    fn random_basis(rng: &mut Rng, n: usize, range: i64) -> Vec<Vec<Int>> {
        (0..n)
            .map(|_| (0..n).map(|_| Int::from_i64(rng.signed(range))).collect())
            .collect()
    }

    /// Knapsack lattice `[ I | a_i ]` with random `bits`-bit weights.
    fn knapsack(rng: &mut Rng, n: usize, bits: u32) -> Vec<Vec<Int>> {
        (0..n)
            .map(|i| {
                let mut row = vec![Int::ZERO; n + 1];
                row[i] = Int::ONE;
                row[n] = rng.big(bits);
                row
            })
            .collect()
    }

    /// `v` lies in the knapsack lattice iff its last coordinate matches.
    fn in_knapsack(basis: &[Vec<Int>], v: &[Int]) -> bool {
        let n = basis.len();
        let mut s = Int::ZERO;
        for i in 0..n {
            s.addmul(&v[i], &basis[i][n]);
        }
        s == v[n]
    }

    fn gram_det(b: &[Vec<Int>]) -> Option<Int> {
        super::super::integral_gram_schmidt(b).map(|(d, _)| d[b.len()].clone())
    }

    #[test]
    fn dpe_arithmetic() {
        let a = Dpe::from_f64(3.0, ());
        let b = Dpe::from_f64(-0.75, ());
        assert_eq!(Dpe::add_impl(&a, &b).to_f64(), 2.25);
        assert_eq!(a.sub(&b, ()).to_f64(), 3.75);
        assert_eq!(a.mul(&b, ()).to_f64(), -2.25);
        assert_eq!(a.div(&b, ()).to_f64(), -4.0);
        assert!(Fp::lt(&b, &a) && !Fp::lt(&a, &b) && !Fp::lt(&a, &a));
        assert_eq!(Dpe::from_f64(2.5, ()).rint(()).to_int(), Int::from_i64(3));
        assert_eq!(Dpe::from_f64(-2.5, ()).rint(()).to_int(), Int::from_i64(-3));
        assert_eq!(Dpe::from_f64(0.49, ()).rint(()).to_int(), Int::ZERO);
        assert_eq!(Dpe::from_f64(-0.5, ()).rint(()).to_int(), Int::from_i64(-1));
        // Far beyond the f64 range.
        let big = Int::ONE.mul_2k(5000).add(&Int::from_i64(12345));
        let x = Dpe::from_int(&big, ());
        assert_eq!(x.e, 5001);
        assert_eq!(x.rint(()).to_int(), Int::ONE.mul_2k(5000));
        let y = Dpe::from_int(&big.neg(), ());
        assert!(Fp::lt(&y, &x) && y.abs().sub(&x, ()).is_zero());
        let sq = x.mul(&x, ());
        assert_eq!(sq.e, 10001);
        assert_eq!(sq.div(&x, ()).sub(&x, ()).m, 0.0);
    }

    #[test]
    fn f64_helpers() {
        assert_eq!(round_f64(2.5), 3.0);
        assert_eq!(round_f64(-2.5), -3.0);
        assert_eq!(round_f64(2.49), 2.0);
        assert_eq!(round_f64(-0.4), 0.0);
        assert_eq!(frexp(8.0), (0.5, 4));
        assert_eq!(frexp(-0.75), (-0.75, 0));
        assert_eq!(
            <f64 as Fp>::to_int(&1.0e30),
            Int::from_u128(1_000_000_000_000_000_019_884_624_838_656)
        );
        assert_eq!(<f64 as Fp>::to_int(&-7.0), Int::from_i64(-7));
        assert_eq!(
            f64_to_rational(0.75),
            Rational::new(Int::from_i64(3), Int::from_i64(4))
        );
    }

    #[test]
    fn small_examples() {
        let iv = |v: &[i64]| -> Vec<Int> { v.iter().map(|&x| Int::from_i64(x)).collect() };
        let b = vec![iv(&[1, 1, 1]), iv(&[-1, 0, 2]), iv(&[3, 5, 6])];
        let out = lll_reduce_fp(&b);
        assert_eq!(exact_check(&out, 0.99, 0.51), Check::Reduced);
        assert_eq!(gram_det(&out), gram_det(&b));
        // Dependent input yields a reduced basis of the generated lattice.
        let dep = vec![iv(&[2, 4, 6]), iv(&[1, 2, 3]), iv(&[0, 1, 1])];
        let out = lll_reduce_fp(&dep);
        assert_eq!(out.len(), 2);
        assert_eq!(exact_check(&out, 0.99, 0.51), Check::Reduced);
        assert_eq!(gram_det(&out), gram_det(&dep[1..]));
        let dep2 = vec![iv(&[1, 0]), iv(&[0, 1]), iv(&[3, 7])];
        let out = lll_reduce_fp(&dep2);
        assert_eq!(gram_det(&out), Some(Int::ONE));
        assert_eq!(
            lll_reduce_fp(&[iv(&[6]), iv(&[10]), iv(&[15])]),
            vec![iv(&[1])]
        );
        assert!(lll_reduce_fp(&[iv(&[0, 0]), iv(&[0, 0])]).is_empty());
        // Trivial sizes.
        assert!(lll_reduce_fp(&[]).is_empty());
        assert_eq!(lll_reduce_fp(&[iv(&[5, 0])]), vec![iv(&[5, 0])]);
    }

    #[test]
    fn random_bases_all_tiers() {
        let mut rng = Rng(0x0f1e_2d3c_4b5a_6978);
        for n in 2..=12 {
            for _ in 0..6 {
                let b = random_basis(&mut rng, n, 1000);
                let out = lll_reduce_fp(&b);
                if gram_det(&b).is_none() {
                    assert_eq!(out, b);
                    continue;
                }
                assert_eq!(exact_check(&out, 0.99, 0.51), Check::Reduced);
                assert_eq!(gram_det(&out), gram_det(&b));
                // Each arithmetic on its own (a completed run is reduced).
                for which in 0..3 {
                    let mut st = State::new(&b, false, false);
                    let o = match which {
                        0 => l2::<f64>(&mut st, 0.99, 0.505, ()),
                        1 => l2::<Dpe>(&mut st, 0.99, 0.505, ()),
                        #[cfg(feature = "float")]
                        _ => l2::<MpFloat>(&mut st, 0.99, 0.505, 120),
                        #[cfg(not(feature = "float"))]
                        _ => l2::<Dpe>(&mut st, 0.99, 0.505, ()),
                    };
                    assert_eq!(o, Outcome::Done, "n={n} tier={which}");
                    assert_eq!(exact_check(&st.b, 0.99, 0.51), Check::Reduced);
                    assert_eq!(gram_det(&st.b), gram_det(&b));
                    // The maintained Gram matrix stays exact.
                    for i in 0..n {
                        for j in 0..=i {
                            assert_eq!(st.g[i][j], dot(&st.b[i], &st.b[j]));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn knapsack_large_weights() {
        let mut rng = Rng(0x1234_5678_9abc_def0);
        for &(n, bits) in &[(8usize, 200u32), (12, 1100), (16, 2000), (24, 600)] {
            let b = knapsack(&mut rng, n, bits);
            let (out, tier) = reduce_traced(&b, 0.99, 0.51);
            assert_eq!(tier, Tier::Double, "n={n} bits={bits}");
            assert_eq!(
                exact_check(&out, 0.99, 0.51),
                Check::Reduced,
                "n={n} bits={bits}"
            );
            assert_eq!(gram_det(&out), gram_det(&b));
            assert!(out.iter().all(|v| in_knapsack(&b, v)));
        }
    }

    #[test]
    fn parameters_and_eta_half() {
        let mut rng = Rng(0x5555_aaaa_0000_1111);
        let b = knapsack(&mut rng, 10, 300);
        for &(delta, eta) in &[(0.75, 0.5), (0.75, 0.55), (0.3, 0.5), (0.999, 0.501)] {
            let (out, tier) = reduce_traced(&b, delta, eta);
            assert_eq!(tier, Tier::Double);
            assert_eq!(
                exact_check(&out, delta, eta),
                Check::Reduced,
                "{delta} {eta}"
            );
            assert_eq!(gram_det(&out), gram_det(&b));
        }
    }

    #[test]
    fn fallback_tiers() {
        let mut rng = Rng(0x9999_1234_abcd_0042);
        let iv = |v: &[i64]| -> Vec<Int> { v.iter().map(|&x| Int::from_i64(x)).collect() };
        let dep = vec![iv(&[2, 4, 6]), iv(&[1, 2, 3]), iv(&[0, 1, 1])];
        for b in [
            knapsack(&mut rng, 12, 400),
            random_basis(&mut rng, 9, 1 << 20),
            dep,
        ] {
            let indep = gram_det(&b).is_some();
            #[cfg(feature = "float")]
            let starts = [Tier::Multi, Tier::Exact];
            #[cfg(not(feature = "float"))]
            let starts = [Tier::Exact];
            for start in starts {
                let (out, tier) = reduce_from(&b, 0.99, 0.51, start);
                if !indep {
                    // Generating set: a reduced basis of the generated lattice.
                    assert_eq!(tier, start);
                    assert_eq!(exact_check(&out, 0.99, 0.51), Check::Reduced);
                    assert_eq!(gram_det(&out), gram_det(&b[1..]));
                    continue;
                }
                assert_eq!(tier, start);
                assert_eq!(exact_check(&out, 0.99, 0.51), Check::Reduced);
                assert_eq!(gram_det(&out), gram_det(&b));
            }
        }
    }

    #[test]
    fn interval_check_agrees_with_exact() {
        let mut rng = Rng(0xfeed_f00d_1234_5678);
        let mut decided = 0;
        let mut total = 0;
        for n in 2..=14 {
            for t in 0..8 {
                let b = if t % 2 == 0 {
                    random_basis(&mut rng, n, 1 << 12)
                } else {
                    knapsack(&mut rng, n, 64 + 50 * t as u32)
                };
                if gram_det(&b).is_none() {
                    continue;
                }
                let reduced = lll_reduce_fp(&b);
                // Also a nearly reduced basis: swap two reduced vectors.
                let mut swapped = reduced.clone();
                swapped.swap(0, n - 1);
                for basis in [&b, &reduced, &swapped] {
                    for &(delta, eta) in &[(0.99, 0.51), (0.75, 0.5), (0.99, 0.6)] {
                        let mut st = State::new(basis, false, false);
                        st.discover(n - 1);
                        total += 1;
                        let want = exact_check(basis, delta, eta);
                        if let Some(c) = interval_check(&st.g, delta, eta, false) {
                            decided += 1;
                            assert_eq!(c, want, "n={n} t={t}");
                        }
                        // Every arithmetic must agree when it decides.
                        if let Some(c) = interval_check_in::<f64>(&st.g, delta, eta, (), false) {
                            assert_eq!(c, want, "f64 n={n} t={t}");
                        }
                        if let Some(c) = interval_check_in::<Dpe>(&st.g, delta, eta, (), false) {
                            assert_eq!(c, want, "dpe n={n} t={t}");
                        }
                        #[cfg(feature = "float")]
                        if let Some(c) = interval_check_in::<MpFloat>(&st.g, delta, eta, 100, false)
                        {
                            assert_eq!(c, want, "mp n={n} t={t}");
                        }
                    }
                }
            }
        }
        // The certificate must decide the vast majority of cases.
        assert!(decided * 10 >= total * 8, "decided {decided}/{total}");
    }

    /// The sub-range entry point: the Gram matrix stays exact, the rows outside
    /// the reported range are untouched, the lattice is unchanged, and the rows
    /// `[0, end)` come out `(δ, η)`-reduced. Run with both goals, and with a
    /// prefix that is already reduced (as BKZ calls it).
    #[test]
    fn range_reduces_a_sub_range() {
        let mut rng = Rng(0x5a9e_0001);
        for &(n, start, end) in &[
            (8usize, 0usize, 8usize),
            (10, 3, 8),
            (12, 5, 12),
            (9, 7, 9),
            (5, 5, 5),
        ] {
            for goal in [RangeGoal::BestEffort, RangeGoal::Certified] {
                let input = random_basis(&mut rng, n, 1 << 20);
                // Reduce the prefix first, as the contract asks.
                let mut b = input.clone();
                let head = lll_reduce_fp_with(&b[..start], FP_DEFAULT_DELTA, FP_DEFAULT_ETA);
                b[..start].clone_from_slice(&head);
                let mut g = gram_lower(&b);
                let before = b.clone();
                let det = gram_det(&b).unwrap();
                let moved = lll_range_fp_impl(
                    &mut b,
                    &mut g,
                    start,
                    end,
                    FP_DEFAULT_DELTA,
                    FP_DEFAULT_ETA,
                    goal,
                    false,
                );
                if start == end {
                    assert_eq!(moved, None);
                    assert_eq!(b, before);
                }
                assert_eq!(g, gram_lower(&b), "gram stale: n={n} {start}..{end}");
                assert_eq!(gram_det(&b).unwrap(), det, "lattice changed");
                let (lo, hi) = moved.unwrap_or((end, end));
                for i in (0..lo).chain(hi..n) {
                    assert_eq!(b[i], before[i], "row {i} touched outside {lo}..{hi}");
                }
                // `BestEffort` decides just below the requested δ (its caller
                // is expected to finish with the exact δ), `Certified` proves
                // the requested one.
                let slack = (1.0 - FP_DEFAULT_DELTA) / 16.0;
                let want = match goal {
                    RangeGoal::Certified => FP_DEFAULT_DELTA,
                    RangeGoal::BestEffort => FP_DEFAULT_DELTA - slack,
                };
                assert_eq!(
                    exact_check(&b[..end], want, FP_DEFAULT_ETA),
                    Check::Reduced,
                    "not reduced: n={n} {start}..{end} goal={goal:?}"
                );
                // The rows past `end` keep their value (they are not reduced).
                assert_eq!(b[end..], before[end..]);
            }
        }
    }

    #[test]
    fn gram_dot_mixed_widths_and_cancellation() {
        let mut rng = Rng(0xcdab29e);
        for bits in [1, 17, 63, 64, 65, 127, 256, 512, 767, 768, 769, 1024, 2048] {
            // Include both a carry into the extra limb and total cancellation.
            let full = Int::ONE.mul_2k(bits).sub_u64(1);
            let mut a = vec![full.clone(); 40];
            let mut b = a.clone();
            for i in 0..20 {
                let mut expected = Int::ZERO;
                for (x, y) in a.iter().zip(&b) {
                    expected.addmul(x, y);
                }
                assert_eq!(dot(&a, &b), expected);
                if i == 0 {
                    b[..20].fill(full.neg());
                } else {
                    for (x, y) in a.iter_mut().zip(&mut b) {
                        *x = rng.big(bits as u32);
                        let extra = rng.next() % 5;
                        *y = rng.big((bits + extra) as u32);
                    }
                }
            }
        }
    }

    #[cfg(feature = "parallel-pool")]
    #[test]
    fn pooled_gram_updates_match_exact_rows() {
        let mut rng = Rng(0x15451);
        let b = random_basis(&mut rng, 144, 1500);
        let mut st = State::new(&b, true, true);
        let xs: Vec<_> = (0..99).map(|j| (j, rng.big(91))).collect();
        let mut expected = b[99].clone();
        let mut u = vec![Int::ZERO; 144];
        u[99] = Int::ONE;
        for (j, x) in &xs {
            u[*j] = x.neg();
            for (v, w) in expected.iter_mut().zip(&b[*j]) {
                v.submul(x, w);
            }
        }
        crate::parallel::ThreadPool::new(4).unwrap().install(|| {
            st.discover(143);
            st.sub_combination(99, &xs);
            st.insert(12, 99);
        });
        assert_eq!(st.b[12], expected);
        assert_eq!(st.u.as_ref().unwrap()[12], u);
        assert_eq!(st.g, gram_lower(&st.b));
    }

    #[test]
    fn insert_permutes_gram() {
        let mut rng = Rng(77);
        let b = random_basis(&mut rng, 6, 50);
        let mut st = State::new(&b, false, false);
        st.discover(5);
        st.insert(1, 4);
        for i in 0..6 {
            for j in 0..=i {
                assert_eq!(st.g[i][j], dot(&st.b[i], &st.b[j]));
            }
        }
        assert_eq!(st.b[1], b[4]);
        assert_eq!(st.b[2], b[1]);
        assert_eq!(st.b[5], b[5]);
    }

    fn mat_mul(a: &[Vec<Int>], b: &[Vec<Int>]) -> Vec<Vec<Int>> {
        a.iter()
            .map(|row| {
                let mut out = vec![Int::ZERO; b.first().map_or(0, Vec::len)];
                for (x, br) in row.iter().zip(b) {
                    for (o, y) in out.iter_mut().zip(br) {
                        o.addmul(x, y);
                    }
                }
                out
            })
            .collect()
    }

    /// Checks the transform contract: `u` square unimodular, `u·b = [0; out]`,
    /// `out` independent and `(0.99, 0.51)`-reduced.
    fn assert_transform(b: &[Vec<Int>], out: &[Vec<Int>], u: &[Vec<Int>]) {
        let m = b.len();
        assert_eq!(u.len(), m);
        assert!(u.iter().all(|r| r.len() == m));
        if m > 0 {
            assert_eq!(gram_det(u), Some(Int::ONE), "u must be unimodular");
        }
        let ub = mat_mul(u, b);
        let r = out.len();
        assert!(ub[..m - r].iter().flatten().all(Int::is_zero));
        assert_eq!(&ub[m - r..], out);
        if r > 0 {
            assert_eq!(exact_check(out, 0.99, 0.51), Check::Reduced);
        }
    }

    #[test]
    fn transform_matches_reduction_all_tiers() {
        let mut rng = Rng(0x7a3f_19c2_55e1_0b4d);
        for (n, bits) in [(2usize, 10u32), (6, 40), (10, 120), (14, 200)] {
            let b = knapsack(&mut rng, n, bits);
            for start in [Tier::Double, Tier::Multi, Tier::Exact] {
                let r = reduce(&b, 0.99, 0.51, start, true, false);
                let u = r.u.expect("tracked");
                assert_transform(&b, &r.b, &u);
                assert_eq!(r.b.len(), n);
                // Tracking does not change the reduced basis.
                assert_eq!(reduce(&b, 0.99, 0.51, start, false, false).b, r.b);
            }
            let b = random_basis(&mut rng, n, 1 << 20);
            let (out, u) = lll_reduce_fp_transform(&b);
            assert_transform(&b, &out, &u);
            assert_eq!(out, lll_reduce_fp(&b));
        }
    }

    #[test]
    fn generating_sets() {
        let mut rng = Rng(0x1d2c_3b4a_5968_7786);
        // Random combinations of `rank` random vectors in dimension `dim`, some
        // zero rows and duplicates; big entries force K to be squared.
        for (rank, dim, extra, bits) in [
            (1usize, 1usize, 2usize, 8u32),
            (2, 3, 3, 20),
            (3, 5, 4, 60),
            (5, 5, 1, 64),
            (4, 7, 6, 30),
            (8, 10, 5, 100),
        ] {
            let gens: Vec<Vec<Int>> = (0..rank)
                .map(|_| (0..dim).map(|_| rng.big(bits)).collect())
                .collect();
            let mut b: Vec<Vec<Int>> = gens.clone();
            for _ in 0..extra {
                let c: Vec<Vec<Int>> =
                    vec![(0..rank).map(|_| Int::from_i64(rng.signed(5))).collect()];
                b.push(mat_mul(&c, &gens).remove(0));
            }
            b.push(vec![Int::ZERO; dim]);
            b.push(gens[0].clone());
            // Shuffle deterministically.
            for i in (1..b.len()).rev() {
                let j = (rng.next() % (i as u64 + 1)) as usize;
                b.swap(i, j);
            }
            let (out, u) = lll_reduce_fp_transform(&b);
            assert_eq!(out.len(), rank);
            assert_transform(&b, &out, &u);
            assert_eq!(lll_reduce_fp(&b), out);
        }
        // Independent rows whose relations are huge (Cramer minors): `dim + 1`
        // random generators in dimension `dim`.
        for (dim, bits) in [(4usize, 64u32), (6, 128)] {
            let b: Vec<Vec<Int>> = (0..=dim)
                .map(|_| (0..dim).map(|_| rng.big(bits)).collect())
                .collect();
            let (out, u) = lll_reduce_fp_transform(&b);
            assert_eq!(out.len(), dim);
            assert_transform(&b, &out, &u);
        }
        // Degenerate sizes.
        let iv = |v: &[i64]| -> Vec<Int> { v.iter().map(|&x| Int::from_i64(x)).collect() };
        let (out, u) = lll_reduce_fp_transform(&[iv(&[0, 0, 0])]);
        assert!(out.is_empty());
        assert_eq!(u, vec![iv(&[1])]);
        let (out, u) = lll_reduce_fp_transform(&[]);
        assert!(out.is_empty() && u.is_empty());
        let b = vec![iv(&[0, 0]), iv(&[0, 0]), iv(&[0, 0])];
        let (out, u) = lll_reduce_fp_transform(&b);
        assert!(out.is_empty());
        assert_transform(&b, &out, &u);
    }

    #[test]
    fn rank_residues_match_euclidean_remainders() {
        let prime = Int::from_u64(RANK_PRIME);
        let mut rng = Rng(173451);
        for bits in [0, 1, 61, 62, 64, 65, 122, 127, 128, 129, 512, 4096] {
            for _ in 0..32 {
                let a = rng.big(bits);
                for x in [
                    a.clone(),
                    a.mul(&prime),
                    a.mul(&prime).add(&Int::ONE),
                    Int::ONE.mul_2k(u64::from(bits)).sub(&Int::ONE),
                ] {
                    assert_eq!(rank_residue(&x), x.rem_euclid(&prime).to_u64().unwrap());
                }
            }
        }
    }

    #[test]
    fn rank_panels_handle_late_pivots_and_dependent_rows() {
        let mut rng = Rng(97);
        for n in [15, 16, 17, 31, 32, 33, 128] {
            // The missing odd columns and reversed order force pivots
            // outside a panel. The last two rows add no rank.
            let mut rows: Vec<Vec<Int>> = (0..n)
                .rev()
                .map(|i| {
                    let mut row = vec![Int::ZERO; 2 * n];
                    row[2 * i] = Int::from(-3);
                    for j in i + 1..n {
                        row[2 * j] = rng.big(127);
                    }
                    row
                })
                .collect();
            rows.push(rows[1].clone());
            rows.push(vec![Int::from_u64(RANK_PRIME); 2 * n]);
            assert_eq!(rank_mod_p_impl(&rows, false), n);
            #[cfg(feature = "parallel")]
            assert_eq!(
                crate::parallel::with_threads(4, || rank_mod_p_impl(&rows, true)),
                n
            );
            #[cfg(feature = "parallel-pool")]
            {
                let pool = crate::parallel::ThreadPool::new(4).unwrap();
                assert_eq!(pool.install(|| rank_mod_p_impl(&rows, true)), n);
            }
        }
    }

    #[test]
    fn rank_mod_p_small() {
        let rank_mod_p = |rows: &[Vec<Int>]| rank_mod_p_impl(rows, false);
        let iv = |v: &[i64]| -> Vec<Int> { v.iter().map(|&x| Int::from_i64(x)).collect() };
        assert_eq!(rank_mod_p(&[iv(&[1, 2]), iv(&[2, 4])]), 1);
        assert_eq!(rank_mod_p(&[iv(&[1, 2]), iv(&[2, -4])]), 2);
        assert_eq!(rank_mod_p(&[iv(&[0, 0, 0]), iv(&[0, 0, 5])]), 1);
        assert_eq!(rank_mod_p(&[]), 0);
        let p = Int::from_u64(RANK_PRIME);
        // Dependent modulo the prime only: the fallback still treats it right.
        let b = vec![vec![Int::ONE, Int::ZERO], vec![Int::ZERO, p.clone()]];
        assert_eq!(rank_mod_p(&b), 1);
        let (out, u) = lll_reduce_fp_transform(&b);
        assert_transform(&b, &out, &u);
        assert_eq!(out.len(), 2);
    }
}

#[cfg(all(test, feature = "std"))]
mod bench {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "tier survey; run with --release -- --ignored --nocapture"]
    fn tier_survey() {
        let mut rng = tests_rng();
        for &(n, bits) in &[(100usize, 60u32), (180, 30), (100, 400), (160, 400)] {
            let b: Vec<Vec<Int>> = (0..n)
                .map(|i| {
                    let mut row = vec![Int::ZERO; n + 1];
                    row[i] = Int::ONE;
                    row[n] = (0..bits.div_ceil(64))
                        .fold(Int::ZERO, |a, _| a.mul_2k(64).add(&Int::from_u64(rng())))
                        .mod_2k(u64::from(bits));
                    row
                })
                .collect();
            let t = Instant::now();
            let (out, tier) = reduce_traced(&b, 0.99, 0.51);
            std::println!(
                "knapsack n={n} bits={bits}: {tier:?} {:.1}ms",
                t.elapsed().as_secs_f64() * 1e3
            );
            assert_eq!(exact_check(&out, 0.99, 0.51), Check::Reduced);
        }
    }

    fn tests_rng() -> impl FnMut() -> u64 {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        }
    }

    #[test]
    #[ignore = "profiling breakdown; run with --release -- --ignored --nocapture"]
    fn breakdown() {
        let mut seed = 0x1234_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut big = |bits: u32| {
            let limbs: Vec<u64> = (0..bits.div_ceil(64)).map(|_| next()).collect();
            Int::from_limbs(crate::int::Sign::Positive, &limbs).mod_2k(u64::from(bits))
        };
        let cases: Vec<(&str, usize, u32)> = vec![
            ("knap", 40, 2000),
            ("knap", 80, 10),
            ("knap", 40, 100),
            ("square", 60, 100),
            ("square", 40, 2000),
            ("square", 80, 500),
            ("square", 70, 500),
        ];
        for (kind, n, bits) in cases {
            let b: Vec<Vec<Int>> = if kind == "knap" {
                (0..n)
                    .map(|i| {
                        let mut row = vec![Int::ZERO; n + 1];
                        row[i] = Int::ONE;
                        row[n] = big(bits);
                        row
                    })
                    .collect()
            } else {
                (0..n)
                    .map(|_| (0..n).map(|_| big(bits)).collect())
                    .collect()
            };
            let t = Instant::now();
            let mut st = State::new(&b, false, false);
            let tg = t.elapsed();
            let t = Instant::now();
            let o = if st.max_norm_bits <= F64_GRAM_BITS {
                l2::<f64>(&mut st, 0.99, 0.505, ())
            } else {
                l2::<Dpe>(&mut st, 0.99, 0.505, ())
            };
            let tl = t.elapsed();
            let t = Instant::now();
            let c = exact_check(&st.b, 0.99, 0.51);
            let tc = t.elapsed();
            let t = Instant::now();
            let ci = interval_check(&st.g, 0.99, 0.51, false);
            let cd = interval_check_in::<Dpe>(&st.g, 0.99, 0.51, (), false);
            std::println!("  dpe-interval {cd:?}");
            let ti = t.elapsed();
            std::println!("  interval {:.2}ms {ci:?}", ti.as_secs_f64() * 1e3);
            std::println!(
                "{kind} n={n} bits={bits}: gram {:.1}ms l2 {:.1}ms check {:.1}ms {o:?} {c:?}",
                tg.as_secs_f64() * 1e3,
                tl.as_secs_f64() * 1e3,
                tc.as_secs_f64() * 1e3
            );
        }
    }
}

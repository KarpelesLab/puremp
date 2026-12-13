//! Lattice enumeration (exact SVP / CVP) and block Korkine–Zolotarev (BKZ)
//! reduction.
//!
//! * [`shortest_vector`] finds a shortest nonzero vector of a lattice by
//!   Schnorr–Euchner enumeration over an LLL-reduced basis.
//! * [`closest_vector`] finds a lattice vector closest to a target (Babai's
//!   nearest plane followed by enumeration around it).
//! * [`bkz_reduce`] / [`bkz_reduce_with`] run classic Schnorr–Euchner BKZ: for
//!   every window `[k, k+β)` of the basis, the shortest vector of the projected
//!   block lattice is enumerated and, if it beats `‖b*_k‖²` by the factor `δ`,
//!   inserted at position `k`.
//!
//! The basis and its Gram–Schmidt data are kept **exactly**, in the integral
//! formulation used by [`lll_reduce_delta`](super::lll_reduce_delta) (Gram
//! determinants `d_i` and `λ_{i,j} = d_{j+1}·μ_{i,j}`). Only the enumeration
//! tree search uses `f64` approximations to normalized Gram–Schmidt data.
//! An extreme profile, large coordinates or an uncertain pruning radius
//! trigger exact rational enumeration with arbitrary-precision coefficients.
//! Every candidate the floating-point search produces is re-checked in exact
//! integer arithmetic, so results are always genuine lattice vectors and every
//! "shorter" decision is exact.
//!
//! An inserted block vector `v = Σ xⱼ·bⱼ` has coprime coefficients, so instead
//! of running LLL on a linearly *dependent* generating set (MLLL), the block is
//! transformed by a unimodular matrix with first row `x`. A final unit
//! coefficient permits an exact row addition followed by adjacent swaps.
//! General insertions use extended GCDs.
//!
//! From rank [`FP_LLL_RANK`] on, maintaining large determinants can dominate
//! the work of reducing a new basis. [`Gso`] can also carry the exact integer
//! Gram matrix and hand row sub-ranges to the
//! certified floating-point L² of [`fplll`](super::fplll), which works from
//! that Gram matrix alone; the exact data is re-derived for the rows the
//! floating-point pass changed. Rows beyond the active prefix accumulate
//! pending column updates until that prefix grows. The exact loop finishes
//! the reduction and checks every output condition in exact integers.
//!
//! References: C. P. Schnorr, M. Euchner, *Lattice basis reduction: Improved
//! practical algorithms and solving subset sum problems*, Math. Programming 66
//! (1994); N. Gama, P. Q. Nguyen, O. Regev, *Lattice Enumeration Using Extreme
//! Pruning*, EUROCRYPT 2010 (§2 for the enumeration recurrence); H. Cohen,
//! *A Course in Computational Algebraic Number Theory*, §2.6.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::gram::{bareiss, dot, gram_lower, gram_refresh, gram_schmidt_columns};
use super::{int_size_reduce_tracked, int_swap, integral_gram_schmidt};
use crate::int::Int;
use crate::rational::Rational;

mod cvp;
mod enumeration;
mod exact;
pub use enumeration::{
    EnumerationLimits, EnumerationResult, EnumerationStatus, VectorSearchResult,
    closest_vector_with_limits, shortest_vector_with_limits, vectors_within, vectors_within_with,
};
mod search;
pub use cvp::{CvpPlan, babai_nearest_plane, lattice_contains, lattice_coordinates};
use search::{Scratch, Search};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Parameters for [`bkz_reduce_with`].
///
/// Build with [`BkzParams::new`] and adjust with the `with_*` methods.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BkzParams {
    /// Block size `β` (≥ 2 to do anything beyond LLL; clamped to the rank).
    pub block_size: usize,
    /// Reduction parameter `δ ∈ (1/4, 1]` (default `99/100`): a block vector
    /// is inserted when its projected squared length is below `δ·‖b*_k‖²`.
    /// The inner LLL uses `min(δ, 99/100)`.
    pub delta: Rational,
    /// Maximum number of tours (`None`, the default, runs until a full tour
    /// changes nothing).
    pub max_tours: Option<usize>,
}

impl BkzParams {
    /// BKZ with block size `block_size`, `δ = 99/100` and no tour limit.
    pub fn new(block_size: usize) -> BkzParams {
        BkzParams {
            block_size,
            delta: Rational::new(Int::from_i64(99), Int::from_i64(100)),
            max_tours: None,
        }
    }

    /// Sets the reduction parameter `δ ∈ (1/4, 1]`.
    pub fn with_delta(mut self, delta: Rational) -> BkzParams {
        self.delta = delta;
        self
    }

    /// Caps the number of BKZ tours (early abort).
    pub fn with_max_tours(mut self, max_tours: usize) -> BkzParams {
        self.max_tours = Some(max_tours);
        self
    }
}

/// BKZ-reduces `basis` (rows = vectors) with block size `block_size` and
/// `δ = 99/100`, running tours until one makes no change.
///
/// See [`bkz_reduce_with`] for the full contract.
pub fn bkz_reduce(basis: &[Vec<Int>], block_size: usize) -> Vec<Vec<Int>> {
    bkz_reduce_with(basis, &BkzParams::new(block_size))
}

/// Parallel [`bkz_reduce`] using the current [thread budget](crate::parallel).
#[cfg(feature = "parallel")]
pub fn bkz_reduce_parallel(basis: &[Vec<Int>], block_size: usize) -> Vec<Vec<Int>> {
    bkz_reduce_with_parallel(basis, &BkzParams::new(block_size))
}

/// BKZ-reduces `basis` (rows = vectors, all of equal dimension) with the given
/// [`BkzParams`].
///
/// The result spans the same lattice and is LLL-reduced (with
/// `δ_LLL = min(δ, 99/100)`) and size-reduced. When the run ends because a
/// full tour made no change (always, unless `max_tours` cut it short), it is
/// also `δ`-BKZ-reduced: for every `k`, `δ·‖b*_k‖²` is at most the squared
/// length of the shortest nonzero vector of the block lattice
/// `π_k(L(b_k, …, b_{min(k+β, n)−1}))`. With `β ≥ n` and `δ = 1` this is an
/// HKZ-reduced basis, whose first vector is a shortest vector of the lattice.
/// `β ≤ 1` performs plain LLL.
///
/// **Dependent input** is accepted: the rows are first turned into a basis of
/// the lattice they generate (zero rows dropped), so the output may have fewer
/// rows than the input. An empty or all-zero input returns an empty basis.
///
/// # Panics
///
/// If the rows do not all have the same length, or `δ ∉ (1/4, 1]`.
pub fn bkz_reduce_with(basis: &[Vec<Int>], params: &BkzParams) -> Vec<Vec<Int>> {
    bkz_reduce_inner(basis, params, None, false)
}

/// Parallel [`bkz_reduce_with`] with identical decisions and output.
///
/// Independent Gram products, Gram–Schmidt entries and floating-point LLL
/// work can use the current [thread budget](crate::parallel). Expensive
/// block searches can split into subtrees. Block visits stay in order.
/// Small inputs may run entirely on the caller.
#[cfg(feature = "parallel")]
pub fn bkz_reduce_with_parallel(basis: &[Vec<Int>], params: &BkzParams) -> Vec<Vec<Int>> {
    bkz_reduce_inner(basis, params, None, true)
}

/// Work performed by a BKZ reduction, including initial and final LLL.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BkzStats {
    /// Adjacent row swaps in LLL. Moving a row by k positions counts as k.
    /// Block insertions are counted separately.
    pub swaps: u64,
    /// Trial coefficients in block enumeration, including rejected branches,
    /// retries and parallel scheduling work. Counts may vary with scheduling.
    pub visited_nodes: u64,
    /// Successful block vector insertions.
    pub insertions: u64,
    /// Completed passes over all blocks, including the final unchanged pass.
    pub tours: usize,
}

/// Like [`bkz_reduce_with`], returning reduction statistics alongside the basis.
pub fn bkz_reduce_with_stats(basis: &[Vec<Int>], params: &BkzParams) -> (Vec<Vec<Int>>, BkzStats) {
    let r = reduce(basis, params, None, false, false);
    (r.basis, r.stats)
}

/// Parallel [`bkz_reduce_with_stats`] under the current [thread budget](crate::parallel).
#[cfg(feature = "parallel")]
pub fn bkz_reduce_with_stats_parallel(
    basis: &[Vec<Int>],
    params: &BkzParams,
) -> (Vec<Vec<Int>>, BkzStats) {
    let r = reduce(basis, params, None, true, false);
    (r.basis, r.stats)
}

/// Like [`bkz_reduce`], returning the unimodular transformation as well.
/// See [`bkz_reduce_transform_with`] for the layout on dependent input.
pub fn bkz_reduce_transform(
    basis: &[Vec<Int>],
    block_size: usize,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    bkz_reduce_transform_with(basis, &BkzParams::new(block_size))
}

/// Returns `(reduced, U)` with the same reduced rows as [`bkz_reduce_with`].
/// For m input rows of rank r, U is an m × m unimodular integer matrix.
/// Its product with the input has m − r leading zero rows followed by
/// `reduced`. This includes zero and dependent input rows.
///
/// ```
/// use puremp::{Int, lattice::bkz_reduce_transform};
/// let b = [vec![Int::from(6)], vec![Int::from(4)]];
/// let (r, u) = bkz_reduce_transform(&b, 2);
/// assert_eq!(r.len(), 1);
/// assert_eq!(u[0][0].mul(&b[0][0]).add(&u[0][1].mul(&b[1][0])), Int::ZERO);
/// ```
pub fn bkz_reduce_transform_with(
    basis: &[Vec<Int>],
    params: &BkzParams,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    let r = reduce(basis, params, None, false, true);
    (r.basis, r.transform)
}

/// Parallel [`bkz_reduce_transform`] with identical reduced rows and transformation.
#[cfg(feature = "parallel")]
pub fn bkz_reduce_transform_parallel(
    basis: &[Vec<Int>],
    block_size: usize,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    bkz_reduce_transform_with_parallel(basis, &BkzParams::new(block_size))
}

/// Parallel [`bkz_reduce_transform_with`] under the current [thread budget](crate::parallel).
#[cfg(feature = "parallel")]
pub fn bkz_reduce_transform_with_parallel(
    basis: &[Vec<Int>],
    params: &BkzParams,
) -> (Vec<Vec<Int>>, Vec<Vec<Int>>) {
    let r = reduce(basis, params, None, true, true);
    (r.basis, r.transform)
}

#[derive(Default)]
struct Reduction {
    basis: Vec<Vec<Int>>,
    transform: Vec<Vec<Int>>,
    stats: BkzStats,
}

/// The tests can force either inner LLL on small, exactly verifiable inputs.
fn bkz_reduce_inner(
    basis: &[Vec<Int>],
    params: &BkzParams,
    fp: Option<bool>,
    parallel: bool,
) -> Vec<Vec<Int>> {
    reduce(basis, params, fp, parallel, false).basis
}

fn reduce(
    basis: &[Vec<Int>],
    params: &BkzParams,
    fp: Option<bool>,
    parallel: bool,
    track: bool,
) -> Reduction {
    let quarter = Rational::new(Int::ONE, Int::from_i64(4));
    assert!(
        params.delta > quarter && params.delta <= Rational::ONE,
        "bkz_reduce: delta must lie in (1/4, 1]"
    );
    let mut result = Reduction::default();
    let mut u = track.then(Vec::new);
    let rows = independent_tracked(
        basis,
        parallel,
        &mut u,
        &mut result.transform,
        &mut result.stats.swaps,
    );
    // The pre-reduction goes by rank alone: whatever the inner LLL ends up
    // doing, building the exact Gram–Schmidt data of an unreduced basis is
    // expensive (see `fp_prereduce`).
    let pre = fp.unwrap_or(rows.len() >= FP_LLL_RANK);
    let rows = if pre && rows.len() >= 2 {
        super::fplll::pre_reduce(
            &rows,
            FP_DELTA,
            FP_ETA,
            parallel,
            &mut u,
            &mut result.stats.swaps,
        )
    } else {
        rows
    };
    let Some(mut g) = Gso::new_impl(rows, fp, parallel) else {
        return result;
    };
    g.u = u;
    g.stats = result.stats;
    let n = g.n();
    let bkz = Delta::new(&params.delta);
    let lll = bkz.capped();
    g.lll(0, n, &lll);
    let beta = params.block_size.min(n);
    if beta >= 2 {
        g.bkz_tours(beta, &bkz, &lll, params.max_tours);
    }
    g.lll(0, n, &lll); // final full size-reduction of the trailing rows
    result.basis = g.b;
    result.stats = g.stats;
    if let Some(u) = g.u {
        if result.transform.is_empty() {
            result.transform = u;
        } else {
            result.transform.extend(u);
        }
    }
    result
}

/// Returns a shortest nonzero vector of the lattice generated by the rows of
/// `basis`, or `None` if that lattice is `{0}` (empty or all-zero input).
///
/// The basis is LLL-reduced (and, from rank 30 on, BKZ-20 preprocessed), then
/// searched exhaustively by Schnorr–Euchner enumeration with the radius shrunk
/// to the best vector found so far. Dependent rows are allowed.
///
/// **Guarantee.** The returned vector is always a nonzero lattice vector, and
/// each improvement is decided by exact integer comparison of squared norms.
/// The tree search itself runs in `f64` over Gram–Schmidt data rounded from
/// exact values, with its pruning radius inflated by a relative margin of
/// `10⁻⁶`. If the profile, coordinates or accumulated error cannot be
/// handled within the search limits, enumeration restarts with exact
/// rationals and arbitrary-precision integer coordinates. Running time
/// is exponential in the rank.
///
/// # Panics
///
/// If the rows do not all have the same length.
pub fn shortest_vector(basis: &[Vec<Int>]) -> Option<Vec<Int>> {
    shortest_vector_impl(basis, false)
}

/// Parallel [`shortest_vector`] with the same result under the current
/// [thread budget](crate::parallel). Small inputs can run entirely on the caller.
#[cfg(feature = "parallel")]
pub fn shortest_vector_parallel(basis: &[Vec<Int>]) -> Option<Vec<Int>> {
    shortest_vector_impl(basis, true)
}

fn reduced_basis(basis: &[Vec<Int>], parallel: bool) -> Option<Gso> {
    let rows = independent_basis_impl(basis, parallel);
    let fp = rows.len() >= FP_LLL_RANK;
    let mut g = Gso::new_impl(fp_prereduce(rows, fp, parallel), None, parallel)?;
    g.lll(0, g.n(), &Delta::new(&BkzParams::new(0).delta));
    Some(g)
}

fn shortest_vector_impl(basis: &[Vec<Int>], parallel: bool) -> Option<Vec<Int>> {
    let mut g = reduced_basis(basis, parallel)?;
    let n = g.n();
    let lll = Delta::new(&BkzParams::new(0).delta);
    if n >= SVP_PREPROCESS_RANK {
        g.bkz_tours(SVP_PREPROCESS_BLOCK, &lll, &lll, Some(8));
        g.lll(0, n, &lll);
    }
    Some(g.svp())
}

/// Returns a vector of the lattice generated by the rows of `basis` that is
/// closest (in Euclidean norm) to `target`. The target may lie outside the
/// lattice's span; only its distance matters. Ties are broken arbitrarily.
///
/// Babai's nearest-plane vector over an LLL-reduced basis seeds the search,
/// then Schnorr–Euchner enumeration around the target finds the exact closest
/// vector, with the same exact-verification guarantee as [`shortest_vector`].
/// Dependent rows are allowed; for an empty or all-zero basis the zero vector
/// is returned. Running time is exponential in the rank.
///
/// # Panics
///
/// If the rows and `target` do not all have the same length.
pub fn closest_vector(basis: &[Vec<Int>], target: &[Int]) -> Vec<Int> {
    cvp::closest_once(basis, target, false)
}

/// Parallel [`closest_vector`] using the current [thread budget](crate::parallel).
/// Use [`CvpPlan::closest_vectors_parallel`] for multiple targets on one basis.
#[cfg(feature = "parallel")]
pub fn closest_vector_parallel(basis: &[Vec<Int>], target: &[Int]) -> Vec<Int> {
    cvp::closest_once(basis, target, true)
}

// ---------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------

/// Rank from which [`Gso::lll`] delegates the bulk of the work to the
/// certified floating-point L² (and [`Gso`] therefore keeps an exact Gram
/// matrix). Below it the exact integral LLL is at least as fast: the Gram
/// determinants it carries are still small, while the floating-point algorithm
/// pays for its Gram matrix, its Cholesky factor and its certificate.
const FP_LLL_RANK: usize = 24;
/// Lovász parameter of the floating-point sub-range calls. The exact pass that
/// follows enforces the caller's own `δ ≤ 99/100`, so this only has to be at
/// least as strong.
const FP_DELTA: f64 = 0.99;
/// Size-reduction parameter of the floating-point sub-range calls (the exact
/// pass that follows tightens `|μ| ≤ η` to `|μ| ≤ 1/2`).
const FP_ETA: f64 = 0.51;
/// Smallest average size of the exact Gram–Schmidt data, in bits per row, for
/// which [`Gso::lll`] delegates: `log₂ d_n / n`, where `d_n = det(B·Bᵀ)` is the
/// largest integer the exact algorithm carries.
///
/// Those integers are what the floating-point route avoids, so it only pays
/// when they are large. Measured on knapsack lattices, whose volume — and
/// therefore whose `d_i` — stays small (5–6 bits a row at ranks 25–41): the
/// exact algorithm is the faster one there, by up to 2× at `β ≥ 30`. The exact
/// data of a Goldstein–Mayer basis is 20 bits a row at rank 50 and 40 at rank
/// 70, where the floating-point route wins 1.3–5×.
const FP_GSO_BITS_PER_ROW: u64 = 10;
/// Rank from which [`shortest_vector`] BKZ-preprocesses before enumerating.
const SVP_PREPROCESS_RANK: usize = 30;
/// Block size of that preprocessing.
const SVP_PREPROCESS_BLOCK: usize = 20;
/// Relative safety margin on `f64` enumeration radii.
const F64_MARGIN: f64 = 1e-6;
/// Largest normalized `‖b*_i‖²` for the `f64` search. Use exact rationals for
/// larger values so an underestimated norm cannot shrink the search radius.
const F64_NORM_CAP: f64 = 3.273390607896142e150; // 2^500
/// Below this normalized `‖b*_i‖²` (or above [`F64_COORD_MAX`] in a
/// coefficient), the enumeration switches to exact rationals.
const F64_NORM_MIN: f64 = 1.4708983551653345e-271; // 2^-900
const F64_COORD_MAX: f64 = 1_099_511_627_776.0; // 2^40

/// `δ = num/den` with `den > 0`.
pub(super) struct Delta {
    num: Int,
    den: Int,
}

impl Delta {
    pub(super) fn new(r: &Rational) -> Delta {
        Delta {
            num: r.numerator().clone(),
            den: r.denominator().clone(),
        }
    }

    /// `min(δ, 99/100)`, the δ used for the inner LLL calls.
    pub(super) fn capped(&self) -> Delta {
        let cap = Delta {
            num: Int::from_i64(99),
            den: Int::from_i64(100),
        };
        if self.num.mul(&cap.den) > cap.num.mul(&self.den) {
            cap
        } else {
            Delta {
                num: self.num.clone(),
                den: self.den.clone(),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact integral Gram–Schmidt state
// ---------------------------------------------------------------------------

/// A basis together with its exact integral Gram–Schmidt data
/// (`d[0..=n]`, `lam[i][j]` for `j < i`; see the parent module).
///
/// [`Gso::lll`] keeps the active prefix exact. The tail is refreshed on
/// demand in row order so both inputs of each Bareiss step are current.
pub(super) struct Gso {
    u: Option<Vec<Vec<Int>>>,
    stats: BkzStats,
    pub(super) b: Vec<Vec<Int>>,
    parallel: bool,
    d: Vec<Int>,
    lam: Vec<Vec<Int>>,
    /// Rows below this index are current. The others carry at most one
    /// pending interval each, merging overlapping windows of a BKZ tour.
    ready: usize,
    /// Column `r` in row `r` denotes the determinant `d[r+1]`.
    pending: Vec<core::ops::Range<usize>>,
    /// Lower triangle of the exact Gram matrix `⟨b_i, b_j⟩`, kept up to date
    /// alongside `b` — the source of truth of the floating-point LLL, and
    /// empty when it is not in use (below [`FP_LLL_RANK`], where the exact
    /// integral LLL is cheaper and needs no Gram matrix).
    gram: Vec<Vec<Int>>,
}

/// Scratch for a tour. In adjacent unchanged windows the overlapping
/// triangle of μ values is identical. The normalized lengths depend on
/// the first row of each window and are always recomputed.
#[derive(Default)]
struct Block {
    mu: Vec<Vec<f64>>,
    bn: Vec<f64>,
    search: Scratch,
    valid: bool,
}

impl Block {
    fn update(&mut self, g: &Gso, k: usize, h: usize) -> Option<()> {
        let (d, lam) = g.exact(h);
        let m = h - k;
        let reused = if core::mem::take(&mut self.valid) {
            self.mu[..self.bn.len()].rotate_left(1);
            self.bn.len() - 1
        } else {
            0
        };
        self.bn.clear();
        if self.mu.len() < m {
            self.mu.resize_with(m, Vec::new);
        }
        for i in 0..m {
            let r = i + k;
            self.bn.push(if i == 0 {
                1.0
            } else {
                f64::from_norm_ratio(&d[r + 1].mul(&d[k]), &d[r].mul(&d[k + 1]))?
            });
            let row = &mut self.mu[i];
            if i < reused {
                row.remove(0);
            } else {
                row.clear();
                for j in k..r {
                    row.push(f64::from_coord_ratio(&lam[r][j], &d[j + 1])?);
                }
            }
        }
        self.valid = true;
        Some(())
    }
}

impl Gso {
    /// `None` for an empty or linearly dependent basis.
    pub(super) fn new(b: Vec<Vec<Int>>) -> Option<Gso> {
        Gso::new_impl(b, None, false)
    }

    #[cfg(test)]
    fn new_with(b: Vec<Vec<Int>>, fp: Option<bool>) -> Option<Gso> {
        Gso::new_impl(b, fp, false)
    }

    /// [`Gso::new`] with [`Gso::lll`]'s delegation to the floating-point L²
    /// (which needs the exact Gram matrix) forced on or off; `None` decides by
    /// rank and by the size of the exact data, the two things that make the
    /// exact algorithm expensive.
    fn new_impl(b: Vec<Vec<Int>>, fp: Option<bool>, parallel: bool) -> Option<Gso> {
        if b.is_empty() {
            return None;
        }
        let n = b.len();
        // If the floating-point loop may run, build the Gram matrix just
        // once. Its final determinant decides whether to keep it for tours.
        let gram = if fp.unwrap_or(n >= FP_LLL_RANK) {
            gram_lower(&b, parallel)
        } else {
            Vec::new()
        };
        let (d, lam) = if gram.is_empty() {
            integral_gram_schmidt(&b)?
        } else {
            gram_schmidt_columns(&gram, parallel)?
        };
        let fp = fp.unwrap_or_else(|| {
            n >= FP_LLL_RANK && u64::from(d[n].bit_len()) >= FP_GSO_BITS_PER_ROW * n as u64
        });
        Some(Gso {
            u: None,
            stats: BkzStats::default(),
            b,
            parallel,
            d,
            lam,
            gram: if fp { gram } else { Vec::new() },
            ready: n,
            pending: vec![0..0; n],
        })
    }

    pub(super) fn n(&self) -> usize {
        self.b.len()
    }

    /// LLL-reduces the rows `[0, end)`, assuming `[0, start)` already are.
    /// Column updates past `end` may be deferred to a later window.
    ///
    /// From rank [`FP_LLL_RANK`] on, the bulk of the work is done by the
    /// certified floating-point L² on the same row sub-range
    /// ([`lll_range_fp`](super::fplll::lll_range_fp)), which never forms the
    /// Gram determinants `d_i` — the integers that make the exact algorithm
    /// expensive. The exact data is then re-derived for the rows it changed and
    /// the exact loop below finishes the job, so the contract (an exactly
    /// `δ`-LLL-reduced, `|μ| ≤ 1/2` prefix with exact `d`/`λ`) is unchanged;
    /// only *which* reduced basis comes out may differ. Returns `true` if either
    /// pass changed any rows.
    pub(super) fn lll(&mut self, start: usize, end: usize, delta: &Delta) -> bool {
        let mut from = start;
        let mut changed = false;
        if !self.gram.is_empty()
            && start + 2 <= end
            && let Some((lo, hi)) = super::fplll::lll_range_fp(
                &mut self.b,
                &mut self.gram,
                &mut self.u,
                &mut self.stats.swaps,
                start,
                end,
                FP_DELTA,
                FP_ETA,
                super::fplll::RangeGoal::BestEffort,
                self.parallel,
            )
        {
            self.invalidate(lo, hi);
            from = from.min(lo); // a swap cascade may have reached below `start`
            changed = true;
        }
        if let Some((lo, hi)) = self.lll_exact(from, end, delta) {
            if !self.gram.is_empty() {
                gram_refresh(&mut self.gram, &self.b, lo, hi, self.parallel);
            }
            changed = true;
        }
        changed
    }

    /// The exact integral LLL loop (Cohen §2.6.3) over the rows `[start, end)`,
    /// returning the range `[lowest, highest)` of rows it changed.
    fn lll_exact(&mut self, start: usize, end: usize, delta: &Delta) -> Option<(usize, usize)> {
        self.ensure_prefix(end);
        // An integral swap can update already-current rows much more
        // cheaply than re-deriving their columns by Bareiss division.
        // Keep deferring the tail that is already pending.
        let n = self.ready;
        let (mut lo, mut hi) = (usize::MAX, 0);
        let mut k = start.max(1);
        while k < end {
            if int_size_reduce_tracked(
                &mut self.b,
                self.u.as_deref_mut(),
                &mut self.lam,
                &self.d,
                k,
                k - 1,
            ) {
                (lo, hi) = (lo.min(k), hi.max(k + 1));
            }
            let lamkk = &self.lam[k][k - 1];
            let lhs = delta
                .den
                .mul(&self.d[k + 1].mul(&self.d[k - 1]).add(&lamkk.mul(lamkk)));
            let rhs = delta.num.mul(&self.d[k].mul(&self.d[k]));
            if lhs.cmp(&rhs) != Ordering::Less {
                for l in (0..k - 1).rev() {
                    if int_size_reduce_tracked(
                        &mut self.b,
                        self.u.as_deref_mut(),
                        &mut self.lam,
                        &self.d,
                        k,
                        l,
                    ) {
                        (lo, hi) = (lo.min(k), hi.max(k + 1));
                    }
                }
                k += 1;
            } else {
                self.stats.swaps = self.stats.swaps.saturating_add(1);
                if let Some(u) = &mut self.u {
                    u.swap(k, k - 1);
                }
                int_swap(&mut self.b, &mut self.lam, &mut self.d, k, n, self.parallel);
                self.defer_columns(n, k - 1, k + 1);
                (lo, hi) = (lo.min(k - 1), hi.max(k + 1));
                k = (k - 1).max(1);
            }
        }
        (lo != usize::MAX).then_some((lo, hi))
    }

    /// Replacing rows `[k, h)` by a unimodular combination, possibly also
    /// adding earlier rows, preserves every prefix lattice from `h` onward.
    /// Thus later rows retain their determinants and all λ outside `[k, h)`.
    fn invalidate(&mut self, k: usize, h: usize) {
        self.ready = self.ready.min(k);
        for (r, cols) in self.pending[..h].iter_mut().enumerate().skip(k) {
            *cols = 0..r + 1;
        }
        self.defer_columns(h, k, h);
    }

    fn defer_columns(&mut self, start: usize, k: usize, h: usize) {
        self.ready = self.ready.min(start);
        for cols in &mut self.pending[start..] {
            if cols.start == cols.end {
                *cols = k..h;
            } else {
                cols.start = cols.start.min(k);
                cols.end = cols.end.max(h);
            }
        }
    }

    /// A block rewrite typically invalidates entire rows of λ. Columns
    /// preceding the block depend only on unchanged pivot rows, so rebuild
    /// them independently for each affected row before advancing the block.
    #[cfg(feature = "parallel")]
    fn refresh_leading_columns(&mut self, end: usize) {
        let k = self.ready;
        if k < 2 || end <= k + 1 || !self.parallel || self.gram.is_empty() {
            return;
        }
        let pending = &self.pending[k..end];
        // A completely invalidated row needs k(k−1)/2 Bareiss steps.
        // Count actual prefixes, including partially deferred updates.
        let mut steps = 0usize;
        let mut active = 0;
        for cols in pending {
            let last = cols.end.min(k);
            if cols.start < last {
                let weight = (last - cols.start).saturating_mul(cols.start + last - 1) / 2;
                steps = steps.saturating_add(weight);
                active += 1;
            }
        }
        let limbs = (self.d[k].bit_len() as usize).div_ceil(64);
        let grain: usize = if crate::parallel::pooled() {
            16384
        } else {
            65536
        };
        let count = crate::parallel::workers(steps.saturating_mul(limbs), grain).min(active);
        if count < 2 {
            return;
        }
        let (top, rows) = self.lam[..end].split_at_mut(k);
        let chunk = rows.len().div_ceil(count);
        crate::parallel::for_each_chunk_mut(rows, chunk, |i, part| {
            for (r, row) in part.iter_mut().enumerate() {
                let offset = i * chunk + r;
                let cols = &pending[offset];
                for j in cols.start..cols.end.min(k) {
                    let dot = self.gram[k + offset][j].clone();
                    row[j] = bareiss(dot, &self.d, &row[..j], &top[j][..j]);
                }
            }
        });
        for cols in &mut self.pending[k..end] {
            cols.start = cols.start.max(k.min(cols.end));
        }
    }

    /// Bring all rows before `end` up to date, strictly in dependency order:
    /// λ[r][j] needs the earlier columns of row r and the earlier row j.
    /// A row hit by several sliding windows pays for the covering interval once.
    pub(super) fn ensure_prefix(&mut self, end: usize) {
        #[cfg(feature = "parallel")]
        self.refresh_leading_columns(end);
        for r in self.ready..end {
            for j in core::mem::take(&mut self.pending[r]) {
                let dot = if self.gram.is_empty() {
                    dot(&self.b[r], &self.b[j])
                } else {
                    self.gram[r][j].clone()
                };
                let u = bareiss(dot, &self.d, &self.lam[r][..j], &self.lam[j][..j]);
                if j < r {
                    self.lam[r][j] = u;
                } else {
                    debug_assert!(!u.is_zero());
                    self.d[r + 1] = u;
                }
            }
        }
        self.ready = self.ready.max(end);
    }

    /// Only expose a refreshed prefix to immutable readers such as the
    /// sieve and its exact change-of-basis checks.
    pub(super) fn exact(&self, end: usize) -> (&[Int], &[Vec<Int>]) {
        assert!(end <= self.ready, "Gram–Schmidt prefix needs refreshing");
        (&self.d[..=end], &self.lam[..end])
    }

    /// `Σ xⱼ·b_{k+j}`.
    pub(super) fn combine<T: Clone + Into<Int>>(&self, k: usize, x: &[T]) -> Vec<Int> {
        let mut v = vec![Int::ZERO; self.b[0].len()];
        for (j, xj) in x.iter().enumerate() {
            let c: Int = xj.clone().into();
            if !c.is_zero() {
                for (vt, bt) in v.iter_mut().zip(&self.b[k + j]) {
                    vt.addmul(&c, bt);
                }
            }
        }
        v
    }

    /// Whether `‖π_k(Σ xⱼ·b_{k+j})‖² < δ·‖b*_k‖²`, decided exactly:
    /// `‖π_k(v)‖² = Σ_{i≥k} Λᵢ²/(dᵢ·d_{i+1})` with
    /// `Λᵢ = Σ_{j≥i} xⱼ·λ_{j,i}` (`λ_{i,i} = d_{i+1}`).
    pub(super) fn projected_below(&self, k: usize, x: &[i64], delta: &Delta) -> bool {
        self.projected_numerator(k, x).mul(&delta.den) < delta.num.mul(&self.d[k + 1])
    }

    /// The integer `d[k] · ‖π_k(v)‖²`. At each level i this is the Gram
    /// determinant of (b_0, …, b_{i-1}, v). Adding Λ_i²/(d_i·d_{i+1})
    /// to the partial norm therefore needs only one exact division, with
    /// no rational normalization or GCDs.
    fn projected_numerator(&self, k: usize, x: &[i64]) -> Int {
        let h = k + x.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
        let (d, lam) = self.exact(h);
        let mut sum = Int::ZERO;
        for i in (k..h).rev() {
            let mut big = Int::from_i64(x[i - k]).mul(&d[i + 1]);
            for j in i + 1..h {
                if x[j - k] != 0 {
                    big.addmul(&Int::from_i64(x[j - k]), &lam[j][i]);
                }
            }
            sum = sum.mul(&d[i]);
            sum.addmul(&big, &big);
            sum = sum.div_exact(&d[i + 1]);
        }
        sum
    }

    /// Replaces the block `[k, k+len(x))` by a basis of the same block lattice
    /// whose first vector is `Σ xⱼ·b_{k+j}` (divided by `gcd(x)`), via
    /// extended-GCD row operations (unimodular), and refreshes the GSO data.
    pub(super) fn insert<T: Clone + Into<Int>>(&mut self, k: usize, x: &[T]) {
        let h = self.insert_rows(k, x);
        self.invalidate(k, h);
        self.ensure_prefix(self.n());
    }

    /// [`Gso::insert`] immediately followed by an LLL of the rows `[k, end)`,
    /// re-deriving the exact Gram–Schmidt data **once** instead of twice: the
    /// floating-point LLL reduces the freshly inserted block from the exact
    /// Gram matrix alone, so the data the insertion invalidated need not be
    /// rebuilt before it runs.
    pub(super) fn insert_and_lll<T: Clone + Into<Int>>(
        &mut self,
        k: usize,
        x: &[T],
        end: usize,
        delta: &Delta,
    ) {
        if self.gram.is_empty() {
            self.insert(k, x);
            self.lll_exact(k, end, delta);
            return;
        }
        let h = self.insert_rows(k, x);
        let (mut lo, mut hi) = (k, h);
        if let Some((flo, fhi)) = super::fplll::lll_range_fp(
            &mut self.b,
            &mut self.gram,
            &mut self.u,
            &mut self.stats.swaps,
            k,
            end,
            FP_DELTA,
            FP_ETA,
            super::fplll::RangeGoal::BestEffort,
            self.parallel,
        ) {
            (lo, hi) = (lo.min(flo), hi.max(fhi));
        }
        self.invalidate(lo, hi);
        if let Some((elo, ehi)) = self.lll_exact(lo, end, delta) {
            gram_refresh(&mut self.gram, &self.b, elo, ehi, self.parallel);
        }
    }

    /// The unimodular block rewrite of [`Gso::insert`], without re-deriving
    /// the exact Gram–Schmidt data (the Gram matrix is kept up to date).
    /// Returns one past the last row it changed: the rows above the support of
    /// `x` keep their value, and so does their Gram–Schmidt data.
    fn insert_rows<T: Clone + Into<Int>>(&mut self, k: usize, x: &[T]) -> usize {
        let mut x: Vec<Int> = x.iter().cloned().map(Into::into).collect();
        let h = k
            + 1
            + x.iter()
                .rposition(|v| !v.is_zero())
                .expect("nonzero vector");
        let p = x.iter().position(|v| !v.is_zero()).unwrap();
        let mut gcd = x[p].abs();
        for v in &x[p + 1..] {
            if gcd.is_one() {
                break;
            }
            gcd = gcd.gcd(v);
        }
        if !gcd.is_one() {
            for v in &mut x[p..] {
                *v = v.div_exact(&gcd);
            }
        }
        for j in p + 1..x.len() {
            if x[j].is_zero() {
                continue;
            }
            let (a, c) = (&x[p], &x[j]);
            let (g, si, t) = a.extended_gcd(c);
            // [new_p; new_j] = [[a/g, c/g], [−t, s]]·[b_p; b_j], determinant 1.
            let (ag, cg) = (a.div_exact(&g), c.div_exact(&g));
            let ti = t.neg();
            for rows in core::iter::once(&mut self.b).chain(self.u.iter_mut()) {
                let (bp, bj) = (&rows[k + p], &rows[k + j]);
                let mut np = Vec::with_capacity(bp.len());
                let mut nj = Vec::with_capacity(bp.len());
                for (u, w) in bp.iter().zip(bj) {
                    let mut e = ag.mul(u);
                    e.addmul(&cg, w);
                    np.push(e);
                    let mut f = ti.mul(u);
                    f.addmul(&si, w);
                    nj.push(f);
                }
                rows[k + p] = np;
                rows[k + j] = nj;
            }
            x[p] = g;
        }
        debug_assert!(x[p].abs().is_one());
        for rows in core::iter::once(&mut self.b).chain(self.u.iter_mut()) {
            if x[p].is_negative() {
                for e in &mut rows[k + p] {
                    *e = e.neg();
                }
            }
            rows[k..=k + p].rotate_right(1);
        }
        if !self.gram.is_empty() {
            gram_refresh(&mut self.gram, &self.b, k, h, self.parallel);
        }
        h
    }

    /// If the last active coefficient is one, the combination can replace
    /// that row using only additions of earlier rows. Its orthogonal component
    /// stays unchanged, so only its own λ row changes. Move it into position
    /// by exact adjacent swaps and keep the remaining columns up to date.
    fn insert_block(&mut self, k: usize, x: &[Int], end: usize, delta: &Delta) {
        let last = x
            .iter()
            .rposition(|v| !v.is_zero())
            .expect("nonzero vector");
        if !x[last].is_one() {
            self.insert_and_lll(k, x, end, delta);
            return;
        }
        let r = k + last;
        self.ensure_prefix(end);
        let (prefix, rows) = self.b.split_at_mut(r);
        let (top, lam) = self.lam.split_at_mut(r);
        for (j, coeff) in x[..last].iter().enumerate() {
            if coeff.is_zero() {
                continue;
            }
            let j = j + k;
            for (v, b) in rows[0].iter_mut().zip(&prefix[j]) {
                v.addmul(coeff, b);
            }
            if let Some(u) = &mut self.u {
                let (top, dest) = u.split_at_mut(r);
                for (v, b) in dest[0].iter_mut().zip(&top[j]) {
                    v.addmul(coeff, b);
                }
            }
            for (a, b) in lam[0][..j].iter_mut().zip(&top[j]) {
                a.addmul(coeff, b);
            }
            lam[0][j].addmul(coeff, &self.d[j + 1]);
        }
        if let Some(u) = &mut self.u {
            u[k..=r].rotate_right(1);
        }
        for j in (k + 1..=r).rev() {
            int_swap(
                &mut self.b,
                &mut self.lam,
                &mut self.d,
                j,
                self.ready,
                self.parallel,
            );
        }
        self.defer_columns(self.ready, k, r + 1);
        let (mut lo, mut hi) = (k, r + 1);
        if let Some((a, b)) = self.lll_exact(k, end, delta) {
            lo = lo.min(a);
            hi = hi.max(b);
        }
        if !self.gram.is_empty() {
            gram_refresh(&mut self.gram, &self.b, lo, hi, self.parallel);
        }
    }

    /// Classic Schnorr–Euchner BKZ tours over the whole basis, which must be
    /// LLL-reduced on entry.
    fn bkz_tours(&mut self, beta: usize, bkz: &Delta, lll: &Delta, max_tours: Option<usize>) {
        let n = self.n();
        let mut block = Block::default();
        let mut tours = 0usize;
        while max_tours.is_none_or(|t| tours < t) {
            tours += 1;
            // A complete tour finishes with a fully reduced prefix. Only
            // insertions can expose a row needing reduction on the next step.
            let mut reduced = n;
            let mut changed = false;
            block.valid = false;
            for k in 0..n - 1 {
                let h = (k + beta).min(n);
                if reduced < h {
                    if self.lll(reduced, h, lll) {
                        block.valid = false;
                        changed = true;
                    }
                    reduced = h;
                }
                if let Some(x) = self.block_svp(k, h, bkz, &mut block) {
                    self.stats.insertions = self.stats.insertions.saturating_add(1);
                    self.insert_block(k, &x, h, lll);
                    reduced = h;
                    block.valid = false;
                    changed = true;
                }
            }
            self.stats.tours += 1;
            if !changed {
                break;
            }
        }
    }

    /// Enumerates the block `[k, h)` for a projected vector shorter than
    /// `δ·‖b*_k‖²`, returning the coefficients of the shortest one found.
    fn block_svp(
        &mut self,
        k: usize,
        h: usize,
        delta: &Delta,
        block: &mut Block,
    ) -> Option<Vec<Int>> {
        if block.update(self, k, h).is_some() {
            let search = Search {
                mu: &block.mu,
                bn: &block.bn,
                target: None,
            };
            let bound = ratio_f64(&delta.num, &delta.den);
            let found = search.run(bound, &mut block.search, self.parallel, |x| {
                if x[1..].iter().all(|&c| c == 0) {
                    return None; // A multiple of b_k cannot improve a δ ≤ 1 bound.
                }
                let norm = self.projected_numerator(k, x);
                (norm.mul(&delta.den) < delta.num.mul(&self.d[k + 1])).then_some(norm)
            });
            self.stats.visited_nodes = self
                .stats
                .visited_nodes
                .saturating_add(block.search.visited_nodes);
            if let Ok(best) = found {
                return best;
            }
        }
        let (mu, bn, _) = self.block_data::<Rational>(k, h, None).unwrap();
        let bound = Rational::new(delta.num.clone(), delta.den.clone());
        exact::enumerate_counted(&mu, &bn, None, bound, &mut self.stats.visited_nodes)
    }

    /// Enumeration data of block `[k, h)`: in-block `μ`, `‖b*_i‖²/‖b*_k‖²`
    /// and (for CVP) the target's coordinates `λ_t[i]/d_{i+1}`. `None` when
    /// `T` cannot represent it faithfully (only possible for `f64`).
    #[allow(clippy::type_complexity)]
    fn block_data<T: Scalar>(
        &self,
        k: usize,
        h: usize,
        target: Option<&[Int]>,
    ) -> Option<(Vec<Vec<T>>, Vec<T>, Vec<T>)> {
        let m = h - k;
        let (d, lam) = self.exact(h);
        let mut mu = Vec::with_capacity(m);
        let mut bn = Vec::with_capacity(m);
        for i in 0..m {
            let r = k + i;
            let bi = if i == 0 {
                T::from_i64(1)
            } else {
                T::from_norm_ratio(&d[r + 1].mul(&d[k]), &d[r].mul(&d[k + 1]))?
            };
            bn.push(bi);
            mu.push(
                (0..i)
                    .map(|j| T::from_coord_ratio(&lam[r][k + j], &d[k + j + 1]))
                    .collect::<Option<Vec<T>>>()?,
            );
        }
        let t = match target {
            Some(lt) => (0..m)
                .map(|i| T::from_coord_ratio(&lt[k + i], &d[k + i + 1]))
                .collect::<Option<Vec<T>>>()?,
            None => Vec::new(),
        };
        Some((mu, bn, t))
    }

    /// Exact SVP over the whole (LLL-reduced) basis.
    fn svp(&self) -> Vec<Int> {
        self.svp_below(&self.d[1], self.b[0].clone(), self.parallel)
    }

    /// A sieve may already have found a tighter starting radius than ‖b₀‖².
    pub(super) fn svp_below(&self, radius2: &Int, seed: Vec<Int>, parallel: bool) -> Vec<Int> {
        let n = self.n();
        let result = self.block_data::<f64>(0, n, None).and_then(|(mu, bn, _)| {
            let search = Search {
                mu: &mu,
                bn: &bn,
                target: None,
            };
            search
                .run(
                    ratio_f64(radius2, &self.d[1]),
                    &mut Scratch::default(),
                    parallel,
                    |x| {
                        let norm = sq_norm(&self.combine(0, x));
                        (&norm < radius2).then_some(norm)
                    },
                )
                .ok()
        });
        let best = result.unwrap_or_else(|| {
            let (mu, bn, _) = self.block_data::<Rational>(0, n, None).unwrap();
            let bound = Rational::new(radius2.clone(), self.d[1].clone());
            exact::enumerate(&mu, &bn, None, bound)
        });
        best.map_or(seed, |x| self.combine(0, &x))
    }
}

pub(super) fn sq_norm(v: &[Int]) -> Int {
    dot(v, v)
}

/// Pre-reduces an (independent) basis with the certified floating-point LLL
/// before its exact integral Gram–Schmidt data is built.
///
/// The determinants `d_i` of that data are the products of the first `i`
/// Gram–Schmidt norms, so on an unreduced basis they carry the *input* row
/// sizes — orders of magnitude more bits than on a reduced one, where they
/// carry the (much smaller) norms of a reduced basis. Reducing first therefore
/// makes both [`integral_gram_schmidt`] and everything that later works with
/// `d`/`λ` cheaper, at no cost to the contract: the exact LLL pass still runs
/// afterwards.
fn fp_prereduce(rows: Vec<Vec<Int>>, fp: bool, _parallel: bool) -> Vec<Vec<Int>> {
    if !fp || rows.len() < 2 {
        return rows;
    }
    #[cfg(feature = "parallel")]
    if _parallel {
        return super::fplll::lll_reduce_fp_with_parallel(&rows, FP_DELTA, FP_ETA);
    }
    super::fplll::lll_reduce_fp_with(&rows, FP_DELTA, FP_ETA)
}

/// A basis of the lattice generated by `gens` (zero rows dropped): `gens`
/// itself when its nonzero rows are independent. On dependent inputs use
/// extended-GCD elimination or a certified generating-set reduction.
pub(super) fn independent_basis(gens: &[Vec<Int>]) -> Vec<Vec<Int>> {
    independent_basis_impl(gens, false)
}

fn independent_basis_impl(gens: &[Vec<Int>], parallel: bool) -> Vec<Vec<Int>> {
    independent_tracked(gens, parallel, &mut None, &mut Vec::new(), &mut 0)
}

// Carry identity columns through dependency elimination. Split them off
// before Gram products so the extra coordinates never alter the geometry.
fn independent_tracked(
    gens: &[Vec<Int>],
    parallel: bool,
    u: &mut Option<Vec<Vec<Int>>>,
    kernel: &mut Vec<Vec<Int>>,
    swaps: &mut u64,
) -> Vec<Vec<Int>> {
    if let Some(first) = gens.first() {
        let dim = first.len();
        assert!(
            gens.iter().all(|v| v.len() == dim),
            "lattice: all basis vectors must share the same dimension"
        );
    }
    let mut rows: Vec<Vec<Int>> = gens
        .iter()
        .filter(|r| r.iter().any(|x| !x.is_zero()))
        .cloned()
        .collect();
    if let Some(active) = u.as_mut() {
        for (r, id) in gens.iter().zip(super::fplll::identity(gens.len())) {
            if r.iter().all(Int::is_zero) {
                kernel.push(id);
            } else {
                active.push(id);
            }
        }
    }
    // Full modular rank proves independence. Reserve the more expensive
    // integral check for inconclusive primes and small inputs. More rows
    // than columns prove dependence without either calculation.
    if rows.is_empty()
        || (rows.len() <= rows[0].len()
            && ((rows.len() >= 8 && super::fplll::rank_mod_p(&rows, parallel) == rows.len())
                || integral_gram_schmidt(&rows).is_some()))
    {
        return rows;
    }
    let dim = rows[0].len();
    // Unreduced Bezout coefficients can grow exponentially through the
    // later columns of a dense generating set. On larger, nearly square
    // inputs use the scaled generating-set LLL, whose identity tail also
    // gives all relations needed for the transform.
    if rows.len() >= 10 && dim >= 8 && rows.len() <= dim.saturating_mul(2) {
        let image = super::fplll::pre_reduce(&rows, FP_DELTA, FP_ETA, parallel, u, swaps);
        if let Some(active) = u.as_mut() {
            kernel.extend(active.drain(..rows.len() - image.len()));
        }
        return image;
    }
    if let Some(active) = u.as_mut() {
        for (r, coeffs) in rows.iter_mut().zip(active.drain(..)) {
            r.extend(coeffs);
        }
    }
    let mut out = Vec::new();
    for col in 0..dim {
        let Some(p) = rows.iter().position(|r| !r[col].is_zero()) else {
            continue;
        };
        let mut pivot = rows.swap_remove(p);
        for r in rows.iter_mut() {
            if r[col].is_zero() {
                continue;
            }
            let (g, s, t) = pivot[col].extended_gcd(&r[col]);
            let a = pivot[col].div_exact(&g);
            let c = r[col].div_exact(&g);
            // [pivot; r] ← [[s, t], [−c, a]]·[pivot; r], determinant 1.
            for (pe, re) in pivot.iter_mut().zip(r.iter_mut()) {
                let mut np = s.mul(pe);
                np.addmul(&t, re);
                let mut nr = a.mul(re);
                nr.submul(&c, pe);
                *pe = np;
                *re = nr;
            }
        }
        rows.retain_mut(|r| {
            let zero = r[..dim].iter().all(Int::is_zero);
            if zero && u.is_some() {
                kernel.push(r.split_off(dim));
            }
            !zero
        });
        if let Some(active) = u.as_mut() {
            active.push(pivot.split_off(dim));
        }
        out.push(pivot);
    }
    out
}

// ---------------------------------------------------------------------------
// Enumeration
// ---------------------------------------------------------------------------

/// Arithmetic for the enumeration tree search: `f64` (fast) or exact
/// [`Rational`] (fallback).
trait Scalar: Clone {
    fn zero() -> Self;
    fn from_i64(v: i64) -> Self;
    /// A positive normalized `‖b*‖²` ratio, or `None` if unrepresentable.
    fn from_norm_ratio(num: &Int, den: &Int) -> Option<Self>;
    /// A coordinate (`μ` or target) ratio, or `None` if unrepresentable.
    fn from_coord_ratio(num: &Int, den: &Int) -> Option<Self>;
    fn add(&self, o: &Self) -> Self;
    fn mul(&self, o: &Self) -> Self;
}

impl Scalar for f64 {
    fn zero() -> f64 {
        0.0
    }
    fn from_i64(v: i64) -> f64 {
        v as f64
    }
    fn from_norm_ratio(num: &Int, den: &Int) -> Option<f64> {
        let r = ratio_f64(num, den);
        (F64_NORM_MIN..=F64_NORM_CAP).contains(&r).then_some(r)
    }
    fn from_coord_ratio(num: &Int, den: &Int) -> Option<f64> {
        let r = ratio_f64(num, den);
        (-F64_COORD_MAX..=F64_COORD_MAX).contains(&r).then_some(r)
    }
    fn add(&self, o: &f64) -> f64 {
        self + o
    }
    fn mul(&self, o: &f64) -> f64 {
        self * o
    }
}

impl Scalar for Rational {
    fn zero() -> Rational {
        Rational::ZERO
    }
    fn from_i64(v: i64) -> Rational {
        Rational::from_integer(Int::from_i64(v))
    }
    fn from_norm_ratio(num: &Int, den: &Int) -> Option<Rational> {
        Some(Rational::new(num.clone(), den.clone()))
    }
    fn from_coord_ratio(num: &Int, den: &Int) -> Option<Rational> {
        Some(Rational::new(num.clone(), den.clone()))
    }
    fn add(&self, o: &Rational) -> Rational {
        Rational::add(self, o)
    }
    fn mul(&self, o: &Rational) -> Rational {
        Rational::mul(self, o)
    }
}

/// `num/den` (`den > 0`) as an `f64`, with relative error ≲ 2^-52 and no
/// intermediate overflow; `±∞`/`0` only when the true value is out of range.
pub(super) fn ratio_f64(num: &Int, den: &Int) -> f64 {
    if num.is_zero() {
        return 0.0;
    }
    let e = i64::from(num.bit_len()) - i64::from(den.bit_len());
    let s = 65 - e; // quotient lands in [2^64, 2^66)
    let q = if s >= 0 {
        num.mul_2k(s as u64).div_trunc(den)
    } else {
        num.div_trunc(&den.mul_2k(s.unsigned_abs()))
    };
    ldexp(q.to_f64(), -s)
}

/// `x·2^e` without `f64::powi` (unavailable in `core`).
fn ldexp(mut x: f64, mut e: i64) -> f64 {
    let pow2 = |k: i64| f64::from_bits(((k + 1023) as u64) << 52); // −1022 ≤ k ≤ 1023
    while e > 1000 && x.is_finite() && x != 0.0 {
        x *= pow2(1000);
        e -= 1000;
    }
    while e < -1000 && x != 0.0 {
        x *= pow2(-1000);
        e += 1000;
    }
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    x * pow2(e.clamp(-1000, 1000))
}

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
            (self.next() % (2 * range + 1) as u64) as i64 - range
        }
    }

    fn iv(v: &[i64]) -> Vec<Int> {
        v.iter().map(|&x| Int::from_i64(x)).collect()
    }

    fn to_i64(rows: &[Vec<Int>]) -> Vec<Vec<i64>> {
        rows.iter()
            .map(|r| r.iter().map(|x| x.to_i64().unwrap()).collect())
            .collect()
    }

    /// Determinant and adjugate of a small square integer matrix (i128).
    fn det_adj(m: &[Vec<i64>]) -> (i128, Vec<Vec<i128>>) {
        fn det(m: &[Vec<i128>]) -> i128 {
            let n = m.len();
            if n == 1 {
                return m[0][0];
            }
            (0..n)
                .map(|j| {
                    let minor: Vec<Vec<i128>> = m[1..]
                        .iter()
                        .map(|r| (0..n).filter(|&c| c != j).map(|c| r[c]).collect())
                        .collect();
                    let s = if j % 2 == 0 { 1 } else { -1 };
                    s * m[0][j] * det(&minor)
                })
                .sum()
        }
        let n = m.len();
        let mm: Vec<Vec<i128>> = m
            .iter()
            .map(|r| r.iter().map(|&x| i128::from(x)).collect())
            .collect();
        let d = det(&mm);
        let mut adj = vec![vec![0i128; n]; n];
        for i in 0..n {
            for j in 0..n {
                if n == 1 {
                    adj[0][0] = 1;
                    continue;
                }
                let minor: Vec<Vec<i128>> = (0..n)
                    .filter(|&r| r != i)
                    .map(|r| (0..n).filter(|&c| c != j).map(|c| mm[r][c]).collect())
                    .collect();
                let s = if (i + j) % 2 == 0 { 1 } else { -1 };
                adj[j][i] = s * det(&minor); // transpose of cofactors
            }
        }
        (d, adj)
    }

    /// All lattice vectors `v` with `‖v − center‖² ≤ r2` (square full-rank
    /// basis), by brute force over the integer ball and an adjugate
    /// membership test — independent of the enumeration code.
    fn ball_points(basis: &[Vec<i64>], center: &[i64], r2: i64) -> Vec<Vec<i64>> {
        let n = basis.len();
        let (d, adj) = det_adj(basis);
        assert!(d != 0);
        let mut out = Vec::new();
        let mut v = vec![0i64; n];
        fn rec(
            i: usize,
            left: i64,
            v: &mut Vec<i64>,
            center: &[i64],
            d: i128,
            adj: &[Vec<i128>],
            out: &mut Vec<Vec<i64>>,
        ) {
            let n = v.len();
            if i == n {
                // v ∈ L ⇔ v·adj(B) ≡ 0 (mod det B).
                let member = (0..n).all(|j| {
                    (0..n)
                        .map(|t| i128::from(v[t]) * adj[t][j])
                        .sum::<i128>()
                        .rem_euclid(d.abs())
                        == 0
                });
                if member {
                    out.push(v.clone());
                }
                return;
            }
            let mut r = 0i64;
            while (r + 1) * (r + 1) <= left {
                r += 1;
            }
            for e in -r..=r {
                v[i] = center[i] + e;
                rec(i + 1, left - e * e, v, center, d, adj, out);
            }
        }
        rec(0, r2, &mut v, center, d, &adj, &mut out);
        out
    }

    fn nrm(v: &[i64]) -> i64 {
        v.iter().map(|x| x * x).sum()
    }

    fn random_full_rank(rng: &mut Rng, n: usize, range: i64) -> Vec<Vec<Int>> {
        loop {
            let b: Vec<Vec<Int>> = (0..n)
                .map(|_| (0..n).map(|_| Int::from_i64(rng.signed(range))).collect())
                .collect();
            if integral_gram_schmidt(&b).is_some() {
                return b;
            }
        }
    }

    fn lll99(b: &[Vec<Int>]) -> Gso {
        let mut g = Gso::new(b.to_vec()).unwrap();
        let n = g.n();
        g.lll(
            0,
            n,
            &Delta::new(&Rational::new(Int::from_i64(99), Int::from_i64(100))),
        );
        g
    }

    /// SVP through the exact-rational enumeration path.
    fn svp_exact(g: &Gso) -> Int {
        let n = g.n();
        let (mu, bn, _) = g.block_data::<Rational>(0, n, None).unwrap();
        exact::enumerate(&mu, &bn, None, Rational::ONE)
            .map_or_else(|| g.d[1].clone(), |x| sq_norm(&g.combine(0, &x)))
    }

    #[test]
    fn svp_matches_brute_force() {
        let mut rng = Rng(0x5eed_0001);
        for n in 1..=6usize {
            let range = if n <= 4 { 6 } else { 3 };
            for _ in 0..12 {
                let b = random_full_rank(&mut rng, n, range);
                let bi = to_i64(&b);
                // Independent radius: the shortest input row.
                let r2 = bi.iter().map(|r| nrm(r)).min().unwrap();
                let pts = ball_points(&bi, &vec![0; n], r2);
                let lambda1 = pts.iter().map(|v| nrm(v)).filter(|&x| x > 0).min().unwrap();
                let sv = shortest_vector(&b).unwrap();
                let svi: Vec<i64> = sv.iter().map(|x| x.to_i64().unwrap()).collect();
                assert_eq!(nrm(&svi), lambda1, "n={n} basis={bi:?}");
                assert!(pts.contains(&svi), "not a lattice vector: {svi:?}");
                // Exact-rational enumeration agrees.
                assert_eq!(svp_exact(&lll99(&b)), Int::from_i64(lambda1));
            }
        }
    }

    #[test]
    fn cvp_matches_brute_force() {
        let mut rng = Rng(0x5eed_0002);
        for n in 1..=4usize {
            for _ in 0..12 {
                let b = random_full_rank(&mut rng, n, 5);
                let bi = to_i64(&b);
                let t: Vec<i64> = (0..n).map(|_| rng.signed(12)).collect();
                // Radius: distance to the nearest of 0 and the rows.
                let r2 = core::iter::once(vec![0; n])
                    .chain(bi.iter().cloned())
                    .map(|v| nrm(&v.iter().zip(&t).map(|(a, b)| a - b).collect::<Vec<_>>()))
                    .min()
                    .unwrap();
                let pts = ball_points(&bi, &t, r2);
                let dist =
                    |v: &[i64]| nrm(&v.iter().zip(&t).map(|(a, b)| a - b).collect::<Vec<_>>());
                let best = pts.iter().map(|v| dist(v)).min().unwrap();
                let cv = closest_vector(&b, &iv(&t));
                let cvi: Vec<i64> = cv.iter().map(|x| x.to_i64().unwrap()).collect();
                assert_eq!(dist(&cvi), best, "n={n} basis={bi:?} t={t:?}");
                assert!(pts.contains(&cvi));
            }
        }
    }

    #[test]
    fn cvp_off_span_and_degenerate() {
        // Rank-1 lattice in Z³, target off the span.
        let b = vec![iv(&[3, 0, 0])];
        assert_eq!(closest_vector(&b, &iv(&[5, 7, -3])), iv(&[6, 0, 0]));
        // Target in the lattice.
        let b = vec![iv(&[3, 1]), iv(&[1, 4])];
        assert_eq!(closest_vector(&b, &iv(&[4, 5])), iv(&[4, 5]));
        // Empty / zero basis.
        assert_eq!(closest_vector(&[], &iv(&[1, 2])), iv(&[0, 0]));
        assert_eq!(closest_vector(&[iv(&[0, 0])], &iv(&[1, 2])), iv(&[0, 0]));
    }

    #[test]
    fn dependent_inputs() {
        assert_eq!(shortest_vector(&[]), None);
        assert_eq!(shortest_vector(&[iv(&[0, 0, 0])]), None);
        let sv = shortest_vector(&[iv(&[2, 4]), iv(&[1, 2])]).unwrap();
        assert!(sv == iv(&[1, 2]) || sv == iv(&[-1, -2]));
        // ⟨(2,0), (0,2), (1,1)⟩ = {(a,b): a ≡ b mod 2}, volume 2, λ1² = 2.
        let gens = vec![iv(&[2, 0]), iv(&[0, 2]), iv(&[1, 1])];
        let sv = shortest_vector(&gens).unwrap();
        assert_eq!(sq_norm(&sv), Int::from_i64(2));
        let red = bkz_reduce(&gens, 2);
        assert_eq!(red.len(), 2);
        let (d, _) = integral_gram_schmidt(&red).unwrap();
        assert_eq!(d[2], Int::from_i64(4)); // det² = 2²
        // Random dependent sets: the rank and Gram volume match the echelon basis.
        let mut rng = Rng(0x5eed_0003);
        for _ in 0..20 {
            let rows: Vec<Vec<Int>> = (0..3)
                .map(|_| (0..4).map(|_| Int::from_i64(rng.signed(4))).collect())
                .collect();
            let mut gens = rows.clone();
            let mut comb = vec![Int::ZERO; 4];
            for r in &rows {
                let c = Int::from_i64(rng.signed(3));
                for (a, x) in comb.iter_mut().zip(r) {
                    a.addmul(&c, x);
                }
            }
            gens.push(comb);
            gens.push(vec![Int::ZERO; 4]);
            let basis = independent_basis(&gens);
            let red = bkz_reduce(&gens, 3);
            assert_eq!(red.len(), basis.len());
            let (d1, _) = integral_gram_schmidt(&basis).unwrap();
            let (d2, _) = integral_gram_schmidt(&red).unwrap();
            assert_eq!(d1.last(), d2.last());
        }
    }

    #[test]
    #[cfg(feature = "parallel-pool")]
    fn parallel_columns_match_fresh_integral_data() {
        let pool = crate::parallel::ThreadPool::new(4).unwrap();
        pool.install(|| {
            let mut rng = Rng(0x5eed_1501);
            let n = 32;
            let b = random_full_rank(&mut rng, n, 1 << 40);
            let mut g = Gso::new_impl(b, Some(true), true).unwrap();
            let check = |g: &Gso, end| {
                let (d, lam) = integral_gram_schmidt(&g.b).unwrap();
                assert_eq!(g.exact(end), (&d[..=end], &lam[..end]));
            };
            check(&g, n);
            // A late changed block, then an earlier one with an overlapping
            // pending tail. Each prefix must match a complete recomputation.
            for (k, end) in [(22, 31), (12, 21)] {
                let h = g.insert_rows(k, &[1, 2, -1, 1, 0, -1]);
                g.invalidate(k, h);
                g.ensure_prefix(end);
                check(&g, end);
            }
            g.ensure_prefix(n);
            check(&g, n);
        });
    }

    #[test]
    fn sliding_windows_match_fresh_profiles_and_exact_norms() {
        let mut rng = Rng(0x5eed_a98e);
        let n = 14;
        let mut g = lll99(&random_full_rank(&mut rng, n, 32));
        let mut block = Block::default();
        for k in 0..n - 1 {
            let h = (k + 7).min(n);
            if k == 4 {
                g.insert(k, &[1, -2, 3]);
                block.valid = false;
            }
            block.update(&g, k, h).unwrap();
            let (mu, bn, _) = g.block_data::<f64>(k, h, None).unwrap();
            assert_eq!(block.mu[..h - k], mu);
            assert_eq!(block.bn, bn);
            let x: Vec<_> = (k..h).map(|_| rng.signed(5)).collect();
            let mut rows = g.b[..k].to_vec();
            rows.push(g.combine(k, &x));
            let expected =
                integral_gram_schmidt(&rows).map_or(Int::ZERO, |(d, _)| d[k + 1].clone());
            assert_eq!(g.projected_numerator(k, &x), expected);
        }
    }

    #[test]
    fn lazy_windows_match_fresh_exact_data() {
        let mut rng = Rng(0x5eed_000b);
        let delta = Delta::new(&BkzParams::new(4).delta);
        let n = 12;
        for fp in [false, true] {
            let b = random_full_rank(&mut rng, n, 40);
            let mut lazy = Gso::new_with(b.clone(), Some(fp)).unwrap();
            let mut eager = Gso::new_with(b, Some(fp)).unwrap();
            lazy.lll(0, n, &delta);
            eager.lll(0, n, &delta);
            // Slide forward, rewind, skip rows, and finally consume the tail.
            // The last nonzero need not be at the end of the current block.
            for (k, end) in [(0, 4), (1, 5), (2, 6), (1, 5), (5, 10), (0, 6), (6, n)] {
                let x = [1, rng.signed(4), -1, 0];
                lazy.lll(k, end, &delta);
                eager.lll(k, end, &delta);
                lazy.insert_and_lll(k, &x, end, &delta);
                eager.insert(k, &x);
                eager.lll(k, end, &delta);
                assert_eq!(lazy.b, eager.b);
                if fp {
                    assert_eq!(lazy.ready, end);
                    assert!(lazy.pending[end..].iter().all(|cols| cols.start < cols.end));
                    assert_eq!(lazy.gram, gram_lower(&lazy.b, false));
                }
                let (d, lam) = integral_gram_schmidt(&lazy.b).unwrap();
                assert_eq!(lazy.exact(end), (&d[..=end], &lam[..end]));
                lazy.ensure_prefix(end.saturating_sub(1));
                assert_eq!(lazy.exact(end), (&d[..=end], &lam[..end]));
                eager.ensure_prefix(n);
                assert_eq!(eager.exact(n), (d.as_slice(), lam.as_slice()));
            }
        }
    }

    #[test]
    fn exact_swap_with_a_pending_tail() {
        let mut rng = Rng(0x5eed_000c);
        let b = random_full_rank(&mut rng, 10, 70);
        let mut g = Gso::new_with(b, Some(true)).unwrap();
        let delta = Delta::new(&BkzParams::new(4).delta);
        // Force swaps and size reductions on a prefix with a very long first row.
        let h = g.insert_rows(0, &[1000, 1]);
        g.invalidate(0, h);
        let (lo, hi) = g.lll_exact(0, 5, &delta).unwrap();
        assert_eq!(lo, 0);
        gram_refresh(&mut g.gram, &g.b, lo, hi, false);
        g.ensure_prefix(8);
        let (d, lam) = integral_gram_schmidt(&g.b).unwrap();
        assert_eq!(g.exact(8), (&d[..=8], &lam[..8]));
        g.ensure_prefix(10);
        assert_eq!(g.exact(10), (d.as_slice(), lam.as_slice()));
    }

    #[test]
    fn block_insertion_matches_rebuilt_prefix_and_tail() {
        let mut rng = Rng(0x5eed_b104);
        let lll = Delta::new(&BkzParams::new(6).delta);
        for fp in [false, true] {
            let mut g = Gso::new_with(random_full_rank(&mut rng, 16, 90), Some(fp)).unwrap();
            g.lll(0, 16, &lll);
            let volume = g.d[16].clone();
            // A non-unit insertion leaves deferred columns in the cached
            // Gram case. Exercise a unit insertion before refreshing them.
            for (k, x) in [
                (2, [1, 0, 2, -1, 3, 0]),
                (3, [-1, 2, 0, 1, 0, 0]),
                (5, [0, 3, -1, 0, -2, 1]),
            ] {
                let end = k + x.len();
                g.lll(k, end, &lll);
                g.insert_block(k, &iv(&x), end, &lll);
                let (d, lam) = integral_gram_schmidt(&g.b).unwrap();
                assert_eq!(d[16], volume);
                assert_eq!(g.exact(end), (&d[..=end], &lam[..end]));
                assert_lll_reduced(&g.b[..end], &BkzParams::new(6).delta);
                if fp {
                    assert_eq!(g.gram, gram_lower(&g.b, false));
                }
            }
            g.ensure_prefix(16);
            let (d, lam) = integral_gram_schmidt(&g.b).unwrap();
            assert_eq!(g.exact(16), (d.as_slice(), lam.as_slice()));
        }
    }

    #[test]
    fn arbitrary_precision_insertion_preserves_volume() {
        let mut g = lll99(&[iv(&[1, 0]), iv(&[0, 1])]);
        let x = [Int::ONE.mul_2k(191), Int::ONE.mul_2k(142).add_u64(1)];
        let first = g.combine(0, &x);
        g.insert(0, &x);
        assert_eq!(g.b[0], first);
        assert_eq!(g.d[2], Int::ONE);
    }

    #[test]
    fn insertion_is_unimodular() {
        let mut rng = Rng(0x5eed_0004);
        for _ in 0..30 {
            let b = random_full_rank(&mut rng, 5, 9);
            let mut g = lll99(&b);
            let vol = g.d[5].clone();
            let x: Vec<i64> = (0..4).map(|_| rng.signed(6)).collect();
            if x.iter().all(|&v| v == 0) {
                continue;
            }
            let gx = x
                .iter()
                .fold(Int::ZERO, |a, &v| a.gcd(&Int::from_i64(v)))
                .to_i64()
                .unwrap();
            let want: Vec<Int> = g.combine(1, &x.iter().map(|v| v / gx).collect::<Vec<_>>());
            let before = Gso::new(g.b.clone()).unwrap();
            g.u = Some(super::super::fplll::identity(g.n()));
            g.insert(1, &x);
            for (coeffs, row) in g.u.as_ref().unwrap().iter().zip(&g.b) {
                assert_eq!(&before.combine(0, coeffs), row);
            }
            assert_eq!(g.b[1], want);
            assert_eq!(g.d[5], vol);
            let (d, lam) = integral_gram_schmidt(&g.b).unwrap();
            assert_eq!(d, g.d);
            for i in 0..5 {
                assert_eq!(lam[i][..i], g.lam[i][..i]);
            }
        }
    }

    /// Exact block-δ-HKZ check: no block has a projected vector shorter than
    /// `δ·‖b*_k‖²` (exact-rational enumeration).
    fn assert_bkz_reduced(b: &[Vec<Int>], beta: usize, delta: &Rational) {
        let g = Gso::new(b.to_vec()).unwrap();
        let n = g.n();
        for k in 0..n.saturating_sub(1) {
            let h = (k + beta).min(n);
            let (mu, bn, _) = g.block_data::<Rational>(k, h, None).unwrap();
            assert_eq!(
                exact::enumerate(&mu, &bn, None, delta.clone()),
                None,
                "block {k}..{h}"
            );
        }
    }

    #[test]
    fn bkz_blocks_are_reduced() {
        let mut rng = Rng(0x5eed_0005);
        let delta = Rational::new(Int::from_i64(99), Int::from_i64(100));
        for &(n, beta) in &[(6usize, 2usize), (6, 3), (8, 4), (8, 8), (10, 5)] {
            for _ in 0..3 {
                let b = random_full_rank(&mut rng, n, 40);
                let red = bkz_reduce(&b, beta);
                let (d0, _) = integral_gram_schmidt(&b).unwrap();
                let (d1, _) = integral_gram_schmidt(&red).unwrap();
                assert_eq!(d0[n], d1[n], "volume");
                assert_bkz_reduced(&red, beta, &delta);
            }
        }
    }

    #[test]
    fn hkz_first_vector_is_shortest() {
        let mut rng = Rng(0x5eed_0006);
        for n in 2..=8usize {
            let b = random_full_rank(&mut rng, n, 30);
            let red = bkz_reduce_with(&b, &BkzParams::new(n).with_delta(Rational::ONE));
            let sv = shortest_vector(&b).unwrap();
            assert_eq!(sq_norm(&red[0]), sq_norm(&sv), "n={n}");
            assert_bkz_reduced(&red, n, &Rational::ONE);
        }
    }

    #[test]
    fn ratio_and_round_helpers() {
        let big = Int::ONE.mul_2k(3000);
        assert_eq!(ratio_f64(&Int::from_i64(3), &Int::from_i64(4)), 0.75);
        assert_eq!(ratio_f64(&big.mul_u64(5), &big.mul_u64(2)), 2.5);
        assert_eq!(
            ratio_f64(&Int::from_i64(-1), &Int::ONE.mul_2k(10)),
            -1.0 / 1024.0
        );
        assert_eq!(ratio_f64(&big, &Int::ONE), f64::INFINITY);
        assert_eq!(ratio_f64(&Int::ONE, &big), 0.0);
        for (x, r) in [
            (0.5f64.next_down(), 0),
            (0.49, 0),
            (0.5, 1),
            (-0.5, 0),
            (-0.51, -1),
            (2.7, 3),
            (-2.7, -3),
        ] {
            assert_eq!(search::nearest(x), r, "{x}");
        }
    }

    #[test]
    fn exact_fallback_on_extreme_profiles() {
        // The normalized Gram–Schmidt norms span more than the f64 range.
        // Both public searches must fall back to exact arithmetic.
        let big = Int::ONE.mul_2k(1000);
        let b = vec![
            iv(&[1, 0, 0]),
            vec![Int::from_i64(3), big.clone(), Int::ZERO],
            vec![Int::from_i64(1), Int::from_i64(7), big.mul(&big)],
        ];
        let g = lll99(&b);
        assert!(g.block_data::<f64>(0, 3, None).is_none());
        assert_eq!(svp_exact(&g), Int::ONE);
        assert_eq!(shortest_vector(&b).unwrap(), iv(&[1, 0, 0]));
        let t = vec![Int::from_i64(5), big.mul_u64(2).add(&Int::ONE), Int::ZERO];
        assert_eq!(
            closest_vector(&b, &t),
            vec![Int::from_i64(5), big.mul_u64(2), Int::ZERO]
        );
    }

    /// Exact size-reducedness (`|λ_{i,j}| ≤ d_{j+1}/2`) and the Lovász
    /// condition with `δ`, from an independent Gram–Schmidt of the rows.
    fn assert_lll_reduced(b: &[Vec<Int>], delta: &Rational) {
        let (d, lam) = integral_gram_schmidt(b).unwrap();
        let (num, den) = (delta.numerator(), delta.denominator());
        for i in 1..b.len() {
            for j in 0..i {
                assert!(
                    lam[i][j].abs().mul_2k(1) <= d[j + 1],
                    "not size-reduced at ({i},{j})"
                );
            }
            let l = &lam[i][i - 1];
            let lhs = den.mul(&d[i + 1].mul(&d[i - 1]).add(&l.mul(l)));
            assert!(lhs >= num.mul(&d[i].mul(&d[i])), "Lovász fails at {i}");
        }
    }

    /// Which inner LLL [`Gso::new`] picks: the floating-point one for a
    /// Goldstein–Mayer basis, whose Gram determinants are hundreds of bits a
    /// row, and the exact one for a knapsack lattice of the same rank, whose
    /// volume — and so whose exact data — stays small (the measured crossover;
    /// see [`FP_GSO_BITS_PER_ROW`]).
    #[test]
    fn inner_lll_choice_follows_the_data_size() {
        let mut rng = Rng(0x5eed_000a);
        let ks = knapsack(&mut rng, 30, 36);
        let n = ks.len();
        let g = Gso::new(ks).unwrap();
        assert!(
            u64::from(g.d[n].bit_len()) < FP_GSO_BITS_PER_ROW * n as u64,
            "knapsack volume unexpectedly large"
        );
        assert!(g.gram.is_empty(), "knapsack should stay on the exact LLL");

        let big = Int::ONE.mul_2k(300);
        let gm: Vec<Vec<Int>> = (0..30)
            .map(|i| {
                let mut row = vec![Int::ZERO; 30];
                if i == 0 {
                    row[0] = big.clone();
                } else {
                    row[0] = Int::from_u64(rng.next()).mul_2k(200).add(&Int::ONE);
                    row[i] = Int::ONE;
                }
                row
            })
            .collect();
        let g = Gso::new(gm).unwrap();
        assert!(!g.gram.is_empty(), "q-ary basis should use the fp LLL");
        // Below the rank threshold the exact algorithm is kept whatever the
        // size of the data.
        let small = vec![vec![big.clone(), Int::ZERO], vec![Int::ONE, big.clone()]];
        assert!(Gso::new(small).unwrap().gram.is_empty());
    }

    /// The floating-point inner LLL only engages from [`FP_LLL_RANK`], past
    /// the ranks where exact cross-checks are affordable, so force it here
    /// instead: it must keep the contract — same lattice, exactly LLL-reduced,
    /// exactly block-reduced — and reach the same first-vector norm as the
    /// exact path.
    #[test]
    fn fp_inner_lll_keeps_the_contract() {
        let mut rng = Rng(0x5eed_0008);
        let delta = Rational::new(Int::from_i64(99), Int::from_i64(100));
        for &(n, beta) in &[(5usize, 2usize), (6, 3), (8, 4), (8, 8), (10, 5), (12, 6)] {
            for _ in 0..3 {
                let b = random_full_rank(&mut rng, n, 60);
                let (d0, _) = integral_gram_schmidt(&b).unwrap();
                let exact = bkz_reduce_inner(&b, &BkzParams::new(beta), Some(false), false);
                let red = bkz_reduce_inner(&b, &BkzParams::new(beta), Some(true), false);
                let (d1, _) = integral_gram_schmidt(&red).unwrap();
                assert_eq!(d0[n], d1[n], "volume n={n} beta={beta}");
                assert_lll_reduced(&red, &delta);
                assert_bkz_reduced(&red, beta, &delta);
                assert_eq!(sq_norm(&red[0]), sq_norm(&exact[0]), "n={n} beta={beta}");
            }
        }
    }

    /// Forced floating-point inner LLL with `β = n`, `δ = 1`: HKZ, so the first
    /// vector must be a shortest vector, and SVP over the floating-point path's
    /// own Gram–Schmidt data must agree with the exact one.
    #[test]
    fn fp_inner_lll_hkz_and_svp() {
        let mut rng = Rng(0x5eed_0009);
        for n in 2..=8usize {
            let b = random_full_rank(&mut rng, n, 30);
            let params = BkzParams::new(n).with_delta(Rational::ONE);
            let red = bkz_reduce_inner(&b, &params, Some(true), false);
            let sv = shortest_vector(&b).unwrap();
            assert_eq!(sq_norm(&red[0]), sq_norm(&sv), "n={n}");
            assert_bkz_reduced(&red, n, &Rational::ONE);
            // The Gram matrix the floating-point path keeps stays exact, and
            // the exact data re-derived from it supports the exact search.
            let mut g = Gso::new_with(b.clone(), Some(true)).unwrap();
            g.lll(
                0,
                n,
                &Delta::new(&Rational::new(Int::from_i64(99), Int::from_i64(100))),
            );
            assert_eq!(g.gram, gram_lower(&g.b, false));
            let (d, lam) = integral_gram_schmidt(&g.b).unwrap();
            assert_eq!((d, lam), (g.d.clone(), g.lam.clone()));
            assert_eq!(sq_norm(&g.svp()), sq_norm(&sv));
        }
    }

    /// Knapsack lattice (2eᵢ, N·aᵢ), (1,…,1, N·S) with random weights.
    fn knapsack(rng: &mut Rng, n: usize, bits: u32) -> Vec<Vec<Int>> {
        let big = Int::ONE.mul_2k(u64::from(bits / 2 + 8));
        let mask = (1u64 << bits) - 1;
        let a: Vec<Int> = (0..n).map(|_| Int::from_u64(rng.next() & mask)).collect();
        let mut sum = Int::ZERO;
        let mut rows = Vec::new();
        for i in 0..n {
            if rng.next() & 1 == 1 {
                sum = sum.add(&a[i]);
            }
            let mut row = vec![Int::ZERO; n + 1];
            row[i] = Int::from_i64(2);
            row[n] = big.mul(&a[i]);
            rows.push(row);
        }
        let mut last = vec![Int::ONE; n + 1];
        last[n] = big.mul(&sum);
        rows.push(last);
        rows
    }

    /// Goldstein–Mayer-style q-ary lattice: rows `(q, 0, …)` and `(xᵢ, eᵢ)`.
    #[cfg(any(test, feature = "std"))]
    fn goldstein_mayer(rng: &mut Rng, n: usize, bits: u32) -> Vec<Vec<Int>> {
        let mut draw = |bits: u32| {
            let mut x = Int::ZERO;
            let mut left = bits;
            while left > 0 {
                let take = left.min(32);
                x = x
                    .mul_2k(u64::from(take))
                    .add(&Int::from_u64(rng.next() & ((1u64 << take) - 1)));
                left -= take;
            }
            x
        };
        let q = draw(bits).add(&Int::ONE.mul_2k(u64::from(bits)));
        (0..n)
            .map(|i| {
                let mut row = vec![Int::ZERO; n];
                if i == 0 {
                    row[0] = q.clone();
                } else {
                    row[0] = draw(bits).div_rem(&q).unwrap().1;
                    row[i] = Int::ONE;
                }
                row
            })
            .collect()
    }

    /// The exact and the floating-point inner LLL on the *same* instance, back
    /// to back in one process, so that a loaded machine moves both timings
    /// together and the ratio stays meaningful (`fp = false` reproduces the
    /// all-exact algorithm).
    ///
    /// Timed over a *fixed* number of tours, not to convergence: how many tours
    /// BKZ needs is a chaotic function of the basis it starts from, so two
    /// reduced bases that are equally good by every guarantee can still differ
    /// several-fold in time to converge, which drowns out the cost of the inner
    /// LLL. Run with
    /// `cargo test --release --lib -- --ignored --nocapture bench_fp_inner_lll`.
    #[test]
    #[ignore = "heavy; run in release with --ignored --nocapture"]
    fn bench_fp_inner_lll() {
        let run = |tag: &str, b: &[Vec<Int>], beta: usize, tours: usize| {
            let params = BkzParams::new(beta).with_max_tours(tours);
            let mut out = [(0.0, Int::ZERO), (0.0, Int::ZERO)];
            for (i, fp) in [false, true].into_iter().enumerate() {
                let t = std::time::Instant::now();
                let red = bkz_reduce_inner(b, &params, Some(fp), false);
                out[i] = (t.elapsed().as_secs_f64(), sq_norm(&red[0]));
            }
            std::eprintln!(
                "{tag} n={} BKZ-{beta:<2} {tours} tour(s): exact={:8.3}s fp={:8.3}s {:5.2}x  \
                 ‖b1‖² {} -> {}",
                b.len(),
                out[0].0,
                out[1].0,
                out[0].0 / out[1].0,
                out[0].1,
                out[1].1,
            );
        };
        for &n in &[30usize, 40, 50, 60, 70] {
            let mut rng = Rng(0x9e37_79b9 + n as u64);
            let b = goldstein_mayer(&mut rng, n, 10 * n as u32);
            for &beta in &[10usize, 20, 30, 40] {
                for &tours in &[1usize, 4] {
                    run("GM", &b, beta, tours);
                }
            }
        }
        for &(n, bits) in &[(24usize, 32u32), (30, 36), (36, 42), (40, 48)] {
            let mut rng = Rng(0x7117 + n as u64);
            let b = knapsack(&mut rng, n, bits);
            for &beta in &[10usize, 20, 30, 40] {
                for &tours in &[1usize, 4] {
                    run("KS", &b, beta, tours);
                }
            }
        }
    }

    /// Exact cross-checks of the f64 search on mid-size instances: the
    /// BKZ output passes an exact-rational block check, and f64 SVP agrees
    /// with exact-rational SVP. Slow in debug builds.
    ///
    /// The knapsack instances stay on the exact inner LLL (small volume, see
    /// [`FP_GSO_BITS_PER_ROW`]); the q-ary ones exercise the floating-point
    /// one, against the same exact checks.
    #[test]
    #[ignore = "slow; run with --release -- --ignored"]
    fn f64_search_matches_exact_mid_size() {
        let mut rng = Rng(0x5eed_0007);
        let delta = Rational::new(Int::from_i64(99), Int::from_i64(100));
        let check = |b: Vec<Vec<Int>>, beta: usize| {
            let red = bkz_reduce(&b, beta);
            assert_bkz_reduced(&red, beta, &delta);
            let g = lll99(&red);
            let sv = shortest_vector(&b).unwrap();
            assert_eq!(svp_exact(&g), sq_norm(&sv), "n={}", b.len());
        };
        for &(n, bits, beta) in &[(24usize, 30u32, 12usize), (36, 42, 20), (30, 36, 30)] {
            check(knapsack(&mut rng, n, bits), beta);
        }
        for &(n, beta) in &[(26usize, 12usize), (30, 20)] {
            check(goldstein_mayer(&mut rng, n, 10 * n as u32), beta);
        }
    }
}

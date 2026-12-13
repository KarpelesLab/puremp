//! Lattice **sieving**: a sieve kernel over projected sublattices, with
//! progressive sieving, "dimensions for free" lifting and pump-driven
//! reduction.
//!
//! Where [`shortest_vector`](super::shortest_vector) searches a single
//! enumeration tree, a sieve keeps a *database* of lattice vectors and
//! repeatedly replaces a vector by a shorter difference of two database
//! vectors. The database saturates with vectors near the Gaussian-heuristic
//! length, among them (heuristically) a shortest one. Sieving costs
//! `2^{O(d)}` time *and* memory, but its exponent is smaller than
//! enumeration's `d^{O(d)}`, so it wins once the rank is large enough.
//!
//! * [`sieve_shortest_vector`] — sieve-based SVP: progressive sieves over the
//!   whole basis at growing sieving dimension (a "workout"), lifting short
//!   projected vectors back to the full rank. Heuristic: the result is always
//!   an exact lattice vector (verified in [`Int`] arithmetic), and is a
//!   shortest one with high probability.
//! * [`certified_shortest_vector`] — the same, then Schnorr–Euchner
//!   enumeration with the sieve's norm as the starting radius, which *proves*
//!   the answer. Much faster than [`shortest_vector`](super::shortest_vector)
//!   alone whenever the sieve's guess is right, because the radius prunes the
//!   tree from the root.
//! * [`sieve_bkz`] / [`sieve_bkz_with`] — pump-and-jump tours: BKZ whose SVP
//!   oracle is a pump instead of an enumeration, as in the reference below.
//!
//! # The kernel
//!
//! The state is a context `[l, r)` of a reduced basis `b_0, …, b_{n−1}`,
//! i.e. the projected block lattice `π_l(L(b_l, …, b_{r−1}))`, plus a
//! database of vectors of that lattice. A vector is stored twice: as the
//! integer coefficients `x` over the rows `[κ, r)` (so it *is* a lattice
//! vector, and lifting it to the left only fills in more coefficients) and as
//! the `f64` Gram–Schmidt coordinates
//! `y_i = (x_i + Σ_{j>i} x_j·μ_{j,i})·‖b*_i‖`, whose squared sum over
//! `i ∈ [l, r)` is `‖π_l(v)‖²`. Only the *search* is floating point: every
//! vector the kernel returns is re-derived from `x` and the exact basis, and
//! every insertion decision is made exactly, so a wrong `f64` decision can
//! only cost quality, never correctness.
//!
//! Operations, following the reference:
//!
//! * **extend right** (`r += 1`) — free: a vector of the smaller context is
//!   one of the larger with `x_r = 0`, so the kernel simply opens the context
//!   at its final `r` and never has to grow rightwards.
//! * **extend left** (`l −= 1`) — each vector gains the coordinate `y_l`,
//!   whose coefficient is chosen by Babai's rounding (which keeps it short).
//! * **shrink left** (`l += 1`) — drop the coordinate `y_l`.
//! * **sieve** — Nguyen–Vidick/Gauss-style pair reduction: replace the longer
//!   of `u, v` by `u ∓ v` whenever that is shorter, which happens exactly when
//!   `2|⟨u, v⟩| > min(‖u‖², ‖v‖²)`. Above a size threshold the pairs are
//!   pre-filtered twice: by BGJ1-style random bucketing (only pairs sharing a
//!   bucket are tried, which drops a pass from `O(N²d)` to about
//!   `O(N^{3/2}d)`), and inside a bucket by a 128-bit SimHash of the
//!   coordinates, which rejects nearly-orthogonal pairs for two `popcount`s
//!   instead of a `d`-term inner product. The buckets are filled eight
//!   centers at a time, so that the scan — which reads the whole database and
//!   is what a large pass mostly costs — does eight fused multiply-adds per
//!   coordinate loaded instead of one. A pass first searches its buckets
//!   read-only, keeping for each vector the one partner that shortens it most
//!   (which beats taking the first that shortens it at all), and then applies
//!   those reductions in bucket order; the search is what
//!   [`SieveParams::with_threads`] spreads over workers, so the answer never
//!   depends on the thread count.
//! * **saturation** — the sieve stops when the database holds the
//!   heuristically expected number of vectors below `4/3·gh²` (`gh` = the
//!   Gaussian heuristic of the context), or after `max_loops` passes.
//! * **lift** — a short `π_l(v)` is lifted to `π_κ(v)` by Babai's nearest
//!   plane over the positions `[κ, l)`; with `f = l − κ` free dimensions the
//!   sieve runs in dimension `d − f` yet still finds vectors of the
//!   `d`-dimensional lattice ("dimensions for free").
//! * **insert** — a lifted candidate shorter than `δ·‖b*_κ‖²` (checked
//!   exactly) is inserted at position `κ` by the unimodular extended-GCD
//!   transform used by [`bkz_reduce`](super::bkz_reduce). The database
//!   survives it: the stored coefficients are rewritten over the new rows
//!   (exactly, in `Int`) so that every vector stays the very vector it was,
//!   instead of being reinterpreted in the new basis, so the reduction work of
//!   every dimension sieved so far is kept.
//!
//! The **pump** chains these: from an empty context at `r` it extends left
//! one position at a time, sieving at each step — progressive sieving, where
//! each dimension starts from the previous dimension's already reduced
//! database, which is what makes this affordable — lifting and inserting at
//! `κ` on the way. It can then walk back *down* — shrink left, re-sieve,
//! insert the database's shortest vector at the new `l` — which leaves the
//! whole block near-HKZ-reduced rather than only improving `b_κ`; that phase
//! is off by default because it does not pay here, even now that the database
//! is carried through its insertions (see
//! [`SieveParams::with_pump_down`]). [`sieve_bkz_with`] runs pumps at
//! positions `κ = 0, jump, 2·jump, …`.
//!
//! # Memory
//!
//! The database holds about `3.2·(4/3)^{d/2}` vectors, each one `f64`
//! coordinate plus one `i32` coefficient per position of the block, i.e.
//! roughly `38·β·(4/3)^{d/2}` bytes: ~2.5 MB at `d = 50`, ~75 MB at
//! `d = 70`, ~2 GB at `d = 90`. [`SieveParams::with_max_db_size`] caps it, at
//! the cost of the sieve's quality.
//!
//! References: M. R. Albrecht, L. Ducas, G. Herold, E. Kirshanova,
//! E. W. Postlethwaite, M. Stevens, *The General Sieve Kernel and New Records
//! in Lattice Reduction*, EUROCRYPT 2019 (the kernel, the pump and
//! pump-and-jump BKZ); P. Q. Nguyen, T. Vidick, *Sieve algorithms for the
//! shortest vector problem are practical*, J. Math. Cryptol. 2 (2008);
//! D. Micciancio, P. Voulgaris, *Faster exponential time algorithms for the
//! shortest vector problem*, SODA 2010 (the Gauss sieve); T. Laarhoven,
//! A. Mariano, *Progressive lattice sieving*, PQCrypto 2018; L. Ducas,
//! *Shortest Vector from Lattice Sieving: a Few Dimensions for Free*,
//! EUROCRYPT 2018; A. Becker, N. Gama, A. Joux, *Speeding-up lattice sieving
//! without increasing the memory, using sub-quadratic nearest neighbor
//! search*, ePrint 2015/522 (BGJ1); M. S. Charikar, *Similarity estimation
//! techniques from rounding algorithms*, STOC 2002 (SimHash).
//!
//! This is an independent implementation from the papers above.

use alloc::vec;
use alloc::vec::Vec;

use super::bkz::{Delta, Gso, enumerate_verified, independent_basis, ratio_f64, sq_norm};
use crate::int::Int;
use crate::rational::Rational;
use crate::simd_kernels as k;

#[cfg(feature = "parallel")]
use crate::parallel::scope;
// The sieve also supports explicit threads with just std.
#[cfg(all(feature = "std", not(feature = "parallel")))]
#[path = "../parallel/scope.rs"]
mod scope;

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

/// Parameters of the sieve kernel and its drivers ([`sieve_bkz_with`],
/// [`sieve_shortest_vector_with`]).
///
/// Build with [`SieveParams::new`] and adjust with the `with_*` methods.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SieveParams {
    /// Block size `β` of [`sieve_bkz_with`] (ignored by the SVP drivers).
    pub block_size: usize,
    /// Positions skipped between consecutive pumps of a tour (the "jump" of
    /// pump-and-jump; default `1`). Larger jumps trade quality for speed.
    pub jump: usize,
    /// Free dimensions `f`: a pump sieves in dimension `β − f` and lifts.
    /// `None` (the default) uses `f ≈ β·ln(4/3)/ln(β/2πe)` (Ducas 2018).
    pub dims_for_free: Option<usize>,
    /// Maximum number of tours (`None`, the default, runs until a full tour
    /// inserts nothing).
    pub max_tours: Option<usize>,
    /// Insertion parameter `δ ∈ (1/4, 1]` (default `99/100`), used exactly as
    /// in [`BkzParams`](super::BkzParams).
    pub delta: Rational,
    /// Database size factor: the target size is `db_size_factor·(4/3)^{d/2}`
    /// in sieving dimension `d` (default `3.2`).
    pub db_size_factor: f64,
    /// Hard cap on the database size, i.e. on memory (default `1 << 21`
    /// vectors — about 250 MB at `d = 80`).
    pub max_db_size: usize,
    /// Fraction of the heuristically expected number of lattice vectors below
    /// `4/3·gh²` that must be in the database before a sieve stops (default
    /// `0.5`).
    pub saturation_ratio: f64,
    /// Maximum reduction passes per sieving dimension (default `8`).
    pub max_loops: usize,
    /// Whether a pump, after sieving up, walks back down inserting the best
    /// database vector at each position, which leaves the whole block close to
    /// HKZ-reduced instead of only improving `b_κ`.
    ///
    /// Default `false`. The paper's pump does walk down, but here it is a poor
    /// trade: this kernel cannot carry a reduced database through an
    /// insertion (it reinterprets the coefficients in the new basis and
    /// re-sieves), so the walk costs 2–3× the pump and, measured on
    /// Goldstein–Mayer lattices of rank 50–60 at `β = 20…50`, never improved
    /// `b_1` and sometimes made it worse.
    pub pump_down: bool,
    /// Sieving dimension a pump starts from (default `2`: progressive
    /// sieving from the bottom, as in the reference; clamped to the pump's
    /// largest sieving dimension). Raising it skips the — very cheap — low
    /// dimensions at the cost of a colder start.
    pub start_dim: usize,
    /// Seed of the internal sampler (the sieve is deterministic given it).
    pub seed: u64,
    /// Maximum threads, including the caller, for large bucket searches,
    /// coordinate refreshes and sketch updates. Defaults to one. With
    /// `parallel` this is also capped by the current scoped thread budget.
    /// Without `std` execution is always serial.
    ///
    /// See [`SieveParams::with_threads`] for what this does to determinism.
    pub threads: usize,
}

impl SieveParams {
    /// Default parameters with block size `block_size`.
    pub fn new(block_size: usize) -> SieveParams {
        SieveParams {
            block_size,
            jump: 1,
            dims_for_free: None,
            max_tours: None,
            delta: Rational::new(Int::from_i64(99), Int::from_i64(100)),
            db_size_factor: 3.2,
            max_db_size: 1 << 21,
            saturation_ratio: 0.5,
            max_loops: 8,
            pump_down: false,
            start_dim: 2,
            seed: 0x5eed_51e7_e000_0001,
            threads: 1,
        }
    }

    /// Sets the pump-and-jump jump (at least `1`).
    pub fn with_jump(mut self, jump: usize) -> SieveParams {
        self.jump = jump.max(1);
        self
    }

    /// Fixes the number of free dimensions `f` instead of estimating it.
    pub fn with_dims_for_free(mut self, f: usize) -> SieveParams {
        self.dims_for_free = Some(f);
        self
    }

    /// Caps the number of tours.
    pub fn with_max_tours(mut self, max_tours: usize) -> SieveParams {
        self.max_tours = Some(max_tours);
        self
    }

    /// Sets the insertion parameter `δ ∈ (1/4, 1]`.
    pub fn with_delta(mut self, delta: Rational) -> SieveParams {
        self.delta = delta;
        self
    }

    /// Sets the database size factor (at least `0.5`).
    pub fn with_db_size_factor(mut self, factor: f64) -> SieveParams {
        self.db_size_factor = if factor > 0.5 { factor } else { 0.5 };
        self
    }

    /// Caps the database size (in vectors), bounding memory use.
    pub fn with_max_db_size(mut self, max_db_size: usize) -> SieveParams {
        self.max_db_size = max_db_size.max(16);
        self
    }

    /// Sets the saturation ratio (clamped to `(0, 1]`).
    pub fn with_saturation_ratio(mut self, ratio: f64) -> SieveParams {
        self.saturation_ratio = if ratio > 0.0 && ratio < 1.0 {
            ratio
        } else {
            1.0
        };
        self
    }

    /// Sets the maximum number of reduction passes per sieving dimension.
    pub fn with_max_loops(mut self, max_loops: usize) -> SieveParams {
        self.max_loops = max_loops.max(1);
        self
    }

    /// Turns the pump's insertion walk back down on or off.
    pub fn with_pump_down(mut self, pump_down: bool) -> SieveParams {
        self.pump_down = pump_down;
        self
    }

    /// Sets the sieving dimension pumps start from.
    pub fn with_start_dim(mut self, start_dim: usize) -> SieveParams {
        self.start_dim = start_dim.max(2);
        self
    }

    /// Sets the sampler seed.
    pub fn with_seed(mut self, seed: u64) -> SieveParams {
        self.seed = seed;
        self
    }

    /// Set the maximum thread count including the caller. Zero and one
    /// select serial execution. With `parallel`, `parallel::with_threads`
    /// can lower this limit and nested workers run serially.
    ///
    /// **Determinism.** The result depends on the seed only, never on the
    /// thread count or on scheduling: a pass searches the database read-only
    /// — that is the part the workers share out — and then applies the
    /// reductions it found sequentially, in a fixed bucket order, re-deciding
    /// each one against the database as it stands by then. Threads buy time,
    /// not a different answer.
    ///
    /// Without the `std` feature this is ignored (there are no threads to
    /// spawn) and the kernel behaves as if it were `1`.
    pub fn with_threads(mut self, threads: usize) -> SieveParams {
        self.threads = threads.max(1);
        self
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Returns a short nonzero vector of the lattice generated by the rows of
/// `basis`, found by sieving, or `None` if that lattice is `{0}`.
///
/// **Heuristic.** The vector is *always* an exact lattice vector — it is
/// re-derived from integer coefficients and the exact basis, and compared with
/// the alternatives in exact integer arithmetic — but it is a *shortest*
/// vector only with high probability, as for every sieve. Use
/// [`certified_shortest_vector`] to prove it, or
/// [`shortest_vector`](super::shortest_vector) for an unconditional answer.
///
/// Running time and memory are both exponential in the rank; see the module
/// docs for the database size.
///
/// # Panics
///
/// If the rows do not all have the same length.
pub fn sieve_shortest_vector(basis: &[Vec<Int>]) -> Option<Vec<Int>> {
    sieve_shortest_vector_with(basis, &SieveParams::new(0))
}

/// [`sieve_shortest_vector`] with explicit parameters (`block_size`, `jump`,
/// `max_tours` and `delta` are ignored; the kernel parameters apply).
///
/// # Panics
///
/// If the rows do not all have the same length.
pub fn sieve_shortest_vector_with(basis: &[Vec<Int>], params: &SieveParams) -> Option<Vec<Int>> {
    let mut g = Gso::new(independent_basis(basis))?;
    Some(workout(&mut g, params).1)
}

/// Returns a shortest nonzero vector of the lattice generated by the rows of
/// `basis`, or `None` if that lattice is `{0}`.
///
/// Same unconditional guarantee as [`shortest_vector`](super::shortest_vector)
/// — this *is* exhaustive enumeration — but a sieve runs first and its norm
/// becomes the enumeration radius, which prunes the tree from the root. When
/// the sieve's guess is right (the usual case) the enumeration only has to
/// confirm it, instead of discovering the radius by descending to shorter and
/// shorter leaves.
///
/// That buys less than it sounds: the sieve's own time is added, and
/// [`shortest_vector`](super::shortest_vector) already starts from the
/// `‖b_0‖²` of a BKZ-preprocessed basis, which is within a few percent of
/// `λ1`. Measured on Goldstein–Mayer lattices the two end up within 10% of
/// each other at rank 50, even though the sieve alone is ~2.5× faster than the
/// enumeration it replaces: the proof costs what it costs. Prefer
/// [`sieve_shortest_vector`] when a heuristic answer is enough, and this when
/// you want the answer *and* a proof.
///
/// # Panics
///
/// If the rows do not all have the same length.
pub fn certified_shortest_vector(basis: &[Vec<Int>]) -> Option<Vec<Int>> {
    certified_shortest_vector_with(basis, &SieveParams::new(0))
}

/// [`certified_shortest_vector`] with explicit sieve parameters.
///
/// # Panics
///
/// If the rows do not all have the same length.
pub fn certified_shortest_vector_with(
    basis: &[Vec<Int>],
    params: &SieveParams,
) -> Option<Vec<Int>> {
    let mut g = Gso::new(independent_basis(basis))?;
    let (norm, v) = workout(&mut g, params);
    // Enumeration is very sensitive to the Gram–Schmidt profile, far more so
    // than to the basis having a short `b_0`, so preprocess the sieve's output
    // the same way `shortest_vector` does before searching. The radius is a
    // property of the lattice, not of the basis, so it carries over.
    let g = if g.n() >= CERT_PREPROCESS_RANK {
        let params = super::BkzParams::new(CERT_PREPROCESS_BLOCK).with_max_tours(8);
        Gso::new(super::bkz_reduce_with(&g.b, &params)).expect("independent basis")
    } else {
        g
    };
    Some(enumerate_below(&g, &norm, v))
}

/// Sieve-driven BKZ ("pump and jump") with block size `block_size`: tours of
/// pumps at positions `κ = 0, 1, 2, …`, each inserting the best lifted vector
/// its sieve found.
///
/// See [`sieve_bkz_with`] for the full contract.
pub fn sieve_bkz(basis: &[Vec<Int>], block_size: usize) -> Vec<Vec<Int>> {
    sieve_bkz_with(basis, &SieveParams::new(block_size))
}

/// Sieve-driven BKZ with the given [`SieveParams`].
///
/// The result spans the same lattice as the input (the transform is
/// unimodular) and is LLL-reduced with `δ_LLL = min(δ, 99/100)`. Unlike
/// [`bkz_reduce_with`](super::bkz_reduce_with) it is *not* certified
/// `δ`-BKZ-reduced: the block oracle is a heuristic sieve, so a block may
/// still hold a shorter projected vector that the sieve missed. In exchange
/// the oracle's cost grows single-exponentially in the block size, which is
/// what makes large blocks reachable at all.
///
/// **Dependent input** is accepted: the rows are first turned into a basis of
/// the lattice they generate (zero rows dropped), so the output may have fewer
/// rows than the input. An empty or all-zero input returns an empty basis.
///
/// # Panics
///
/// If the rows do not all have the same length, or `δ ∉ (1/4, 1]`.
pub fn sieve_bkz_with(basis: &[Vec<Int>], params: &SieveParams) -> Vec<Vec<Int>> {
    let quarter = Rational::new(Int::ONE, Int::from_i64(4));
    assert!(
        params.delta > quarter && params.delta <= Rational::ONE,
        "sieve_bkz: delta must lie in (1/4, 1]"
    );
    let Some(mut g) = Gso::new(independent_basis(basis)) else {
        return Vec::new();
    };
    let n = g.n();
    let bkz = Delta::new(&params.delta);
    let lll = bkz.capped();
    g.lll(0, n, &lll);
    let beta = params.block_size.min(n);
    if beta >= MIN_BLOCK {
        let mut rng = Rng::new(params.seed);
        let mut tours = 0usize;
        while params.max_tours.is_none_or(|t| tours < t) {
            tours += 1;
            let mut changed = false;
            let mut kappa = 0usize;
            while kappa + MIN_BLOCK <= n {
                let r = (kappa + beta).min(n);
                let (_, inserted) =
                    pump(&mut g, kappa, r, params, &bkz, &lll, &mut rng, usize::MAX);
                changed |= inserted;
                kappa += params.jump;
            }
            g.lll(0, n, &lll);
            if !changed {
                break;
            }
        }
    }
    g.lll(0, n, &lll);
    g.b
}

// ---------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------

/// Rank from which [`certified_shortest_vector`] BKZ-preprocesses the sieve's
/// basis before enumerating, and the block size it uses (the same choice as
/// [`shortest_vector`](super::shortest_vector)).
const CERT_PREPROCESS_RANK: usize = 30;
const CERT_PREPROCESS_BLOCK: usize = 20;

/// Smallest block a pump is run on (below this, sieving is pointless and
/// enumeration is instant).
const MIN_BLOCK: usize = 4;
/// Sieving-dimension increment between the pumps of a workout.
const WORKOUT_STEP: usize = 8;

/// Progressive-dimension SVP ("workout"): pumps over the whole basis at
/// growing sieving dimension, each inserting what it finds, returning the
/// shortest exactly verified vector seen (never longer than `b_0`).
fn workout(g: &mut Gso, params: &SieveParams) -> (Int, Vec<Int>) {
    let n = g.n();
    let lll = Delta::new(&Rational::new(Int::from_i64(99), Int::from_i64(100)));
    g.lll(0, n, &lll);
    let mut best = g.b[0].clone();
    let mut best_norm = sq_norm(&best);
    if n < MIN_BLOCK {
        // Too small for the kernel; enumeration is immediate at this rank.
        return (best_norm.clone(), enumerate_below(g, &best_norm, best));
    }
    // δ = 1: insert whenever the candidate is shorter at all.
    let insert = Delta::new(&Rational::ONE);
    let mut rng = Rng::new(params.seed);
    let top = n - free_dims(n, params);
    let mut dim = params.start_dim.clamp(2, top);
    loop {
        if let (Some((norm, v)), _) = pump(g, 0, n, params, &insert, &lll, &mut rng, dim)
            && norm < best_norm
        {
            best_norm = norm;
            best = v;
        }
        let b0 = sq_norm(&g.b[0]);
        if b0 < best_norm {
            best_norm = b0;
            best = g.b[0].clone();
        }
        if dim >= top {
            break;
        }
        dim = (dim + WORKOUT_STEP).min(top);
    }
    (best_norm, best)
}

/// One pump over the block `[kappa, r)`: a progressive sieve up to sieving
/// dimension `min(r − kappa − f, cap)`, lifting to `kappa` at every step, then
/// an exact insertion of the best candidate if it beats `δ·‖b*_kappa‖²`.
/// Returns the exact squared norm and the vector of the best candidate found,
/// and whether anything was inserted (which is what makes a BKZ tour).
#[allow(clippy::too_many_arguments)]
fn pump(
    g: &mut Gso,
    kappa: usize,
    r: usize,
    params: &SieveParams,
    insert: &Delta,
    lll: &Delta,
    rng: &mut Rng,
    cap: usize,
) -> (Option<(Int, Vec<Int>)>, bool) {
    let beta = r - kappa;
    if beta < MIN_BLOCK {
        return (None, false);
    }
    let top = (beta - free_dims(beta, params)).max(2).min(cap);
    let start = params.start_dim.clamp(2, top);

    g.ensure_prefix(r);
    let mut s = Sieve::new(g, kappa, r, params, rng.next());
    for _ in 0..start {
        s.extend_left();
    }
    let mut best: Option<(Vec<i64>, f64)> = None;
    loop {
        s.sieve();
        if let Some((x, nrm)) = s.best_lift()
            && best.as_ref().is_none_or(|(_, b)| nrm < *b)
        {
            best = Some((x, nrm));
        }
        if s.dim() >= top {
            break;
        }
        s.extend_left();
    }
    let Some((x, _)) = best else {
        return (None, false);
    };
    // Exact verification, then insertion at the pump's own position.
    let v = g.combine(kappa, &x);
    if v.iter().all(|c| c.is_zero()) {
        return (None, false);
    }
    let norm = sq_norm(&v);
    let mut inserted = false;
    let mut old = if params.pump_down {
        g.b[kappa..r].to_vec()
    } else {
        Vec::new()
    };
    if g.projected_below(kappa, &x, insert) {
        g.insert_and_lll(kappa, &x, r, lll);
        inserted = true;
    }
    if params.pump_down {
        // Walk the context back up (`l` increasing), inserting the best
        // database vector at each position in turn: the sieve already holds
        // short vectors of every projected sublattice `π_l`, so this reduces
        // the whole block rather than only `b_κ`.
        if inserted {
            s.carry_or_rebuild(g, &old);
        }
        while s.dim() > 2 {
            s.shrink_left();
            s.sieve();
            let l = kappa + s.lo;
            if let Some(x) = s.best_in_db()
                && g.projected_below(l, &x, insert)
            {
                old.clear();
                old.extend_from_slice(&g.b[kappa..r]);
                g.insert_and_lll(l, &x, r, lll);
                // An insertion at `l` leaves the rows left of `l` alone, so
                // `π_l` is unchanged and the carry is exactly norm-preserving:
                // the walk re-sieves an already reduced database.
                s.carry_or_rebuild(g, &old);
                inserted = true;
            }
        }
    }
    (Some((norm, v)), inserted)
}

/// `f ≈ d·ln(4/3)/ln(d/(2πe))`, the number of "free" dimensions (Ducas 2018),
/// or the value fixed in `params`.
///
/// That estimate is asymptotic: `ln(d/2πe)` is small (even negative) in low
/// rank, where the formula overshoots wildly, and even in the 40–60 range it
/// is optimistic for a sieve as simple as this one (around `f = d/6` the
/// lifted vectors start to miss `λ1` on some instances). It is therefore
/// capped at `d/8` — which recovered `λ1` on every Goldstein–Mayer and random
/// instance measured up to rank 50, and on all but one up to rank 70 (a rank
/// 55 lattice where the answer came out 1.1% long) — and dropped altogether
/// below rank 16, where sieving is cheap anyway. Pass
/// [`SieveParams::with_dims_for_free`] to trade that margin for speed, or
/// `0` to buy certainty back by sieving the full rank.
fn free_dims(d: usize, params: &SieveParams) -> usize {
    if let Some(f) = params.dims_for_free {
        return f.min(d.saturating_sub(2));
    }
    if d < 16 {
        return 0;
    }
    let x = d as f64 / (2.0 * core::f64::consts::PI * core::f64::consts::E);
    let f = if x > 1.2 {
        let f = d as f64 * LN_4_3 / fln(x);
        if f > 0.0 { f as usize } else { 0 }
    } else {
        0
    };
    f.min(d / 8)
}

/// Exhaustive Schnorr–Euchner enumeration of the whole lattice with the
/// starting radius `radius2` (the squared norm of `seed`), returning the
/// shortest vector found — `seed` itself when nothing shorter exists, which
/// then proves `seed` shortest.
fn enumerate_below(g: &Gso, radius2: &Int, seed: Vec<Int>) -> Vec<Int> {
    let n = g.n();
    let (d, _) = g.exact(n);
    let mut best_norm = radius2.clone();
    let mut best = seed;
    let mut on_leaf = |x: &[i64]| -> bool {
        let v = g.combine(0, x);
        let nv = sq_norm(&v);
        if nv < best_norm && v.iter().any(|c| !c.is_zero()) {
            best_norm = nv;
            best = v;
            true
        } else {
            false
        }
    };
    match g.block_data::<f64>(0, n, None) {
        Some((mu, bn, _)) => {
            let bound = ratio_f64(radius2, &d[1]);
            enumerate_verified(&mu, &bn, None, bound, &mut on_leaf);
        }
        None => {
            let (mu, bn, _) = g.block_data::<Rational>(0, n, None).unwrap();
            let bound = Rational::new(radius2.clone(), d[1].clone());
            enumerate_verified(&mu, &bn, None, bound, &mut on_leaf);
        }
    }
    best
}

// ---------------------------------------------------------------------------
// The sieve kernel
// ---------------------------------------------------------------------------

/// Database size above which a pass buckets (BGJ1) instead of trying all
/// pairs, and below which the SimHash pre-filter is not worth its sketches.
const BUCKET_MIN_DB: usize = 2048;
/// Sieving dimension below which neither pre-filter is worth it.
const FILTER_MIN_DIM: usize = 20;
/// Centers whose buckets one pass over the database fills at once (see
/// [`Sieve::bucket_group`]). The paired dot-product kernel assigns each
/// of its eight lanes to a center and shares the loads across two vectors.
const BUCKET_CENTERS: usize = 8;
/// Error budget of a vector's coordinates, in halvings of the `f64`
/// significand: once the reductions it has taken have cost it this much
/// relative accuracy (`2^20·ε ≈ 2·10⁻¹⁰`), they are recomputed from its exact
/// coefficients. A wrong norm would derail the pair test of every later pass,
/// and a wrong lift would cost the pump its candidate.
///
/// A reduction `b ← b ∓ a` charges `b` one rounding plus
/// `log₂(‖b‖²/‖b ∓ a‖²)` — the cancellation amplifies whatever relative error
/// `b` had — and inherits `a`'s budget, because `a`'s absolute error enters
/// `b` and is amplified by the same cancellation. Leaving that inheritance out
/// (an earlier version did) under-charges chains of reductions by orders of
/// magnitude.
const REFRESH_AFTER: u8 = 20;
/// Database size from which [`SieveParams::threads`] workers are used: below
/// it a pass is shorter than the thread spawns would cost.
#[cfg(feature = "std")]
const THREAD_MIN_DB: usize = 8192;

#[cfg(feature = "std")]
fn sieve_threads(requested: usize, rows: usize) -> usize {
    if requested <= 1 || rows < THREAD_MIN_DB {
        return 1;
    }
    #[cfg(feature = "parallel")]
    let requested = requested.min(crate::parallel::threads());
    requested.min(rows)
}

// Move disjoint mutable slices to workers. The lock is taken once per
// worker and released before processing its chunk.
#[cfg(feature = "std")]
fn run_chunks<I: ExactSizeIterator + Send>(chunks: I, f: impl Fn(I::Item) + Sync) {
    let count = chunks.len();
    let pending = std::sync::Mutex::new(chunks);
    scope::run(count, |_| {
        let chunk = pending.lock().unwrap().next().unwrap();
        f(chunk);
    });
}

/// SimHash: 64-bit words per sketch, taps per bit, and the `popcount`
/// acceptance threshold (a pair is tried when the Hamming distance of the two
/// sketches is at most `XPC` or at least `bits − XPC`; the reduction
/// condition `|cos| > 1/2` corresponds to a distance below `bits/3`).
const SK_WORDS: usize = 2;
const SK_BITS: usize = 64 * SK_WORDS;
const SK_TAPS: usize = 4;
const XPC: u32 = 51;

/// A sieve context `[l, r)` over the projected block lattice of a basis,
/// together with its vector database. `base` (`κ` in the docs) is the leftmost
/// position vectors may be lifted to: slots exist for every position in
/// `[base, r)`, and those below `l` stay zero until a lift fills them in.
struct Sieve<'a> {
    /// Leftmost position vectors may be lifted to (`κ`).
    base: usize,
    /// `μ_{i,j}` for `base ≤ j < i < r`, indexed relative to `base`.
    mu: Vec<Vec<f64>>,
    /// `‖b*_i‖` and `‖b*_i‖²`, indexed relative to `base`.
    rn: Vec<f64>,
    rn2: Vec<f64>,
    /// Slots per database vector: `r − base`.
    stride: usize,
    /// Relative index of `l`: the context is the slot range `[lo, stride)`.
    lo: usize,
    /// Coefficients, `stride` per vector.
    x: Vec<i32>,
    /// Gram–Schmidt coordinates, `stride` per vector.
    y: Vec<f64>,
    /// `‖π_l(v)‖²` per vector.
    nrm: Vec<f64>,
    /// Reductions each vector's coordinates have taken since they were last
    /// recomputed from its coefficients (see [`Sieve::refresh_one`]).
    aged: Vec<u8>,
    /// SimHash sketches, [`SK_WORDS`] per vector (only kept while filtering).
    sk: Vec<u64>,
    /// Sketch taps: `SK_TAPS` slot indices per bit, alternately added and
    /// subtracted.
    taps: Vec<u32>,
    params: &'a SieveParams,
    rng: Rng,
    /// Scratch: a copy of one vector's coefficients and coordinates, and one
    /// new coefficient vector.
    sx: Vec<i32>,
    sy: Vec<f64>,
    nx: Vec<i32>,
}

impl<'a> Sieve<'a> {
    fn new(g: &Gso, base: usize, r: usize, params: &'a SieveParams, seed: u64) -> Sieve<'a> {
        let (d, lam) = g.exact(r);
        let stride = r - base;
        let mut mu = vec![Vec::new(); stride];
        let mut rn = vec![0.0; stride];
        let mut rn2 = vec![0.0; stride];
        for i in 0..stride {
            let a = base + i;
            rn2[i] = ratio_f64(&d[a + 1], &d[a]);
            rn[i] = fsqrt(rn2[i]);
            mu[i] = (0..i)
                .map(|j| ratio_f64(&lam[a][base + j], &d[base + j + 1]))
                .collect();
        }
        Sieve {
            base,
            mu,
            rn,
            rn2,
            stride,
            lo: stride,
            x: Vec::new(),
            y: Vec::new(),
            nrm: Vec::new(),
            aged: Vec::new(),
            sk: Vec::new(),
            taps: Vec::new(),
            params,
            rng: Rng::new(seed),
            sx: vec![0; stride],
            sy: vec![0.0; stride],
            nx: vec![0; stride],
        }
    }

    fn dim(&self) -> usize {
        self.stride - self.lo
    }

    fn len(&self) -> usize {
        self.nrm.len()
    }

    /// The coordinate slice of vector `k` over the current context.
    fn ys(&self, k: usize) -> &[f64] {
        &self.y[k * self.stride + self.lo..(k + 1) * self.stride]
    }

    /// Grows the context by one position to the left, giving every database
    /// vector a Babai-rounded coefficient there.
    fn extend_left(&mut self) {
        debug_assert!(self.lo > 0);
        self.taps.clear(); // the sketches index into the context
        self.lo -= 1;
        let o = self.lo;
        let rn = self.rn[o];
        for kk in 0..self.len() {
            let s = kk * self.stride;
            let mut c = 0.0;
            for j in o + 1..self.stride {
                let xj = self.x[s + j];
                if xj != 0 {
                    c += f64::from(xj) * self.mu[j][o];
                }
            }
            let xi = -round(c);
            self.x[s + o] = xi as i32;
            let yi = (xi as f64 + c) * rn;
            self.y[s + o] = yi;
            self.nrm[kk] += yi * yi;
        }
    }

    /// Drops the leftmost coordinate of the context (`l += 1`), i.e. projects
    /// the database one step further. The dropped coefficient is cleared, so
    /// every vector stays the canonical representative of its class in
    /// `π_{l+1}`; vectors that become zero are resampled.
    fn shrink_left(&mut self) {
        debug_assert!(self.lo < self.stride);
        self.taps.clear(); // the sketches index into the context
        let o = self.lo;
        self.lo += 1;
        for kk in 0..self.len() {
            let s = kk * self.stride;
            self.x[s + o] = 0;
            self.y[s + o] = 0.0;
            if self.x[s + self.lo..s + self.stride].iter().all(|&v| v == 0) {
                self.sample(kk);
            } else {
                self.nrm[kk] = k::norm2(&self.y[s + self.lo..s + self.stride]);
            }
        }
        // One dimension lower needs a smaller database: drop the longest
        // vectors rather than sieve a database sized for the dimension above.
        self.truncate_best(self.target_size());
    }

    /// Keeps the `want` shortest database vectors, dropping the rest.
    fn truncate_best(&mut self, want: usize) {
        let m = self.len();
        if m <= want {
            return;
        }
        let mut order: Vec<u32> = (0..m as u32).collect();
        order.sort_unstable_by(|&a, &b| self.nrm[a as usize].total_cmp(&self.nrm[b as usize]));
        order.truncate(want);
        let st = self.stride;
        let mut nx = Vec::with_capacity(want * st);
        let mut ny = Vec::with_capacity(want * st);
        let mut nn = Vec::with_capacity(want);
        let mut na = Vec::with_capacity(want);
        for &ki in &order {
            let s = ki as usize * st;
            nx.extend_from_slice(&self.x[s..s + st]);
            ny.extend_from_slice(&self.y[s..s + st]);
            nn.push(self.nrm[ki as usize]);
            na.push(self.aged[ki as usize]);
        }
        self.x = nx;
        self.y = ny;
        self.nrm = nn;
        self.aged = na;
        self.sk.truncate(want * SK_WORDS);
        self.taps.clear(); // the sketches no longer match their vectors
    }

    /// Re-reads the Gram–Schmidt data of the block from `g`.
    fn read_gso(&mut self, g: &Gso) {
        let base = self.base;
        let (d, lam) = g.exact(base + self.stride);
        for i in 0..self.stride {
            let a = base + i;
            self.rn2[i] = ratio_f64(&d[a + 1], &d[a]);
            self.rn[i] = fsqrt(self.rn2[i]);
            for j in 0..i {
                self.mu[i][j] = ratio_f64(&lam[a][base + j], &d[base + j + 1]);
            }
        }
    }

    /// Re-reads the Gram–Schmidt data from `g` (after an insertion changed the
    /// basis) and re-derives every vector's coordinates. The coefficients are
    /// kept and simply *reinterpreted* in the new basis, so the database stays
    /// a set of genuine — but no longer short — vectors of the new projected
    /// lattice, which the next sieve pass has to reduce from scratch. Prefer
    /// [`Sieve::carry`], which keeps the reduction work.
    fn rebuild(&mut self, g: &Gso) {
        self.read_gso(g);
        self.refresh();
        self.taps.clear();
    }

    /// Carries the database through a change of basis of the block: rewrites
    /// every stored coefficient vector over the *new* rows so that it still
    /// denotes the same vector of the projected lattice, instead of being
    /// reinterpreted as [`Sieve::rebuild`] does. The reduction work of every
    /// sieving dimension so far is thereby kept across an insertion.
    ///
    /// `g` must already hold the new basis and `old` the block rows
    /// `[base, r)` as they were when the coefficients were last written (i.e.
    /// a snapshot taken just before the insertion). Only the current context
    /// `π_l` is preserved: coefficients below `l` are dropped, which is what
    /// makes each vector the canonical representative of its class in `π_l`,
    /// exactly as [`Sieve::shrink_left`] leaves them.
    ///
    /// Returns `false`, having changed nothing, when the rewrite is impossible
    /// — when the *lattice* `π_l(L)` changed rather than only its basis, which
    /// an LLL step across the left end of the block can do — or when the new
    /// coefficients would not fit; the caller must then [`Sieve::rebuild`].
    fn carry(&mut self, g: &Gso, old: &[Vec<Int>]) -> bool {
        let (st, lo) = (self.stride, self.lo);
        // Row `j − lo` of `v` holds the coefficients of the old row `base + j`
        // over the new rows: `old = V·new` (modulo the rows left of `base`),
        // so a vector `x·old` becomes `(x·V)·new`.
        let mut v = vec![0i64; (st - lo) * st];
        let mut vmax = 0i64;
        for j in lo..st {
            let Some(c) = project_coeffs(g, self.base, self.base + st, &old[j]) else {
                return false;
            };
            for &e in &c {
                vmax = vmax.max(e.abs());
            }
            v[(j - lo) * st..(j - lo + 1) * st].copy_from_slice(&c);
        }
        let xmax = self
            .x
            .iter()
            .fold(0i64, |m, &e| m.max(i64::from(e).abs()))
            .max(1);
        // One bound instead of a checked multiply-add per term.
        if i128::from(vmax) * i128::from(xmax) * (st - lo) as i128 > i128::from(i64::MAX) {
            return false;
        }
        let mut bad: Vec<u32> = Vec::new();
        let mut acc = vec![0i64; st];
        for kk in 0..self.len() {
            let s = kk * st;
            acc[lo..].fill(0);
            for j in lo..st {
                let xj = i64::from(self.x[s + j]);
                if xj == 0 {
                    continue;
                }
                let row = &v[(j - lo) * st..(j - lo + 1) * st];
                for (a, &e) in acc[lo..].iter_mut().zip(&row[lo..]) {
                    *a += xj * e;
                }
            }
            let mut zero = true;
            let mut fits = true;
            for &a in &acc[lo..] {
                zero &= a == 0;
                fits &= a <= i64::from(i32::MAX) && a >= i64::from(i32::MIN);
            }
            if zero || !fits {
                bad.push(kk as u32);
                continue;
            }
            self.x[s..s + lo].fill(0);
            for (xe, &a) in self.x[s + lo..s + st].iter_mut().zip(&acc[lo..]) {
                *xe = a as i32;
            }
        }
        self.read_gso(g);
        self.refresh();
        self.taps.clear();
        for kk in bad {
            self.sample(kk as usize);
        }
        true
    }

    /// [`Sieve::carry`], falling back to [`Sieve::rebuild`] when the database
    /// cannot be carried.
    fn carry_or_rebuild(&mut self, g: &Gso, old: &[Vec<Int>]) {
        if !self.carry(g, old) {
            self.rebuild(g);
        }
    }

    /// The coefficients (over the rows `[l, r)`) of the shortest database
    /// vector, for insertion at `l`.
    fn best_in_db(&self) -> Option<Vec<i64>> {
        let mut best = (f64::INFINITY, 0usize);
        for (kk, &n) in self.nrm.iter().enumerate() {
            if n < best.0 {
                best = (n, kk);
            }
        }
        if !best.0.is_finite() {
            return None;
        }
        let s = best.1 * self.stride;
        let x: Vec<i64> = (self.lo..self.stride)
            .map(|j| i64::from(self.x[s + j]))
            .collect();
        x.iter().any(|&v| v != 0).then_some(x)
    }

    /// Recomputes every vector's coordinates and norm from its integer
    /// coefficients. The coordinates are updated in place by the reduction
    /// passes, so they slowly drift (each reduction is a near-cancellation);
    /// `x` is the source of truth, and this restores agreement. Costs
    /// `O(N·d²)`, i.e. as much as a whole bucketing pass, so it runs once per
    /// sieving dimension and otherwise only per vector, on
    /// [`REFRESH_AFTER`] reductions.
    fn refresh(&mut self) {
        self.aged.fill(0);
        #[cfg(feature = "std")]
        let threads = sieve_threads(self.params.threads, self.len());
        let Sieve {
            mu,
            rn,
            stride,
            lo,
            x,
            y,
            nrm,
            ..
        } = self;
        let (st, lo) = (*stride, *lo);
        #[cfg(feature = "std")]
        if threads > 1 {
            let chunk = nrm.len().div_ceil(threads);
            let xc = x.chunks(chunk * st);
            let yc = y.chunks_mut(chunk * st);
            let nc = nrm.chunks_mut(chunk);
            run_chunks(xc.zip(yc).zip(nc), |((xs, ys), ns)| {
                refresh_chunk(xs, ys, ns, mu, rn, lo, st);
            });
            return;
        }
        refresh_chunk(x, y, nrm, mu, rn, lo, st);
    }

    /// [`Sieve::refresh`] for the single vector `kk`.
    fn refresh_one(&mut self, kk: usize) {
        let (st, lo) = (self.stride, self.lo);
        let s = kk * st;
        refresh_chunk(
            &self.x[s..s + st],
            &mut self.y[s..s + st],
            &mut self.nrm[kk..kk + 1],
            &self.mu,
            &self.rn,
            lo,
            st,
        );
        self.aged[kk] = 0;
    }

    /// Target database size in the current dimension.
    fn target_size(&self) -> usize {
        let d = self.dim();
        let want = self.params.db_size_factor * pow43_half(d);
        let want = if want.is_finite() && want > 0.0 {
            want as usize
        } else {
            usize::MAX
        };
        want.max(64 + 8 * d).min(self.params.max_db_size)
    }

    /// Samples a fresh database vector into slot `kk` (appending when `kk` is
    /// the current length): a unit coefficient on a random position in the
    /// upper half of the context, then randomized Babai rounding downwards.
    fn sample(&mut self, kk: usize) {
        let d = self.dim();
        let p = self.stride - 1 - self.rng.below((d as u64).div_ceil(2)) as usize;
        if kk == self.len() {
            self.x.extend(core::iter::repeat_n(0, self.stride));
            self.y.extend(core::iter::repeat_n(0.0, self.stride));
            self.nrm.push(0.0);
            self.aged.push(0);
            self.sk.extend(core::iter::repeat_n(0u64, SK_WORDS));
        }
        self.aged[kk] = 0;
        let s = kk * self.stride;
        self.x[s..s + self.stride].fill(0);
        self.y[s..s + self.stride].fill(0.0);
        self.x[s + p] = 1;
        self.y[s + p] = self.rn[p];
        for i in (self.lo..p).rev() {
            let mut c = 0.0;
            for j in i + 1..=p {
                let xj = self.x[s + j];
                if xj != 0 {
                    c += f64::from(xj) * self.mu[j][i];
                }
            }
            let mut xi = -round(c);
            if p - i <= 4 {
                // Randomize the top few positions, for a diverse database.
                xi += self.rng.below(3) as i64 - 1;
            }
            self.x[s + i] = xi as i32;
            self.y[s + i] = (xi as f64 + c) * self.rn[i];
        }
        self.nrm[kk] = k::norm2(self.ys(kk));
        if !self.taps.is_empty() {
            self.resketch(kk);
        }
    }

    /// Fills the database up to [`Sieve::target_size`].
    fn grow(&mut self) {
        let want = self.target_size();
        while self.len() < want {
            let kk = self.len();
            self.sample(kk);
        }
    }

    /// Sieves the current dimension to saturation (or `max_loops` passes).
    fn sieve(&mut self) {
        self.grow();
        let filter = self.len() >= BUCKET_MIN_DB && self.dim() >= FILTER_MIN_DIM;
        if filter {
            self.build_taps();
        } else {
            self.taps.clear();
        }
        let sat_bound = 4.0 / 3.0 * gaussian_heuristic_sq(&self.rn2[self.lo..]);
        let target = self.params.saturation_ratio * 0.5 * pow43_half(self.dim());
        let target = if target.is_finite() {
            target as usize
        } else {
            usize::MAX
        };
        self.refresh();
        for _ in 0..self.params.max_loops {
            // At least one pass, and the stall test before the saturation
            // test: in low dimension the expected number of lattice points
            // below `4/3·gh²` is a handful, which a *random* database already
            // meets, so saturation alone would stop the sieve before it had
            // reduced anything.
            let reductions = self.pass(filter);
            if reductions * 200 < self.len() || self.saturated(sat_bound, target) {
                break;
            }
        }
    }

    fn saturated(&self, bound: f64, target: usize) -> bool {
        if target == usize::MAX {
            return false;
        }
        let mut count = 0usize;
        for &n in &self.nrm {
            if n <= bound {
                count += 1;
                if count >= target {
                    return true;
                }
            }
        }
        false
    }

    /// One reduction pass over the database; returns the number of successful
    /// reductions.
    fn pass(&mut self, filter: bool) -> usize {
        let m = self.len();
        let mut order: Vec<u32> = (0..m as u32).collect();
        // Increasing norm: a pass reduces later (longer) vectors against
        // earlier (shorter) ones.
        order.sort_unstable_by(|&a, &b| self.nrm[a as usize].total_cmp(&self.nrm[b as usize]));
        if !filter {
            return self.reduce_group(&order, false);
        }
        self.resketch_all();
        // Spherical-cap filter: a bucket around a random center `c` holds the
        // vectors with `|⟨v, c⟩| ≥ α·‖v‖·‖c‖`; such a cap has relative measure
        // ≈ `(1 − α²)^{d/2}`, so `α = √(1 − φ^{2/d})` gives buckets of about a
        // `φ` fraction of the database.
        let d = self.dim();
        let bt = bucket_size(m);
        let phi = bt as f64 / m as f64;
        let alpha2 = (1.0 - fexp(2.0 * fln(phi) / d as f64)).clamp(0.0, 0.9);
        // About `m/bt` buckets cover the database, so each vector lands in a
        // couple of them per pass. They are filled [`BUCKET_CENTERS`] at a
        // time, which is what keeps the scan compute-bound: the database is
        // read once per *group* of centers, not once per center.
        let buckets = (m / bt).max(1) * 2;
        let groups = buckets.div_ceil(BUCKET_CENTERS);
        let mut centers: Vec<u32> = Vec::with_capacity(groups * BUCKET_CENTERS);
        let per = BUCKET_CENTERS.min(m);
        for _ in 0..groups {
            let from = centers.len();
            while centers.len() < from + per {
                // Distinct within a group: a repeat would sieve one bucket
                // twice and leave another unopened.
                let c = order[self.rng.below(m as u64) as usize];
                if !centers[from..].contains(&c) {
                    centers.push(c);
                }
            }
        }
        // Search read-only, then apply: the pass is the same whether one
        // thread or eight ran the search (see `SieveParams::with_threads`).
        let props = self.propose(&order, &centers, alpha2);
        // No sketch updates: the next pass sketches the whole database again.
        self.apply(&props, false)
    }

    /// The reductions every bucket of `centers` offers, group by group.
    fn propose_serial(&self, order: &[u32], centers: &[u32], alpha2: f64) -> Vec<(u32, u32)> {
        let mut out = Vec::new();
        let mut gs: Vec<Vec<u32>> = vec![Vec::new(); BUCKET_CENTERS];
        let mut cmat = vec![0.0f64; BUCKET_CENTERS * self.dim()];
        for cs in centers.chunks(BUCKET_CENTERS) {
            self.bucket_group(order, cs, alpha2, &mut cmat, &mut gs);
            for g in &gs {
                self.propose_group(g, &mut out);
            }
        }
        out
    }

    /// Fills the [`BUCKET_CENTERS`] buckets of the centers `cs` in one pass
    /// over the database: `gs[c]` collects the indices, in `order` (so by
    /// increasing norm), whose coordinate vector lies in the spherical cap
    /// `|⟨v, cs[c]⟩|² ≥ α²·‖v‖²·‖cs[c]‖²`. `cmat` is scratch of
    /// `BUCKET_CENTERS·dim()` entries.
    ///
    /// Purely a read of the database, so the buckets of several groups can be
    /// built at once.
    fn bucket_group(
        &self,
        order: &[u32],
        cs: &[u32],
        alpha2: f64,
        cmat: &mut [f64],
        gs: &mut [Vec<u32>],
    ) {
        let d = self.dim();
        // `∞` for a center this group does not have (only the last group can
        // be short): nothing enters that bucket.
        let mut cn = [f64::INFINITY; BUCKET_CENTERS];
        for g in gs.iter_mut() {
            g.clear();
        }
        for (c, &ci) in cs.iter().enumerate() {
            let y = self.ys(ci as usize);
            for i in 0..d {
                cmat[i * BUCKET_CENTERS + c] = y[i];
            }
            cn[c] = alpha2 * self.nrm[ci as usize];
        }
        // Keep input order within each bucket: reductions rely on the
        // entries being sorted by norm. A center passes its own test.
        let mut collect = |ki: u32, dots| {
            let mut bits = k::bucket_mask(dots, cn, self.nrm[ki as usize]);
            while bits != 0 {
                gs[bits.trailing_zeros() as usize].push(ki);
                bits &= bits - 1;
            }
        };
        let (pairs, tail) = order.as_chunks::<2>();
        for &[i, j] in pairs {
            let [x, y] = k::dot_many_pair(self.ys(i as usize), self.ys(j as usize), cmat);
            collect(i, x);
            collect(j, y);
        }
        if let &[i] = tail {
            let mut dots = [0.0; BUCKET_CENTERS];
            k::dot_many(self.ys(i as usize), cmat, &mut dots);
            collect(i, dots);
        }
    }

    /// Pairwise Gauss reduction inside a group of database indices, which must
    /// be sorted by increasing norm. With `filter`, pairs are pre-screened by
    /// their SimHash distance.
    fn reduce_group(&mut self, group: &[u32], filter: bool) -> usize {
        let mut reductions = 0usize;
        for (ai, &aki) in group.iter().enumerate() {
            let a = aki as usize;
            let an = self.nrm[a];
            self.load(a);
            let mut ask = [0u64; SK_WORDS];
            ask.copy_from_slice(&self.sk[a * SK_WORDS..(a + 1) * SK_WORDS]);
            for &bki in &group[ai + 1..] {
                let b = bki as usize;
                if self.nrm[b] < an {
                    continue; // only the longer vector of a pair is replaced
                }
                if filter {
                    let h = k::xor_popcount(&ask, &self.sk[b * SK_WORDS..(b + 1) * SK_WORDS]);
                    if h > XPC && h < SK_BITS as u32 - XPC {
                        continue;
                    }
                }
                if self.fold(an, self.aged[a], b, filter) {
                    reductions += 1;
                }
            }
        }
        reductions
    }

    /// The reductions a group (sorted by increasing norm) offers, found
    /// read-only: for every vector of the group, the one partner that would
    /// shorten it most, as a `(reduced, partner)` index pair appended to
    /// `out`. The caller applies them with [`Sieve::apply`].
    ///
    /// This is [`Sieve::reduce_group`] turned inside out — the reduced vector
    /// in the outer loop — so that it never writes to the database and several
    /// groups can be searched at once. It does mean a vector is reduced at
    /// most once per group instead of once per partner.
    fn propose_group(&self, group: &[u32], out: &mut Vec<(u32, u32)>) {
        for (bi, &bki) in group.iter().enumerate() {
            let b = bki as usize;
            let bn = self.nrm[b];
            let ys = self.ys(b);
            let bsk = &self.sk[b * SK_WORDS..(b + 1) * SK_WORDS];
            // Beat `b`'s own norm, by the same margin `fold` insists on.
            let mut best = (bn * (1.0 - 1e-9), u32::MAX);
            for &aki in &group[..bi] {
                let a = aki as usize;
                let an = self.nrm[a]; // ≤ bn: the group is sorted
                let h = k::xor_popcount(bsk, &self.sk[a * SK_WORDS..(a + 1) * SK_WORDS]);
                if h > XPC && h < SK_BITS as u32 - XPC {
                    continue;
                }
                let adot = 2.0 * k::dot(ys, self.ys(a)).abs();
                if adot <= an {
                    continue;
                }
                let new_norm = bn + an - adot;
                if new_norm < best.0 {
                    best = (new_norm, aki);
                }
            }
            if best.1 != u32::MAX {
                out.push((bki, best.1));
            }
        }
    }

    /// Split only between complete bucket groups. Keep proposals in
    /// group order so applying them gives the same result for every split.
    fn propose(&self, order: &[u32], centers: &[u32], alpha2: f64) -> Vec<(u32, u32)> {
        #[cfg(feature = "std")]
        {
            let groups = centers.len().div_ceil(BUCKET_CENTERS);
            let threads = sieve_threads(self.params.threads, self.len()).min(groups);
            if threads > 1 {
                let chunk = groups.div_ceil(threads) * BUCKET_CENTERS;
                return scope::run(centers.len().div_ceil(chunk), |i| {
                    let end = ((i + 1) * chunk).min(centers.len());
                    self.propose_serial(order, &centers[i * chunk..end], alpha2)
                })
                .concat();
            }
        }
        self.propose_serial(order, centers, alpha2)
    }

    /// Applies the reductions [`Sieve::propose_group`] found, in order,
    /// re-deciding each one against the current state of the database (the
    /// vectors may have moved since, and a stale pair is simply skipped).
    /// Returns how many were applied.
    fn apply(&mut self, props: &[(u32, u32)], filter: bool) -> usize {
        let mut reductions = 0usize;
        for &(bki, aki) in props {
            let (a, b) = (aki as usize, bki as usize);
            if a == b {
                continue;
            }
            let an = self.nrm[a];
            if self.nrm[b] < an {
                continue;
            }
            self.load(a);
            if self.fold(an, self.aged[a], b, filter) {
                reductions += 1;
            }
        }
        reductions
    }

    /// Copies vector `a` into the scratch buffers, where [`Sieve::fold`] reads
    /// it (the database it writes to aliases it otherwise).
    fn load(&mut self, a: usize) {
        let s = a * self.stride;
        self.sx[self.lo..].copy_from_slice(&self.x[s + self.lo..s + self.stride]);
        self.sy[self.lo..].copy_from_slice(&self.y[s + self.lo..s + self.stride]);
    }

    /// Replaces vector `b` by `b ∓ a` — `a` being in the scratch buffers with
    /// squared norm `a_norm` and error budget `a_aged` — when that shortens
    /// `b`, which is exactly when `2|⟨a, b⟩| > ‖a‖²`. Returns whether it did.
    fn fold(&mut self, a_norm: f64, a_aged: u8, b: usize, filter: bool) -> bool {
        let bn = self.nrm[b];
        let dot = k::dot(self.ys(b), &self.sy[self.lo..]);
        let adot = 2.0 * dot.abs();
        if adot <= a_norm {
            return false;
        }
        let new_norm = bn + a_norm - adot;
        if new_norm >= bn * (1.0 - 1e-9) {
            return false;
        }
        let sign: i32 = if dot > 0.0 { 1 } else { -1 };
        // Coefficients first: skip the reduction if they would outgrow `i32`
        // (which does not happen in practice).
        let t = b * self.stride;
        let mut zero = true;
        for j in self.lo..self.stride {
            let v = i64::from(self.x[t + j]) - i64::from(sign) * i64::from(self.sx[j]);
            if v > i64::from(i32::MAX) || v < i64::from(i32::MIN) {
                return false;
            }
            zero &= v == 0;
            self.nx[j] = v as i32;
        }
        if zero {
            // Collision: this slot is resampled and left alone.
            self.sample(b);
            return false;
        }
        self.x[t + self.lo..t + self.stride].copy_from_slice(&self.nx[self.lo..]);
        let (ys, sy) = (
            &mut self.y[t + self.lo..t + self.stride],
            &self.sy[self.lo..],
        );
        if sign > 0 {
            k::sub_into(ys, sy);
        } else {
            k::add_into(ys, sy);
        }
        // Recomputed, not updated to `new_norm`: the incremental formula
        // drifts badly over a chain of reductions (each one is a
        // near-cancellation), and a wrong norm derails the pair test of every
        // later pass.
        self.nrm[b] = k::norm2(&self.y[t + self.lo..t + self.stride]);
        // A reduction cancels: the coordinates' relative error is multiplied
        // by `‖b‖²/‖b ∓ a‖²` (and one more rounding is added). Charge that to
        // the vector's error budget and recompute its coordinates from its
        // coefficients when the budget runs out, which is what keeps the
        // database's norms trustworthy without a full `refresh` per pass.
        let amp = frexp(bn / self.nrm[b].max(f64::MIN_POSITIVE))
            .1
            .clamp(0, 60) as u8;
        self.aged[b] = self.aged[b].max(a_aged).saturating_add(1 + amp);
        if self.aged[b] >= REFRESH_AFTER {
            self.refresh_one(b);
        }
        if filter {
            self.resketch(b);
        }
        true
    }

    /// Draws the SimHash taps for the current context.
    fn build_taps(&mut self) {
        let d = self.dim();
        self.taps.clear();
        for _ in 0..SK_BITS * SK_TAPS {
            self.taps.push(self.rng.below(d as u64) as u32);
        }
        self.resketch_all();
    }

    /// Recomputes the sketch of vector `kk`.
    fn resketch(&mut self, kk: usize) {
        if self.taps.is_empty() {
            return;
        }
        let (st, lo) = (self.stride, self.lo);
        sketch_chunk(
            &self.y[kk * st..(kk + 1) * st],
            &mut self.sk[kk * SK_WORDS..(kk + 1) * SK_WORDS],
            &self.taps,
            lo,
            st,
        );
    }

    /// Recomputes every sketch — `O(N)`, but with [`SK_BITS`]·[`SK_TAPS`]
    /// coordinate reads per vector it is one of a pass's larger terms, so it
    /// is shared over the workers like [`Sieve::refresh`].
    fn resketch_all(&mut self) {
        if self.taps.is_empty() {
            return;
        }
        #[cfg(feature = "std")]
        let threads = sieve_threads(self.params.threads, self.len());
        let Sieve {
            stride,
            lo,
            y,
            sk,
            taps,
            ..
        } = self;
        let (st, lo) = (*stride, *lo);
        #[cfg(feature = "std")]
        if threads > 1 {
            let chunk = (y.len() / st).div_ceil(threads);
            let yc = y.chunks(chunk * st);
            let sc = sk.chunks_mut(chunk * SK_WORDS);
            run_chunks(yc.zip(sc), |(ys, ss)| sketch_chunk(ys, ss, taps, lo, st));
            return;
        }
        sketch_chunk(y, sk, taps, lo, st);
    }

    /// Lifts every database vector to the base position by Babai's nearest
    /// plane over `[base, l)` and returns the coefficients (over the rows
    /// `[base, r)`) and the squared norm of the shortest lift.
    fn best_lift(&self) -> Option<(Vec<i64>, f64)> {
        let mut best: Option<(Vec<i64>, f64)> = None;
        let mut x = vec![0i64; self.stride];
        for kk in 0..self.len() {
            let s = kk * self.stride;
            for j in self.lo..self.stride {
                x[j] = i64::from(self.x[s + j]);
            }
            let mut norm = self.nrm[kk];
            for i in (0..self.lo).rev() {
                let mut c = 0.0;
                for j in i + 1..self.stride {
                    if x[j] != 0 {
                        c += x[j] as f64 * self.mu[j][i];
                    }
                }
                let xi = -round(c);
                x[i] = xi;
                let yi = (xi as f64 + c) * self.rn[i];
                norm += yi * yi;
            }
            if best.as_ref().is_none_or(|(_, b)| norm < *b) {
                best = Some((x.clone(), norm));
            }
        }
        best
    }
}

/// The exact integer coefficients of `v` over the rows `[base, r)` of `g` in
/// the projected lattice `π_base`, i.e. the `c_i` with
/// `π_base(v) = Σ c_i·π_base(b_i)`.
///
/// `None` when no such integers exist — `π_base(v)` is then not in
/// `π_base(L(b_base, …, b_{r−1}))` at all — or when one does not fit in `i64`.
fn project_coeffs(g: &Gso, base: usize, r: usize, v: &[Int]) -> Option<Vec<i64>> {
    // `Λ_i = ⟨v, dᵢ·b*ᵢ⟩ ∈ ℤ`, by the same exact recursion the integral
    // Gram–Schmidt update uses (which is where the divisions' exactness comes
    // from): `Λ_i = (d_t·Λ_i − Λ_t·λ_{i,t})/d_t` unrolled over `t < i`.
    let (d, lam) = g.exact(r);
    let mut lamv: Vec<Int> = Vec::with_capacity(r);
    for i in 0..r {
        let mut u = Int::ZERO;
        for (a, b) in v.iter().zip(&g.b[i]) {
            u.addmul(a, b);
        }
        for t in 0..i {
            u = d[t + 1]
                .mul(&u)
                .sub(&lamv[t].mul(&lam[i][t]))
                .div_exact(&d[t]);
        }
        lamv.push(u);
    }
    // `⟨v, b*ᵢ⟩/‖b*ᵢ‖² = Σ_{j≥i} c_j·μ_{j,i}` (with `μ_{i,i} = 1`), solved from
    // the top down: `c_i = (Λ_i − Σ_{j>i} c_j·λ_{j,i})/d_{i+1}`. Only indices
    // `≥ base` appear because `b*ᵢ ⊥ b_0, …, b_{base−1}` for those.
    let mut c = vec![0i64; r - base];
    for i in (base..r).rev() {
        let mut num = lamv[i].clone();
        for j in i + 1..r {
            let cj = c[j - base];
            if cj != 0 {
                num = num.sub(&Int::from_i64(cj).mul(&lam[j][i]));
            }
        }
        let (q, rem) = num.div_rem(&d[i + 1])?;
        if !rem.is_zero() {
            return None;
        }
        c[i - base] = q.to_i64()?;
    }
    Some(c)
}

/// Sketches the database vectors whose coordinates are `y` (`stride` entries
/// per vector, the context being `[lo, stride)`): one bit per tap group, the
/// sign of an alternating sum of four coordinates (Charikar's SimHash over a
/// sparse random projection).
fn sketch_chunk(y: &[f64], sk: &mut [u64], taps: &[u32], lo: usize, stride: usize) {
    for (ys, ss) in y.chunks(stride).zip(sk.chunks_mut(SK_WORDS)) {
        let v = &ys[lo..];
        for (w, word) in ss.iter_mut().enumerate() {
            let mut bits = 0u64;
            for bit in 0..64 {
                let t = (w * 64 + bit) * SK_TAPS;
                let e = v[taps[t] as usize] - v[taps[t + 1] as usize] + v[taps[t + 2] as usize]
                    - v[taps[t + 3] as usize];
                bits |= u64::from(e > 0.0) << bit;
            }
            *word = bits;
        }
    }
}

/// Recomputes the coordinates `y` and squared norms `nrm` of the database
/// vectors whose coefficients are `x` (`stride` entries per vector, the
/// context being `[lo, stride)`), the kernel shared by the sequential and the
/// threaded [`Sieve::refresh`].
fn refresh_chunk(
    x: &[i32],
    y: &mut [f64],
    nrm: &mut [f64],
    mu: &[Vec<f64>],
    rn: &[f64],
    lo: usize,
    stride: usize,
) {
    for ((xs, ys), n) in x.chunks(stride).zip(y.chunks_mut(stride)).zip(nrm) {
        for i in lo..stride {
            let mut c = 0.0;
            for j in i + 1..stride {
                let xj = xs[j];
                if xj != 0 {
                    c += f64::from(xj) * mu[j][i];
                }
            }
            ys[i] = (f64::from(xs[i]) + c) * rn[i];
        }
        *n = k::norm2(&ys[lo..]);
    }
}

/// Target bucket size of a BGJ1 pass: balancing the `m·rounds·d` filter cost
/// against the `rounds·bucket²·d` pair cost gives `bucket ≈ √m`.
fn bucket_size(m: usize) -> usize {
    let mut r = 1usize;
    while (r + 1) * (r + 1) <= m {
        r += 1;
    }
    (2 * r).max(64).min(m)
}

// ---------------------------------------------------------------------------
// `core`-only floating point helpers
// ---------------------------------------------------------------------------

const LN_4_3: f64 = 0.287_682_072_451_780_93;
/// `√(4/3)`.
const SQRT_4_3: f64 = 1.154_700_538_379_251_5;
const LN_2: f64 = core::f64::consts::LN_2;

/// Nearest integer (`f64::round` is unavailable in `core`); `|x| < 2^62`.
fn round(x: f64) -> i64 {
    let y = x + 0.5;
    let t = y as i64;
    if (t as f64) > y { t - 1 } else { t }
}

/// `x·2^e`.
fn ldexp(mut x: f64, mut e: i64) -> f64 {
    let pow2 = |k: i64| f64::from_bits(((k + 1023) as u64) << 52);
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

/// `x = m·2^e` with `m ∈ [1, 2)`, for finite `x > 0`.
fn frexp(x: f64) -> (f64, i64) {
    let bits = x.to_bits();
    let be = ((bits >> 52) & 0x7ff) as i64;
    if be == 0 {
        // Subnormal: scale into the normal range first.
        let (m, e) = frexp(x * ldexp(1.0, 200));
        return (m, e - 200);
    }
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    (m, be - 1023)
}

/// Square root (`f64::sqrt` is unavailable in `core`): exponent halving plus
/// Newton iterations, accurate to a few ulp.
fn fsqrt(x: f64) -> f64 {
    if x.is_nan() || !x.is_finite() {
        return x;
    }
    if x <= 0.0 {
        return 0.0;
    }
    let (m, e) = frexp(x);
    // An even exponent makes the halving exact.
    let (m, e) = if e % 2 == 0 { (m, e) } else { (m * 2.0, e - 1) };
    let mut y = 0.5 * m + 0.5; // m ∈ [1, 4): within 20% of √m
    for _ in 0..5 {
        y = 0.5 * (y + m / y);
    }
    ldexp(y, e / 2)
}

/// Natural logarithm (`f64::ln` is unavailable in `core`): `ln(m·2^e)` with
/// `ln m` from the `atanh` series, whose argument is at most `1/3`.
fn fln(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let (m, e) = frexp(x);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    // Σ_{k odd} t^k/k, summed downwards; `t ≤ 1/3`, so `t^27 < 2^-43·t`.
    let mut sum = 0.0;
    let mut i = 27i32;
    while i >= 1 {
        sum = sum * t2 + 1.0 / f64::from(i);
        i -= 2;
    }
    2.0 * t * sum + e as f64 * LN_2
}

/// Exponential (`f64::exp` is unavailable in `core`): `exp(k·ln2 + r)` with
/// `|r| ≤ ln2/2` from the Taylor series.
fn fexp(x: f64) -> f64 {
    if x > 1024.0 * LN_2 {
        return f64::INFINITY;
    }
    if x < -1080.0 * LN_2 {
        return 0.0;
    }
    let k = round(x / LN_2);
    let r = x - k as f64 * LN_2;
    let mut sum = 1.0;
    let mut i = 16i32;
    while i >= 1 {
        sum = 1.0 + sum * r / f64::from(i);
        i -= 1;
    }
    ldexp(sum, k)
}

/// `(4/3)^{d/2}`.
fn pow43_half(d: usize) -> f64 {
    let mut p = 1.0;
    for _ in 0..d {
        p *= SQRT_4_3;
        if p > 1e300 {
            return f64::INFINITY;
        }
    }
    p
}

/// The Gaussian heuristic `gh² ≈ (d/2πe)·det^{2/d}` of a projected lattice,
/// from its `‖b*_i‖²` profile.
fn gaussian_heuristic_sq(rn2: &[f64]) -> f64 {
    let d = rn2.len();
    if d == 0 {
        return 0.0;
    }
    let mut s = 0.0;
    for &v in rn2 {
        s += fln(v);
    }
    fexp(s / d as f64) * d as f64 / (2.0 * core::f64::consts::PI * core::f64::consts::E)
}

/// xorshift64 — the sieve's sampler; deterministic given its seed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform-ish in `[0, n)` (`n > 0`).
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::lattice::{bkz_reduce, lll_reduce, shortest_vector};

    fn iv(v: &[i64]) -> Vec<Int> {
        v.iter().map(|&x| Int::from_i64(x)).collect()
    }

    fn rng_basis(rng: &mut Rng, n: usize, range: i64) -> Vec<Vec<Int>> {
        loop {
            let b: Vec<Vec<Int>> = (0..n)
                .map(|_| {
                    (0..n)
                        .map(|_| Int::from_i64(rng.below(2 * range as u64 + 1) as i64 - range))
                        .collect()
                })
                .collect();
            if Gso::new(b.clone()).is_some() {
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

    #[cfg(feature = "parallel")]
    #[test]
    fn worker_budget_counts_caller_and_caps_nested_sieves() {
        use crate::parallel::{threads, with_threads};
        let caller = std::thread::current().id();
        with_threads(3, || {
            let n = sieve_threads(8, THREAD_MIN_DB);
            assert_eq!(n, threads());
            assert_eq!(sieve_threads(8, THREAD_MIN_DB - 1), 1);
            assert_eq!(sieve_threads(0, THREAD_MIN_DB), 1);
            let ids = scope::run(n, |_| {
                assert_eq!(sieve_threads(8, THREAD_MIN_DB), 1);
                std::thread::current().id()
            });
            assert_eq!(ids.len(), n);
            assert_eq!(ids[0], caller);
        });
    }

    #[cfg(feature = "std")]
    #[test]
    fn threaded_sieve_preserves_coordinates_sketches_and_proposal_order() {
        let g = lll99(&rng_basis(&mut Rng::new(7), 12, 30));
        let compute = |threads| {
            let params = SieveParams::new(12).with_threads(threads);
            let mut s = Sieve::new(&g, 0, 12, &params, 42);
            for _ in 0..12 {
                s.extend_left();
            }
            for i in 0..THREAD_MIN_DB + 3 {
                s.sample(i);
            }
            s.refresh();
            s.build_taps();
            let mut order: Vec<u32> = (0..256).collect();
            order.sort_unstable_by(|&i, &j| s.nrm[i as usize].total_cmp(&s.nrm[j as usize]));
            let props = s.propose(&order, &order[..5 * BUCKET_CENTERS], 0.1);
            assert!(!props.is_empty());
            (s.y, s.nrm, s.sk, props)
        };
        let expected = compute(1);
        assert_eq!(compute(3), expected);
        #[cfg(feature = "parallel")]
        assert_eq!(crate::parallel::with_threads(1, || compute(3)), expected);
    }

    #[test]
    fn float_helpers() {
        for &x in &[1e-300, 1e-5, 0.25, 1.0, 2.0, 3.0, 1e5, 1e300] {
            let s = fsqrt(x);
            assert!((s * s / x - 1.0).abs() < 1e-14, "sqrt({x}) = {s}");
            let l = fln(x);
            assert!((fexp(l) / x - 1.0).abs() < 1e-13, "ln/exp({x})");
        }
        assert_eq!(fsqrt(0.0), 0.0);
        assert_eq!(fsqrt(4.0), 2.0);
        assert_eq!(fln(0.0), f64::NEG_INFINITY);
        assert_eq!(fexp(0.0), 1.0);
        assert!((fln(core::f64::consts::E) - 1.0).abs() < 1e-15);
        assert!((fexp(1.0) - core::f64::consts::E).abs() < 1e-15);
        assert!((pow43_half(2) - 4.0 / 3.0).abs() < 1e-15);
        assert_eq!(round(-0.5), 0);
        assert_eq!(round(2.5), 3);
        // Gaussian heuristic of Zⁿ: gh² ≈ n/2πe.
        let rn2 = vec![1.0; 40];
        let gh = gaussian_heuristic_sq(&rn2);
        assert!((gh - 40.0 / (2.0 * core::f64::consts::PI * core::f64::consts::E)).abs() < 1e-12);
    }

    /// The `f64` coordinates the kernel keeps agree with the exact norms of
    /// the integer combinations they claim to represent.
    #[test]
    fn paired_buckets_match_scalar_scan() {
        let mut rng = Rng::new(0x5eed_a007);
        let g = lll99(&rng_basis(&mut rng, 12, 30));
        let params = SieveParams::new(12);
        let mut s = Sieve::new(&g, 0, 12, &params, 42);
        for _ in 0..11 {
            s.extend_left();
        }
        s.grow();
        let mut order: Vec<u32> = (0..s.len() as u32).collect();
        order.sort_unstable_by(|&i, &j| s.nrm[i as usize].total_cmp(&s.nrm[j as usize]));
        let mut mat = vec![0.0; BUCKET_CENTERS * s.dim()];
        let mut groups = vec![Vec::new(); BUCKET_CENTERS];
        for count in [BUCKET_CENTERS, 3, 1] {
            let centers = &order[..count];
            for end in [0, 1, 12, 13] {
                let scan = &order[..end];
                s.bucket_group(scan, centers, 0.1, &mut mat, &mut groups);
                for (group, &c) in groups.iter().zip(centers) {
                    let yc = s.ys(c as usize);
                    let expected: Vec<u32> = scan
                        .iter()
                        .copied()
                        .filter(|&i| {
                            let dot: f64 =
                                s.ys(i as usize).iter().zip(yc).map(|(x, y)| x * y).sum();
                            dot * dot >= 0.1 * s.nrm[c as usize] * s.nrm[i as usize]
                        })
                        .collect();
                    assert_eq!(*group, expected);
                }
                assert!(groups[count..].iter().all(Vec::is_empty));
            }
        }
    }

    #[test]
    fn coordinates_match_exact_norms() {
        let mut rng = Rng::new(0x5eed_a001);
        let params = SieveParams::new(0);
        for n in [6usize, 10, 14] {
            let b = rng_basis(&mut rng, n, 20);
            let g = lll99(&b);
            let mut s = Sieve::new(&g, 0, n, &params, 42);
            for _ in 0..n {
                s.extend_left();
            }
            s.grow();
            s.pass(false);
            assert_eq!(s.dim(), n);
            for kk in 0..s.len().min(50) {
                let x: Vec<i64> = (0..n).map(|j| i64::from(s.x[kk * n + j])).collect();
                let exact = sq_norm(&g.combine(0, &x)).to_f64();
                // The context is the whole basis, so this is the full norm.
                assert!(
                    (s.nrm[kk] / exact - 1.0).abs() < 1e-9,
                    "n={n} k={kk}: {} vs {exact}",
                    s.nrm[kk]
                );
                assert!((k::norm2(s.ys(kk)) / exact - 1.0).abs() < 1e-9);
            }
        }
    }

    /// Lifting a projected vector produces the coefficients of a genuine
    /// lattice vector whose exact norm matches the lift's own estimate.
    #[test]
    fn lift_norms_match_exact() {
        let mut rng = Rng::new(0x5eed_a002);
        let params = SieveParams::new(0);
        for n in [10usize, 16] {
            let b = rng_basis(&mut rng, n, 25);
            let g = lll99(&b);
            let mut s = Sieve::new(&g, 0, n, &params, 7);
            for _ in 0..n - 4 {
                s.extend_left();
            }
            s.sieve();
            let (x, nrm) = s.best_lift().unwrap();
            let v = g.combine(0, &x);
            let exact = sq_norm(&v).to_f64();
            assert!((nrm / exact - 1.0).abs() < 1e-6, "{nrm} vs {exact}");
        }
    }

    /// Carrying the database through an insertion keeps every vector: with the
    /// context at the whole block (`π_0`, so the projection itself cannot
    /// change) the multiset of norms is preserved, which is exactly the
    /// reduction work `rebuild` throws away.
    #[test]
    fn carry_preserves_the_database() {
        let mut rng = Rng::new(0x5eed_a005);
        let params = SieveParams::new(0);
        let lll = Delta::new(&Rational::new(Int::from_i64(99), Int::from_i64(100)));
        for n in [12usize, 20] {
            let b = rng_basis(&mut rng, n, 30);
            let mut g = lll99(&b);
            let mut s = Sieve::new(&g, 0, n, &params, 11);
            for _ in 0..n {
                s.extend_left();
            }
            s.sieve();
            let mut before: Vec<f64> = s.nrm.clone();
            before.sort_by(f64::total_cmp);
            let x = s.best_in_db().expect("nonempty database");
            let old = g.b.clone();
            g.insert(0, &x);
            g.lll(0, n, &lll);
            assert!(s.carry(&g, &old), "n={n}: carry failed");
            let mut after: Vec<f64> = s.nrm.clone();
            after.sort_by(f64::total_cmp);
            assert_eq!(before.len(), after.len());
            for (p, q) in before.iter().zip(&after) {
                assert!((p / q - 1.0).abs() < 1e-6, "n={n}: {p} vs {q}");
            }
            // The rewritten coefficients still denote those very vectors.
            for kk in 0..s.len().min(20) {
                let xs: Vec<i64> = (0..n).map(|j| i64::from(s.x[kk * n + j])).collect();
                let exact = sq_norm(&g.combine(0, &xs)).to_f64();
                assert!((s.nrm[kk] / exact - 1.0).abs() < 1e-9, "n={n} k={kk}");
            }
        }
    }

    #[test]
    fn moving_pump_refreshes_exact_coordinates() {
        let mut rng = Rng::new(0x5eed_a006);
        let n = 24;
        let b = rng_basis(&mut rng, n, 500);
        let params = SieveParams::new(8).with_pump_down(true);
        let delta = Delta::new(&params.delta);
        let lll = delta.capped();
        let mut g = lll99(&b);
        for k in [0, 1, 4, 2, 10, 16] {
            // Give each pump a pending tail, even when it finds no candidate.
            g.insert_and_lll(k, &[1, 0, -1], k + 4, &lll);
            let end = k + 8;
            pump(&mut g, k, end, &params, &delta, &lll, &mut rng, usize::MAX);
            let fresh = Gso::new(g.b.clone()).unwrap();
            assert_eq!(g.exact(end), fresh.exact(end));
            for i in k..end {
                let mut want = vec![0; end - k];
                want[i - k] = 1;
                assert_eq!(project_coeffs(&g, k, end, &g.b[i]), Some(want));
            }
        }
    }

    #[test]
    fn sieve_svp_matches_exact_small() {
        let mut rng = Rng::new(0x5eed_a003);
        for n in [5usize, 8, 12, 16] {
            let b = rng_basis(&mut rng, n, 30);
            let want = sq_norm(&shortest_vector(&b).unwrap());
            let got = sieve_shortest_vector(&b).unwrap();
            assert_eq!(sq_norm(&got), want, "n={n}");
            assert_eq!(
                certified_shortest_vector(&b).map(|v| sq_norm(&v)),
                Some(want)
            );
        }
    }

    #[test]
    fn degenerate_inputs() {
        assert_eq!(sieve_shortest_vector(&[]), None);
        assert_eq!(sieve_shortest_vector(&[iv(&[0, 0])]), None);
        assert_eq!(certified_shortest_vector(&[]), None);
        assert_eq!(sieve_bkz(&[], 20), Vec::<Vec<Int>>::new());
        let sv = sieve_shortest_vector(&[iv(&[2, 4]), iv(&[1, 2])]).unwrap();
        assert!(sv == iv(&[1, 2]) || sv == iv(&[-1, -2]));
        // Dependent generators: rank drops to 2, λ1² = 2.
        let gens = vec![iv(&[2, 0]), iv(&[0, 2]), iv(&[1, 1])];
        assert_eq!(
            sq_norm(&sieve_shortest_vector(&gens).unwrap()),
            Int::from_i64(2)
        );
        assert_eq!(sieve_bkz(&gens, 10).len(), 2);
    }

    #[test]
    fn sieve_bkz_is_no_worse_than_lll() {
        let mut rng = Rng::new(0x5eed_a004);
        for n in [8usize, 12, 16] {
            let b = rng_basis(&mut rng, n, 40);
            let red = sieve_bkz_with(&b, &SieveParams::new(n).with_max_tours(1));
            assert_eq!(red.len(), n);
            let lll = lll_reduce(&b);
            assert!(sq_norm(&red[0]) <= sq_norm(&lll[0]), "n={n}");
            // Same lattice: equal Gram volume (the full check lives in tests/).
            let vol = |m: &[Vec<Int>]| Gso::new(m.to_vec()).unwrap().exact(n).0[n].clone();
            assert_eq!(vol(&red), vol(&bkz_reduce(&b, 10)), "n={n}");
        }
    }
}

//! Index calculus for discrete logarithms in prime-order subgroups of `𝔽_p*`.
//!
//! The square-root methods in the parent module ([`bsgs`](super::bsgs),
//! [`pollard_rho`](super::pollard_rho)) are generic: they work in any group and
//! cost `O(√q)` operations for a subgroup of prime order `q`. The multiplicative
//! group of a prime field has more structure — its elements are integers that
//! can be *factored* — and index calculus exploits it for a subexponential
//! `L_p[1/2]` running time (Adleman 1979; Crandall & Pomerance §6.4; HAC §3.6.5).
//!
//! # Setting
//!
//! `p` is prime, `q` is a prime with `q ∥ p − 1` (`q` divides `p − 1` but `q²`
//! does not), and `g` has order `q`. Write `c = (p − 1)/q` and
//! `u = c⁻¹ mod q`, and define the *virtual logarithm*
//!
//! ```text
//! L(x) = u · log_g(x^c)  (mod q)        for x ∈ 𝔽_p*.
//! ```
//!
//! `x ↦ x^c` maps `𝔽_p*` onto `⟨g⟩` (as `q ∥ p − 1`), so `L` is a group
//! homomorphism `𝔽_p* → ℤ/qℤ`, and `L(y) = log_g y` for every `y ∈ ⟨g⟩`. It is
//! defined on *every* small prime `ℓ`, not only on those that happen to lie in
//! the subgroup, which is what lets a factor base of small primes work inside a
//! subgroup that contains none of them. Since `c` is even, `L(−1) = 0`.
//!
//! # Algorithm
//!
//! 1. **Relations.** For exponents `e`, reduce `z = g^e mod p` to a fraction
//!    `z ≡ a/b (mod p)` with `|a|, |b| < √p` (a truncated extended Euclid,
//!    i.e. rational reconstruction). When both `a` and `b` are smooth over the
//!    factor base `ℓ₁ < … < ℓ_n ≤ B`, applying `L` gives the linear relation
//!    `Σ vᵢ(a)·L(ℓᵢ) − Σ vᵢ(b)·L(ℓᵢ) ≡ e (mod q)`. Testing two `√p`-sized
//!    numbers for smoothness is far likelier to succeed than testing one
//!    `p`-sized number.
//! 2. **Linear algebra.** Solve the sparse system modulo the prime `q` by
//!    structured Gaussian elimination (sparse primes first, sparsest pivot
//!    row), then back-substitute. Primes the system leaves undetermined are
//!    simply marked unknown.
//! 3. **Descent.** For a target `h`, search `e` until `h·g^e ≡ a/b` with `a` and
//!    `b` smooth over the *known* factor-base primes; then
//!    `log_g h = Σ vᵢ(a)·L(ℓᵢ) − Σ vᵢ(b)·L(ℓᵢ) − e (mod q)`.
//!
//! Steps 1–2 depend only on `(g, p, q)`, so [`IndexCalculus`] runs them once and
//! answers any number of step-3 queries against the stored table. Every answer
//! is checked by exponentiation before it is returned, so a result is never
//! wrong — at worst the search gives up and returns `None`.
//!
//! The search is randomized (by a fixed seed, so results are reproducible) but
//! the returned logarithm is always the unique `x ∈ [0, q)` with `g^x = h`.

use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use alloc::vec;
use alloc::vec::Vec;

use crate::int::Int;
use crate::random::SeedRng;

/// Smallest modulus accepted: below this, the square-root methods are instant
/// and the factor base would be degenerate.
const MIN_MODULUS_BITS: u32 = 16;

/// Extra relations collected beyond the number of factor-base primes seen, so
/// that the system is overdetermined and (generically) of full column rank.
const RELATION_SLACK: usize = 24;

/// Large primes up to `LARGE_PRIME_FACTOR · B` are kept in partial relations.
const LARGE_PRIME_FACTOR: u64 = 64;

/// Trial budget for a walk in the order-`q` subgroup with an `n`-prime factor
/// base: generous, but never past `2q` (the walk would be cycling).
fn walk_cap(q: &Int, n: usize) -> u64 {
    let generous = 4_000_000u64.saturating_mul(n as u64 + 1);
    q.to_u64()
        .map_or(generous, |q| generous.min(q.saturating_mul(2)))
}

/// Advances the relation walk: `z ← z·g^s`, `e ← e + s (mod q)`.
#[inline]
fn continue_walk(z: &mut Int, e: &mut Int, stride: &Int, stride_exp: &Int, p: &Int, q: &Int) {
    *z = z.mul(stride).rem_euclid(p);
    *e = e.add(stride_exp).rem_euclid(q);
}

/// Factor-base bound `B` as a function of `⌈log₂ p⌉`, chosen by measurement
/// (see the `bench_index_calculus_vs_rho` test). Linear interpolation between
/// the knots; clamped at both ends.
const SMOOTHNESS_BOUND: &[(u32, u64)] = &[
    (16, 40),
    (32, 100),
    (48, 450),
    (64, 1_500),
    (80, 3_600),
    (96, 8_000),
    (112, 16_000),
    (128, 32_000),
    (160, 100_000),
    (192, 250_000),
];

/// Measured setup cost of [`IndexCalculus::new`], as `log₂` of nanoseconds
/// times 10, against `⌈log₂ p⌉` (single core, release build). Moduli past 126
/// bits leave the machine-word fast path, hence the jump.
const SETUP_COST_LOG2_NS_X10: &[(u32, u32)] = &[
    (16, 160),
    (32, 190),
    (48, 220),
    (64, 252),
    (80, 291),
    (96, 322),
    (112, 355),
    (126, 385),
    (127, 420),
    (160, 500),
    (192, 580),
    (256, 720),
];

/// Whether index calculus is expected to beat a square-root method (Pollard
/// rho / baby-step giant-step, about `2^{q/2}·300 ns`) for a `p_bits`-bit
/// prime modulus and a `q_bits`-bit prime subgroup order.
pub(super) fn preferred(p_bits: u64, q_bits: u64) -> bool {
    let p_bits = p_bits.min(u64::from(u32::MAX)) as u32;
    let table = SETUP_COST_LOG2_NS_X10;
    let ic = if p_bits <= table[0].0 {
        table[0].1
    } else {
        table
            .windows(2)
            .find(|w| p_bits <= w[1].0)
            .map_or(u32::MAX, |w| {
                let ((b0, v0), (b1, v1)) = (w[0], w[1]);
                v0 + (v1 - v0) * (p_bits - b0) / (b1 - b0)
            })
    };
    let rho = q_bits.saturating_mul(5).saturating_add(82);
    u64::from(ic) < rho
}

/// Smoothness bound for a `bits`-bit modulus.
fn smoothness_bound(bits: u32) -> u64 {
    let table = SMOOTHNESS_BOUND;
    if bits <= table[0].0 {
        return table[0].1;
    }
    for w in table.windows(2) {
        let ((b0, v0), (b1, v1)) = (w[0], w[1]);
        if bits <= b1 {
            return v0 + (v1 - v0) * u64::from(bits - b0) / u64::from(b1 - b0);
        }
    }
    table[table.len() - 1].1
}

/// All primes `≤ limit` (sieve of Eratosthenes).
fn primes_up_to(limit: u64) -> Vec<u64> {
    let n = limit as usize;
    let mut composite = vec![false; n + 1];
    let mut out = Vec::new();
    for i in 2..=n {
        if !composite[i] {
            out.push(i as u64);
            let mut j = i * i;
            while j <= n {
                composite[j] = true;
                j += i;
            }
        }
    }
    out
}

/// A factorization over the factor base: `(prime index, exponent)` pairs with
/// strictly increasing indices.
type Factorization = Vec<(u32, u32)>;

/// The factor-base primes with precomputed data for division-free
/// divisibility tests: for odd `ℓ`, `n` is divisible by `ℓ` iff
/// `n·ℓ⁻¹ mod 2⁶⁴ ≤ ⌊(2⁶⁴ − 1)/ℓ⌋`, and then `n·ℓ⁻¹ mod 2⁶⁴` is the quotient.
#[derive(Clone, Debug)]
struct FactorBase {
    primes: Vec<u64>,
    /// `(ℓ⁻¹ mod 2⁶⁴, ⌊(2⁶⁴ − 1)/ℓ⌋)`; unused placeholder for `ℓ = 2`.
    inv: Vec<(u64, u64)>,
}

impl FactorBase {
    fn new(bound: u64) -> FactorBase {
        let primes = primes_up_to(bound);
        let inv = primes
            .iter()
            .map(|&l| {
                // Newton iteration for the 2-adic inverse of odd l.
                let mut x = l; // correct to 3 bits
                for _ in 0..5 {
                    x = x.wrapping_mul(2u64.wrapping_sub(l.wrapping_mul(x)));
                }
                (x, u64::MAX / l)
            })
            .collect();
        FactorBase { primes, inv }
    }

    fn len(&self) -> usize {
        self.primes.len()
    }
}

/// Trial-divides `n` over the factor base; `true` exactly when `n ≥ 1` is
/// smooth, with the factorization left in `out`.
fn factor_u64(n: u64, fb: &FactorBase, out: &mut Factorization) -> bool {
    out.clear();
    factor_u64_from(n, fb, 0, out) == 1
}

/// Trial-divides `n` by the factor-base primes from index `start` on,
/// appending to `out`. Returns the cofactor left over: `1` when `n` is smooth,
/// a prime `P > B` when `n = (smooth)·P` with `P < B²`, and `0` otherwise
/// (including `n = 0`).
fn factor_u64_from(mut n: u64, fb: &FactorBase, start: usize, out: &mut Factorization) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut i = start;
    if i == 0 {
        let tz = n.trailing_zeros();
        if tz > 0 {
            n >>= tz;
            out.push((0, tz));
        }
        i = 1;
    }
    let primes = &fb.primes;
    while i < primes.len() {
        if n == 1 {
            return 1;
        }
        let l = primes[i];
        // Remaining cofactor is prime once it is below l²: finish it directly.
        if l.saturating_mul(l) > n {
            return match primes[i..].binary_search(&n) {
                Ok(j) => {
                    out.push(((i + j) as u32, 1));
                    1
                }
                // A prime beyond the factor base.
                Err(_) if n > *primes.last().unwrap() => n,
                Err(_) => 0,
            };
        }
        let (inv, lim) = fb.inv[i];
        let mut quo = n.wrapping_mul(inv);
        if quo <= lim {
            let mut e = 0u32;
            loop {
                n = quo;
                e += 1;
                quo = n.wrapping_mul(inv);
                if quo > lim {
                    break;
                }
            }
            out.push((i as u32, e));
        }
        i += 1;
    }
    // Every prime ≤ B is divided out, so a cofactor below B² is prime.
    let b = *primes.last().unwrap();
    if n == 1 {
        1
    } else if n / b < b {
        n
    } else {
        0
    }
}

/// [`factor_u64`] for arbitrary-size `n ≥ 1` (used only for moduli whose `√p`
/// halves exceed a machine word).
fn factor_int(n: &Int, fb: &FactorBase, out: &mut Factorization) -> bool {
    if let Some(v) = n.to_u64() {
        return factor_u64(v, fb, out);
    }
    out.clear();
    let mut n = n.clone();
    for (i, &l) in fb.primes.iter().enumerate() {
        if let Some(v) = n.to_u64() {
            // Fell into a machine word: finish on the fast path.
            // (i ≥ 1 here: an n that fits a word returned above.)
            return factor_u64_from(v, fb, i, out) == 1;
        }
        let li = Int::from(l);
        let mut e = 0u32;
        loop {
            let (quo, rem) = n.div_rem_euclid(&li);
            if !rem.is_zero() {
                break;
            }
            n = quo;
            e += 1;
        }
        if e > 0 {
            out.push((i as u32, e));
        }
    }
    n.is_one()
}

/// Rational reconstruction: returns `(a, b)` with `z·b ≡ a (mod p)`,
/// `0 ≤ a < √p` and `0 < |b| < √p`-ish (the sign of `b` is dropped, which is
/// harmless because `L(−1) = 0`). Machine-word version for `p < 2^126`.
fn ratrec_u128(z: u128, p: u128) -> (u64, u64) {
    let (mut r0, mut r1) = (p, z);
    let (mut t0, mut t1) = (0i128, 1i128);
    // Stop at the first remainder with r² < p. Double-word steps only while
    // the remainders need them.
    while r0 > u128::from(u64::MAX) {
        if r1.checked_mul(r1).is_some_and(|sq| sq < p) {
            return (r1 as u64, t1.unsigned_abs() as u64);
        }
        let quo = r0 / r1;
        (r0, r1) = (r1, r0 - quo * r1);
        (t0, t1) = (t1, t0 - quo as i128 * t1);
    }
    // Before stopping, |t| ≤ p / r_prev ≤ √p < 2^63, so i64 cofactors suffice.
    let (mut r0, mut r1) = (r0 as u64, r1 as u64);
    let (mut t0, mut t1) = (t0 as i64, t1 as i64);
    while u128::from(r1) * u128::from(r1) >= p {
        let quo = r0 / r1;
        (r0, r1) = (r1, r0 - quo * r1);
        (t0, t1) = (t1, t0 - quo as i64 * t1);
    }
    (r1, t1.unsigned_abs())
}

/// [`ratrec_u128`] for arbitrary-size moduli.
fn ratrec_int(z: &Int, p: &Int) -> (Int, Int) {
    let (mut r0, mut r1) = (p.clone(), z.clone());
    let (mut t0, mut t1) = (Int::ZERO, Int::ONE);
    while &r1.square() >= p {
        let (quo, rem) = r0.div_rem_euclid(&r1);
        (r0, r1) = (r1, rem);
        let t2 = t0.sub(&quo.mul(&t1));
        (t0, t1) = (t1, t2);
    }
    (r1, t1.abs())
}

/// Shared smoothness-search state: modulus, factor base, scratch buffers.
struct Smooth<'a> {
    p: &'a Int,
    p_small: Option<u128>,
    fbase: &'a FactorBase,
    fa: Factorization,
    fb: Factorization,
}

/// Result of testing one candidate for smoothness.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Fail,
    /// Both halves smooth.
    Full,
    /// Smooth up to one large prime `P ∈ (B, lp_max]`, in the numerator
    /// (`false`) or the denominator (`true`).
    Partial(u64, bool),
}

impl Smooth<'_> {
    /// Writes `z ≡ a/b` and factors both halves; on success the factorizations
    /// are left in `self.fa` (numerator) and `self.fb` (denominator).
    /// Candidates with a single large prime up to `lp_max` are reported as
    /// [`Outcome::Partial`] (pass `lp_max = 0` to disable).
    fn test(&mut self, z: &Int, lp_max: u64) -> Outcome {
        if z.is_zero() {
            return Outcome::Fail;
        }
        self.fa.clear();
        self.fb.clear();
        if let Some(p) = self.p_small {
            let (a, b) = ratrec_u128(z.to_u128().expect("residue below p"), p);
            let ca = factor_u64_from(a, self.fbase, 0, &mut self.fa);
            if ca == 0 || (ca != 1 && ca > lp_max) {
                return Outcome::Fail;
            }
            let cb = factor_u64_from(b, self.fbase, 0, &mut self.fb);
            match (ca, cb) {
                (1, 1) => Outcome::Full,
                (_, 1) => Outcome::Partial(ca, false),
                (1, cb) if cb != 0 && cb <= lp_max => Outcome::Partial(cb, true),
                _ => Outcome::Fail,
            }
        } else {
            let (a, b) = ratrec_int(z, self.p);
            if factor_int(&a, self.fbase, &mut self.fa) && factor_int(&b, self.fbase, &mut self.fb)
            {
                Outcome::Full
            } else {
                Outcome::Fail
            }
        }
    }
}

/// A sparse row over `ℤ/qℤ`: `(column, nonzero coefficient)` pairs sorted by
/// column, plus the right-hand side.
#[derive(Clone)]
struct Row {
    entries: Vec<(u32, Int)>,
    rhs: Int,
}

/// `dst ← dst − f·src` (mod `q`), merging the sorted sparse rows.
fn row_axpy(dst: &mut Row, f: &Int, src: &Row, q: &Int) {
    let mut out = Vec::with_capacity(dst.entries.len() + src.entries.len());
    let (mut i, mut j) = (0, 0);
    let (a, b) = (&dst.entries, &src.entries);
    while i < a.len() || j < b.len() {
        let ca = a.get(i).map_or(u32::MAX, |e| e.0);
        let cb = b.get(j).map_or(u32::MAX, |e| e.0);
        if ca < cb {
            out.push(a[i].clone());
            i += 1;
        } else {
            let sub = f.mul(&b[j].1);
            let v = if ca == cb {
                let v = a[i].1.sub(&sub).rem_euclid(q);
                i += 1;
                v
            } else {
                sub.neg().rem_euclid(q)
            };
            j += 1;
            if !v.is_zero() {
                out.push((cb, v));
            }
        }
    }
    dst.entries = out;
    dst.rhs = dst.rhs.sub(&f.mul(&src.rhs)).rem_euclid(q);
}

/// Solves the sparse system modulo the prime `q` for `ncols` unknowns. Returns
/// one entry per column: `Some(value)` when the system pins it down uniquely,
/// `None` otherwise.
fn solve_mod_prime(mut rows: Vec<Row>, ncols: usize, q: &Int) -> Vec<Option<Int>> {
    // Column occurrence lists, maintained loosely (rows may have dropped a
    // column through cancellation; we re-check membership on use).
    let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); ncols];
    for (ri, r) in rows.iter().enumerate() {
        for &(c, _) in &r.entries {
            col_rows[c as usize].push(ri as u32);
        }
    }
    let mut used = vec![false; rows.len()];
    // pivots[k] = (column, row) in elimination order.
    let mut pivots: Vec<(u32, u32)> = Vec::new();

    // Large primes (high column index) occur rarely: eliminating them first
    // keeps fill-in confined to the already-dense small-prime columns.
    for col in (0..ncols as u32).rev() {
        let has = |r: &Row| r.entries.binary_search_by_key(&col, |e| e.0).is_ok();
        // Choose the sparsest unused row containing `col` as the pivot.
        let mut best: Option<u32> = None;
        for &ri in &col_rows[col as usize] {
            let r = &rows[ri as usize];
            if used[ri as usize] || !has(r) {
                continue;
            }
            if best.is_none_or(|b| r.entries.len() < rows[b as usize].entries.len()) {
                best = Some(ri);
            }
        }
        let Some(pr) = best else { continue };
        used[pr as usize] = true;

        // Normalize the pivot row so its `col` coefficient is 1.
        let pivot = &mut rows[pr as usize];
        let k = pivot.entries.binary_search_by_key(&col, |e| e.0).unwrap();
        let inv = pivot.entries[k].1.modinv(q).expect("q is prime");
        for e in &mut pivot.entries {
            e.1 = e.1.mul(&inv).rem_euclid(q);
        }
        pivot.rhs = pivot.rhs.mul(&inv).rem_euclid(q);
        let pivot = pivot.clone();

        // Eliminate `col` from every other unused row; record new occurrences.
        let candidates = core::mem::take(&mut col_rows[col as usize]);
        for ri in candidates {
            if used[ri as usize] {
                continue;
            }
            let r = &mut rows[ri as usize];
            let Ok(k) = r.entries.binary_search_by_key(&col, |e| e.0) else {
                continue;
            };
            let f = r.entries[k].1.clone();
            let before: Vec<u32> = r.entries.iter().map(|e| e.0).collect();
            row_axpy(r, &f, &pivot, q);
            for &(c, _) in &r.entries {
                if before.binary_search(&c).is_err() {
                    col_rows[c as usize].push(ri);
                }
            }
        }
        pivots.push((col, pr));
    }

    // Back-substitution, latest pivot first: a pivot row only mentions its own
    // column and columns pivoted later (or never — those stay unknown).
    let mut value: Vec<Option<Int>> = vec![None; ncols];
    for &(col, pr) in pivots.iter().rev() {
        let r = &rows[pr as usize];
        let mut acc = r.rhs.clone();
        let mut known = true;
        for (c, coef) in &r.entries {
            if *c == col {
                continue;
            }
            match &value[*c as usize] {
                Some(v) => acc = acc.sub(&coef.mul(v)),
                None => {
                    known = false;
                    break;
                }
            }
        }
        if known {
            value[col as usize] = Some(acc.rem_euclid(q));
        }
    }
    value
}

/// Precomputed index-calculus state for one subgroup `⟨g⟩ ⊂ 𝔽_p*` of prime
/// order `q`: the factor base and the virtual logarithms of its primes. Build
/// it once with [`IndexCalculus::new`], then answer any number of
/// [`log`](IndexCalculus::log) queries.
///
/// Requirements: `p` prime, `q` prime with `q ∥ p − 1`, and `g` of order `q`
/// (`g ≠ 1`, `g^q ≡ 1`). Pohlig–Hellman reduces every discrete logarithm in
/// `𝔽_p*` to this case; [`discrete_log`](super::discrete_log) does so and calls
/// index calculus automatically for large prime-order pieces.
///
/// # Example
///
/// ```
/// use puremp::{Int, dlog::IndexCalculus};
///
/// // A safe prime p = 2q + 1 with q prime; 4 = 2² generates the order-q subgroup.
/// let p: Int = "2000000000000447".parse().unwrap();
/// let q: Int = "1000000000000223".parse().unwrap();
/// let g = Int::from(4);
/// let ic = IndexCalculus::new(&g, &p, &q).unwrap();
/// let h = g.modpow(&Int::from(123_456_789_012u64), &p);
/// assert_eq!(ic.log(&h), Some(Int::from(123_456_789_012u64)));
/// ```
#[derive(Clone, Debug)]
pub struct IndexCalculus {
    g: Int,
    p: Int,
    q: Int,
    fbase: FactorBase,
    /// `L(ℓᵢ)` for each factor-base prime, or `None` if undetermined.
    logs: Vec<Option<Int>>,
}

impl IndexCalculus {
    /// Runs relation collection and linear algebra for `⟨g⟩ ⊂ 𝔽_p*` of prime
    /// order `q`. Returns `None` if the requirements above are not met, if `q`
    /// is too small for the subgroup to supply enough independent relations
    /// (roughly `q` below a few thousand times the factor-base size — use
    /// [`bsgs`](super::bsgs) there), or if (with negligible probability) the
    /// system leaves the logarithm table too incomplete to be useful.
    pub fn new(g: &Int, p: &Int, q: &Int) -> Option<IndexCalculus> {
        Self::with_bound(g, p, q, None)
    }

    /// [`new`](Self::new) with an explicit smoothness bound `B` (testing and
    /// tuning hook).
    fn with_bound(g: &Int, p: &Int, q: &Int, bound: Option<u64>) -> Option<IndexCalculus> {
        if !p.is_positive() || p.bit_len() < MIN_MODULUS_BITS || !p.is_prime_bpsw() {
            return None;
        }
        if !q.is_positive() || !q.is_prime_bpsw() || *q == Int::from(2) {
            return None;
        }
        let pm1 = p.sub(&Int::ONE);
        let (cof, r) = pm1.div_rem_euclid(q);
        if !r.is_zero() || cof.rem_euclid(q).is_zero() {
            return None; // need q | p − 1 and q² ∤ p − 1
        }
        let g = g.rem_euclid(p);
        if g.is_one() || g.is_zero() || !g.modpow(q, p).is_one() {
            return None;
        }

        let bound = bound
            .unwrap_or_else(|| smoothness_bound(p.bit_len()))
            .max(5);
        let fbase = FactorBase::new(bound);
        let n = fbase.len();
        let mut sm = Smooth {
            p,
            p_small: if p.bit_len() <= 126 {
                p.to_u128()
            } else {
                None
            },
            fbase: &fbase,
            fa: Vec::new(),
            fb: Vec::new(),
        };

        // Relation collection: walk z = g^e with a random stride g^s, one
        // modular multiplication per candidate. (A small stride such as g = 4
        // would make consecutive candidates z and 4z reconstruct to fractions
        // differing only by a power of 2, flooding the system with dependent
        // rows.)
        let mut rng = SeedRng::new(0x1dc0_ffee ^ p.limbs()[0]);
        let stride_exp = Int::random_below(q, &mut rng)?.max(Int::ONE);
        let stride = g.modpow(&stride_exp, p);
        let mut e = Int::random_below(q, &mut rng)?;
        let mut z = g.modpow(&e, p);
        let mut rows: Vec<Row> = Vec::new();
        let mut seen = vec![false; n];
        let mut seen_count = 0usize;
        // The walk visits each element of the order-q subgroup once per q
        // steps, so past 2q trials it is cycling: q is too small to supply
        // enough relations (and a square-root method is faster anyway).
        let trial_cap = walk_cap(q, n);
        let mut trials = 0u64;
        let mut slack = RELATION_SLACK;
        let lp_max = fbase
            .primes
            .last()
            .copied()
            .unwrap_or(0)
            .saturating_mul(LARGE_PRIME_FACTOR);
        let mut partials: BTreeMap<u64, (Row, bool)> = BTreeMap::new();
        loop {
            while rows.len() < (seen_count + slack).min(n + slack) {
                trials += 1;
                if trials > trial_cap {
                    return None;
                }
                let outcome = sm.test(&z, lp_max);
                if outcome != Outcome::Fail {
                    let mut row = Row {
                        entries: merge_relation(&sm.fa, &sm.fb, q),
                        rhs: e.clone(),
                    };
                    if let Outcome::Partial(lp, in_b) = outcome {
                        // Pair partials sharing the large prime P: with
                        // L(P) entering as +1 (numerator) or −1 (denominator),
                        // r₂ − (s₁s₂)·r₁ cancels it.
                        match partials.entry(lp) {
                            Entry::Vacant(v) => {
                                v.insert((row, in_b));
                                continue_walk(&mut z, &mut e, &stride, &stride_exp, p, q);
                                continue;
                            }
                            Entry::Occupied(o) => {
                                let (first, first_in_b) = o.get();
                                let f = if *first_in_b == in_b {
                                    Int::ONE
                                } else {
                                    q.sub(&Int::ONE)
                                };
                                row_axpy(&mut row, &f, first, q);
                            }
                        }
                    }
                    for &(c, _) in &row.entries {
                        if !seen[c as usize] {
                            seen[c as usize] = true;
                            seen_count += 1;
                        }
                    }
                    if !row.entries.is_empty() {
                        rows.push(row);
                    }
                }
                continue_walk(&mut z, &mut e, &stride, &stride_exp, p, q);
            }
            let logs = solve_mod_prime(rows.clone(), n, q);
            let known = logs.iter().filter(|v| v.is_some()).count();
            // Rank deficiency leaves whole chains unknown; when that happens,
            // gather more relations and solve again.
            if known + RELATION_SLACK >= seen_count || slack > 8 * RELATION_SLACK + n {
                break Some(IndexCalculus {
                    g,
                    p: p.clone(),
                    q: q.clone(),
                    fbase,
                    logs,
                })
                .filter(|ic| ic.logs.iter().take(8).all(Option::is_some));
            }
            slack *= 2;
        }
    }

    /// The factor-base bound `B` in use.
    pub fn smoothness_bound(&self) -> u64 {
        *self.fbase.primes.last().unwrap_or(&0)
    }

    /// Number of factor-base primes whose logarithm is known.
    pub fn known_logs(&self) -> usize {
        self.logs.iter().filter(|v| v.is_some()).count()
    }

    /// The discrete logarithm `x ∈ [0, q)` with `g^x ≡ target (mod p)`, or
    /// `None` when `target` is not in `⟨g⟩`.
    pub fn log(&self, target: &Int) -> Option<Int> {
        let (p, q) = (&self.p, &self.q);
        let h = target.rem_euclid(p);
        if h.is_zero() || !h.modpow(q, p).is_one() {
            return None; // not in the order-q subgroup
        }
        if h.is_one() {
            return Some(Int::ZERO);
        }
        let mut sm = Smooth {
            p,
            p_small: if p.bit_len() <= 126 {
                p.to_u128()
            } else {
                None
            },
            fbase: &self.fbase,
            fa: Vec::new(),
            fb: Vec::new(),
        };
        let mut rng = SeedRng::new(0xdec0_de00 ^ h.limbs()[0]);
        let stride_exp = Int::random_below(q, &mut rng)?.max(Int::ONE);
        let stride = self.g.modpow(&stride_exp, p);
        let mut e = Int::random_below(q, &mut rng)?;
        let mut z = h.mul(&self.g.modpow(&e, p)).rem_euclid(p);
        let cap = walk_cap(q, self.fbase.len());
        for _ in 0..cap {
            if sm.test(&z, 0) == Outcome::Full
                && let Some(s) = self.evaluate(&sm.fa, &sm.fb)
            {
                // L(h) + e ≡ L(a) − L(b).
                let x = s.sub(&e).rem_euclid(q);
                if self.g.modpow(&x, p) == h {
                    return Some(x);
                }
            }
            z = z.mul(&stride).rem_euclid(p);
            e = e.add(&stride_exp).rem_euclid(q);
        }
        None
    }

    /// `L(a) − L(b)` from the factorizations, or `None` if a prime involved has
    /// no known logarithm.
    fn evaluate(&self, fa: &Factorization, fb: &Factorization) -> Option<Int> {
        let mut acc = Int::ZERO;
        for &(i, k) in fa {
            acc = acc.add(&self.logs[i as usize].as_ref()?.mul(&Int::from(k)));
        }
        for &(i, k) in fb {
            acc = acc.sub(&self.logs[i as usize].as_ref()?.mul(&Int::from(k)));
        }
        Some(acc.rem_euclid(&self.q))
    }
}

/// Combines numerator/denominator factorizations into a sparse row of
/// `v(a) − v(b)` (mod `q`), dropping zero coefficients.
fn merge_relation(fa: &Factorization, fb: &Factorization, q: &Int) -> Vec<(u32, Int)> {
    let mut out = Vec::with_capacity(fa.len() + fb.len());
    let (mut i, mut j) = (0, 0);
    while i < fa.len() || j < fb.len() {
        let ca = fa.get(i).map_or(u32::MAX, |e| e.0);
        let cb = fb.get(j).map_or(u32::MAX, |e| e.0);
        let (c, v) = if ca < cb {
            i += 1;
            (ca, i64::from(fa[i - 1].1))
        } else if cb < ca {
            j += 1;
            (cb, -i64::from(fb[j - 1].1))
        } else {
            i += 1;
            j += 1;
            (ca, i64::from(fa[i - 1].1) - i64::from(fb[j - 1].1))
        };
        if v != 0 {
            out.push((c, Int::from(v).rem_euclid(q)));
        }
    }
    out
}

/// One-shot index calculus: the `x ∈ [0, q)` with `g^x ≡ h (mod p)`, for `g` of
/// prime order `q ∥ p − 1` in `𝔽_p*`. Returns `None` if the inputs do not meet
/// [`IndexCalculus`]'s requirements or `h ∉ ⟨g⟩`. To take several logarithms
/// to the same base, build an [`IndexCalculus`] once instead.
pub fn index_calculus(g: &Int, h: &Int, p: &Int, q: &Int) -> Option<Int> {
    IndexCalculus::new(g, p, q)?.log(h)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::println;

    /// A prime `p = 2kq + 1` with `q` a `qbits`-bit prime and `p` of about
    /// `pbits` bits, plus a generator `g` of the order-`q` subgroup.
    fn instance(pbits: u64, qbits: u64, seed: u64) -> (Int, Int, Int) {
        let mut rng = SeedRng::new(seed);
        loop {
            let q = Int::random_below(&Int::from(2).pow(qbits), &mut rng)
                .unwrap()
                .add(&Int::from(2).pow(qbits - 1));
            if !q.is_prime_bpsw() {
                continue;
            }
            for _ in 0..2000 {
                let k = Int::random_below(&Int::from(2).pow(pbits - qbits - 1), &mut rng)
                    .unwrap()
                    .add(&Int::from(2).pow(pbits - qbits - 2));
                let p = Int::from(2).mul(&k).mul(&q).add(&Int::ONE);
                if !p.is_prime_bpsw() || k.rem_euclid(&q).is_zero() {
                    continue;
                }
                let cof = p.sub(&Int::ONE).div_exact(&q);
                for b in 2u64.. {
                    let g = Int::from(b).modpow(&cof, &p);
                    if !g.is_one() {
                        return (p, q, g);
                    }
                }
            }
        }
    }

    #[test]
    fn helpers() {
        let primes = FactorBase::new(50);
        let mut f = Vec::new();
        assert!(factor_u64(2 * 2 * 3 * 47, &primes, &mut f));
        assert_eq!(f, vec![(0, 2), (1, 1), (14, 1)]);
        assert!(!factor_u64(2 * 53, &primes, &mut f));
        assert!(factor_u64(1, &primes, &mut f) && f.is_empty());
        let big = Int::from(3u64).pow(50).mul(&Int::from(47));
        assert!(factor_int(&big, &primes, &mut f));
        assert_eq!(f, vec![(1, 50), (14, 1)]);
        for (z, p) in [
            (123_456u128, 1_000_003u128),
            (999_999, 1_000_003),
            (7, 1_000_003),
        ] {
            let (a, b) = ratrec_u128(z, p);
            let (a, b) = (u128::from(a), u128::from(b));
            assert!(a * a < p && b != 0);
            let zb = (z * b) % p;
            assert!(zb == a || zb == p - a, "z={z}");
            let (ai, bi) = ratrec_int(&Int::from_u128(z), &Int::from_u128(p));
            assert_eq!((ai, bi), (Int::from_u128(a), Int::from_u128(b)));
        }
    }

    #[test]
    fn matches_known_logs() {
        for (pbits, qbits, seed) in [
            (24, 12, 1),
            (32, 20, 2),
            (48, 30, 3),
            (64, 50, 4),
            (80, 40, 5),
        ] {
            let (p, q, g) = instance(pbits, qbits, seed);
            let ic = IndexCalculus::new(&g, &p, &q).expect("setup");
            let mut rng = SeedRng::new(seed * 77);
            for _ in 0..5 {
                let x = Int::random_below(&q, &mut rng).unwrap();
                let h = g.modpow(&x, &p);
                assert_eq!(ic.log(&h), Some(x), "p={p} q={q}");
            }
            assert_eq!(ic.log(&Int::ONE), Some(Int::ZERO));
            assert_eq!(ic.log(&g), Some(Int::ONE));
            // A non-member of ⟨g⟩ (a generator of all of 𝔽_p*) is rejected.
            let outside = (2u64..)
                .map(Int::from)
                .find(|b| !b.modpow(&q, &p).is_one())
                .unwrap();
            assert_eq!(ic.log(&outside), None);
        }
    }

    #[test]
    fn discrete_log_dispatches_to_index_calculus() {
        // Full order p − 1 = 2kq: Pohlig–Hellman hands the q-part to index
        // calculus (rho on a 44-bit q would take ~1 s; this is milliseconds).
        let (p, q, _) = instance(56, 44, 11);
        assert!(preferred(56, 44) && !preferred(56, 20) && !preferred(256, 60));
        let gen_ = p.primitive_root().unwrap();
        let order = p.sub(&Int::ONE);
        let x = Int::random_below(&order, &mut SeedRng::new(3)).unwrap();
        let h = gen_.modpow(&x, &p);
        assert_eq!(super::super::discrete_log(&gen_, &h, &p, &order), Some(x));
        let _ = q;
    }

    #[test]
    fn rejects_bad_inputs() {
        let (p, q, g) = instance(40, 24, 9);
        assert!(IndexCalculus::new(&g, &p.add(&Int::from(2)), &q).is_none()); // p composite (even)
        assert!(IndexCalculus::new(&g, &p, &q.add(&Int::from(2))).is_none()); // q ∤ p−1
        assert!(IndexCalculus::new(&Int::ONE, &p, &q).is_none()); // order 1
        assert!(
            IndexCalculus::new(&Int::from(3), &p, &q).is_none()
                || Int::from(3).modpow(&q, &p).is_one()
        );
        // q² | p − 1 is rejected.
        let p2 = Int::from(2 * 9 * 7 * 7 * 101 * 101u64 + 1); // check primality below
        if p2.is_prime_bpsw() {
            let g2 = Int::from(2).modpow(&p2.sub(&Int::ONE).div_exact(&Int::from(101)), &p2);
            assert!(IndexCalculus::new(&g2, &p2, &Int::from(101)).is_none());
        }
    }

    /// `cargo test --release --lib bench_index_calculus -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_index_calculus_vs_rho() {
        use std::time::Instant;
        for (pbits, qbits) in [
            (24u64, 20u64),
            (32, 28),
            (40, 32),
            (40, 36),
            (48, 40),
            (64, 56),
            (80, 72),
            (96, 88),
        ] {
            let (p, q, g) = instance(pbits, qbits, pbits * qbits);
            let x = Int::random_below(&q, &mut SeedRng::new(5)).unwrap();
            let h = g.modpow(&x, &p);
            let t = Instant::now();
            let ic = IndexCalculus::new(&g, &p, &q).unwrap();
            let setup = t.elapsed();
            let t = Instant::now();
            assert_eq!(ic.log(&h), Some(x.clone()));
            let desc = t.elapsed();
            let rho = if qbits <= 40 {
                let t = Instant::now();
                let r = (0..24).find_map(|s| super::super::pollard_rho(&g, &h, &p, &q, s));
                assert_eq!(r, Some(x.clone()));
                let rho = t.elapsed();
                let t = Instant::now();
                assert_eq!(super::super::bsgs(&g, &h, &p, &q), Some(x));
                std::format!("{rho:?} bsgs={:?}", t.elapsed())
            } else {
                "-".into()
            };
            println!(
                "p{pbits} q{qbits}: B={} known={}/{} setup={setup:?} descent={desc:?} rho={rho}",
                ic.smoothness_bound(),
                ic.known_logs(),
                ic.fbase.len()
            );
        }
    }
}

//! Univariate polynomial factorization over ℚ.
//!
//! [`Poly::factor`](crate::poly::Poly::factor) factors a rational polynomial into
//! irreducible factors over ℚ with multiplicities, by the classical
//! Berlekamp–Zassenhaus pipeline: square-free decomposition (Yun), factorization
//! modulo a well-chosen prime (deterministic Cantor–Zassenhaus), Hensel lifting
//! by factor degree, and recombination of the lifted factors into true integer
//! factors. Reconstruction uses exact division and increases the modulus only
//! when a degree bound or the next lattice columns require more precision.
//!
//! Recombination uses **van Hoeij's LLL knapsack** when the `lattice` feature is
//! enabled: the true factors correspond to short vectors of a lattice built from
//! bounded integer data of the modular factors, found in polynomial time rather
//! than by the worst-case-exponential subset search. Two families supply that
//! data — the power sums (traces) of the roots, and the **CLDs**, the
//! coefficients of the logarithmic derivative `f·g'/g` — and each round feeds
//! whichever has the cheaper bound, so the fewest p-adic digits buy the most
//! information (the Hart–van Hoeij–Novocin heuristic). The columns are fed
//! gradually, a few leading p-adic digits of a few columns per LLL round, with a
//! provable Gram–Schmidt cut after each, and the Hensel lift is raised on
//! demand, until the lattice exhibits the factor partition. Every candidate is
//! division-verified, so an under-resolved lattice safely falls back to trial
//! recombination — which is also the path when `lattice` is off.
//!
//! The lift doubles its precision until each new block fits a machine word,
//! then continues in blocks of the same width. The factor corrections use
//! machine-word residues and the products use exact `Int` coefficients.
//! References: Knuth, *TAOCP* Vol. 2
//! §4.6.2; Brent & Zimmermann, *Modern Computer Arithmetic* §3; van Hoeij,
//! *Factoring polynomials and the knapsack problem*, J. Number Theory 95
//! (2002); Hart, van Hoeij & Novocin, *Practical polynomial factoring in
//! polynomial time*, ISSAC 2011.

use alloc::vec;
use alloc::vec::Vec;

use crate::int::Int;

// ---------------------------------------------------------------------------
// 𝔽ₚ polynomial arithmetic (coefficients are `u64 < p`, low-to-high, trimmed).
// ---------------------------------------------------------------------------

#[inline]
fn mulmod(a: u64, b: u64, p: u64) -> u64 {
    ((a as u128 * b as u128) % p as u128) as u64
}

#[inline]
fn addmod(a: u64, b: u64, p: u64) -> u64 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

#[inline]
fn submod(a: u64, b: u64, p: u64) -> u64 {
    if a >= b { a - b } else { a + p - b }
}

/// `a^e mod p` (fast exponentiation).
fn powmod(mut a: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1u64 % p;
    a %= p;
    while e > 0 {
        if e & 1 == 1 {
            r = mulmod(r, a, p);
        }
        a = mulmod(a, a, p);
        e >>= 1;
    }
    r
}

/// Modular inverse of `a` (nonzero) mod prime `p`, by Fermat.
fn invmod(a: u64, p: u64) -> u64 {
    powmod(a, p - 2, p)
}

/// Drops trailing (high-degree) zero coefficients.
fn trim(mut a: Vec<u64>) -> Vec<u64> {
    while a.last() == Some(&0) {
        a.pop();
    }
    a
}

fn deg(a: &[u64]) -> isize {
    a.len() as isize - 1
}

fn fp_sub(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut r = vec![0u64; n];
    for (i, slot) in r.iter_mut().enumerate() {
        let x = *a.get(i).unwrap_or(&0);
        let y = *b.get(i).unwrap_or(&0);
        *slot = submod(x, y, p);
    }
    trim(r)
}

fn fp_mul(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut r = vec![0u64; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0 {
            continue;
        }
        for (j, &bj) in b.iter().enumerate() {
            r[i + j] = addmod(r[i + j], mulmod(ai, bj, p), p);
        }
    }
    trim(r)
}

fn fp_scale(a: &[u64], s: u64, p: u64) -> Vec<u64> {
    trim(a.iter().map(|&x| mulmod(x, s, p)).collect())
}

/// Multiplies a monic-normalizing scalar so the leading coefficient becomes 1.
fn fp_monic(a: &[u64], p: u64) -> Vec<u64> {
    match a.last() {
        None => Vec::new(),
        Some(&lc) => {
            if lc == 1 {
                a.to_vec()
            } else {
                fp_scale(a, invmod(lc, p), p)
            }
        }
    }
}

/// Polynomial division: returns `(quotient, remainder)` with `a = q·b + r`,
/// `deg r < deg b`. `b` must be nonzero.
fn fp_divmod(a: &[u64], b: &[u64], p: u64) -> (Vec<u64>, Vec<u64>) {
    let mut r = a.to_vec();
    let db = deg(b);
    if deg(&r) < db {
        return (Vec::new(), trim(r));
    }
    // Monic division works over a composite prime power during lifting.
    // Fermat's inverse is used only by the finite field algorithms.
    let lc = *b.last().unwrap();
    let inv_lc = if lc == 1 { 1 } else { invmod(lc, p) };
    let mut q = vec![0u64; (deg(&r) - db + 1) as usize];
    while deg(&r) >= db && !r.is_empty() {
        let d = (deg(&r) - db) as usize;
        let coef = mulmod(*r.last().unwrap(), inv_lc, p);
        q[d] = coef;
        // r -= coef · x^d · b
        for (j, &bj) in b.iter().enumerate() {
            r[d + j] = submod(r[d + j], mulmod(coef, bj, p), p);
        }
        r = trim(r);
    }
    (trim(q), r)
}

fn fp_rem(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
    fp_divmod(a, b, p).1
}

fn fp_gcd(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
    let mut a = trim(a.to_vec());
    let mut b = trim(b.to_vec());
    while !b.is_empty() {
        let r = fp_rem(&a, &b, p);
        a = b;
        b = r;
    }
    fp_monic(&a, p)
}

/// `base^e mod modulus` in `𝔽ₚ[x]`.
fn fp_powmod(base: &[u64], mut e: u64, modulus: &[u64], p: u64) -> Vec<u64> {
    let mut r = vec![1u64 % p];
    let mut b = fp_rem(base, modulus, p);
    while e > 0 {
        if e & 1 == 1 {
            r = fp_rem(&fp_mul(&r, &b, p), modulus, p);
        }
        b = fp_rem(&fp_mul(&b, &b, p), modulus, p);
        e >>= 1;
    }
    trim(r)
}

fn fp_derivative(a: &[u64], p: u64) -> Vec<u64> {
    if a.len() <= 1 {
        return Vec::new();
    }
    let mut r = vec![0u64; a.len() - 1];
    for i in 1..a.len() {
        r[i - 1] = mulmod(a[i], (i as u64) % p, p);
    }
    trim(r)
}

// ---------------------------------------------------------------------------
// Cantor–Zassenhaus: factor a square-free monic `f` in 𝔽ₚ[x] into irreducibles.
// ---------------------------------------------------------------------------

/// Distinct-degree factorization: splits square-free monic `f` into `(d, g_d)`
/// where `g_d` is the product of all monic irreducible factors of degree `d`.
fn distinct_degree(f: &[u64], p: u64) -> Vec<(usize, Vec<u64>)> {
    let mut out = Vec::new();
    let mut fstar = f.to_vec();
    let mut d = 1usize;
    // x^(p^d) mod f, maintained by repeated p-power Frobenius.
    let mut xp = fp_powmod(&[0, 1], p, &fstar, p); // x^p mod f
    while deg(&fstar) >= 2 * d as isize {
        // gcd(f*, x^(p^d) - x)
        let g = fp_gcd(&fstar, &fp_sub(&xp, &[0, 1], p), p);
        if deg(&g) > 0 {
            out.push((d, g.clone()));
            fstar = fp_divmod(&fstar, &g, p).0;
        }
        d += 1;
        if deg(&fstar) >= 2 * d as isize {
            xp = fp_powmod(&xp, p, &fstar, p); // (x^(p^{d-1}))^p = x^(p^d)
        }
    }
    if deg(&fstar) > 0 {
        out.push((deg(&fstar) as usize, fstar));
    }
    out
}

/// Equal-degree factorization: `f` is a product of monic irreducibles each of
/// degree `d`; split it fully. Deterministic — tries a reproducible sequence of
/// splitting polynomials seeded from `f`.
fn equal_degree(f: &[u64], d: usize, p: u64) -> Vec<Vec<u64>> {
    let r = (deg(f) / d as isize) as usize; // number of irreducible factors
    if r == 1 {
        return vec![fp_monic(f, p)];
    }
    let mut factors = vec![fp_monic(f, p)];
    // Deterministic pseudo-random splitting polynomials via an LCG seeded from f.
    let mut seed = f.iter().fold(0x9E37_79B9_7F4A_7C15u64, |s, &c| {
        s.wrapping_mul(6364136223846793005).wrapping_add(c | 1)
    });
    let mut next = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    while factors.len() < r {
        // Build a random polynomial a of degree < deg(f).
        let n = f.len() - 1;
        let a: Vec<u64> = (0..n).map(|_| next() % p).collect();
        let a = trim(a);
        if a.is_empty() {
            continue;
        }
        // b = a^((p^d - 1)/2) - 1 mod f
        let b = fp_sub(&fp_pow_half_pd(&a, d, f, p), &[1], p);
        let mut new_factors = Vec::with_capacity(factors.len());
        for h in factors.into_iter() {
            if deg(&h) == d as isize {
                new_factors.push(h);
                continue;
            }
            let g = fp_gcd(&h, &b, p);
            if deg(&g) > 0 && deg(&g) < deg(&h) {
                let other = fp_divmod(&h, &g, p).0;
                new_factors.push(fp_monic(&g, p));
                new_factors.push(fp_monic(&other, p));
            } else {
                new_factors.push(h);
            }
        }
        factors = new_factors;
    }
    factors
}

/// `a^((p^d − 1)/2) mod f` for odd `p`. When `p^d` fits a machine word this is a
/// single exponentiation; otherwise — e.g. the degree-36 factors of `x²⁷⁰ − 1`
/// modulo 7 — it is computed as `(a·a^p·…·a^{p^{d−1}})^((p−1)/2)` (since
/// `(p^d − 1)/2 = (p−1)/2·(1 + p + … + p^{d−1})`), never forming `p^d`.
fn fp_pow_half_pd(a: &[u64], d: usize, f: &[u64], p: u64) -> Vec<u64> {
    let mut pd = Some(1u64);
    for _ in 0..d {
        pd = pd.and_then(|x| x.checked_mul(p));
    }
    if let Some(pd) = pd {
        return fp_powmod(a, (pd - 1) / 2, f, p);
    }
    let mut ai = fp_rem(a, f, p); // a^{p^i}
    let mut t = ai.clone();
    for _ in 1..d {
        ai = fp_powmod(&ai, p, f, p);
        t = fp_rem(&fp_mul(&t, &ai, p), f, p);
    }
    fp_powmod(&t, (p - 1) / 2, f, p)
}

/// Full factorization of a square-free monic `f` in 𝔽ₚ[x] into monic irreducibles.
fn factor_mod_p(f: &[u64], p: u64) -> Vec<Vec<u64>> {
    let mut out = Vec::new();
    for (d, g) in distinct_degree(f, p) {
        out.extend(equal_degree(&g, d, p));
    }
    out
}

/// Extended Euclid in 𝔽ₚ[x]: returns `(s, t)` with `s·a + t·b ≡ gcd ≡ 1` when
/// `a, b` are coprime (the only case used here).
fn fp_bezout(a: &[u64], b: &[u64], p: u64) -> (Vec<u64>, Vec<u64>) {
    let (mut r0, mut r1) = (a.to_vec(), b.to_vec());
    let (mut s0, mut s1) = (vec![1u64 % p], Vec::new());
    let (mut t0, mut t1) = (Vec::new(), vec![1u64 % p]);
    while !r1.is_empty() {
        let (q, r) = fp_divmod(&r0, &r1, p);
        r0 = r1;
        r1 = r;
        let s = fp_sub(&s0, &fp_mul(&q, &s1, p), p);
        s0 = s1;
        s1 = s;
        let t = fp_sub(&t0, &fp_mul(&q, &t1, p), p);
        t0 = t1;
        t1 = t;
    }
    // Normalize so gcd is 1 (r0 is a nonzero constant here).
    let inv = invmod(*r0.last().unwrap(), p);
    (fp_scale(&s0, inv, p), fp_scale(&t0, inv, p))
}

// ---------------------------------------------------------------------------
// ℤ[x] arithmetic (coefficients `Int`, low-to-high, trimmed).
// ---------------------------------------------------------------------------

fn ip_trim(mut a: Vec<Int>) -> Vec<Int> {
    while a.last().is_some_and(Int::is_zero) {
        a.pop();
    }
    a
}

fn ip_mul(a: &[Int], b: &[Int]) -> Vec<Int> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut r = vec![Int::ZERO; a.len() + b.len() - 1];
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            r[i + j].addmul(ai, bj);
        }
    }
    ip_trim(r)
}

fn ip_sub(a: &[Int], b: &[Int]) -> Vec<Int> {
    let n = a.len().max(b.len());
    let mut r = vec![Int::ZERO; n];
    for (i, slot) in r.iter_mut().enumerate() {
        let x = a.get(i).unwrap_or(&Int::ZERO);
        let y = b.get(i).unwrap_or(&Int::ZERO);
        *slot = x.sub(y);
    }
    ip_trim(r)
}

/// Polynomial division by a **monic** divisor `b` over ℤ (exact integer arithmetic).
fn ip_divmod_monic(a: &[Int], b: &[Int]) -> (Vec<Int>, Vec<Int>) {
    debug_assert!(
        b.last().map(|c| c == &Int::ONE).unwrap_or(false),
        "divisor must be monic"
    );
    let db = b.len() as isize - 1;
    let mut r = a.to_vec();
    if (r.len() as isize - 1) < db {
        return (Vec::new(), ip_trim(r));
    }
    let mut q = vec![Int::ZERO; (r.len() as isize - db) as usize];
    while (r.len() as isize - 1) >= db && !r.is_empty() {
        let d = (r.len() as isize - 1 - db) as usize;
        let coef = r.last().unwrap().clone();
        for (j, bj) in b.iter().enumerate() {
            r[d + j] = r[d + j].sub(&coef.mul(bj));
        }
        q[d] = coef;
        r = ip_trim(r);
    }
    (ip_trim(q), ip_trim(r))
}

/// Reduces every coefficient of `a` into the symmetric range `(-m/2, m/2]`.
fn ip_sym_mod(a: &[Int], m: &Int) -> Vec<Int> {
    let half = m.div_floor(&Int::from_i64(2));
    ip_trim(
        a.iter()
            .map(|c| {
                let r = c.rem_euclid(m);
                if r.cmp(&half) == core::cmp::Ordering::Greater {
                    r.sub(m)
                } else {
                    r
                }
            })
            .collect(),
    )
}

fn fp_to_ip(a: &[u64]) -> Vec<Int> {
    a.iter().map(|&c| Int::from_u64(c)).collect()
}

fn ip_content(a: &[Int]) -> Int {
    a.iter().fold(Int::ZERO, |g, c| g.gcd(c))
}

fn ip_primitive(a: &[Int]) -> Vec<Int> {
    let c = ip_content(a);
    if c.is_zero() || c == Int::ONE {
        return a.to_vec();
    }
    a.iter().map(|x| x.div_exact(&c)).collect()
}

// ---------------------------------------------------------------------------
// Hensel lifting and recombination (monic case).
// ---------------------------------------------------------------------------

/// A lifted monic pair `g·h ≡ f (mod p^k)`, and the low digits needed
/// for the next correction. The inverse satisfies `s·g ≡ 1 (mod h, p^width)`.
/// Taking at most 63 bits keeps additions in `addmod` and `submod` in range.
struct HenselPair {
    g: Vec<Int>,
    h: Vec<Int>,
    low_g: Vec<u64>,
    low_h: Vec<u64>,
    s: Vec<u64>,
    width: u32,
}

impl HenselPair {
    fn new(low_g: Vec<u64>, low_h: Vec<u64>, p: u64) -> Self {
        let (s, _) = fp_bezout(&low_g, &low_h, p);
        Self {
            g: fp_to_ip(&low_g),
            h: fp_to_ip(&low_h),
            low_g,
            low_h,
            s,
            width: 1,
        }
    }

    /// Newton iteration in (ℤ/p^wℤ)[x]/h. Since the error 1 − g·s
    /// squares at every step, at most twice as many digits become valid.
    /// Once the modulus fills a word this cache never changes again.
    fn prepare(&mut self, p: u64, width: u32) {
        while self.width < width {
            self.width = width.min(2 * self.width);
            let m = p.pow(self.width);
            self.low_g = reduce_mod_p(&self.g, m);
            self.low_h = reduce_mod_p(&self.h, m);
            let gs = fp_mul(&self.low_g, &self.s, m);
            let correction = fp_rem(&fp_sub(&[2], &gs, m), &self.low_h, m);
            self.s = fp_rem(&fp_mul(&self.s, &correction, m), &self.low_h, m);
        }
    }

    /// Continue from p^k to p^to without repeating an earlier stage.
    /// For t ≤ k the cross term p^(2k)·u·v vanishes modulo p^(k+t),
    /// so g·u + h·v = (f − g·h)/p^k mod p^t determines the next t digits.
    fn lift(&mut self, f: &[Int], p: u64, mut k: u32, to: u32) {
        let max_width = (i64::MAX as u64).ilog(p);
        let mut pk = Int::from_u64(p).pow(u64::from(k));
        while k < to {
            let t = k.min(to - k).min(max_width);
            self.prepare(p, t);
            // A final short block can use a wider cached inverse. Its
            // corrections are reduced to the requested width below.
            let m = p.pow(self.width);
            let step = p.pow(t);
            let e = ip_sub(f, &ip_mul(&self.g, &self.h));
            let error = trim(
                e.iter()
                    .map(|c| word_residue(&c.div_exact(&pk), m))
                    .collect(),
            );
            let u = fp_rem(&fp_mul(&self.s, &error, m), &self.low_h, m);
            let residual = fp_sub(&error, &fp_mul(&self.low_g, &u, m), m);
            let (v, rem) = fp_divmod(&residual, &self.low_h, m);
            debug_assert!(rem.is_empty());
            for (poly, correction) in [(&mut self.g, v), (&mut self.h, u)] {
                debug_assert!(correction.len() < poly.len());
                for (a, c) in poly.iter_mut().zip(correction) {
                    let digit = if m == step { c } else { c % step };
                    if digit != 0 {
                        a.addmul(&pk, &Int::from_u64(digit));
                    }
                }
            }
            k += t;
            if k < to {
                pk.mul_assign_u64(step);
            }
        }
    }
}

/// The Hensel lifting tree of a mod-`p` factorization (a recursive subproduct
/// split), keeping each split's lifted pair so the lift can later be continued
/// to a higher precision without starting over.
enum LiftTree {
    Leaf,
    Split {
        pair: HenselPair,
        left: alloc::boxed::Box<LiftTree>,
        right: alloc::boxed::Box<LiftTree>,
    },
}

impl LiftTree {
    /// The (unlifted, precision `p¹`) tree of `modfacs`.
    fn new(modfacs: &[Vec<u64>], p: u64) -> LiftTree {
        if modfacs.len() == 1 {
            return LiftTree::Leaf;
        }
        let mid = modfacs.len() / 2;
        let prod = |fs: &[Vec<u64>]| fs.iter().fold(vec![1u64 % p], |acc, g| fp_mul(&acc, g, p));
        let (g0, h0) = (prod(&modfacs[..mid]), prod(&modfacs[mid..]));
        LiftTree::Split {
            pair: HenselPair::new(g0, h0, p),
            left: alloc::boxed::Box::new(LiftTree::new(&modfacs[..mid], p)),
            right: alloc::boxed::Box::new(LiftTree::new(&modfacs[mid..], p)),
        }
    }

    /// Continues the lift of monic `f` (`f` known mod `m = p^to`) from `p^from`
    /// to `p^to`, appending the lifted leaves (symmetric residues mod `m`).
    fn lift(&mut self, f: &[Int], p: u64, from: u32, to: u32, m: &Int, out: &mut Vec<Vec<Int>>) {
        match self {
            LiftTree::Leaf => out.push(ip_sym_mod(f, m)),
            LiftTree::Split { pair, left, right } => {
                pair.lift(f, p, from, to);
                left.lift(&pair.g, p, from, to, m, out);
                right.lift(&pair.h, p, from, to, m, out);
            }
        }
    }
}

/// Try the symmetric residue of a modular group. Even below the Mignotte
/// bound, exact division certifies a successful reconstruction because the
/// modular factors are pairwise coprime. A failure at low precision says
/// nothing about the group.
fn split_group(remaining: &[Int], lift: &Lift, group: &[usize]) -> Option<(Vec<Int>, Vec<Int>)> {
    let mut candidate = lift.lifted[group[0]].clone();
    for &i in &group[1..] {
        candidate = ip_sym_mod(&ip_mul(&candidate, &lift.lifted[i]), &lift.m);
    }
    if !remaining[0].is_zero() && !candidate[0].divides(&remaining[0]) {
        return None;
    }
    let (quotient, remainder) = ip_divmod_monic(remaining, &candidate);
    remainder.is_empty().then_some((candidate, quotient))
}

/// Trial recombination in increasing subset cardinality. Every smaller
/// possible factor must be excluded at sufficient precision before accepting
/// a larger subset, or an accidentally reconstructible composite could pass.
/// Test just one side of each split and recover its complement by division.
fn recombine(f: &[Int], lift: &mut Lift) -> Vec<Vec<Int>> {
    let mut remaining = f.to_vec();
    let mut pool: Vec<usize> = (0..lift.lifted.len()).collect();
    let mut out = Vec::new();
    let mut size = 1;
    while size <= pool.len() / 2 {
        let mut found = None;
        for combo in subsets(pool.len(), size) {
            if 2 * size == pool.len() && combo[0] != 0 {
                break; // the complementary subset has already been tested
            }
            let mut group: Vec<_> = combo.iter().map(|&i| pool[i]).collect();
            let group_degree = lift.degree(&group);
            let other_degree = remaining.len() - 1 - group_degree;
            let complement = group_degree > other_degree;
            if complement {
                group = pool
                    .iter()
                    .copied()
                    .filter(|i| !group.contains(i))
                    .collect();
            }
            let mut split = split_group(&remaining, lift, &group);
            let degree = group_degree.min(other_degree);
            if split.is_none() && !lift.covers(degree) {
                // For the last unresolved subset size fall back to the
                // global bound, shared by every remaining trial.
                let bound = if size == pool.len() / 2 {
                    f.len() - 1
                } else {
                    degree
                };
                lift.cover(f, bound);
                split = split_group(&remaining, lift, &group);
            }
            if let Some((a, b)) = split {
                let (factor, quotient) = if complement { (b, a) } else { (a, b) };
                out.push(factor);
                remaining = quotient;
                found = Some(combo);
                break;
            }
        }
        if let Some(combo) = found {
            for i in combo.into_iter().rev() {
                pool.remove(i);
            }
            // Previously ruled-out smaller subsets remain impossible.
        } else {
            size += 1;
        }
    }
    out.push(remaining);
    out
}

// ---------------------------------------------------------------------------
// Drivers.
// ---------------------------------------------------------------------------

/// Reduces an ℤ-polynomial mod `p` into `𝔽ₚ` (coefficients in `[0, p)`).
fn reduce_mod_p(f: &[Int], p: u64) -> Vec<u64> {
    trim(f.iter().map(|c| word_residue(c, p)).collect())
}

/// Euclidean residue without allocating a full quotient.
fn word_residue(c: &Int, m: u64) -> u64 {
    let r = c.limbs().iter().rev().fold(0u64, |r, &word| {
        (((u128::from(r) << 64) | u128::from(word)) % u128::from(m)) as u64
    });
    if c.is_negative() && r != 0 { m - r } else { r }
}

/// Factors a **monic square-free** `f ∈ ℤ[x]` (degree ≥ 1) into monic irreducible
/// integer factors, by Berlekamp–Zassenhaus.
fn factor_monic_squarefree(f: &[Int]) -> Vec<Vec<Int>> {
    let mut lift = match lift_for_recombination(f) {
        Ok(l) => l,
        Err(irreducible) => return irreducible,
    };

    // Prefer van Hoeij's polynomial-time LLL recombination; it verifies every
    // candidate by division, so a `None` (under-resolved lattice) is safe to fall
    // back from.
    #[cfg(feature = "lattice")]
    if let Some(factors) = van_hoeij(f, &mut lift) {
        return factors;
    }
    recombine(f, &mut lift)
}

/// Hensel leaves modulo m = p^exp in stable tree order. Keep the original
/// norm even after extracting a factor, since it bounds all divisors of f.
struct Lift {
    p: u64,
    exp: u32,
    m: Int,
    norm1: Int,
    lifted: Vec<Vec<Int>>,
    tree: LiftTree,
}

impl Lift {
    fn new(f: &[Int], p: u64, modfacs: &[Vec<u64>]) -> Self {
        Self {
            p,
            exp: 1,
            m: Int::from_u64(p),
            norm1: f.iter().fold(Int::ZERO, |a, c| a.add(&c.abs())),
            lifted: Vec::with_capacity(modfacs.len()),
            tree: LiftTree::new(modfacs, p),
        }
    }

    fn degree(&self, group: &[usize]) -> usize {
        group.iter().map(|&i| self.lifted[i].len() - 1).sum()
    }

    /// Mignotte bounds each coefficient of a monic divisor of degree d by
    /// 2^d·‖f‖₂ ≤ 2^d·‖f‖₁. Strictly more than twice this bound gives unique
    /// reconstruction from the symmetric residues.
    fn covers(&self, degree: usize) -> bool {
        let bits = u64::from(self.norm1.bit_len()) + degree as u64 + 1;
        match u64::from(self.m.bit_len()).cmp(&bits) {
            core::cmp::Ordering::Greater => true,
            core::cmp::Ordering::Less => false,
            core::cmp::Ordering::Equal => self.m > self.norm1.mul_2k(degree as u64 + 1),
        }
    }

    fn cover(&mut self, f: &[Int], degree: usize) {
        let bound = self.norm1.mul_2k(degree as u64 + 1);
        let mut m = self.m.clone();
        let mut exp = self.exp;
        // Skip whole blocks only while their product is certainly below
        // the bound. Finish one digit at a time for the least valid exponent.
        let width = (i64::MAX as u64).ilog(self.p);
        let step = self.p.pow(width);
        while m.bit_len().saturating_add(63) < bound.bit_len() {
            m.mul_assign_u64(step);
            exp += width;
        }
        while m <= bound {
            m.mul_assign_u64(self.p);
            exp += 1;
        }
        self.raise_to(f, exp, m);
    }

    #[cfg(feature = "lattice")]
    fn raise(&mut self, f: &[Int], exp: u32) {
        self.raise_to(f, exp, Int::from_u64(self.p).pow(u64::from(exp)));
    }

    fn raise_to(&mut self, f: &[Int], exp: u32, m: Int) {
        if exp <= self.exp && !self.lifted.is_empty() {
            return;
        }
        self.m = m;
        self.lifted.clear();
        self.tree
            .lift(f, self.p, self.exp, exp, &self.m, &mut self.lifted);
        self.exp = exp;
    }
}

/// The modular stage of [`factor_monic_squarefree`]: the modular factors of `f`
/// Hensel-lifted modulo `m`, or `Err([f])` when `f` is already known to be
/// irreducible.
fn lift_for_recombination(f: &[Int]) -> Result<Lift, Vec<Vec<Int>>> {
    let n = f.len() - 1;
    if n <= 1 {
        return Err(alloc::vec![f.to_vec()]);
    }
    // Pick a prime keeping f square-free mod p (f is monic, so p never divides lc).
    const PRIMES: [u64; 24] = [
        3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    ];
    // A square-free input can have a discriminant divisible by every
    // prime in the short list. Continue the search in that case.
    let extra = (101..=i64::MAX as u64)
        .step_by(2)
        .filter(|&p| crate::Nat::from_u64(p).is_prime_bpsw());
    let (p, fp) = PRIMES
        .into_iter()
        .chain(extra)
        .find_map(|p| {
            let fp = reduce_mod_p(f, p);
            if deg(&fp) != n as isize {
                return None;
            }
            (deg(&fp_gcd(&fp, &fp_derivative(&fp, p), p)) == 0).then_some((p, fp))
        })
        .expect("a small prime keeps a square-free polynomial square-free mod p");

    let modfacs = factor_mod_p(&fp, p);
    let r = modfacs.len();
    if r == 1 {
        return Err(alloc::vec![f.to_vec()]); // irreducible over ℤ
    }
    // Start with enough digits for every single modular factor. If one
    // factor exceeds half the degree, its smaller complement suffices.
    let initial = modfacs
        .iter()
        .map(|g| g.len() - 1)
        .max()
        .unwrap()
        .min(n / 2);
    let mut lift = Lift::new(f, p, &modfacs);
    lift.cover(f, initial);
    Ok(lift)
}

/// Factors a **primitive square-free** `f ∈ ℤ[x]` (possibly non-monic) into
/// primitive irreducible integer factors, via the monic-associate substitution
/// `F(x) = l^{n-1}·f(x/l)` (`l = lc f`), factoring the monic `F`, then mapping
/// each factor `G` back as `primitive_part(G(l·x))`.
fn factor_primitive_squarefree(f: &[Int]) -> Vec<Vec<Int>> {
    let n = f.len() - 1;
    if n <= 1 {
        return alloc::vec![f.to_vec()];
    }
    let l = f.last().unwrap().clone();
    if l == Int::ONE {
        return factor_monic_squarefree(f);
    }
    if l == Int::from_i64(-1) {
        let neg: Vec<Int> = f.iter().map(Int::neg).collect();
        return factor_monic_squarefree(&neg);
    }
    // Monic associate F: F_k = f_k·l^{n-1-k} for k < n, F_n = 1.
    let mut bigf = alloc::vec![Int::ZERO; n + 1];
    bigf[n] = Int::ONE;
    for (k, slot) in bigf.iter_mut().enumerate().take(n) {
        *slot = f[k].mul(&l.pow((n - 1 - k) as u64));
    }
    factor_monic_squarefree(&bigf)
        .iter()
        .map(|g| {
            // g(l·x) then primitive part.
            let sub: Vec<Int> = g
                .iter()
                .enumerate()
                .map(|(i, c)| c.mul(&l.pow(i as u64)))
                .collect();
            ip_primitive(&ip_trim(sub))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// van Hoeij recombination (LLL knapsack). Optional; requires the `lattice`
// feature. Correctness is guaranteed by dividing every candidate into f (and by
// only ever discarding lattice directions that provably contain no true-factor
// indicator), so an under-resolved lattice simply returns `None` and the caller
// uses trial recombination.
// ---------------------------------------------------------------------------

/// Power sums `p_1, …, p_L` of the roots of monic `u`, reduced mod `m` into
/// `[0, m)`, via Newton's identities. For a product of monic polynomials the
/// power sums add, and for a genuine integer factor they are bounded integers —
/// the property van Hoeij's lattice exploits.
#[cfg(feature = "lattice")]
fn power_sums_mod(u: &[Int], l: usize, m: &Int) -> Vec<Int> {
    let d = u.len() - 1;
    let c = |i: usize| -> Int {
        if (1..=d).contains(&i) {
            u[d - i].rem_euclid(m)
        } else {
            Int::ZERO
        }
    };
    let mut p: Vec<Int> = Vec::with_capacity(l);
    for k in 1..=l {
        let mut acc = Int::ZERO;
        for i in 1..=(k - 1).min(d) {
            acc = acc.add(&c(i).mul(&p[k - i - 1])).rem_euclid(m);
        }
        if k <= d {
            acc = acc.add(&Int::from_u64(k as u64).mul(&c(k))).rem_euclid(m);
        }
        p.push(if acc.is_zero() {
            Int::ZERO
        } else {
            m.sub(&acc)
        }); // −acc mod m
    }
    p
}

/// The coefficients of `x^i`, `i = 0, …, i_max`, of the logarithmic derivative
/// data `f·g'ⱼ/gⱼ = g'ⱼ·(f/gⱼ)` modulo `m`, for each lifted monic factor `gⱼ`
/// — the low-order **CLDs** of van Hoeij's knapsack.
///
/// For a true factor `g = ∏_{j∈S} gⱼ` of `f` one has
/// `f·g'/g = Σ_{j∈S} f·g'ⱼ/gⱼ`, and the left side is the integer polynomial
/// `g'·(f/g)`, whose coefficients are bounded — exactly the knapsack structure
/// the power sums provide, but bounded from the *other* end of `f`.
///
/// Only the low `i_max + 1` coefficients of the quotient `f/gⱼ` are formed, so
/// the cost is `O(r·i_max·deg gⱼ)` rather than that of a full division.
#[cfg(feature = "lattice")]
fn cld_bot_rows(fm: &[Int], lifted: &[Vec<Int>], m: &Int, i_max: usize) -> Vec<Vec<Int>> {
    let n = fm.len() - 1;
    lifted
        .iter()
        .map(|g| {
            let d = g.len() - 1;
            let gc = |i: usize| -> Int { g[i].rem_euclid(m) };
            // h = f/g from the bottom: h_i = (f_i − Σ_{1≤k≤d} g_k·h_{i−k})/g_0,
            // which needs g(0) to be a unit mod m — true unless p | g(0). Since
            // f is square-free mod p that can happen for at most one modular
            // factor, which falls back to the full top-down division.
            let h: Vec<Int> = match gc(0).modinv(m) {
                Some(inv0) => {
                    let mut h: Vec<Int> = Vec::with_capacity(i_max + 1);
                    for i in 0..=i_max {
                        let mut acc = fm.get(i).cloned().unwrap_or(Int::ZERO);
                        for k in 1..=d.min(i) {
                            acc = acc.sub(&gc(k).mul(&h[i - k]));
                        }
                        h.push(acc.mul(&inv0).rem_euclid(m));
                    }
                    h
                }
                None => {
                    let mut q = alloc::vec![Int::ZERO; n - d + 1];
                    let mut rem: Vec<Int> = fm.to_vec();
                    for t in 0..=(n - d) {
                        let c = rem[n - t].rem_euclid(m);
                        q[n - d - t] = c.clone();
                        for (j, gj) in g.iter().enumerate() {
                            let at = n - d - t + j;
                            rem[at] = rem[at].sub(&c.mul(gj));
                        }
                    }
                    (0..=i_max)
                        .map(|i| q.get(i).cloned().unwrap_or(Int::ZERO))
                        .collect()
                }
            };
            let gp = |a: usize| -> Int { Int::from_u64(a as u64 + 1).mul(&gc(a + 1)) };
            (0..=i_max)
                .map(|i| {
                    let mut acc = Int::ZERO;
                    for k in 0..=(d - 1).min(i) {
                        acc = acc.add(&gp(k).mul(&h[i - k]));
                    }
                    acc.rem_euclid(m)
                })
                .collect()
        })
        .collect()
}

/// A candidate knapsack column of the van Hoeij lattice.
#[cfg(feature = "lattice")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Col {
    /// The power sum `p_j` of the roots (`j ≥ 1`).
    Trace(usize),
    /// The coefficient of `x^i` in `f·g'/g` (see [`cld_bot_rows`]).
    Cld(usize),
}

/// The candidate columns of `f`, each paired with a `log₂` upper bound on the
/// integer value `Σ_{j∈S} cⱼ` it takes on a true factor, **cheapest bound
/// first**. The bound is what the p-adic precision has to cover before a column
/// carries information, so this ordering is the Hart–van Hoeij–Novocin
/// "bound-to-precision" heuristic: each round feeds the columns that buy the
/// most information per lifted digit.
///
/// With `B ≥ max|α|` and `b ≥ max 1/|α|` over the roots of `f` (Fujiwara, on
/// `f` and on its reversal):
///
/// * `p_j` is bounded by `n·B^j`;
/// * writing `f·g'/g = Σ_{i∈S} ∏_{l≠i}(x−α_l)`, the coefficient of `x^t` is a
///   sum of at most `n` elementary symmetric functions `e_{n−1−t}`, so it is
///   bounded both by `n·C(n−1,n−1−t)·B^{n−1−t}` (top side) and — using
///   `e_m(α) = (∏α)·e_{n−1−m}(1/α)` and `|∏_{l≠i} α_l| ≤ |f₀|·b` — by
///   `n·|f₀|·C(n−1,t)·b^{t+1}` (bottom side).
///
/// Only the **low-order** CLDs enter the pool, and only when the bottom bound
/// is decisively better. Two facts make the rest worthless:
///
/// * the top of `f·g'/g` is `Σ_{t≤s} f_{n−s+t}·P_t`, a ℤ-combination of the
///   power sums — no new information (for `x^N − 1` it *is* `P_s`), and its
///   bound carries an extra `C(n−1,s)`, so it would only displace a trace
///   column by a weaker copy of it;
/// * the low-order CLDs are the mirror statement for the *reciprocal* roots,
///   which is genuinely new — unless `f` is reciprocal-like, where `α^{-1}` is
///   again a root and they degrade to power sums once more.
///
/// The second case is caught by comparing the two families at the depth the
/// knapsack is likely to need (`r` columns): the CLDs are kept only when
/// `Cld(r)`'s bound is below ¾ of `p_r`'s. That is the regime where `b ≪ B` —
/// root moduli spread over many orders of magnitude, as for a product with
/// large random coefficients — and there the power sums would need `j·log₂B`
/// digits for the `j`-th column while the CLDs need `log₂|f₀| + j·log₂b`.
/// Fed unconditionally instead, they cost x²⁴⁰ − 1 some 70% more time.
///
/// The `x^{n−1}` CLD is left out in any case: its column is the vector of
/// modular-factor degrees, which the digit scaling always flattens to zero.
#[cfg(feature = "lattice")]
fn column_pool(f: &[Int], lg_n: f64, lg_root: f64, r: usize) -> Vec<(f64, Col)> {
    let n = f.len() - 1;
    let mut out: Vec<(f64, Col)> = Vec::with_capacity(2 * n);
    for j in 1..=n {
        out.push((lg_n + j as f64 * lg_root, Col::Trace(j)));
    }
    // log₂ C(n−1, k), rounded up.
    let mut lgbin = alloc::vec![0.0f64; n.max(1)];
    for k in 1..n {
        lgbin[k] = lgbin[k - 1] + log2_f64((n - k) as f64) - log2_f64(k as f64) + 1e-8;
    }
    // The bottom side needs the reciprocal roots to be bounded, i.e. f(0) ≠ 0.
    if let Some((lg_f0, lg_b)) = log2_recip_root_bound(f).map(|b| (lg_abs_up(&f[0]), b)) {
        let d = r.min(n - 1);
        let cld_at = |i: usize| lg_f0 + lgbin[i] + (i + 1) as f64 * lg_b;
        if cld_at(d) < 0.75 * (d as f64 * lg_root) {
            for i in 0..n.saturating_sub(1) {
                let top = lgbin[n - 1 - i] + (n - 1 - i) as f64 * lg_root;
                let bot = cld_at(i);
                if bot.is_finite() && bot < top {
                    out.push((lg_n + bot, Col::Cld(i)));
                }
            }
        }
    }
    out.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| col_key(a.1).cmp(&col_key(b.1)))
    });
    out
}

/// A deterministic tie-break key for [`Col`] (traces before CLDs).
#[cfg(feature = "lattice")]
fn col_key(c: Col) -> (u8, usize) {
    match c {
        Col::Trace(j) => (0, j),
        Col::Cld(i) => (1, i),
    }
}

/// The column values of the lifted modular factors at one p-adic precision,
/// grown on demand and dropped whenever the precision is raised.
#[cfg(feature = "lattice")]
#[derive(Default)]
struct ColCache {
    /// `f` reduced mod `m` (the dividend of the CLD divisions).
    fm: Vec<Int>,
    /// Power sums `1..=traces[j].len()` of each lifted factor.
    traces: Vec<Vec<Int>>,
    /// `cld[j][i]` = coefficient of `x^i` in `f·g'ⱼ/gⱼ`.
    cld: Vec<Vec<Int>>,
}

#[cfg(feature = "lattice")]
impl ColCache {
    fn clear(&mut self) {
        self.fm.clear();
        self.traces.clear();
        self.cld.clear();
    }

    /// The raw (unscaled) value of column `c` for each modular factor,
    /// computing and caching whatever it reads from. Rows are grown to twice
    /// the depth asked for, since the next rounds go deeper.
    fn raw(&mut self, c: Col, f: &[Int], lift: &Lift, n: usize) -> Vec<Int> {
        let (rows, at) = match c {
            Col::Trace(j) => {
                if self.traces.first().is_none_or(|t| t.len() < j) {
                    let l = (2 * j).max(16).min(n);
                    self.traces = lift
                        .lifted
                        .iter()
                        .map(|u| power_sums_mod(u, l, &lift.m))
                        .collect();
                }
                (&self.traces, j - 1)
            }
            Col::Cld(i) => {
                if self.fm.is_empty() {
                    self.fm = f.iter().map(|c| c.rem_euclid(&lift.m)).collect();
                }
                if self.cld.first().is_none_or(|t| t.len() <= i) {
                    let depth = (2 * i + 1).min(n - 1);
                    self.cld = cld_bot_rows(&self.fm, &lift.lifted, &lift.m, depth);
                }
                (&self.cld, i)
            }
        };
        rows.iter().map(|row| row[at].clone()).collect()
    }
}

/// `log₂ x` for finite `x > 0` (normal), to within about `1e-11` — by
/// repeated squaring of the mantissa, as bare `no_std` has no `libm`.
#[cfg(feature = "lattice")]
fn log2_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52)); // [1, 2)
    let mut frac = 0.0;
    let mut w = 0.5;
    for _ in 0..40 {
        m *= m;
        if m >= 2.0 {
            m *= 0.5;
            frac += w;
        }
        w *= 0.5;
    }
    e as f64 + frac
}

/// `⌈x⌉` for `0 ≤ x < 2³²`.
#[cfg(feature = "lattice")]
fn ceil_u32(x: f64) -> u32 {
    let t = x as u32;
    if (t as f64) < x { t + 1 } else { t }
}

/// An upper bound on `log₂|a|` for nonzero `a` (the `f64` conversion is within
/// one ulp; a huge `a` falls back to its bit length).
#[cfg(feature = "lattice")]
fn lg_abs_up(a: &Int) -> f64 {
    let bl = a.bit_len();
    if bl <= 1000 {
        log2_f64(a.abs().to_f64()) * (1.0 + 1e-12) + 1e-9
    } else {
        f64::from(bl)
    }
}

/// A lower bound on `log₂|a|` for nonzero `a`.
#[cfg(feature = "lattice")]
fn lg_abs_down(a: &Int) -> f64 {
    let bl = a.bit_len();
    if bl <= 1000 {
        log2_f64(a.abs().to_f64()) * (1.0 - 1e-12) - 1e-9
    } else {
        f64::from(bl) - 1.0
    }
}

/// An upper bound on `log₂ max|α|` over the complex roots `α` of monic `f`
/// (degree ≥ 1), from Fujiwara's bound `|α| ≤ 2·max(|f_{n−1}|, |f_{n−2}|^{1/2},
/// …, |f_1|^{1/(n−1)}, |f_0/2|^{1/n})`. Much tighter than Cauchy's `1 + max|fᵢ|`
/// on polynomials with large coefficients but small roots (Swinnerton–Dyer,
/// cyclotomic products), which directly shrinks the precision the trace
/// columns need.
#[cfg(feature = "lattice")]
fn log2_root_bound(f: &[Int]) -> f64 {
    let n = f.len() - 1;
    // Every root of x^n ± 1 has modulus one. Using Fujiwara here would
    // charge almost one additional bit for each successive power sum.
    if (f[0] == Int::ONE || f[0] == Int::MINUS_ONE) && f[1..n].iter().all(Int::is_zero) {
        return 0.0;
    }
    let mut best = f64::NEG_INFINITY;
    for k in 1..=n {
        let a = &f[n - k];
        if a.is_zero() {
            continue;
        }
        let mut lg = lg_abs_up(a);
        if k == n {
            lg -= 1.0; // the |f_0/2| term
        }
        best = best.max(lg / k as f64);
    }
    if best == f64::NEG_INFINITY {
        best = 0.0;
    }
    1.0 + best + 1e-9
}

/// An upper bound on `log₂ max 1/|α|` over the complex roots of monic `f`, i.e.
/// Fujiwara's bound for the reversed polynomial `x^n·f(1/x)/f(0)` (whose roots
/// are the `1/α`). `None` when `f(0) = 0`. This is the second half of the
/// two-sided CLD bounds: it governs how large the **low-order** coefficients of
/// `f·g'/g` can be.
#[cfg(feature = "lattice")]
fn log2_recip_root_bound(f: &[Int]) -> Option<f64> {
    let n = f.len() - 1;
    if f[0].is_zero() {
        return None;
    }
    let lg0 = lg_abs_down(&f[0]);
    let mut best = f64::NEG_INFINITY;
    for (k, c) in f.iter().enumerate().skip(1) {
        if c.is_zero() {
            continue;
        }
        let mut lg = lg_abs_up(c) - lg0;
        if k == n {
            lg -= 1.0; // the |f_n/(2 f_0)| term
        }
        best = best.max(lg / k as f64);
    }
    Some(1.0 + best + 1e-9)
}

/// Leading principal minors `D₁, …, D_d` of the Gram matrix of `rows` (exact,
/// by fraction-free Bareiss elimination of the symmetric Gram matrix). For
/// linearly independent rows `‖b*ᵢ‖² = Dᵢ / Dᵢ₋₁` (`D₀ = 1`).
#[cfg(feature = "lattice")]
fn gram_minors(rows: &[Vec<Int>]) -> Vec<Int> {
    let d = rows.len();
    let dot = |a: &[Int], b: &[Int]| -> Int {
        a.iter()
            .zip(b)
            .fold(Int::ZERO, |acc, (x, y)| acc.add(&x.mul(y)))
    };
    // Upper triangle only (the Schur complements stay symmetric).
    let mut a: Vec<Vec<Int>> = (0..d)
        .map(|i| {
            (0..d)
                .map(|j| {
                    if j >= i {
                        dot(&rows[i], &rows[j])
                    } else {
                        Int::ZERO
                    }
                })
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(d);
    let mut prev = Int::ONE;
    for k in 0..d {
        let piv = a[k][k].clone();
        out.push(piv.clone());
        if piv.is_zero() {
            // Dependent rows (never produced by the callers); stop here.
            break;
        }
        for i in k + 1..d {
            let aki = a[k][i].clone();
            for j in i..d {
                let v = piv.mul(&a[i][j]).sub(&aki.mul(&a[k][j]));
                a[i][j] = v.div_exact(&prev);
            }
        }
        prev = piv;
    }
    out
}

/// van Hoeij recombination: recover the true monic integer factors of monic `f`
/// from its Hensel-lifted modular factors by LLL on a knapsack lattice of
/// bounded integer data. Returns `Some(factors)` only when a complete,
/// division-verified factorization is found; otherwise `None` (caller falls
/// back to trial recombination).
///
/// The columns are fed **gradually**, in the style of van Hoeij (2002) and
/// Hart–van Hoeij–Novocin (ISSAC 2011). A basis `M` (rows in `ℤʳ`, initially the
/// identity) of a lattice `L ⊇ W` is maintained, where `W` is spanned by the
/// 0/1 indicator vectors of the true factors. Each round appends a small batch
/// of columns drawn from [`column_pool`] — power sums of the roots, or
/// coefficients of the logarithmic derivative `f·g'/g` — each holding only a
/// few *leading* p-adic digits of its value: for a genuine factor `g`, the sum
/// of the column entries of `g`'s modular factors is a small integer
/// (≤ `r/2 + 1`) modulo `p^dd`, because the column's a-priori bound (`n·B^j`
/// for trace `j`, the two-sided root bounds for a CLD) is absorbed by the
/// dropped low digits. The lattice `[M | M·C ; 0 | p^dd·I]` is LLL-reduced
/// (floating-point L², started from the reduced `M`), and trailing vectors
/// whose Gram–Schmidt norm exceeds the bound on the true-factor indicators —
/// checked **exactly** from the Gram minors — are discarded: every lattice
/// vector at most that long lies in the span of the kept ones, so `W ⊆ L`
/// survives. The process stops as soon as the columns of `M` take exactly
/// `dim L` distinct values (then `L` is spanned by the indicators of those
/// groups, each a union of true factors) and every group's product divides
/// `f` (so each is a true factor). New columns keep coming — the whole pool,
/// with more digits per column on a second pass — and the Hensel lift is
/// raised on demand when a column needs more precision. A column whose entries
/// all come out zero is skipped without spending a round on it: its values lie
/// far below their bound, so the dropped digits took everything (the low traces
/// of `x³² + 1` are like that).
///
/// One column per modular factor at a fixed precision can genuinely fail: for
/// `x¹²⁰ − 1` modulo 7 the product of the modular factors of `x⁴⁰ − ζ₃`
/// (ζ₃ ∈ ℤ₇) has power sums `0` for `j = 1, …, 39`, so with the 39 traces
/// `1..=r` its indicator is indistinguishable from a true factor at any
/// precision; trace 40 separates it.
#[cfg(feature = "lattice")]
fn van_hoeij(f: &[Int], lift: &mut Lift) -> Option<Vec<Vec<Int>>> {
    van_hoeij_traced(f, lift).0
}

/// Diagnostics of one [`van_hoeij`] run (tests and benchmarks).
#[cfg(feature = "lattice")]
#[derive(Clone, Copy, Debug, Default)]
struct VhTrace {
    /// LLL rounds (column batches fed).
    rounds: usize,
    /// Highest power sum used.
    max_trace: usize,
    /// Power-sum columns fed.
    traces: usize,
    /// CLD columns fed.
    clds: usize,
    /// Columns skipped as carrying no information (all entries zero).
    empty: usize,
    /// Final Hensel exponent.
    exp: u32,
}

/// [`van_hoeij`], also reporting [`VhTrace`] diagnostics.
#[cfg(feature = "lattice")]
fn van_hoeij_traced(f: &[Int], lift: &mut Lift) -> (Option<Vec<Vec<Int>>>, VhTrace) {
    let n = f.len() - 1;
    let r = lift.lifted.len();
    let p = lift.p;
    let pp = Int::from_u64(p);
    let lg_p = log2_f64(p as f64) - 1e-9; // rounded down: digits are counted up
    let lg_b = log2_root_bound(f);
    let lg_n = log2_f64(n as f64) + 1e-9;
    let mut stats = VhTrace {
        exp: lift.exp,
        ..VhTrace::default()
    };

    // Column data at the current precision (cleared when the precision is
    // raised), grown on demand.
    let mut cache = ColCache::default();

    // M = identity: every modular factor on its own. If they are all true
    // factors this resolves immediately.
    let mut basis: Vec<Vec<Int>> = (0..r)
        .map(|i| {
            let mut row = alloc::vec![Int::ZERO; r];
            row[i] = Int::ONE;
            row
        })
        .collect();
    let partition = vh_partition(f, &basis, lift);
    stats.exp = lift.exp;
    if partition.is_some() {
        return (partition, stats);
    }

    // Each true-factor indicator has at most r ones and per-column entries of
    // absolute value at most ⌈(r+2)/2⌉.
    let col_bound = (r as u64).div_ceil(2) + 1;
    // The candidate columns, cheapest p-adic bound first.
    let pool = column_pool(f, lg_n, lg_b, r);
    let mut cursor = 0usize;
    let mut extra_bits = 0.0f64; // raised when a round makes no progress
    let mut stall = 1usize; // batch-size multiplier, doubled when a round stalls
    let mut pass = 0u32;
    // Digits a column has to drop before its leading digits are informative.
    let drop_of = |lg: f64| ceil_u32((lg + 1.0) / lg_p);
    loop {
        let s = basis.len();
        if s <= 1 {
            // s == 1 resolves in vh_partition; s == 0 cannot happen (W ⊆ L).
            return (None, stats);
        }
        if cursor >= pool.len() {
            pass += 1;
            if pass >= 2 {
                return (None, stats);
            }
            cursor = 0;
            extra_bits += 16.0;
        }
        // Batch size and digits per column: enough fresh bits in total to cut
        // the s − dim W spurious directions (heuristically ~ log₂ of the bound
        // per dimension), spread over 2–8 columns — more after a round that
        // cut nothing (low columns can carry no information at all, e.g. for
        // cyclotomic factors).
        let k = {
            let lg_bw = 0.5 * log2_f64((r as f64) + 8.0 * (col_bound * col_bound) as f64);
            let want = (s as f64) * (lg_bw + 1.0);
            let base = (ceil_u32(want / 24.0) as usize).clamp(4, 8);
            (base * stall).min(pool.len() - cursor)
        };
        let dd = {
            let bw2 = Int::from_u64(r as u64 + k as u64 * col_bound * col_bound);
            let lg_bw = 0.5 * log2_f64(bw2.to_f64());
            ceil_u32((lg_bw + 12.0 + (s as f64) / 2.0 + extra_bits) / lg_p)
        };
        let need = pool[cursor..cursor + k]
            .iter()
            .map(|&(lg, _)| drop_of(lg))
            .max()
            .unwrap()
            + dd;
        if need > lift.exp {
            // Lift a little ahead — as far as the next batch of columns would
            // need, capping speculative work at 1.5× the current precision.
            // A first large jump from a low degree bound should pay only
            // for the digits the current batch actually requires.
            let ahead = pool[(cursor + k).min(pool.len())..(cursor + 2 * k).min(pool.len())]
                .iter()
                .map(|&(lg, _)| drop_of(lg) + dd)
                .max()
                .unwrap_or(need);
            lift.raise(
                f,
                need.max(ahead.min(lift.exp.saturating_add(lift.exp / 2))),
            );
            cache.clear();
            stats.exp = lift.exp;
        }

        // Column entries: the leading dd digits (rounded) above the dropped
        // ones. A column whose entries are all zero carries no information at
        // all — its values sit far below their a-priori bound, so the dropped
        // digits took everything — and is left out of the lattice; when a whole
        // batch is like that, the next one is taken without spending an LLL
        // round on nothing.
        let big_p = pp.pow(u64::from(dd));
        let mut cols: Vec<Vec<Int>> = Vec::with_capacity(k);
        let batch = &pool[cursor..cursor + k];
        cursor += k;
        for &(lg, c) in batch {
            let pb = pp.pow(u64::from(drop_of(lg)));
            let window = pb.mul(&big_p);
            let half = pb.div_floor(&Int::from_u64(2));
            let col: Vec<Int> = cache
                .raw(c, f, lift, n)
                .iter()
                .map(|v| v.rem_euclid(&window).add(&half).div_floor(&pb))
                .collect();
            if col.iter().all(Int::is_zero) {
                stats.empty += 1;
                continue;
            }
            match c {
                Col::Trace(j) => {
                    stats.traces += 1;
                    stats.max_trace = stats.max_trace.max(j);
                }
                Col::Cld(_) => stats.clds += 1,
            }
            cols.push(col);
        }
        if cols.is_empty() {
            continue; // every column was uninformative: take the next ones
        }
        let k = cols.len();
        let bw2 = Int::from_u64(r as u64 + k as u64 * col_bound * col_bound);
        stats.rounds += 1;
        let dim = r + k;
        let mut lat: Vec<Vec<Int>> = Vec::with_capacity(s + k);
        for row in &basis {
            let mut v = Vec::with_capacity(dim);
            v.extend(row.iter().cloned());
            for col in &cols {
                let dotv = row
                    .iter()
                    .zip(col)
                    .fold(Int::ZERO, |acc, (x, c)| acc.add(&x.mul(c)));
                v.push(ip_sym_mod(&[dotv], &big_p).pop().unwrap_or(Int::ZERO));
            }
            lat.push(v);
        }
        for t in 0..k {
            let mut v = alloc::vec![Int::ZERO; dim];
            v[r + t] = big_p.clone();
            lat.push(v);
        }
        let reduced = crate::lattice::lll_reduce_fp(&lat);

        // Exact cut: drop the longest suffix whose Gram–Schmidt norms all exceed
        // the bound (every lattice vector of norm ≤ √bw2 then lies in the span of
        // the kept prefix).
        let minors = gram_minors(&reduced);
        let mut keep = reduced.len();
        if minors.len() == reduced.len() {
            while keep > 0 {
                let prev = if keep >= 2 {
                    minors[keep - 2].clone()
                } else {
                    Int::ONE
                };
                if minors[keep - 1].cmp(&bw2.mul(&prev)) == core::cmp::Ordering::Greater {
                    keep -= 1;
                } else {
                    break;
                }
            }
        }
        let proj: Vec<Vec<Int>> = reduced[..keep].iter().map(|v| v[..r].to_vec()).collect();
        // The projection may (rarely) be dependent; reduce it as a generating set.
        let new_basis = crate::lattice::lll_reduce_fp(&proj);
        if new_basis.len() >= s {
            // No progress: more columns and digits per column next time.
            extra_bits += 8.0;
            stall = (stall * 2).min(4);
        } else {
            stall = 1;
        }
        basis = new_basis;
        if basis.is_empty() {
            return (None, stats);
        }
        let partition = vh_partition(f, &basis, lift);
        if lift.exp != stats.exp {
            // A failed candidate may have forced a precision increase.
            cache.clear();
            stats.exp = lift.exp;
        }
        if partition.is_some() {
            return (partition, stats);
        }
    }
}

/// Tries to read the factorization off a basis of `L ⊇ W`: groups the modular
/// factors by their column in `basis` (an indicator of a group is constant on
/// it); when there are exactly `dim L` groups, `L` is spanned by the group
/// indicators, so each true factor is a union of groups, and if every group's
/// product divides `f` the groups are exactly the true factors.
#[cfg(feature = "lattice")]
fn vh_partition(f: &[Int], basis: &[Vec<Int>], lift: &mut Lift) -> Option<Vec<Vec<Int>>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..lift.lifted.len() {
        if let Some(group) = groups
            .iter_mut()
            .find(|g| basis.iter().all(|row| row[g[0]] == row[i]))
        {
            group.push(i);
        } else {
            if groups.len() >= basis.len() {
                return None;
            }
            groups.push(vec![i]);
        }
    }
    if groups.len() != basis.len() {
        return None;
    }
    // Smaller groups cost fewer digits. The last (largest) group is the
    // exact quotient, so it never requires a reconstruction bound of its own.
    // Sort indices so the result retains the modular factors' original order.
    let mut order: Vec<_> = (0..groups.len()).collect();
    order.sort_by_key(|&i| lift.degree(&groups[i]));
    let largest = order.pop()?;
    let mut factors = vec![Vec::new(); groups.len()];
    let mut remaining = f.to_vec();
    for i in order {
        let group = &groups[i];
        let mut split = split_group(&remaining, lift, group);
        if split.is_none() {
            let degree = lift.degree(group);
            if !lift.covers(degree) {
                lift.cover(f, degree);
                split = split_group(&remaining, lift, group);
            }
        }
        let (factor, quotient) = split?;
        factors[i] = factor;
        remaining = quotient;
    }
    factors[largest] = remaining;
    Some(factors)
}

/// Stream combinations in lexicographic order. Trial recombination can stop
/// after the first success without materializing every subset.
fn subsets(n: usize, k: usize) -> impl Iterator<Item = Vec<usize>> {
    let first = (k > 0 && k <= n).then(|| (0..k).collect::<Vec<_>>());
    core::iter::successors(first, move |current| {
        let i = (0..k).rev().find(|&i| current[i] != i + n - k)?;
        let mut next = current.clone();
        next[i] += 1;
        for j in i + 1..k {
            next[j] = next[j - 1] + 1;
        }
        Some(next)
    })
}

// ---------------------------------------------------------------------------
// Top level: square-free decomposition (Yun) + Poly<Rational> entry point.
// ---------------------------------------------------------------------------

use crate::poly::Poly;
use crate::rational::Rational;

fn is_constant(p: &Poly<Rational>) -> bool {
    p.degree().is_none_or(|d| d == 0)
}

/// Yun's square-free decomposition of a monic `f`: returns `(sᵢ, i)` with
/// `f = ∏ sᵢ^i`, each `sᵢ` monic and square-free.
fn yun(f: &Poly<Rational>) -> alloc::vec::Vec<(Poly<Rational>, usize)> {
    let fp = f.derivative();
    let a0 = f.gcd(&fp);
    let mut b = f.div_rem(&a0).0;
    let mut c = fp.div_rem(&a0).0;
    let mut d = c.sub(&b.derivative());
    let mut out = alloc::vec::Vec::new();
    let mut i = 1;
    while !is_constant(&b) {
        let a = b.gcd(&d);
        if !is_constant(&a) {
            out.push((a.monic(), i));
        }
        let b_next = b.div_rem(&a).0;
        c = d.div_rem(&a).0;
        d = c.sub(&b_next.derivative());
        b = b_next;
        i += 1;
    }
    out
}

/// Converts a rational polynomial to its primitive integer form (clear
/// denominators, then divide out the integer content).
fn to_primitive_int(p: &Poly<Rational>) -> Vec<Int> {
    let mut lcm = Int::ONE;
    for c in p.coeffs() {
        lcm = lcm.lcm(c.denominator());
    }
    let ints: Vec<Int> = p
        .coeffs()
        .iter()
        .map(|c| c.numerator().mul(&lcm.div_exact(c.denominator())))
        .collect();
    ip_primitive(&ip_trim(ints))
}

/// Converts an integer polynomial to a monic rational polynomial (divide by lc).
fn to_monic_rat(g: &[Int]) -> Poly<Rational> {
    let lc = g.last().unwrap();
    Poly::new(
        g.iter()
            .map(|c| Rational::new(c.clone(), lc.clone()))
            .collect(),
    )
}

/// Factors a rational polynomial into monic irreducible factors over ℚ with
/// multiplicities. Constants (and the zero polynomial) yield an empty list.
pub(crate) fn factor_rational(f: &Poly<Rational>) -> alloc::vec::Vec<(Poly<Rational>, usize)> {
    if is_constant(f) {
        return alloc::vec::Vec::new();
    }
    let mut out = alloc::vec::Vec::new();
    for (sqfree, mult) in yun(&f.monic()) {
        for g in factor_primitive_squarefree(&to_primitive_int(&sqfree)) {
            out.push((to_monic_rat(&g), mult));
        }
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;

    fn prod(fs: &[Vec<u64>], p: u64) -> Vec<u64> {
        fs.iter().fold(vec![1u64], |acc, g| fp_mul(&acc, g, p))
    }

    #[test]
    fn trial_recombination_reaches_full_bound_when_needed() {
        // x^4 − 26 is Eisenstein at 2 and splits into four linear factors
        // modulo 5. The initial modulus 125 rules out linear factors but
        // cannot rule out quadratics just by their symmetric residues.
        let f = vec![Int::from(-26), Int::ZERO, Int::ZERO, Int::ZERO, Int::ONE];
        let modular = factor_mod_p(&reduce_mod_p(&f, 5), 5);
        assert_eq!(modular.len(), 4);
        let mut lift = Lift::new(&f, 5, &modular);
        lift.cover(&f, 1);
        assert!(lift.covers(1) && !lift.covers(2));
        assert_eq!(recombine(&f, &mut lift), vec![f.clone()]);
        assert!(lift.covers(4));
    }

    #[test]
    fn trial_recovers_the_larger_side_by_exact_division() {
        // The modular singleton of degree three has the smaller cardinality
        // but higher degree. Its complement splits into two linear factors.
        let a = vec![Int::from(1), Int::from(2), Int::ZERO, Int::ONE];
        let b = vec![Int::from(-6), Int::ZERO, Int::ONE];
        let f = ip_mul(&a, &b);
        let modular = factor_mod_p(&reduce_mod_p(&f, 5), 5);
        assert_eq!(modular.len(), 3);
        let mut lift = Lift::new(&f, 5, &modular);
        lift.cover(&f, 2);
        let exp = lift.exp;
        let mut factors = recombine(&f, &mut lift);
        factors.sort_by_key(Vec::len);
        assert_eq!(factors, vec![b, a]);
        assert_eq!(lift.exp, exp);
    }

    #[test]
    fn staged_lift_matches_single_digits_and_can_resume() {
        for p in [3, 5, 7, 13, 97, 101] {
            // h = x*g + 1, so these two monic factors are coprime for all p.
            let pair = || HenselPair::new(vec![1, 0, 1], vec![1, 1, 0, 1], p);
            let mut staged = pair();
            let mut linear = pair();
            let mut f = ip_mul(&staged.g, &staged.h);
            for (i, c) in f[..5].iter_mut().enumerate() {
                let delta = Int::from_u64(p).mul_2k(81 * i as u64 + 7);
                *c = if i % 2 == 0 {
                    c.add(&delta)
                } else {
                    c.sub(&delta)
                };
            }
            let mut from = 1;
            for to in [2, 5, 13, 14, 31, 40, 79, 80, 163] {
                staged.lift(&f, p, from, to);
                for k in from..to {
                    linear.lift(&f, p, k, k + 1);
                }
                assert_eq!(staged.g, linear.g);
                assert_eq!(staged.h, linear.h);
                let modulus = Int::from_u64(p).pow(u64::from(to));
                let error = ip_sub(&f, &ip_mul(&staged.g, &staged.h));
                assert!(error.iter().all(|c| modulus.divides(c)));
                let m = p.pow(staged.width);
                let gs = fp_mul(&staged.low_g, &staged.s, m);
                assert_eq!(fp_rem(&gs, &staged.low_h, m), vec![1]);
                from = to;
            }
            let mut direct = pair();
            direct.lift(&f, p, 1, from);
            assert_eq!(direct.g, staged.g);
            assert_eq!(direct.h, staged.h);
        }
    }

    #[test]
    fn cantor_zassenhaus_reconstructs() {
        let p = 13;
        // (x+1)(x+2)(x²+2): two linear + one irreducible quadratic (−2 is a
        // non-residue mod 13).
        let f = fp_mul(&fp_mul(&[1, 1], &[2, 1], p), &[2, 0, 1], p);
        let fm = fp_monic(&f, p);
        let facs = factor_mod_p(&fm, p);
        assert_eq!(fp_monic(&prod(&facs, p), p), fm, "product mismatch");
        assert_eq!(facs.len(), 3, "expected 3 irreducible factors: {facs:?}");
        assert_eq!(facs.iter().filter(|g| deg(g) == 2).count(), 1);
    }

    #[test]
    fn equal_degree_beyond_word_size_pd() {
        // x²⁷⁰ − 1 mod 7 has irreducible factors of degree 36 (7 has order 36
        // modulo 135 and 270): the splitting exponent (7³⁶ − 1)/2 does not fit
        // a machine word (formerly truncated, so the splitting never ended).
        let p = 7;
        let mut f = vec![0u64; 271];
        f[0] = p - 1;
        f[270] = 1;
        let facs = factor_mod_p(&f, p);
        assert_eq!(facs.len(), 28);
        assert_eq!(facs.iter().filter(|g| deg(g) == 36).count(), 4);
        assert!(
            facs.iter()
                .all(|g| deg(&fp_gcd(g, &fp_derivative(g, p), p)) == 0)
        );
        assert_eq!(fp_monic(&prod(&facs, p), p), f);
    }

    #[test]
    fn fully_split_linear() {
        let p = 13;
        // (x−1)(x−2)(x−3)(x−4)(x−5): five distinct roots.
        let mut f = vec![1u64];
        for r in 1..=5u64 {
            f = fp_mul(&f, &[p - r, 1], p);
        }
        let facs = factor_mod_p(&fp_monic(&f, p), p);
        assert_eq!(facs.len(), 5);
        assert!(facs.iter().all(|g| deg(g) == 1));
        assert_eq!(fp_monic(&prod(&facs, p), p), fp_monic(&f, p));
    }
}

#[cfg(all(test, feature = "lattice"))]
mod vh_tests {
    use super::*;

    fn ints(c: &[i64]) -> Vec<Int> {
        c.iter().map(|&x| Int::from_i64(x)).collect()
    }

    /// Runs the pipeline up to (and including) van Hoeij only — no trial fallback —
    /// so a `Some` result proves the LLL recombination itself resolved the factors.
    fn run_vh(f: &[Int]) -> Option<Vec<Vec<Int>>> {
        match lift_for_recombination(f) {
            Ok(mut lift) => van_hoeij(f, &mut lift),
            Err(irreducible) => Some(irreducible),
        }
    }

    fn prod(fs: &[Vec<Int>]) -> Vec<Int> {
        fs.iter().fold(alloc::vec![Int::ONE], |a, g| ip_mul(&a, g))
    }

    #[test]
    fn van_hoeij_irreducible_swinnerton_dyer() {
        // x⁴ − 10x² + 1 (√2+√3): irreducible over ℚ but splits into 2–4 factors
        // mod every prime — the case trial recombination handles slowest.
        let f = ints(&[1, 0, -10, 0, 1]);
        let res = run_vh(&f).expect("van Hoeij must resolve");
        assert_eq!(res.len(), 1, "should be irreducible: {res:?}");
        assert_eq!(res[0], f);
    }

    #[test]
    fn van_hoeij_recombines_into_quadratics() {
        // (x²−2)(x²−3) = x⁴ − 5x² + 6: mod many primes this splits into 4 linear
        // factors that van Hoeij must recombine into the two true quadratics.
        let f = ints(&[6, 0, -5, 0, 1]);
        let mut res = run_vh(&f).expect("van Hoeij must resolve");
        assert_eq!(res.len(), 2, "expected two quadratic factors: {res:?}");
        assert!(res.iter().all(|g| g.len() - 1 == 2));
        // Reconstruct.
        res.sort_by(|a, b| a[0].cmp(&b[0]));
        assert_eq!(prod(&res), f);
    }

    #[test]
    fn partition_retries_at_group_degree() {
        let a = ints(&[-8, 0, 1]);
        let b = ints(&[-11, 0, 1]);
        let f = ip_mul(&a, &b);
        // Both true quadratics split modulo seven but neither reconstructs
        // at one digit. Force the retry independently of lattice selection.
        let modular = [vec![1, 1], vec![6, 1], vec![2, 1], vec![5, 1]];
        let mut lift = Lift::new(&f, 7, &modular);
        lift.raise_to(&f, 1, Int::from(7));
        let basis = vec![ints(&[1, 1, 0, 0]), ints(&[0, 0, 1, 1])];
        assert!(split_group(&f, &lift, &[0, 1]).is_none());
        let factors = vh_partition(&f, &basis, &mut lift).unwrap();
        assert_eq!(factors, vec![a, b]);
        assert!(lift.covers(2) && !lift.covers(4));
    }

    #[test]
    fn van_hoeij_multiple_split_factors() {
        // (x²+1)(x²−2)(x²−3): three irreducible quadratics, each splitting mod many
        // primes — van Hoeij must group the modular factors into the three.
        let f = ip_mul(
            &ip_mul(&ints(&[1, 0, 1]), &ints(&[-2, 0, 1])),
            &ints(&[-3, 0, 1]),
        );
        let mut res = run_vh(&f).expect("van Hoeij must resolve");
        assert_eq!(res.len(), 3, "expected three quadratic factors: {res:?}");
        assert!(res.iter().all(|g| g.len() - 1 == 2));
        res.sort_by(|a, b| a[0].cmp(&b[0]));
        assert_eq!(prod(&res), f);
    }

    #[test]
    fn van_hoeij_mixed_reducible() {
        // (x−1)(x+2)(x²−2)(x²+x+1): linear + irreducible pieces of mixed degree.
        let f = ip_mul(
            &ip_mul(&ip_mul(&ints(&[-1, 1]), &ints(&[2, 1])), &ints(&[-2, 0, 1])),
            &ints(&[1, 1, 1]),
        );
        let res = run_vh(&f).expect("van Hoeij must resolve");
        assert_eq!(res.len(), 4, "expected four factors: {res:?}");
        assert_eq!(
            prod(&{
                let mut v = res.clone();
                v.sort_by(|a, b| a.len().cmp(&b.len()).then(a[0].cmp(&b[0])));
                v
            }),
            f
        );
    }

    #[test]
    fn van_hoeij_degree_8_field() {
        // Minimal polynomial of √2+√3+√5: x⁸ −40x⁶ +352x⁴ −960x² +576, irreducible,
        // splits into up to 8 factors mod p (8 modular factors → 2⁸ trial subsets).
        let f = ints(&[576, 0, -960, 0, 352, 0, -40, 0, 1]);
        let res = run_vh(&f).expect("van Hoeij must resolve degree 8");
        assert_eq!(res.len(), 1, "should be irreducible: {res:?}");
    }

    #[test]
    fn log2_and_root_bound() {
        for (x, want) in [
            (1.0, 0.0),
            (8.0, 3.0),
            (7.0, 2.807_354_922_057_604),
            (1000.0, 9.965_784_284_662_087),
            (1e300, 996.578_428_466_208_7),
            (0.75, -0.415_037_499_278_843_8),
        ] {
            assert!((log2_f64(x) - want).abs() < 1e-9, "log2({x})");
        }
        // x² − 4: roots ±2, Fujiwara gives 2·√(4/2) = 2^1.5.
        let lb = log2_root_bound(&ints(&[-4, 0, 1]));
        assert!((1.5..1.5 + 1e-6).contains(&lb), "{lb}");
        // x² + 6x − 1: roots ≈ 0.16, −6.16; bound 2·6 = 12.
        let lb = log2_root_bound(&ints(&[-1, 6, 1]));
        assert!(
            (log2_f64(12.0)..log2_f64(12.0) + 1e-6).contains(&lb),
            "{lb}"
        );
        assert_eq!(log2_root_bound(&x_n_minus_1(120)), 0.0);
        assert_eq!(log2_root_bound(&ints(&[1, 0, 0, 1])), 0.0);
    }

    #[test]
    fn recip_root_bound_covers_reciprocal_roots() {
        // f(0) = 0: the reciprocal roots are unbounded.
        assert!(log2_recip_root_bound(&ints(&[0, -1, 1])).is_none());
        // `max 1/|α|` for each: the bound must not fall below it.
        for (f, truth) in [
            (ints(&[-4, 0, 1]), 0.5),                   // roots ±2
            (ints(&[-1, 6, 1]), 6.162_277_7),           // ≈0.162, −6.162
            (ints(&[6, -5, 0, 0, 1]), 0.70),            // (x²−2)(x²−3)
            (swinnerton_dyer(&[2, 3, 5]), 1.098_684_1), // √5−√3−√2 ≈ −0.910
            (x_n_minus_1(24), 1.0),                     // the unit circle
        ] {
            let lg = log2_recip_root_bound(&f).expect("f(0) ≠ 0");
            assert!(lg >= log2_f64(truth) - 1e-9, "{lg} < log2({truth})");
        }
        // The two bounds agree on a reciprocal polynomial (α ↔ 1/α).
        let recip = ints(&[1, -3, 5, -3, 1]);
        let (b, rb) = (
            log2_root_bound(&recip),
            log2_recip_root_bound(&recip).unwrap(),
        );
        assert!((b - rb).abs() < 1e-6, "{b} vs {rb}");
    }

    /// Derivative of an integer polynomial (test helper).
    fn ip_derivative(g: &[Int]) -> Vec<Int> {
        (1..g.len())
            .map(|i| Int::from_u64(i as u64).mul(&g[i]))
            .collect()
    }

    /// `cld_bot_rows` reproduces the exact integer `f·g'/g` of every modular
    /// factor that happens to be a true factor, and the rows always sum to
    /// `f'` (since `Σ_j f·g'ⱼ/gⱼ = f·f'/f`).
    #[test]
    fn cld_rows_match_exact_log_derivative() {
        let cases = [
            // ∏(x − a): every modular factor is linear and true, so
            // f·g'/g = f/(x−a) exactly.
            ip_mul(
                &ip_mul(&ints(&[-1, 1]), &ints(&[-2, 1])),
                &ip_mul(&ints(&[-3, 1]), &ints(&[-5, 1])),
            ),
            // f(0) ≡ 0 mod 3 (the prime picked): one modular factor is `x`,
            // whose constant term is not invertible, so the row is computed by
            // the full-division fallback.
            ip_mul(&ip_mul(&ints(&[3, 1]), &ints(&[1, 1])), &ints(&[5, 1])),
            // Nonlinear modular factors.
            ip_mul(
                &ints(&[1, 0, 1]),
                &ip_mul(&ints(&[-2, 0, 1]), &ints(&[-3, 0, 1])),
            ),
            swinnerton_dyer(&[2, 3, 5]),
        ];
        for f in cases {
            let n = f.len() - 1;
            let lift = lift_for_recombination(&f).expect("reducible mod p");
            let m = &lift.m;
            let fm: Vec<Int> = f.iter().map(|c| c.rem_euclid(m)).collect();
            let rows = cld_bot_rows(&fm, &lift.lifted, m, n - 1);
            // The rows sum to f' (mod m).
            let fprime: Vec<Int> = ip_derivative(&f).iter().map(|c| c.rem_euclid(m)).collect();
            for i in 0..n {
                let sum = rows
                    .iter()
                    .fold(Int::ZERO, |a, row| a.add(&row[i]))
                    .rem_euclid(m);
                assert_eq!(sum, fprime[i], "Σ_j CLD_j[{i}] ≠ f'[{i}] for {f:?}");
            }
            // For a modular factor that divides f over ℤ, the row is exactly
            // g'·(f/g).
            for (j, g) in lift.lifted.iter().enumerate() {
                let (q, rem) = ip_divmod_monic(&f, g);
                if !rem.is_empty() {
                    continue;
                }
                let want = ip_mul(&q, &ip_trim(ip_derivative(g)));
                for (i, have) in rows[j].iter().enumerate().take(n) {
                    let w = want.get(i).cloned().unwrap_or(Int::ZERO).rem_euclid(m);
                    assert_eq!(*have, w, "CLD_{j}[{i}] for {f:?}");
                }
            }
        }
    }

    /// `x^n − 1` as a coefficient vector.
    fn x_n_minus_1(n: usize) -> Vec<Int> {
        let mut c = vec![Int::ZERO; n + 1];
        c[0] = Int::from_i64(-1);
        c[n] = Int::ONE;
        c
    }

    #[test]
    fn van_hoeij_needs_traces_beyond_r() {
        // x¹²⁰ − 1 mod 7: 39 modular factors, 16 true factors. The modular
        // factors of x⁴⁰ − ζ₃ (ζ₃ ∈ ℤ₇) have power sums 0 for j < 40, so the
        // traces 1..=39 alone cannot exclude that spurious combination; the
        // gradual feeding goes on to higher traces and resolves it.
        let f = x_n_minus_1(120);
        let mut lift = lift_for_recombination(&f).ok().unwrap();
        assert_eq!(lift.lifted.len(), 39);
        let (res, stats) = van_hoeij_traced(&f, &mut lift);
        let mut res = res.expect("van Hoeij must resolve x^120 - 1");
        assert_eq!(res.len(), 16);
        assert!(lift.m.bit_len() < 80, "unnecessary global lift: {stats:?}");
        assert!(stats.max_trace >= 40, "{stats:?}");
        res.sort();
        assert_eq!(prod(&res), f);
        let mut degs: Vec<usize> = res.iter().map(|g| g.len() - 1).collect();
        degs.sort_unstable();
        // φ(d) for the 16 divisors d of 120.
        assert_eq!(degs, [1, 1, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8, 16, 16, 32]);
    }

    /// Deterministic pseudo-random monic square-free products of small factors.
    fn random_products(
        seed: u64,
        count: usize,
        max_factors: usize,
        max_deg: usize,
    ) -> Vec<Vec<Int>> {
        let mut x = seed;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut out = Vec::new();
        while out.len() < count {
            let k = 2 + (next() % max_factors as u64) as usize;
            let mut f = ints(&[1]);
            for _ in 0..k {
                let d = 1 + (next() % max_deg as u64) as usize;
                let mut g: Vec<Int> = (0..d)
                    .map(|_| Int::from_i64((next() % 19) as i64 - 9))
                    .collect();
                g.push(Int::ONE);
                f = ip_mul(&f, &g);
            }
            let poly = Poly::new(
                f.iter()
                    .map(|c| Rational::from_integer(c.clone()))
                    .collect(),
            );
            let sf = yun(&poly.monic());
            if sf.len() == 1 && sf[0].1 == 1 {
                out.push(f);
            }
        }
        out
    }

    /// The factorization through van Hoeij agrees with trial recombination (the
    /// reference, run when it is affordable), as sorted factor lists, and
    /// van Hoeij resolves without the trial fallback.
    fn differential(polys: &[Vec<Int>]) {
        let sorted = |mut fs: Vec<Vec<Int>>| {
            fs.sort();
            fs
        };
        for f in polys {
            let mut lift = match lift_for_recombination(f) {
                Ok(l) => l,
                Err(_) => continue,
            };
            let (vh, stats) = van_hoeij_traced(f, &mut lift);
            let vh = vh.unwrap_or_else(|| panic!("van Hoeij unresolved for {f:?}"));
            #[cfg(feature = "std")]
            if std::env::var("PUREMP_VH_VERBOSE").is_ok() {
                std::eprintln!(
                    "deg {} r {} van Hoeij: {stats:?}",
                    f.len() - 1,
                    lift.lifted.len(),
                );
            }
            let _ = stats;
            if lift.lifted.len() <= 12 {
                let mut early = lift_for_recombination(f).expect("reducible mod p");
                let trial = recombine(f, &mut early);
                lift.cover(f, f.len() - 1);
                let full = recombine(f, &mut lift);
                assert_eq!(sorted(trial.clone()), sorted(full), "early trial differs");
                assert_eq!(
                    sorted(trial),
                    sorted(vh.clone()),
                    "factorizations differ for {f:?}"
                );
            }
            assert_eq!(sorted(factor_monic_squarefree(f)), sorted(vh.clone()));
            assert_eq!(prod(&vh), *f);
        }
    }

    #[test]
    fn differential_vh_vs_trial_small() {
        differential(&random_products(0x5151_7a7a_0102_0304, 12, 3, 4));
    }

    /// Products with large random coefficients: the root moduli spread over
    /// many orders of magnitude, so the column pool feeds **CLD** columns and
    /// the Mignotte-bound precision the modular stage already paid for is
    /// enough — where the power sums alone needed 3–4× that. Checked against
    /// trial recombination, the reference.
    #[test]
    fn differential_cld_large_coefficients() {
        let cases = [
            big_coeff_product(2, &[10, 10], 128),
            big_coeff_product(3, &[12, 12], 256),
            big_coeff_product(5, &[8, 8, 8], 256),
            big_coeff_product(7, &[10, 10, 10], 192),
        ];
        let sorted = |mut fs: Vec<Vec<Int>>| {
            fs.sort();
            fs
        };
        let mut with_clds = 0;
        for f in &cases {
            let mut lift = lift_for_recombination(f).expect("reducible mod p");
            let r = lift.lifted.len();
            let exp0 = lift.exp;
            let (vh, stats) = van_hoeij_traced(f, &mut lift);
            let vh = vh.unwrap_or_else(|| panic!("van Hoeij unresolved, {stats:?}"));
            if stats.clds > 0 {
                with_clds += 1;
            }
            assert!(
                stats.exp <= exp0 + exp0 / 2,
                "precision blew up: {exp0} -> {}, {stats:?}",
                stats.exp
            );
            assert_eq!(prod(&sorted(vh.clone())), *f);
            assert!(r <= 14, "the trial reference would be too slow: r = {r}");
            assert_eq!(
                sorted(recombine(f, &mut lift)),
                sorted(vh),
                "van Hoeij and trial recombination differ, {stats:?}"
            );
        }
        assert!(with_clds >= 3, "CLD columns were never used");
    }

    #[test]
    #[ignore = "differential batch; run with --release -- --ignored"]
    fn differential_vh_vs_trial_batch() {
        differential(&random_products(0x0dd_ba11_c0ff_ee00, 200, 4, 4));
        differential(&[
            swinnerton_dyer(&[2, 3, 5]),
            swinnerton_dyer(&[2, 3, 5, 7]),
            swinnerton_dyer(&[3, 5, 7, 11]),
        ]);
    }

    /// The monic associate `l^{n−1}·f(x/l)` of a primitive `f` (as factored by
    /// [`factor_primitive_squarefree`]).
    fn monic_associate(f: &[Int]) -> Vec<Int> {
        let n = f.len() - 1;
        let l = f[n].clone();
        let mut out: Vec<Int> = (0..n)
            .map(|k| f[k].mul(&l.pow((n - 1 - k) as u64)))
            .collect();
        out.push(Int::ONE);
        out
    }

    /// Harder inputs that van Hoeij must resolve on its own (no trial
    /// fallback): many modular factors, large coefficients, non-monic
    /// associates, cyclotomic and Swinnerton–Dyer products.
    #[test]
    #[ignore = "stress; run with --release -- --ignored --nocapture"]
    fn stress_van_hoeij_resolves() {
        extern crate std;
        let mut polys: Vec<(alloc::string::String, Vec<Int>)> = Vec::new();
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // Random products with large coefficients, some non-monic.
        for t in 0..150 {
            let k = 2 + (next() % 7) as usize;
            let mut f = ints(&[1]);
            for _ in 0..k {
                let d = 1 + (next() % 8) as usize;
                let mut g: Vec<Int> = (0..d)
                    .map(|_| Int::from_i64((next() % 2001) as i64 - 1000))
                    .collect();
                g.push(Int::from_i64(if t % 4 == 0 {
                    1 + (next() % 9) as i64
                } else {
                    1
                }));
                f = ip_mul(&f, &g);
            }
            let f = ip_primitive(&f);
            let poly = Poly::new(
                f.iter()
                    .map(|c| Rational::from_integer(c.clone()))
                    .collect(),
            );
            let sf = yun(&poly.monic());
            if sf.len() == 1 && sf[0].1 == 1 {
                polys.push((alloc::format!("random#{t}"), monic_associate(&f)));
            }
        }
        // x^n ± 1 and products of cyclotomic-like pieces.
        for n in (60..=300).step_by(30) {
            for c0 in [-1i64, 1] {
                let mut c = vec![Int::ZERO; n + 1];
                c[0] = Int::from_i64(c0);
                c[n] = Int::ONE;
                polys.push((alloc::format!("x^{n}{c0:+}"), c));
            }
        }
        // (x^a − 1)(x^b + 2): mixed.
        for (a, b) in [(60usize, 7usize), (72, 9), (90, 5)] {
            let mut u = vec![Int::ZERO; a + 1];
            u[0] = Int::from_i64(-1);
            u[a] = Int::ONE;
            let mut v = vec![Int::ZERO; b + 1];
            v[0] = Int::from_i64(2);
            v[b] = Int::ONE;
            polys.push((alloc::format!("(x^{a}-1)(x^{b}+2)"), ip_mul(&u, &v)));
        }
        // Swinnerton–Dyer products and shifts.
        let sd = [
            swinnerton_dyer(&[2, 3, 5, 7]),
            swinnerton_dyer(&[2, 3, 7, 11]),
            swinnerton_dyer(&[5, 7, 11, 13]),
        ];
        polys.push(("SD16^3".into(), ip_mul(&ip_mul(&sd[0], &sd[1]), &sd[2])));
        let shift = |f: &[Int], a: i64| -> Vec<Int> {
            // f(x + a)
            let mut out = vec![Int::ZERO];
            for c in f.iter().rev() {
                out = ip_mul(&out, &ints(&[a, 1]));
                if out.is_empty() {
                    out.push(Int::ZERO);
                }
                out[0] = out[0].add(c);
            }
            ip_trim(out)
        };
        polys.push((
            "SD16(x)·SD16(x+1)".into(),
            ip_mul(&sd[0], &shift(&sd[0], 1)),
        ));
        polys.push((
            "SD32(x+3)".into(),
            shift(&swinnerton_dyer(&[2, 3, 5, 7, 11]), 3),
        ));
        let mut unresolved = 0;
        let t_all = std::time::Instant::now();
        let verbose = std::env::var("PUREMP_VH_VERBOSE").is_ok();
        for (name, f) in &polys {
            if verbose {
                std::println!("start {name} deg {}", f.len() - 1);
            }
            let t = std::time::Instant::now();
            let mut lift = match lift_for_recombination(f) {
                Ok(l) => l,
                Err(_) => continue,
            };
            let r = lift.lifted.len();
            let (res, stats) = van_hoeij_traced(f, &mut lift);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            match res {
                Some(fs) => {
                    assert_eq!(
                        prod(&{
                            let mut v = fs.clone();
                            v.sort();
                            v
                        }),
                        *f,
                        "{name}: product differs"
                    );
                    if ms > 50.0 {
                        std::println!(
                            "{name}: deg {} r {r} -> {} factors, {ms:.1} ms {stats:?}",
                            f.len() - 1,
                            fs.len()
                        );
                    }
                }
                None => {
                    unresolved += 1;
                    std::println!(
                        "{name}: deg {} r {r} UNRESOLVED {ms:.1} ms {stats:?}",
                        f.len() - 1
                    );
                }
            }
        }
        std::println!(
            "{} polys, {unresolved} unresolved, {:.1} ms",
            polys.len(),
            t_all.elapsed().as_secs_f64() * 1e3
        );
        assert_eq!(unresolved, 0);
    }

    /// Swinnerton–Dyer polynomial: the minimal polynomial of `Σ √pᵢ`
    /// (degree `2^k`), built as `S(x+√p)·S(x−√p) = A² − p·B²`.
    fn swinnerton_dyer(primes: &[i64]) -> Vec<Int> {
        let mut s = ints(&[0, 1]);
        for &p in primes {
            let p = Int::from_i64(p);
            let n = s.len() - 1;
            // (x + √p)^k = Σ_j C(k,j)·x^{k−j}·√p^j: even j → A, odd j → B.
            let mut a = vec![Int::ZERO; n + 1];
            let mut b = vec![Int::ZERO; n + 1];
            for (k, c) in s.iter().enumerate() {
                let mut binom = Int::ONE;
                let mut pw = Int::ONE; // p^{⌊j/2⌋}
                for j in 0..=k {
                    let t = c.mul(&binom).mul(&pw);
                    if j % 2 == 0 {
                        a[k - j] = a[k - j].add(&t);
                    } else {
                        b[k - j] = b[k - j].add(&t);
                        pw = pw.mul(&p);
                    }
                    binom = binom
                        .mul(&Int::from_u64((k - j) as u64))
                        .div_exact(&Int::from_u64(j as u64 + 1));
                }
            }
            let pb2: Vec<Int> = ip_mul(&b, &b).iter().map(|x| x.mul(&p)).collect();
            s = ip_trim(ip_sub(&ip_mul(&a, &a), &pb2));
        }
        s
    }

    #[test]
    fn swinnerton_dyer_construction() {
        assert_eq!(swinnerton_dyer(&[2, 3]), ints(&[1, 0, -10, 0, 1]));
        assert_eq!(
            swinnerton_dyer(&[2, 3, 5]),
            ints(&[576, 0, -960, 0, 352, 0, -40, 0, 1])
        );
    }

    /// The benchmark polynomials (monic, square-free) with labels.
    fn bench_polys(heavy: bool) -> Vec<(alloc::string::String, Vec<Int>)> {
        use alloc::format;
        use alloc::string::String;
        let mut v: Vec<(String, Vec<Int>)> = Vec::new();
        v.push(("SD(2,3,5,7) deg16".into(), swinnerton_dyer(&[2, 3, 5, 7])));
        v.push(("SD(2..11) deg32".into(), swinnerton_dyer(&[2, 3, 5, 7, 11])));
        let sd16 = swinnerton_dyer(&[2, 3, 5, 7]);
        let sd16b = swinnerton_dyer(&[3, 5, 7, 11]);
        v.push(("SD16·SD16' deg32".into(), ip_mul(&sd16, &sd16b)));
        // Products of quadratics x² − q: r = 2k modular factors, k true ones.
        let mut quad = ints(&[1]);
        for q in [2i64, 3, 5, 6, 7, 10, 11, 13, 14, 15, 17, 19] {
            quad = ip_mul(&quad, &ints(&[-q, 0, 1]));
        }
        v.push(("Π(x²−q) 12 quads deg24".into(), quad));
        let cyclo: &[usize] = if heavy {
            &[60, 105, 120, 180, 210, 240]
        } else {
            &[60, 105, 120, 180, 210]
        };
        for &n in cyclo {
            v.push((format!("x^{n}−1"), x_n_minus_1(n)));
        }
        let sd8 = swinnerton_dyer(&[2, 3, 5]);
        let sd8b = swinnerton_dyer(&[2, 5, 7]);
        let sd8c = swinnerton_dyer(&[3, 5, 7]);
        v.push((
            "SD8·SD8'·SD8'' deg24".into(),
            ip_mul(&ip_mul(&sd8, &sd8b), &sd8c),
        ));
        if heavy {
            v.push((
                "SD(2..13) deg64".into(),
                swinnerton_dyer(&[2, 3, 5, 7, 11, 13]),
            ));
        }
        v
    }

    /// A deterministic xorshift stream.
    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    /// A pseudo-random `Int` in `(−2^bits, 2^bits)`.
    fn rand_int(next: &mut impl FnMut() -> u64, bits: u32) -> Int {
        let mut v = Int::ZERO;
        let mut got = 0;
        while got < bits {
            v = v.mul_2k(64).add(&Int::from_u64(next()));
            got += 64;
        }
        v = v.rem_euclid(&Int::ONE.mul_2k(u64::from(bits)));
        if next() & 1 == 0 { v.neg() } else { v }
    }

    /// `∏ gᵢ` with monic `gᵢ` of degree `degs[i]` and `bits`-bit coefficients.
    fn big_coeff_product(seed: u64, degs: &[usize], bits: u32) -> Vec<Int> {
        let mut next = rng(seed);
        let mut f = ints(&[1]);
        for &d in degs {
            let mut g: Vec<Int> = (0..d).map(|_| rand_int(&mut next, bits)).collect();
            g.push(Int::ONE);
            f = ip_mul(&f, &g);
        }
        f
    }

    /// `∏ (x⁴ − aᵢx³ + bᵢx² − aᵢx + 1)`: reciprocal quartics with `bits`-bit
    /// coefficients, so `f₀ = 1` and the root moduli spread over `2^±bits`.
    /// Both ends of `f` are then "cheap" for the CLD bounds while the power
    /// sums grow like `bits·j`.
    fn recip_product(seed: u64, k: usize, bits: u32) -> Vec<Int> {
        let mut next = rng(seed);
        let mut f = ints(&[1]);
        for _ in 0..k {
            let a = rand_int(&mut next, bits);
            let b = rand_int(&mut next, bits);
            let g = alloc::vec![Int::ONE, a.neg(), b, a.neg(), Int::ONE];
            f = ip_mul(&f, &g);
        }
        f
    }

    /// `f(x + a)` for an arbitrary-precision shift `a`.
    fn shift_int(f: &[Int], a: &Int) -> Vec<Int> {
        let lin = alloc::vec![a.clone(), Int::ONE];
        let mut out = alloc::vec![Int::ZERO];
        for c in f.iter().rev() {
            out = ip_mul(&out, &lin);
            if out.is_empty() {
                out.push(Int::ZERO);
            }
            out[0] = out[0].add(c);
        }
        ip_trim(out)
    }

    /// Small/medium polynomials with **large coefficients** (where the trace
    /// columns need high p-adic precision) plus the small cases that the
    /// gradual feeding used to make slower than trial recombination.
    fn bench_polys_wide() -> Vec<(alloc::string::String, Vec<Int>)> {
        use alloc::format;
        use alloc::string::String;
        let mut v: Vec<(String, Vec<Int>)> = Vec::new();
        // --- small cases: few modular factors, uninformative low traces ---
        for n in [16usize, 32, 48, 64] {
            let mut c = vec![Int::ZERO; n + 1];
            c[0] = Int::ONE;
            c[n] = Int::ONE;
            v.push((format!("x^{n}+1"), c));
        }
        v.push(("x^4−10x²+1".into(), ints(&[1, 0, -10, 0, 1])));
        v.push(("SD(2,3,5) deg8".into(), swinnerton_dyer(&[2, 3, 5])));
        // --- large coefficients ---
        v.push((
            "rand 2^64 (12,12)".into(),
            big_coeff_product(1, &[12, 12], 64),
        ));
        v.push((
            "rand 2^64 (20,20)".into(),
            big_coeff_product(2, &[20, 20], 64),
        ));
        v.push((
            "rand 2^256 (12,12)".into(),
            big_coeff_product(3, &[12, 12], 256),
        ));
        v.push((
            "rand 2^256 (20,20)".into(),
            big_coeff_product(4, &[20, 20], 256),
        ));
        v.push((
            "rand 2^256 (8,8,8)".into(),
            big_coeff_product(5, &[8, 8, 8], 256),
        ));
        v.push(("recip 2^64 ×6 deg24".into(), recip_product(6, 6, 64)));
        v.push(("recip 2^64 ×10 deg40".into(), recip_product(7, 10, 64)));
        v.push(("recip 2^256 ×6 deg24".into(), recip_product(8, 6, 256)));
        v.push(("recip 2^256 ×10 deg40".into(), recip_product(9, 10, 256)));
        // Swinnerton–Dyer shifted by a large constant: irreducible, 8/16
        // modular factors, root bound ≈ the shift.
        let sd16 = swinnerton_dyer(&[2, 3, 5, 7]);
        let sd32 = swinnerton_dyer(&[2, 3, 5, 7, 11]);
        for (lbl, k) in [("2^20", 20u64), ("2^64", 64), ("2^256", 256)] {
            let a = Int::ONE.mul_2k(k);
            v.push((format!("SD16(x+{lbl}) deg16"), shift_int(&sd16, &a)));
        }
        v.push((
            "SD32(x+2^64) deg32".into(),
            shift_int(&sd32, &Int::ONE.mul_2k(64)),
        ));
        // Large-prime Swinnerton–Dyer: huge coefficients, many modular factors.
        v.push((
            "SD(big primes) deg16".into(),
            swinnerton_dyer(&[1000003, 1000033, 1000037, 1000039]),
        ));
        v.push((
            "SD(big primes) deg32".into(),
            swinnerton_dyer(&[1000003, 1000033, 1000037, 1000039, 1000081]),
        ));
        v
    }

    /// One line of the recombination benchmark for `f`.
    fn bench_one(name: &str, f: &[Int]) {
        extern crate std;
        use std::time::Instant;
        let sorted = |mut fs: Vec<Vec<Int>>| {
            fs.sort();
            fs
        };
        let t = Instant::now();
        let Ok(mut lift) = lift_for_recombination(f) else {
            std::println!("{name:<24} {:>4} irreducible mod p", f.len() - 1);
            return;
        };
        let t_lift = t.elapsed().as_secs_f64() * 1e3;
        let r = lift.lifted.len();
        let exp0 = lift.exp;
        let t = Instant::now();
        let (vh, stats) = van_hoeij_traced(f, &mut lift);
        let t_vh = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let whole = factor_monic_squarefree(f);
        let t_whole = t.elapsed().as_secs_f64() * 1e3;
        let nf = match &vh {
            Some(fs) => {
                assert_eq!(sorted(whole.clone()), sorted(fs.clone()), "{name}: differs");
                alloc::format!("{}", fs.len())
            }
            None => "UNRES".into(),
        };
        assert_eq!(prod(&sorted(whole)), *f, "{name}: product differs");
        if std::env::var("PUREMP_VH_VERBOSE").is_ok() {
            std::println!("  {name}: {stats:?}");
        }
        let m0 = Int::from_u64(lift.p).pow(u64::from(exp0)).bit_len();
        let m1 = Int::from_u64(lift.p).pow(u64::from(stats.exp)).bit_len();
        std::println!(
            "{name:<24} {:>4} {:>4} {nf:>6} {t_lift:>9.2} {t_vh:>9.2} {:>6} {:>6} {m0:>7} {m1:>7} {t_whole:>10.2}",
            f.len() - 1,
            r,
            stats.rounds,
            stats.max_trace,
        );
    }

    fn bench_header() {
        extern crate std;
        std::println!(
            "{:<24} {:>4} {:>4} {:>6} {:>9} {:>9} {:>6} {:>6} {:>7} {:>7} {:>10}",
            "poly",
            "deg",
            "r",
            "true",
            "lift ms",
            "vH ms",
            "rounds",
            "col",
            "m0 bit",
            "m1 bit",
            "factor ms"
        );
    }

    /// Large-coefficient and small-case recombination timings (the regime CLD
    /// columns target).
    #[test]
    #[ignore = "benchmark; run with --release -- --ignored --nocapture"]
    fn bench_van_hoeij_wide() {
        bench_header();
        for (name, f) in bench_polys_wide() {
            bench_one(&name, &f);
        }
    }

    /// Total wall time of `factor_monic_squarefree` over a 542-polynomial batch
    /// of pseudo-random products (the end-to-end regression guard).
    #[test]
    #[ignore = "benchmark; run with --release -- --ignored --nocapture"]
    fn bench_batch_total() {
        extern crate std;
        let polys = random_products(0x0dd_ba11_c0ff_ee00, 542, 4, 4);
        let t = std::time::Instant::now();
        let mut nf = 0usize;
        for f in &polys {
            nf += factor_monic_squarefree(f).len();
        }
        std::println!(
            "{} polys, {nf} factors, {:.1} ms total",
            polys.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }

    /// Timings of the modular stage and of van Hoeij recombination (gradual
    /// trace feeding) on the benchmark polynomials, checked against `factor`.
    /// `PUREMP_VH_HEAVY=1` adds degree 64 and larger cyclotomic cases.
    #[test]
    #[ignore = "benchmark; run with --release -- --ignored --nocapture"]
    fn bench_van_hoeij_lll() {
        extern crate std;
        use std::time::Instant;
        let heavy = std::env::var("PUREMP_VH_HEAVY").is_ok();
        let sorted = |mut fs: Vec<Vec<Int>>| {
            fs.sort();
            fs
        };
        std::println!(
            "{:<26} {:>4} {:>4} {:>10} {:>10} {:>6} {:>5} {:>7} {:>10}",
            "poly",
            "r",
            "true",
            "lift ms",
            "vH ms",
            "rounds",
            "trace",
            "m bits",
            "factor ms"
        );
        for (name, f) in bench_polys(heavy) {
            let t = Instant::now();
            let Ok(mut lift) = lift_for_recombination(&f) else {
                std::println!("{name:<26} irreducible mod p");
                continue;
            };
            let t_lift = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let (vh, stats) = van_hoeij_traced(&f, &mut lift);
            let t_vh = t.elapsed().as_secs_f64() * 1e3;
            let Some(vh) = vh.map(sorted) else {
                std::println!(
                    "{name:<26} {:>4} {:>4} {t_lift:>10.2} unresolved ({t_vh:.2} ms, {stats:?})",
                    lift.lifted.len(),
                    "-"
                );
                continue;
            };
            let t = Instant::now();
            let whole = factor_monic_squarefree(&f);
            let t_whole = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(sorted(whole), vh, "{name}: factor() differs");
            assert_eq!(prod(&vh), f, "{name}: product differs");
            if std::env::var("PUREMP_VH_VERBOSE").is_ok() {
                std::println!("  {name}: {stats:?}");
            }
            std::println!(
                "{name:<26} {:>4} {:>4} {t_lift:>10.2} {t_vh:>10.2} {:>6} {:>5} {:>7} {t_whole:>10.2}",
                lift.lifted.len(),
                vh.len(),
                stats.rounds,
                stats.max_trace,
                Int::from_u64(lift.p).pow(u64::from(stats.exp)).bit_len(),
            );
        }
    }
}

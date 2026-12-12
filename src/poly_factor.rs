//! Univariate polynomial factorization over ℚ.
//!
//! [`Poly::factor`](crate::poly::Poly::factor) factors a rational polynomial into
//! irreducible factors over ℚ with multiplicities, by the classical
//! Berlekamp–Zassenhaus pipeline: square-free decomposition (Yun), factorization
//! modulo a well-chosen prime (deterministic Cantor–Zassenhaus), Hensel lifting
//! to a modulus exceeding the Mignotte coefficient bound, and recombination of
//! the lifted factors into true integer factors.
//!
//! Recombination uses **van Hoeij's LLL knapsack** when the `lattice` feature is
//! enabled: the true factors correspond to short vectors of a lattice built from
//! the power sums (traces) of the modular factors, found in polynomial time
//! rather than by the worst-case-exponential subset search. Every candidate is
//! division-verified, so an under-resolved lattice safely falls back to trial
//! recombination — which is also the path when `lattice` is off.
//!
//! All modular work uses machine-word `𝔽ₚ` arithmetic; the recombination and the
//! final results are exact `Int`/`Rational`. References: Knuth, *TAOCP* Vol. 2
//! §4.6.2; Brent & Zimmermann, *Modern Computer Arithmetic* §3; van Hoeij,
//! *Factoring polynomials and the knapsack problem*, J. Number Theory (2002).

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
    let inv_lc = invmod(*b.last().unwrap(), p);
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
            r[i + j] = r[i + j].add(&ai.mul(bj));
        }
    }
    ip_trim(r)
}

fn ip_sub(a: &[Int], b: &[Int]) -> Vec<Int> {
    let n = a.len().max(b.len());
    let mut r = vec![Int::ZERO; n];
    for (i, slot) in r.iter_mut().enumerate() {
        let x = a.get(i).cloned().unwrap_or(Int::ZERO);
        let y = b.get(i).cloned().unwrap_or(Int::ZERO);
        *slot = x.sub(&y);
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

/// Linear Hensel lift of a coprime monic pair. Given monic `g0·h0 ≡ f (mod p)`
/// with `g0, h0` coprime in 𝔽ₚ, returns monic `(G, H)` over ℤ with `f ≡ G·H
/// (mod p^exp)`, `G ≡ g0`, `H ≡ h0 (mod p)`. Lifts one power at a time using the
/// fixed mod-`p` Bézout coefficients (`s·g0 + t·h0 ≡ 1`).
fn hensel_lift_two(f: &[Int], g0: &[u64], h0: &[u64], p: u64, exp: u32) -> (Vec<Int>, Vec<Int>) {
    let (s, _t) = fp_bezout(g0, h0, p);
    let mut g = fp_to_ip(g0);
    let mut h = fp_to_ip(h0);
    let mut pk = Int::from_u64(p);
    for _ in 1..exp {
        // e = f − g·h ≡ 0 (mod pk); ē = (e / pk) reduced mod p.
        let e = ip_sub(f, &ip_mul(&g, &h));
        let ebar_fp: Vec<u64> = trim(
            e.iter()
                .map(|c| {
                    let q = c.div_exact(&pk); // exact: e ≡ 0 (mod pk)
                    q.rem_euclid(&Int::from_u64(p)).to_u64().unwrap_or(0)
                })
                .collect(),
        );
        // Solve g0·u + h0·v = ē in 𝔽ₚ with deg u < deg h0, deg v < deg g0.
        let u = fp_rem(&fp_mul(&s, &ebar_fp, p), h0, p);
        let v = fp_divmod(&fp_sub(&ebar_fp, &fp_mul(g0, &u, p), p), h0, p).0;
        // g += pk·v ; h += pk·u  (corrections lift the factors by one power).
        g = ip_add_scaled(&g, &v, &pk);
        h = ip_add_scaled(&h, &u, &pk);
        pk = pk.mul(&Int::from_u64(p));
    }
    (g, h)
}

/// `a + scale·(b as ℤ-poly)`.
fn ip_add_scaled(a: &[Int], b: &[u64], scale: &Int) -> Vec<Int> {
    let n = a.len().max(b.len());
    let mut r = vec![Int::ZERO; n];
    for (i, slot) in r.iter_mut().enumerate() {
        let x = a.get(i).cloned().unwrap_or(Int::ZERO);
        let add = b
            .get(i)
            .map(|&c| Int::from_u64(c).mul(scale))
            .unwrap_or(Int::ZERO);
        *slot = x.add(&add);
    }
    ip_trim(r)
}

/// Lifts the full mod-`p` factorization of monic `f` to monic factors mod
/// `p^exp`, by a recursive subproduct split.
fn lift_all(f: &[Int], modfacs: &[Vec<u64>], p: u64, exp: u32, m: &Int) -> Vec<Vec<Int>> {
    if modfacs.len() == 1 {
        return vec![ip_sym_mod(f, m)];
    }
    let mid = modfacs.len() / 2;
    let gl = modfacs[..mid]
        .iter()
        .fold(vec![1u64 % p], |acc, g| fp_mul(&acc, g, p));
    let hr = modfacs[mid..]
        .iter()
        .fold(vec![1u64 % p], |acc, g| fp_mul(&acc, g, p));
    let (g, h) = hensel_lift_two(f, &gl, &hr, p, exp);
    let mut out = lift_all(&ip_sym_mod(&g, m), &modfacs[..mid], p, exp, m);
    out.extend(lift_all(&ip_sym_mod(&h, m), &modfacs[mid..], p, exp, m));
    out
}

/// Recombines lifted monic factors (mod `m`) into the true monic integer factors
/// of monic `f` (whose content is 1). Trial recombination over subsets of
/// increasing size — exponential in the number of modular factors in the worst
/// case, but correct.
fn recombine(f: &[Int], lifted: &[Vec<Int>], m: &Int) -> Vec<Vec<Int>> {
    let mut remaining = f.to_vec();
    let mut pool: Vec<Vec<Int>> = lifted.to_vec();
    let mut out = Vec::new();
    let mut size = 1;
    while size <= pool.len() {
        let mut found = None;
        for combo in subsets(pool.len(), size) {
            // Candidate = symmetric residue of the subset product (monic).
            let mut cand = vec![Int::ONE];
            for &i in &combo {
                cand = ip_sym_mod(&ip_mul(&cand, &pool[i]), m);
            }
            if (remaining.len() as isize - 1) < (cand.len() as isize - 1) {
                continue;
            }
            let (q, r) = ip_divmod_monic(&remaining, &cand);
            if r.is_empty() {
                out.push(ip_primitive(&cand));
                remaining = q;
                found = Some(combo);
                break;
            }
        }
        match found {
            Some(combo) => {
                // Remove the used factors (high indices first) and restart at size 1.
                let mut idx = combo;
                idx.sort_unstable_by(|a, b| b.cmp(a));
                for i in idx {
                    pool.remove(i);
                }
                size = 1;
            }
            None => size += 1,
        }
    }
    if (remaining.len() as isize - 1) > 0 {
        out.push(ip_primitive(&remaining));
    }
    out
}

// ---------------------------------------------------------------------------
// Drivers.
// ---------------------------------------------------------------------------

/// Reduces an ℤ-polynomial mod `p` into `𝔽ₚ` (coefficients in `[0, p)`).
fn reduce_mod_p(f: &[Int], p: u64) -> Vec<u64> {
    let pp = Int::from_u64(p);
    trim(
        f.iter()
            .map(|c| c.rem_euclid(&pp).to_u64().unwrap_or(0))
            .collect(),
    )
}

/// Factors a **monic square-free** `f ∈ ℤ[x]` (degree ≥ 1) into monic irreducible
/// integer factors, by Berlekamp–Zassenhaus.
fn factor_monic_squarefree(f: &[Int]) -> Vec<Vec<Int>> {
    let (lifted, m) = match lift_for_recombination(f) {
        Ok(lm) => lm,
        Err(irreducible) => return irreducible,
    };

    // Prefer van Hoeij's polynomial-time LLL recombination; it verifies every
    // candidate by division, so a `None` (under-resolved lattice) is safe to fall
    // back from.
    #[cfg(feature = "lattice")]
    if let Some(factors) = van_hoeij(f, &lifted, &m) {
        return factors;
    }
    recombine(f, &lifted, &m)
}

/// The modular stage of [`factor_monic_squarefree`]: the modular factors of `f`
/// Hensel-lifted modulo `m` (returned with `m`), or `Err([f])` when `f` is
/// already known to be irreducible.
#[allow(clippy::type_complexity)]
fn lift_for_recombination(f: &[Int]) -> Result<(Vec<Vec<Int>>, Int), Vec<Vec<Int>>> {
    let n = f.len() - 1;
    if n <= 1 {
        return Err(alloc::vec![f.to_vec()]);
    }
    // Pick a prime keeping f square-free mod p (f is monic, so p never divides lc).
    const PRIMES: [u64; 24] = [
        3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    ];
    let (p, fp) = PRIMES
        .iter()
        .find_map(|&p| {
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
    // Lift to a modulus exceeding twice the Mignotte bound 2^n·‖f‖₂ ≤ 2^n·‖f‖₁ —
    // and, when van Hoeij is available, also large enough that its trace lattice
    // separates the true factors (m ≳ (2n·Rᵐᵗ·2^{r+mt})² with mt = r traces).
    let norm1 = f.iter().fold(Int::ZERO, |a, c| a.add(&c.abs()));
    #[cfg_attr(not(feature = "lattice"), allow(unused_mut))]
    let mut bound = Int::ONE.mul_2k(u64::from(n as u32 + 1)).mul(&norm1);
    #[cfg(feature = "lattice")]
    {
        let rb = root_bound(f);
        let inner = Int::from_u64(2 * n as u64)
            .mul(&rb.pow(r as u64))
            .mul(&Int::ONE.mul_2k(u64::from(2 * r as u32)));
        let sq = inner.mul(&inner);
        let b_vh = sq.mul(&sq); // 4th power → a clear trace/residue gap for LLL
        if b_vh.cmp(&bound) == core::cmp::Ordering::Greater {
            bound = b_vh;
        }
    }
    let mut m = Int::from_u64(p);
    let mut exp = 1u32;
    while m.cmp(&bound) != core::cmp::Ordering::Greater {
        m = m.mul(&Int::from_u64(p));
        exp += 1;
    }
    Ok((lift_all(f, &modfacs, p, exp, &m), m))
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
// feature. Correctness is guaranteed by dividing every candidate into f, so an
// under-resolved lattice simply returns `None` and the caller uses trial.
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

/// Cauchy root bound for monic `f`: every complex root satisfies `|α| ≤ 1 +
/// max|fᵢ|`.
#[cfg(feature = "lattice")]
fn root_bound(f: &[Int]) -> Int {
    let mx = f[..f.len() - 1]
        .iter()
        .map(Int::abs)
        .fold(Int::ZERO, |a, b| {
            if a.cmp(&b) == core::cmp::Ordering::Less {
                b
            } else {
                a
            }
        });
    mx.add(&Int::ONE)
}

/// van Hoeij recombination: recover the true monic integer factors of monic `f`
/// from its lifted modular factors (`mod m`) by LLL on the trace lattice. Returns
/// `Some(factors)` only when a complete, division-verified factorization is found;
/// otherwise `None` (caller falls back to trial recombination).
///
/// The trace lattice (dimension `2r`, entries of `log₂ m` bits — hundreds to
/// thousands) is reduced with the floating-point L² LLL, which is far faster
/// there than the exact integral LLL (e.g. 4.2 s → 55 ms on a degree-16
/// Swinnerton–Dyer polynomial). Its basis differs from the exact one, so when
/// it does not separate the factors the exact reduction is tried as before;
/// either way every factor is division-verified, so the factorization itself
/// does not depend on the reduction.
#[cfg(feature = "lattice")]
fn van_hoeij(f: &[Int], lifted: &[Vec<Int>], m: &Int) -> Option<Vec<Vec<Int>>> {
    van_hoeij_with(f, lifted, m, crate::lattice::lll_reduce_fp)
        .or_else(|| van_hoeij_with(f, lifted, m, crate::lattice::lll_reduce))
}

/// [`van_hoeij`] with the lattice reduction as a parameter (benchmarks compare
/// reductions on the same lattice).
#[cfg(feature = "lattice")]
fn van_hoeij_with(
    f: &[Int],
    lifted: &[Vec<Int>],
    m: &Int,
    lll: impl Fn(&[Vec<Int>]) -> Vec<Vec<Int>>,
) -> Option<Vec<Vec<Int>>> {
    let r = lifted.len();
    let m_t = r; // one trace per factor is enough to separate at adequate precision
    let dim = r + m_t;
    let traces: Vec<Vec<Int>> = lifted.iter().map(|u| power_sums_mod(u, m_t, m)).collect();

    // Rows i<r: eᵢ ‖ traces of uᵢ. Rows r+k: m in trace column k (mod-m reduction).
    let mut basis: Vec<Vec<Int>> = Vec::with_capacity(dim);
    for (i, tr) in traces.iter().enumerate() {
        let mut row = alloc::vec![Int::ZERO; dim];
        row[i] = Int::ONE;
        for (k, t) in tr.iter().enumerate() {
            row[r + k] = t.clone();
        }
        basis.push(row);
    }
    for k in 0..m_t {
        let mut row = alloc::vec![Int::ZERO; dim];
        row[r + k] = m.clone();
        basis.push(row);
    }

    let reduced = lll(&basis);

    // Reduced vectors whose trace part is small span the *solution lattice* L —
    // the ℤ-combinations of the true-factor indicators (a genuine combination has
    // integer, hence bounded, power sums; a spurious one leaves a large residue).
    // Separate the two populations by the largest gap in trace magnitude (falling
    // back to "everything below m" when they are all small, i.e. every modular
    // factor is already a true factor).
    let tbits: Vec<u64> = reduced
        .iter()
        .map(|row| {
            row[r..]
                .iter()
                .map(|e| u64::from(e.bit_len()))
                .max()
                .unwrap_or(0)
        })
        .collect();
    let mut sorted = tbits.clone();
    sorted.sort_unstable();

    // The solution vectors are the *smallest*: take the prefix ending at the first
    // pronounced gap (the jump from the L cluster up to the generic/mod-row
    // vectors). If no such gap, every sub-m vector is a solution (all modular
    // factors are already true factors).
    let gap_min = (m.bit_len() as u64 / 8).max(2);
    let mut threshold = m.bit_len() as u64;
    for w in sorted.windows(2) {
        if w[1] - w[0] >= gap_min {
            threshold = w[1];
            break;
        }
    }
    let sol: Vec<&Vec<Int>> = reduced
        .iter()
        .zip(&tbits)
        .filter(|(_, tb)| **tb < threshold)
        .map(|(row, _)| row)
        .collect();
    if sol.is_empty() {
        return None;
    }

    // Two modular factors lie in the same true factor iff they share the same
    // coordinate in *every* solution vector (an indicator is constant on its
    // group). Group indices by that signature; each group is a candidate factor.
    let mut labels = alloc::vec![0usize; r];
    let mut sigs: Vec<Vec<Int>> = Vec::new();
    for (i, label) in labels.iter_mut().enumerate() {
        let sig: Vec<Int> = sol.iter().map(|v| v[i].clone()).collect();
        *label = match sigs.iter().position(|s| *s == sig) {
            Some(idx) => idx,
            None => {
                sigs.push(sig);
                sigs.len() - 1
            }
        };
    }

    let mut factors = Vec::with_capacity(sigs.len());
    for g in 0..sigs.len() {
        let mut cand = alloc::vec![Int::ONE];
        for (i, &lab) in labels.iter().enumerate() {
            if lab == g {
                cand = ip_sym_mod(&ip_mul(&cand, &lifted[i]), m);
            }
        }
        // Every candidate is division-verified, so a wrong partition fails safely.
        if (f.len() as isize) < (cand.len() as isize) || !ip_divmod_monic(f, &cand).1.is_empty() {
            return None;
        }
        factors.push(ip_primitive(&cand));
    }
    Some(factors)
}

/// All size-`k` subsets of `0..n` (indices), as index vectors.
fn subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut combo: Vec<usize> = (0..k).collect();
    if k == 0 || k > n {
        return out;
    }
    loop {
        out.push(combo.clone());
        // Advance to the next combination in lexicographic order.
        let mut i = k;
        while i > 0 {
            i -= 1;
            if combo[i] != i + n - k {
                combo[i] += 1;
                for j in i + 1..k {
                    combo[j] = combo[j - 1] + 1;
                }
                break;
            }
            if i == 0 {
                return out;
            }
        }
    }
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
        let n = f.len() - 1;
        for &p in &[
            3u64, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59,
        ] {
            let fp = reduce_mod_p(f, p);
            if deg(&fp) != n as isize || deg(&fp_gcd(&fp, &fp_derivative(&fp, p), p)) != 0 {
                continue;
            }
            let modfacs = factor_mod_p(&fp, p);
            if modfacs.len() == 1 {
                return Some(alloc::vec![f.to_vec()]);
            }
            let r = modfacs.len();
            let rb = root_bound(f);
            let inner = Int::from_u64(2 * n as u64)
                .mul(&rb.pow(r as u64))
                .mul(&Int::ONE.mul_2k(u64::from(2 * r as u32)));
            let sq = inner.mul(&inner);
            let bound = sq.mul(&sq);
            let mut m = Int::from_u64(p);
            let mut exp = 1u32;
            while m.cmp(&bound) != core::cmp::Ordering::Greater {
                m = m.mul(&Int::from_u64(p));
                exp += 1;
            }
            let lifted = lift_all(f, &modfacs, p, exp, &m);
            return (modfacs.len(), van_hoeij(f, &lifted, &m)).1;
        }
        None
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

    /// The factorization through the old (exact-LLL) van Hoeij path and the
    /// current one agree, as sorted factor lists.
    fn differential(polys: &[Vec<Int>]) {
        let sorted = |mut fs: Vec<Vec<Int>>| {
            fs.sort();
            fs
        };
        for f in polys {
            let (lifted, m) = match lift_for_recombination(f) {
                Ok(lm) => lm,
                Err(_) => continue,
            };
            let exact = van_hoeij_with(f, &lifted, &m, crate::lattice::lll_reduce);
            #[cfg(feature = "std")]
            let exact_ok = exact.is_some();
            let old = exact.unwrap_or_else(|| recombine(f, &lifted, &m));
            let new = factor_monic_squarefree(f);
            #[cfg(feature = "std")]
            if std::env::var("PUREMP_VH_VERBOSE").is_ok() {
                let fp_ok = van_hoeij_with(f, &lifted, &m, crate::lattice::lll_reduce_fp).is_some();
                std::eprintln!(
                    "deg {} r {} m bits {} van Hoeij resolves: exact {exact_ok}, fp {fp_ok}",
                    f.len() - 1,
                    lifted.len(),
                    m.bit_len()
                );
            }
            assert_eq!(
                sorted(old),
                sorted(new.clone()),
                "factorizations differ for {f:?}"
            );
            assert_eq!(prod(&new), *f);
        }
    }

    #[test]
    fn differential_fp_vs_exact_small() {
        differential(&random_products(0x5151_7a7a_0102_0304, 12, 3, 4));
    }

    #[test]
    #[ignore = "differential batch; run with --release -- --ignored"]
    fn differential_fp_vs_exact_batch() {
        differential(&random_products(0x0dd_ba11_c0ff_ee00, 200, 4, 4));
        differential(&[
            swinnerton_dyer(&[2, 3, 5]),
            swinnerton_dyer(&[2, 3, 5, 7]),
            swinnerton_dyer(&[3, 5, 7, 11]),
        ]);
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
        for n in [60usize, 105, 120] {
            let mut c = vec![Int::ZERO; n + 1];
            c[0] = Int::from_i64(-1);
            c[n] = Int::ONE;
            v.push((format!("x^{n}−1"), c));
        }
        if heavy {
            v.push((
                "SD(2..13) deg64".into(),
                swinnerton_dyer(&[2, 3, 5, 7, 11, 13]),
            ));
        }
        v
    }

    /// van Hoeij recombination with the exact LLL versus the floating-point
    /// LLL on the same trace lattices: timings and identical factorizations.
    /// `PUREMP_VH_HEAVY=1` adds degree 64.
    #[test]
    #[ignore = "benchmark; run with --release -- --ignored --nocapture"]
    fn bench_van_hoeij_lll() {
        extern crate std;
        use std::time::Instant;
        let heavy = std::env::var("PUREMP_VH_HEAVY").is_ok();
        // Exact LLL only up to this many modular factors (it takes seconds at
        // r = 8 and grows steeply); `PUREMP_VH_EXACT_MAX_R` overrides.
        let max_r: usize = std::env::var("PUREMP_VH_EXACT_MAX_R")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let sorted = |mut fs: Vec<Vec<Int>>| {
            fs.sort();
            fs
        };
        std::println!(
            "{:<26} {:>4} {:>7} {:>10} {:>10} {:>10} {:>8} {:>10}",
            "poly",
            "r",
            "m bits",
            "lift ms",
            "exact ms",
            "fp ms",
            "speedup",
            "factor ms"
        );
        for (name, f) in bench_polys(heavy) {
            let t = Instant::now();
            let Ok((lifted, m)) = lift_for_recombination(&f) else {
                std::println!("{name:<26} irreducible mod p");
                continue;
            };
            let t_lift = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            let fp = van_hoeij_with(&f, &lifted, &m, crate::lattice::lll_reduce_fp);
            let t_fp = t.elapsed().as_secs_f64() * 1e3;
            if fp.is_none() {
                // The trace lattice does not separate the factors (the exact
                // reduction fails too on the cases seen); factor() falls back
                // to trial recombination.
                std::println!(
                    "{name:<26} {:>4} {:>7} {t_lift:>10.2} unresolved (fp {t_fp:.2} ms)",
                    lifted.len(),
                    m.bit_len()
                );
                continue;
            }
            let fp = fp.map(sorted);
            // Through the public entry point too (whatever LLL it uses).
            let t = Instant::now();
            let whole = factor_monic_squarefree(&f);
            let t_whole = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(Some(sorted(whole)), fp, "{name}: factor() differs");
            let (t_ex, speedup) = if lifted.len() <= max_r {
                let t = Instant::now();
                let ex = van_hoeij_with(&f, &lifted, &m, crate::lattice::lll_reduce);
                let t_ex = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(ex.map(sorted), fp, "{name}: factorizations differ");
                (
                    std::format!("{t_ex:.2}"),
                    std::format!("{:.1}x", t_ex / t_fp),
                )
            } else {
                ("-".into(), "-".into())
            };
            std::println!(
                "{name:<26} {:>4} {:>7} {t_lift:>10.2} {t_ex:>10} {t_fp:>10.2} {speedup:>8} {t_whole:>10.2}",
                lifted.len(),
                m.bit_len(),
            );
        }
    }
}

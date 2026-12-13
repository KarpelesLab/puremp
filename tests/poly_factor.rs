#![cfg(all(feature = "poly", feature = "rational"))]
//! Polynomial factorization over ℚ: reconstruction and known factorizations.

use puremp::{Int, Poly, Rational};

fn rp(coeffs: &[i64]) -> Poly<Rational> {
    Poly::new(
        coeffs
            .iter()
            .map(|&c| Rational::from_integer(Int::from_i64(c)))
            .collect(),
    )
}

#[test]
fn factors_even_when_the_first_primes_all_merge_two_roots() {
    // x and x + 97! coincide modulo every prime through 97.
    let x = rp(&[0, 1]);
    let y = Poly::new(vec![Rational::from(Int::factorial(97)), Rational::ONE]);
    let f = x.mul(&y);
    let factors = f.factor();
    assert_eq!(factors.len(), 2);
    assert!(factors.contains(&(x, 1)));
    assert!(factors.contains(&(y, 1)));
}

fn reconstruct(factors: &[(Poly<Rational>, usize)]) -> Poly<Rational> {
    let mut prod = Poly::constant(Rational::ONE);
    for (f, m) in factors {
        for _ in 0..*m {
            prod = prod.mul(f);
        }
    }
    prod
}

#[test]
fn factors_reconstruct_and_are_monic() {
    let cases: Vec<Vec<i64>> = vec![
        vec![-1, 0, 1],        // x² − 1
        vec![-2, 0, 1],        // x² − 2 (irreducible)
        vec![-1, 0, 0, 0, 1],  // x⁴ − 1
        vec![0, -1, 0, 1],     // x³ − x
        vec![1, 2, 1],         // (x+1)²
        vec![1, 1, 2, 1, 1],   // (x²+1)(x²+x+1)
        vec![1, 5, 6],         // 6x² + 5x + 1 = (2x+1)(3x+1)
        vec![1, 0, -10, 0, 1], // x⁴ − 10x² + 1 (irreducible)
        vec![-6, 11, -6, 1],   // (x−1)(x−2)(x−3)
        vec![2, 3, 1],         // (x+1)(x+2)
    ];
    for c in &cases {
        let f = rp(c);
        let facs = f.factor();
        assert_eq!(
            reconstruct(&facs),
            f.monic(),
            "reconstruction failed for {c:?}"
        );
        for (g, m) in &facs {
            assert!(*m >= 1 && g.degree().unwrap() >= 1);
            assert_eq!(
                g.leading().unwrap(),
                &Rational::ONE,
                "factor not monic for {c:?}"
            );
        }
    }
}

#[test]
fn known_factorizations() {
    // x² − 1 → 2 linear factors.
    let f = rp(&[-1, 0, 1]).factor();
    assert_eq!(f.len(), 2);
    assert!(f.iter().all(|(g, m)| g.degree() == Some(1) && *m == 1));

    // (x+1)² → single factor with multiplicity 2.
    let f = rp(&[1, 2, 1]).factor();
    assert_eq!(f.len(), 1);
    assert_eq!(f[0].1, 2);
    assert_eq!(f[0].0, rp(&[1, 1]));

    // x² − 2 irreducible → one degree-2 factor.
    let f = rp(&[-2, 0, 1]).factor();
    assert_eq!(f.len(), 1);
    assert_eq!(f[0].0.degree(), Some(2));

    // x⁴ − 1 → (x−1)(x+1)(x²+1): three factors.
    let f = rp(&[-1, 0, 0, 0, 1]).factor();
    assert_eq!(f.len(), 3);
    assert_eq!(f.iter().filter(|(g, _)| g.degree() == Some(2)).count(), 1);

    // 6x² + 5x + 1 = (2x+1)(3x+1) → monic (x+1/2)(x+1/3).
    let f = rp(&[1, 5, 6]).factor();
    assert_eq!(f.len(), 2);
    assert!(f.iter().all(|(g, m)| g.degree() == Some(1) && *m == 1));
}

#[test]
fn stress_random_products() {
    // Build polynomials as known products of small random factors, then confirm
    // factor() reconstructs the monic original. This exercises multi-factor
    // recombination and Hensel lifting across many shapes.
    let mut seed = 0x00C0_FFEE_1234u64;
    let rnd = |lo: i64, hi: i64, s: &mut u64| {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        lo + ((*s >> 33) as i64).rem_euclid(hi - lo + 1)
    };
    for _ in 0..60 {
        // 2–4 random linear/quadratic factors.
        let k = 2 + (rnd(0, 2, &mut seed) as usize);
        let mut f = rp(&[1]);
        for _ in 0..k {
            let g = if rnd(0, 1, &mut seed) == 0 {
                rp(&[rnd(-5, 5, &mut seed), rnd(1, 4, &mut seed)]) // linear
            } else {
                rp(&[
                    rnd(-3, 3, &mut seed),
                    rnd(-3, 3, &mut seed),
                    rnd(1, 3, &mut seed),
                ]) // quadratic
            };
            f = f.mul(&g);
        }
        if f.degree().unwrap_or(0) == 0 {
            continue;
        }
        let facs = f.factor();
        assert_eq!(reconstruct(&facs), f.monic(), "reconstruction failed");
        // Factors must be irreducible: re-factoring each yields itself.
        for (g, _) in &facs {
            let refac = g.factor();
            assert_eq!(refac.len(), 1, "factor not irreducible: {:?}", g.coeffs());
            assert_eq!(refac[0].1, 1);
        }
    }
}

/// `x^n + c`.
fn binomial(n: usize, c: i64) -> Poly<Rational> {
    let mut coeffs = vec![0i64; n + 1];
    coeffs[0] = c;
    coeffs[n] = 1;
    rp(&coeffs)
}

#[test]
fn prime_cyclotomic_with_large_degree_modular_factors() {
    // x⁸³ − 1 = (x − 1)·Φ₈₃: modulo 3, Φ₈₃ splits into two factors of degree
    // 41, whose equal-degree splitting exponent (3⁴¹ − 1)/2 exceeds a machine
    // word.
    let f = binomial(83, -1);
    let facs = f.factor();
    assert_eq!(reconstruct(&facs), f);
    let mut degs: Vec<usize> = facs.iter().map(|(g, _)| g.degree().unwrap()).collect();
    degs.sort_unstable();
    assert_eq!(degs, [1, 82]);
}

#[cfg(feature = "lattice")]
#[test]
fn highly_split_cyclotomic_products() {
    // x^n − 1 = ∏_{d | n} Φ_d: many more modular factors than true ones (39
    // modular factors modulo 7 for n = 120), resolved by van Hoeij with
    // gradually fed traces.
    for (n, divisors) in [(120usize, 16usize), (180, 18), (210, 16)] {
        let f = binomial(n, -1);
        let facs = f.factor();
        assert_eq!(facs.len(), divisors, "x^{n} - 1");
        assert_eq!(reconstruct(&facs), f, "x^{n} - 1");
        assert!(facs.iter().all(|(_, m)| *m == 1));
    }
    // x¹²⁰ + 1 = ∏ Φ_d over d | 240, d ∤ 120.
    let f = binomial(120, 1);
    let facs = f.factor();
    assert_eq!(facs.len(), 4);
    assert_eq!(reconstruct(&facs), f);
}

/// A deterministic batch of polynomials whose `factor()` output is dumped
/// verbatim, so that a refactor of the recombination can be diffed against a
/// previous build byte for byte (`cargo test --release --test poly_factor
/// differential_factor_dump -- --ignored --nocapture > out.txt`).
///
/// The batch mixes small random products (the common case), repeated factors
/// (square-free decomposition), non-monic leading coefficients, cyclotomic
/// `xⁿ ± 1` (many modular factors), and products with 64/128/256-bit random
/// coefficients (where the CLD columns take over from the power sums).
#[test]
#[ignore = "differential dump; run with --release -- --ignored --nocapture"]
fn differential_factor_dump() {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    // A `bits`-bit signed pseudo-random integer.
    let big = |bits: u32, next: &mut dyn FnMut() -> u64| {
        let mut v = Int::ZERO;
        for _ in 0..bits.div_ceil(64) {
            v = v
                .mul(&Int::from_u64(1 << 32))
                .mul(&Int::from_u64(1 << 32))
                .add(&Int::from_u64(next()));
        }
        v = v.rem_euclid(&Int::ONE.mul(&Int::from_u64(2)).pow(u64::from(bits)));
        if next() & 1 == 0 { v.neg() } else { v }
    };
    let mut polys: Vec<Poly<Rational>> = Vec::new();
    // Small random products, some non-monic, some with repeated factors.
    for t in 0..240 {
        let k = 2 + (next() % 4) as usize;
        let mut f = rp(&[1]);
        for _ in 0..k {
            let d = 1 + (next() % 3) as usize;
            let mut c: Vec<i64> = (0..d).map(|_| (next() % 21) as i64 - 10).collect();
            c.push(if t % 5 == 0 {
                1 + (next() % 4) as i64
            } else {
                1
            });
            let g = rp(&c);
            f = f.mul(&g);
            if t % 7 == 0 {
                f = f.mul(&g); // a repeated factor
            }
        }
        polys.push(f);
    }
    // xⁿ ± 1.
    for n in [12usize, 24, 30, 36, 48, 60, 72, 84, 90, 105, 120] {
        polys.push(binomial(n, -1));
        polys.push(binomial(n, 1));
    }
    // Products with large random coefficients.
    for (degs, bits) in [
        (&[6usize, 6usize][..], 64u32),
        (&[10, 10][..], 64),
        (&[8, 8][..], 128),
        (&[12, 12][..], 128),
        (&[6, 6, 6][..], 192),
        (&[10, 10][..], 256),
        (&[5, 5, 5][..], 256),
    ] {
        for _ in 0..4 {
            let mut f = Poly::constant(Rational::ONE);
            for &d in degs {
                let mut c: Vec<Rational> = (0..d)
                    .map(|_| Rational::from_integer(big(bits, &mut next)))
                    .collect();
                c.push(Rational::ONE);
                f = f.mul(&Poly::new(c));
            }
            polys.push(f);
        }
    }
    let mut total = 0usize;
    for (i, f) in polys.iter().enumerate() {
        let mut lines: Vec<String> = f
            .factor()
            .iter()
            .map(|(g, m)| {
                let cs: Vec<String> = g.coeffs().iter().map(|c| c.to_string()).collect();
                format!("^{m} [{}]", cs.join(","))
            })
            .collect();
        lines.sort();
        total += lines.len();
        println!("{i} deg {:?} -> {}", f.degree(), lines.join(" "));
    }
    println!("{} polys, {total} factors", polys.len());
}

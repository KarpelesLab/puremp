//! Differential checks for arithmetic workspaces and optional parallel paths.
#![cfg(feature = "int")]

use puremp::{ArithmeticScratch, Error, ModContext, Nat, Thresholds};

fn sample(len: usize, mut seed: u64) -> Nat {
    Nat::from_limb_vec(
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            })
            .collect(),
    )
}

#[test]
fn reused_workspace_overwrites_all_limbs() {
    let mut scratch = ArithmeticScratch::new();
    let (mut out, mut q, mut r) = (Nat::zero(), Nat::zero(), Nat::zero());
    // Vary size and normalization to detect stale carries and scratch reads.
    for (na, nb) in [
        (405, 330),
        (128, 99),
        (28, 28),
        (5, 7),
        (200, 1),
        (0, 1),
        (97, 64),
        (130, 28),
        (320, 160),
        (192, 95),
        (1990, 1990),
    ] {
        let a = sample(na, 123);
        let b = sample(nb, 987);
        scratch.mul_into(&mut out, &a, &b);
        assert_eq!(out, a.mul(&b));
        scratch.square_into(&mut out, &a);
        assert_eq!(out, a.square());
        for d in [
            &b,
            &b.shl(b.bit_len().next_multiple_of(64) - b.bit_len()),
            &Nat::one(),
        ] {
            scratch.div_rem_into(&mut q, &mut r, &a, d).unwrap();
            assert!(r < *d);
            assert_eq!(q.mul(d).add(&r), a);
        }
    }
    let saved = (q.clone(), r.clone());
    assert_eq!(
        scratch.div_rem_into(&mut q, &mut r, &out, &Nat::zero()),
        Err(Error::DivisionByZero)
    );
    assert_eq!((q, r), saved);
    assert!(scratch.capacity() > 0);
    scratch.release();
    assert_eq!(scratch.capacity(), 0);
}

#[test]
fn tuning_cannot_change_results() {
    for size in [0, 97, 162, usize::MAX] {
        let profile = Thresholds {
            toom3: size,
            burnikel_ziegler: size,
            half_gcd: size,
        };
        for n in [1, 64, 97, 128, 161, 279] {
            let a = sample(n, 23);
            let b = sample(n, 45);
            let p = profile.mul(&a, &b);
            assert_eq!(p, a.mul(&b));
            assert_eq!(profile.div_rem(&p, &b), Some((a.clone(), Nat::zero())));
            assert_eq!(profile.gcd(&a, &b), a.gcd(&b));
        }
        assert!(profile.div_rem(&Nat::one(), &Nat::zero()).is_none());
        assert_eq!(profile.gcd(&Nat::zero(), &Nat::zero()), Nat::zero());
    }
}

fn reference_power(a: &Nat, exp: &Nat, m: &Nat) -> Nat {
    let mut r = Nat::one().div_rem(m).unwrap().1;
    for i in (0..exp.bit_len()).rev() {
        r = r.square().div_rem(m).unwrap().1;
        if exp.bit(i) {
            r = r.mul(a).div_rem(m).unwrap().1;
        }
    }
    r
}

#[test]
fn cached_moduli_match_division_for_changing_bases_and_windows() {
    assert!(ModContext::checked_new(&Nat::zero()).is_none());
    for m in [
        Nat::one(),
        Nat::from_u64(2),
        Nat::from_u64(u64::MAX),
        Nat::one().shl(64),
        Nat::one().shl(128).add(&Nat::one()),
        sample(4, 15).shl(2),
        sample(12, 7).shl(1).add(&Nat::one()),
        sample(32, 5).shl(1).add(&Nat::one()),
    ] {
        let mut ctx = ModContext::new(&m);
        assert_eq!(ctx.modulus(), &m);
        for (a, exp) in [
            (Nat::zero(), Nat::zero()),
            (m.clone(), Nat::one()),
            (sample(5, 37), sample(4, 1)),
            (sample(33, 9), Nat::from_u64(65537)),
            (Nat::from_u64(5), sample(2, 53)),
        ] {
            assert_eq!(ctx.reduce(&a), a.div_rem(&m).unwrap().1);
            let want = reference_power(&a, &exp, &m);
            assert_eq!(ctx.pow(&a, &exp), want);
            assert_eq!(ctx.mul(&a, &exp), a.mul(&exp).div_rem(&m).unwrap().1);
            assert_eq!(a.modpow(&exp, &m), want);
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_products_and_squares_preserve_sign_and_carries() {
    use puremp::Int;
    for (na, nb) in [(0, 1), (8, 11), (4096, 4096), (5217, 4195), (8193, 8300)] {
        let a = sample(na, 815);
        let b = sample(nb, 191);
        assert_eq!(a.mul_parallel(&b), a.mul(&b));
        assert_eq!(a.mul_parallel(&a), a.square());
        let (a, b) = (Int::from(a).neg(), Int::from(b));
        assert_eq!(a.mul_parallel(&b), a.mul(&b));
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_factorization_is_sorted_and_complete() {
    use puremp::Int;
    let p = Int::from(1_000_003);
    let q = Int::from(1_000_033);
    for n in [
        Int::ZERO,
        Int::MINUS_ONE,
        Int::from(-1260),
        p.mul(&q),
        p.mul(&p).mul(&q).mul_2k(7).neg(),
    ] {
        let expected = n.factorize();
        assert_eq!(n.factorize_parallel(), expected);
        assert!(expected.windows(2).all(|w| w[0] <= w[1]));
        for factor in &expected {
            assert!(factor.is_prime_bpsw());
        }
        if !n.is_zero() {
            assert_eq!(expected.iter().fold(Int::ONE, |acc, f| acc.mul(f)), n.abs());
        }
    }
}

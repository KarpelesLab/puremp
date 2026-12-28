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

#[test]
fn recursive_division_overwrites_partial_blocks_and_corrects_estimates() {
    let mut scratch = ArithmeticScratch::new();
    let (mut q, mut r) = (Nat::zero(), Nat::zero());
    for &n in &[161, 192, 255, 384, 389, 770, 160] {
        for seed in [1, 1924, 3456] {
            let mut limbs = sample(n, seed).into_limbs();
            limbs[n - 1] = match seed {
                1 => 1, // maximum normalization shift
                1924 => u64::MAX,
                _ => limbs[n - 1],
            };
            let divisor = Nat::from_limb_vec(limbs);
            // The high estimate can overflow by one when dividing d*β^m - 1.
            for m in [n, n + 47, n + 80, 2 * n - 1, 3 * n + 5] {
                let quotient = Nat::from_limb_vec(vec![u64::MAX; m]);
                let remainder = divisor.checked_sub(&Nat::one()).unwrap();
                let dividend = divisor.shl(64 * m as u64).checked_sub(&Nat::one()).unwrap();
                scratch
                    .div_rem_into(&mut q, &mut r, &dividend, &divisor)
                    .unwrap();
                assert_eq!(q, quotient);
                assert_eq!(r, remainder);

                let dividend = sample(m + n, seed + m as u64);
                scratch
                    .div_rem_into(&mut q, &mut r, &dividend, &divisor)
                    .unwrap();
                assert_eq!(q.mul(&divisor).add(&r), dividend);
                assert!(r < divisor);
            }
        }
    }
}

#[test]
fn shared_scratch_across_roots_gcd_and_products() {
    let mut scratch = ArithmeticScratch::new();
    let mut out = Nat::zero();
    for n in (0..=194).rev().chain([3, 192, 23, 2, 192, 1]) {
        let a = sample(n, 1047 + n as u64);
        let b = sample(n, 2789);
        scratch.mul_into(&mut out, &a, &b);
        scratch.isqrt_into(&mut out, &a);
        assert_eq!(out, a.isqrt());
        assert!(out.square() <= a && out.add_u64(1).square() > a);
        for x in [&a, &b, &Nat::one(), &Nat::zero()] {
            scratch.gcd_into(&mut out, &a, x);
            assert_eq!(out, a.gcd(x));
        }
        scratch.isqrt_into(&mut out, &a.square());
        assert_eq!(out, a);
    }
    let big = sample(331, 19);
    let divisor = sample(165, 7);
    let mut r = Nat::zero();
    scratch
        .div_rem_into(&mut out, &mut r, &big, &divisor)
        .unwrap();
    let cap = scratch.capacity();
    scratch.gcd_into(&mut out, &big, &divisor);
    scratch.isqrt_into(&mut out, &divisor);
    scratch
        .div_rem_into(&mut out, &mut r, &big, &divisor)
        .unwrap();
    assert_eq!(scratch.capacity(), cap);
}

#[test]
fn montgomery_reuses_storage_across_sparse_and_dense_powers() {
    use puremp::Int;
    for n in [11, 12, 13, 47, 48, 49, 127, 256] {
        let m = sample(n, 98_711).shl(1).add_u64(1);
        let a = sample(n + 1, 796);
        let mut ctx = ModContext::new(&m);
        for e in [
            Nat::from_u64(65537),
            sample(2, 671),
            Nat::one().shl(77).add_u64(1),
            Nat::one().shl(123),
        ] {
            let want = reference_power(&a, &e, &m);
            assert_eq!(ctx.pow(&a, &e), want);
            let (a, e, m, want) = (
                Int::from(a.clone()),
                Int::from(e),
                Int::from(m.clone()),
                Int::from(want),
            );
            assert_eq!(a.modpow(&e, &m.neg()), want);
            let negative = if e.is_odd() {
                want.neg().rem_euclid(&m)
            } else {
                want
            };
            assert_eq!(a.neg().modpow(&e, &m), negative);
        }
    }
}

#[test]
fn modular_outputs_reuse_storage_for_unreduced_inputs() {
    let one = Nat::one();
    for n in [1, 2, 4, 8, 11, 12, 13, 47, 96, 159, 160, 161] {
        let high = one.shl(64 * (n - 1));
        // The largest n-limb value can be nearly β times the modulus.
        let full = one.shl(64 * n).checked_sub(&one).unwrap();
        let large = sample(n as usize + 3, 51867);
        let other = sample(2 * n as usize + 1, 3331);
        for m in [&high, &high.add_u64(1), &high.add_u64(2), &full] {
            let mut ctx = ModContext::new(m);
            let mut out = sample(4 * n as usize + 8, 773);
            let ptr = out.as_limbs().as_ptr();
            for (a, b) in [
                (&full, &full),
                (&full, &full.clone()),
                (&large, &other),
                (&one, &full),
                (m, &Nat::zero()),
            ] {
                ctx.reduce_into(&mut out, a);
                assert_eq!(out, a.div_rem(m).unwrap().1);
                ctx.mul_into(&mut out, a, b);
                assert_eq!(out, a.mul(b).div_rem(m).unwrap().1);
                ctx.square_into(&mut out, b);
                assert_eq!(out, b.square().div_rem(m).unwrap().1);
                assert_eq!(ctx.square(b), out);
                assert_eq!(out.as_limbs().as_ptr(), ptr);
            }
            for e in [
                sample(2, 991),
                Nat::zero(),
                Nat::one(),
                Nat::from_u64(2),
                Nat::from_u64(65537),
            ] {
                ctx.pow_into(&mut out, &full, &e);
                assert_eq!(out, reference_power(&full, &e, m));
                assert_eq!(out.as_limbs().as_ptr(), ptr);
                // Product and power operations can share one allocation.
                ctx.mul_into(&mut out, &full, &other);
                assert_eq!(out, full.mul(&other).div_rem(m).unwrap().1);
            }
        }
    }
}

#[test]
fn even_moduli_and_power_of_two_masks() {
    let one = Nat::one();
    for n in [2, 3, 4, 8, 17, 47, 48, 49, 95, 96, 97, 159, 160] {
        let a = sample(n + 1, 6731);
        let b = sample(n + 2, 1567);
        for bits in [64 * n as u64 - 64, 64 * n as u64 - 63, 64 * n as u64 - 1] {
            let high = one.shl(bits);
            for m in [
                &high,
                &high.add_u64(2),
                &high.add(&sample(n - 1, 723).shl(1)),
            ] {
                let mut ctx = ModContext::new(m);
                let last = m.checked_sub(&one).unwrap();
                assert_eq!(ctx.mul(&last, &last), one);
                assert_eq!(ctx.mul(&a, &a), a.square().div_rem(m).unwrap().1);
                assert_eq!(ctx.mul(&a, &b), a.mul(&b).div_rem(m).unwrap().1);
                assert_eq!(ctx.reduce(&a), a.div_rem(m).unwrap().1);
                let e = Nat::from_u64(353);
                assert_eq!(ctx.pow(&a, &e), reference_power(&a, &e, m));
            }
            let mut ctx = ModContext::new(&high);
            let two = Nat::from_u64(2);
            assert_eq!(ctx.pow(&two, &Nat::from_u64(bits - 1)), high.shr(1));
            assert_eq!(ctx.pow(&two, &Nat::from_u64(bits)), Nat::zero());
            assert_eq!(ctx.pow(&two, &one.shl(64)), Nat::zero());
            assert_eq!(ctx.pow(&Nat::zero(), &Nat::zero()), one);
        }
    }
}

#[test]
fn wide_reduction_matches_arbitrary_precision_division() {
    let one = Nat::one();
    // Exact and padded block lengths. Exercise both extreme normalization
    // shifts and the change in reduction algorithm at the crossover.
    for n in [159, 160, 161, 191, 256, 257, 321, 513] {
        let a = sample(n + 3, 218);
        let b = sample(n, 616);
        let high = one.shl(64 * (n as u64 - 1));
        let max = high.shl(64).checked_sub(&one).unwrap();
        for modulus in [&max, &high, &high.add(&one), &sample(n, 21)] {
            let mut ctx = ModContext::new(modulus);
            assert_eq!(ctx.mul(&a, &b), a.mul(&b).div_rem(modulus).unwrap().1);
            let last = modulus.checked_sub(&one).unwrap();
            assert_eq!(ctx.mul(&last, &last), one);
            for (base, e) in [(&b, 65537), (&a, 3575), (&last, 2), (&one, 3), (modulus, 4)] {
                let e = Nat::from_u64(e);
                let want = reference_power(base, &e, modulus);
                assert_eq!(ctx.pow(base, &e), want);
                assert_eq!(base.modpow(&e, modulus), want);
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn large_transform_workers_recombine_across_block_boundaries() {
    use puremp::parallel::with_threads;
    // A short wrap past 65,536 coefficients. (B^n - 1)(B^n + 1)
    // must produce all ones across every worker boundary.
    let n = 32_771;
    let power = Nat::one().shl(64 * n);
    let below = power.checked_sub(&Nat::one()).unwrap();
    let above = power.add_u64(1);
    let all_ones = Nat::from_limb_vec(vec![u64::MAX; 2 * n as usize]);
    with_threads(6, || {
        assert_eq!(below.mul_parallel(&above), all_ones);
        assert_eq!(below.mul_parallel(&below), below.square());
    });

    // Unequal inputs in a 3 * 2^15 transform. A three-way split of
    // 95,002 coefficients has unequal output blocks.
    let a = sample(49_713, 815);
    let b = sample(45_290, 191);
    let serial = a.mul(&b);
    for threads in [3, 6] {
        assert_eq!(with_threads(threads, || a.mul_parallel(&b)), serial);
    }
}

#[test]
fn montgomery_full_carries_at_fixed_widths() {
    for width in [2, 3, 4, 6, 8, 16] {
        let radix = Nat::one().shl(64 * width);
        for m in [
            radix.checked_sub(&Nat::one()).unwrap(),
            radix.shr(63).add(&Nat::one()),
        ] {
            let mut ctx = ModContext::new(&m);
            let last = m.checked_sub(&Nat::one()).unwrap();
            let exp = Nat::from_u64(65537);
            for x in [&last, &last.shr(1), &sample(width as usize, 29)] {
                let prod = last.mul(x).div_rem(&m).unwrap().1;
                assert_eq!(ctx.mul(&last, x), prod);
                assert_eq!(ctx.pow(x, &exp), reference_power(x, &exp, &m));
            }
        }
    }
}

#[test]
fn gcd_workspace_reuses_full_division_buffers() {
    let mut scratch = ArithmeticScratch::new();
    let mut out = Nat::zero();
    for limbs in [4, 17, 2, 3, 96, 9, 51, 6] {
        for shift in [0, 1, 31, 63] {
            let low = sample(limbs - 1, limbs as u64 + 19);
            let d = Nat::one().shl(64 * limbs as u64 - 1 - shift).add(&low);
            let q = sample(limbs + 7, 181 + shift);
            let multiple = d.mul(&q);
            for r in [Nat::zero(), Nat::one(), d.checked_sub(&Nat::one()).unwrap()] {
                let a = multiple.add(&r);
                let expected = if r.is_zero() { &d } else { &Nat::one() };
                scratch.gcd_into(&mut out, &a, &d);
                assert_eq!(&out, expected);
                scratch.gcd_into(&mut out, &d, &a);
                assert_eq!(&out, expected);
            }
        }
    }
}

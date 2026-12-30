//! Exact counts over rational intervals, including roots at either boundary.
#![cfg(all(feature = "rational", feature = "poly"))]
use puremp::{Int, Poly, Rational as Q, SturmSequence, poly::sturm_count};

fn polynomial(xs: &[i64]) -> Poly<Q> {
    Poly::new(xs.iter().copied().map(Q::from).collect())
}

#[test]
fn endpoints_and_multiplicities() {
    let two = Q::from(2);
    let a = polynomial(&[-2, 1]);
    let b = polynomial(&[2, 1]);
    let p = a.mul(&a).mul(&b).mul(&b).mul(&b);
    let s = SturmSequence::new(&p);
    assert_eq!(s.real_root_count(), 2);
    assert_eq!(s.distinct_degree(), 2);
    assert_eq!(s.count_real_roots_in(&two.neg(), &two), 1);
    assert_eq!(s.count_real_roots_in(&two, &two.neg()), 0);
    assert!(s.has_all_roots_in(&two.neg(), &two));
    assert!(!s.has_all_roots_in(&Q::MINUS_ONE, &two));
    assert!(!s.has_all_roots_in(&two.neg(), &Q::ONE));
    assert!(a.mul(&a).has_all_roots_in(&two, &two));
    assert!(!a.has_all_roots_in(&two, &Q::ZERO));
    assert!(polynomial(&[1]).has_all_roots_in(&two, &two));
    let z = SturmSequence::new(&Poly::zero());
    assert!(!z.has_all_roots_in(&Q::ZERO, &Q::ONE));
    assert_eq!(z.real_root_count(), 0);
    assert!(z.isolate_real_roots().is_empty());
    let complex = p.mul(&polynomial(&[1, 0, 1]));
    let t = SturmSequence::new(&complex.neg());
    assert_eq!(t.real_root_count(), 2);
    assert_eq!(t.distinct_degree(), 4);
    assert!(!t.has_all_roots_in(&two.neg(), &two));
}

#[test]
fn compare_with_rational_sign_variations() {
    let mut seed = 9248723u64;
    let mut sample = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as i64 % 9
    };
    let mut xs = (-9..=9)
        .map(|i| Q::new(Int::from(i), Int::from(3)))
        .collect::<Vec<_>>();
    xs.insert(0, Q::from(-20));
    xs.push(Q::from(20));
    for k in 0..128 {
        let mut v = (0..=k % 9).map(|_| sample()).collect::<Vec<_>>();
        v.push(if k % 2 == 0 { 1 } else { -1 });
        let mut p = polynomial(&v);
        if k % 3 == 0 {
            p = p.mul(&p);
        }
        if k % 4 == 0 {
            p = p.mul(&polynomial(&[0, 1]));
        }
        let ints = Poly::new(p.coeffs().iter().map(|x| x.numerator().clone()).collect());
        p = p.scalar_mul(&Q::new(Int::from(-2), Int::from(7)));
        let sf = p.squarefree_part();
        let chain = sf.sturm_chain();
        let expected = sturm_count(&chain, &Q::from(-20), &Q::from(20));
        let sequence = SturmSequence::from_integer(&ints);
        assert_eq!(sequence.real_root_count(), expected);
        let q = SturmSequence::new(&p);
        assert_eq!(q.real_root_count(), expected);
        let bounds = q.isolate_real_roots();
        assert_eq!(bounds.len(), expected);
        assert!(bounds.windows(2).all(|w| w[0].1 <= w[1].0));
        for (lo, hi) in bounds {
            assert_eq!(sturm_count(&chain, &lo, &hi), 1);
        }
        for w in xs.windows(2) {
            let count = sturm_count(&chain, &w[0], &w[1]);
            assert_eq!(q.count_real_roots_in(&w[0], &w[1]), count);
            assert_eq!(sequence.count_real_roots_in(&w[0], &w[1]), count);
            let all = count + usize::from(sf.eval(&w[0]).is_zero()) == sf.degree().unwrap();
            assert_eq!(q.has_all_roots_in(&w[0], &w[1]), all);
        }
    }
}

#[cfg(feature = "float")]
#[test]
fn accurate_rounding_over_distant_binades() {
    use puremp::{Float, RoundingMode::*};
    let tiny = Q::power_of_two(-450);
    let big = Q::power_of_two(470);
    let linear = |x: &Q| Poly::new(vec![x.neg(), Q::ONE]);
    let cubic = linear(&tiny).mul(&linear(&big)).mul(&linear(&Q::ZERO));
    let quadratic = Poly::new(vec![tiny.mul(&tiny).mul(&Q::from(-2)), Q::ZERO, Q::ONE]);
    for mode in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        let bits = 57;
        let roots = cubic.real_roots(bits, mode);
        assert_eq!(
            roots,
            [Q::ZERO, tiny.clone(), big.clone()].map(|x| Float::from_rational(&x, bits, mode))
        );
        let r = quadratic.real_roots(bits, mode);
        let radical = Float::from_int(&Int::from(2), bits, mode);
        let opposite = match mode {
            TowardPositive => TowardNegative,
            TowardNegative => TowardPositive,
            _ => mode,
        };
        assert_eq!(r[0], radical.sqrt(bits, opposite).ldexp(-450).neg());
        assert_eq!(r[1], radical.sqrt(bits, mode).ldexp(-450));
        #[cfg(feature = "algebraic")]
        {
            let a = puremp::Algebraic::new(quadratic.clone(), Q::ZERO, Q::ONE);
            assert_eq!(a.to_float(bits, mode), r[1]);
        }
    }
}

#[cfg(feature = "float")]
#[test]
fn exact_midpoints_and_invisible_perturbations() {
    use puremp::{Float, RoundingMode::*};
    for i in [-1, 1] {
        for b in [1u64, 2, 3, 7, 64, 257] {
            let one = Q::from(i);
            let midpoint = one.add(&Q::power_of_two(-(b as i32)).mul(&one));
            for x in [one, midpoint] {
                for j in [-1, 0, 1] {
                    let r = x.add(&Q::power_of_two(-750).mul(&Q::from(j)));
                    // A nontrivial squarefree part with one real root.
                    let p = Poly::new(vec![r.neg(), Q::ONE]).mul(&polynomial(&[1, 0, 1]));
                    for mode in [
                        Nearest,
                        TowardZero,
                        TowardPositive,
                        TowardNegative,
                        AwayFromZero,
                    ] {
                        assert_eq!(p.real_roots(b, mode), [Float::from_rational(&r, b, mode)]);
                    }
                }
            }
        }
    }
}

#[test]
fn ordered_selection_skips_unrelated_intervals() {
    let mut p = polynomial(&[-2, 0, 1]);
    for i in -8..=8 {
        let x = polynomial(&[-i, 1]);
        p = p.mul(&x);
        if i % 2 == 0 {
            p = p.mul(&x);
        }
    }
    let s = SturmSequence::new(&p.neg());
    assert_eq!(s.squarefree_part(), p.squarefree_part());
    let intervals = s.isolate_real_roots();
    assert_eq!(intervals.len(), 19);
    for (i, x) in intervals.into_iter().enumerate() {
        assert_eq!(s.isolate_real_root(i), Some(x));
    }
    assert_eq!(s.isolate_real_root(19), None);
    assert_eq!(s.isolate_real_root(usize::MAX), None);
    assert_eq!(
        SturmSequence::new(&Poly::zero()).squarefree_part(),
        Poly::zero()
    );
    #[cfg(feature = "float")]
    {
        use puremp::RoundingMode::TowardPositive;
        for (i, x) in s.real_roots(61, TowardPositive).into_iter().enumerate() {
            assert_eq!(s.real_root(i, 61, TowardPositive), Some(x));
        }
        assert_eq!(s.real_root(19, 61, TowardPositive), None);
    }
}

#[test]
fn checked_coefficients_bound_storage_before_copying() {
    let build = SturmSequence::checked_from_coefficients;
    let too_large = puremp::Error::ResourceLimit;
    assert_eq!(build(&[]).unwrap().real_root_count(), 0);
    assert_eq!(
        build(&[Q::ONE, Q::ONE, Q::ZERO]).unwrap().real_root_count(),
        1
    );
    assert_eq!(build(&vec![Q::ONE; 129]).unwrap().distinct_degree(), 128);
    assert_eq!(build(&vec![Q::ZERO; 130]).unwrap_err(), too_large);
    assert_eq!(build(&[Q::power_of_two(16_384)]).unwrap_err(), too_large);
    assert_eq!(
        build(&vec![Q::power_of_two(-1); 129]).unwrap_err(),
        too_large
    );
}

#[test]
fn checked_tarski_query_limits_and_trailing_zeros() {
    let lo = Q::ZERO;
    let hi = Q::from(2);
    let limit = Err(puremp::Error::ResourceLimit);
    let s = SturmSequence::new(&polynomial(&[-2, 0, 1]));
    let query = |q: &[Q]| s.checked_tarski_query(q, &lo, &hi);
    assert_eq!(query(&[]), Ok(0));
    assert_eq!(query(&vec![Q::ZERO; 129]), Ok(0));
    assert_eq!(query(&[Q::MINUS_ONE, Q::ZERO]), Ok(-1));
    assert_eq!(query(&[Q::power_of_two(-1), Q::MINUS_ONE]), Ok(-1));
    assert_eq!(query(&vec![Q::ZERO; 130]), limit);
    assert_eq!(query(&[Q::power_of_two(16_384)]), limit);
    assert_eq!(query(&vec![Q::power_of_two(-1); 129]), limit);
    // Here b=2 and e=1. The combined height reaches 16384 at h=16379.
    assert_eq!(query(&[Q::power_of_two(16_378), Q::ONE]), Ok(1));
    assert_eq!(query(&[Q::power_of_two(16_379), Q::ONE]), limit);

    // P=x^128-1, Q=x^e. Both pass the standalone checks. The combined
    // estimate 128³(1+1+2e+16) hits 2²⁷ at e=23.
    let mut p = vec![Q::ZERO; 129];
    p[0] = Q::MINUS_ONE;
    p[128] = Q::ONE;
    let s = SturmSequence::checked_from_coefficients(&p).unwrap();
    let mut q = vec![Q::ZERO; 129];
    q[23] = Q::ONE;
    assert_eq!(s.checked_tarski_query(&q, &lo, &hi), Ok(1));
    q[24] = Q::ONE;
    assert!(SturmSequence::checked_from_coefficients(&q).is_ok());
    assert_eq!(s.checked_tarski_query(&q, &lo, &hi), limit);
    assert_eq!(s.checked_tarski_query(&q, &hi, &lo), Ok(0));

    // A sequence made by the unrestricted constructor can be larger.
    p.insert(1, Q::ZERO);
    let wide = SturmSequence::new(&Poly::new(p));
    assert_eq!(
        wide.checked_tarski_query(&[Q::ZERO, Q::ONE], &lo, &hi),
        limit
    );
    assert_eq!(wide.checked_tarski_query(&[Q::ONE], &lo, &hi), Ok(1));
}

#[cfg(feature = "float")]
#[test]
fn verify_dense_roots_at_the_two_rounding_boundaries() {
    use puremp::RoundingMode::*;
    // Exactly one positive root. This very different rational Horner
    // evaluation also checks the sign of the midpoint near the root.
    for degree in [5, 15, 31] {
        let p = Poly::new(
            (0..=degree)
                .map(|i| Q::from(7 * i * i + 13 * i - 82))
                .collect(),
        );
        let s = SturmSequence::new(&p);
        let root = |prec, mode| s.real_root(s.real_root_count() - 1, prec, mode).unwrap();
        for bits in [48, 49, 64, 129, 511, 1024] {
            let down = root(bits, TowardNegative);
            let up = root(bits, TowardPositive);
            assert_eq!(down.next_up(), up);
            let a = down.to_rational().unwrap();
            let b = up.to_rational().unwrap();
            let mid = a.add(&b).mul(&Q::power_of_two(-1));
            assert!(p.eval(&a) < Q::ZERO && p.eval(&b) > Q::ZERO);
            let sign = p.eval(&mid);
            assert_ne!(sign, Q::ZERO);
            assert_eq!(root(bits, Nearest), if sign < Q::ZERO { up } else { down });
        }
    }
}

#[cfg(feature = "float")]
#[test]
fn clustered_roots_and_a_nearby_stationary_point() {
    use puremp::{Float, RoundingMode::*};
    let a = Q::from(1).add(&Q::power_of_two(-9));
    for gap in [41, 133, 511] {
        let b = Q::power_of_two(-gap);
        let p = Poly::new(vec![a.mul(&a).sub(&b.mul(&b)), a.mul(&Q::from(-2)), Q::ONE]);
        for mode in [
            Nearest,
            TowardZero,
            TowardPositive,
            TowardNegative,
            AwayFromZero,
        ] {
            for bits in [53, 128, 1024] {
                assert_eq!(
                    p.real_roots(bits, mode),
                    [a.sub(&b), a.add(&b)].map(|x| Float::from_rational(&x, bits, mode))
                );
            }
        }
    }
}

#[test]
fn tarski_queries_at_shared_and_repeated_endpoints() {
    let roots = (-3..=3)
        .map(|i| Q::new(Int::from(i), Int::from(3)))
        .collect::<Vec<_>>();
    let linear = |v: &Q| Poly::new(vec![v.neg(), Q::ONE]);
    let mut p = polynomial(&[1, 0, 1]);
    for root in &roots {
        p = p.mul(&linear(root));
    }
    let s = SturmSequence::new(&p.mul(&p).neg());
    let mut queries = vec![
        p,
        polynomial(&[]),
        polynomial(&[-1]),
        polynomial(&[1]),
        polynomial(&[2, -1, 0, -2, 3, 2, -4, 1, 0, 4, 2, -1]),
    ];
    for (k, root) in roots.iter().enumerate() {
        assert_eq!(s.count_real_roots_at_most(root), k + 1);
        assert_eq!(s.count_real_roots_greater_than(root), roots.len() - k - 1);
        let l = linear(root);
        queries.push(l.neg());
        queries.push(l.mul(&l).mul(&linear(&roots[0])));
    }
    for q in queries {
        for lo in &roots {
            for hi in &roots {
                let expected = roots
                    .iter()
                    .filter(|&x| lo < x && x <= hi)
                    .map(|x| q.eval(x).signum() as isize)
                    .sum::<isize>();
                assert_eq!(s.tarski_query(&q, lo, hi), expected, "{q} ({lo}, {hi}]");
                assert_eq!(s.checked_tarski_query(q.coeffs(), lo, hi), Ok(expected));
            }
        }
    }
}

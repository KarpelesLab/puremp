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

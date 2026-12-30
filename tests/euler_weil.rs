//! Exact Weil transforms and checks of all reciprocal roots.
#![cfg(feature = "lfunctions")]
use puremp::{
    Error, Int, Poly,
    lfunctions::{EulerFactor, ModularFormBasis},
};

fn factor(c: &[i32]) -> EulerFactor {
    EulerFactor::new(c.iter().copied().map(Int::from).collect()).unwrap()
}
fn poly(c: &[i32]) -> Poly<Int> {
    Poly::new(c.iter().copied().map(Int::from).collect())
}

#[test]
fn real_weil_transform_and_invalid_inputs() {
    let q = Int::from(7);
    let h = poly(&[6, -5, 1]);
    let f = EulerFactor::from_real_weil_polynomial(&h, &q).unwrap();
    assert_eq!(
        f,
        factor(&[1, -2, 7])
            .direct_sum(&factor(&[1, -3, 7]))
            .unwrap()
    );
    assert_eq!(f.real_weil_polynomial(&q), Ok(h));
    assert_eq!(f.real_weil_polynomial(&Int::from(5)), Err(Error::Domain));
    assert_eq!(factor(&[1, 1]).real_weil_polynomial(&q), Err(Error::Domain));
    assert_eq!(
        factor(&[1, 0, -7]).real_weil_polynomial(&q),
        Err(Error::Domain)
    );
    assert_eq!(factor(&[1]).real_weil_polynomial(&q), Ok(poly(&[1])));
    for invalid in [poly(&[]), poly(&[2]), poly(&[1, 3]), poly(&[0, -1])] {
        assert_eq!(
            EulerFactor::from_real_weil_polynomial(&invalid, &q),
            Err(Error::Domain)
        );
    }
    for invalid in [Int::ZERO, Int::MINUS_ONE] {
        assert_eq!(f.is_pure(&invalid), Err(Error::Domain));
        assert_eq!(f.real_weil_polynomial(&invalid), Err(Error::Domain));
        assert_eq!(
            EulerFactor::from_real_weil_polynomial(&poly(&[1]), &invalid),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        EulerFactor::from_real_weil_polynomial(&Poly::monomial(Int::ONE, 513), &q),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        EulerFactor::from_parameters(&vec![Int::ONE; 129])
            .unwrap()
            .is_pure(&Int::ONE),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn real_endpoints_nonreal_traces_and_repeated_parameters() {
    let q = Int::from(4);
    let mut f = factor(&[1]);
    for a in [-2, 2, 2, 2, -2] {
        assert!(f.is_pure(&q).unwrap());
        f = f.direct_sum(&factor(&[1, -a])).unwrap();
    }
    for t in [-4, -2, 0, 3, 4] {
        f = f.direct_sum(&factor(&[1, -t, 4])).unwrap();
        assert!(f.is_pure(&q).unwrap());
        assert!(!f.is_pure(&Int::from(5)).unwrap());
    }
    assert!(
        !f.direct_sum(&factor(&[1, -5, 4]))
            .unwrap()
            .is_pure(&q)
            .unwrap()
    );
    assert!(!factor(&[1, 1, 0, -4]).is_pure(&q).unwrap());
    // Reciprocal with the right determinant and nonreal trace roots.
    for h in [poly(&[1, 0, 1]), poly(&[1, 1, 1]), poly(&[-25, 0, 1])] {
        let g = EulerFactor::from_real_weil_polynomial(&h, &q).unwrap();
        assert_eq!(g.real_weil_polynomial(&q).unwrap(), h);
        assert!(!g.is_pure(&q).unwrap());
    }
    // A pure anti-reciprocal denominator with nonsquare q.
    assert!(factor(&[1, -1, 0, 7, -49]).is_pure(&Int::from(7)).unwrap());
    assert!(
        factor(&[1, -1])
            .substitute_power(4096)
            .unwrap()
            .is_pure(&Int::ONE)
            .unwrap()
    );
}

#[test]
fn exact_local_bounds_and_transforms() {
    for k in [12, 16, 24, 36, 48, 72, 96] {
        let b = ModularFormBasis::new(k, 8).unwrap();
        for p in [2, 3, 5, 17] {
            let q = Int::from(p).pow(u64::from(k - 1));
            let f = b.cusp_euler_factor(p).unwrap();
            assert_eq!(
                f.real_weil_polynomial(&q).unwrap(),
                b.cusp_hecke_polynomial(p).unwrap()
            );
            assert!(f.is_pure(&q).unwrap());
            assert!(!f.is_pure(&q.add_u64(1)).unwrap());
        }
    }
    let delta = factor(&[1, 24, 2048]);
    for i in 0..=8 {
        assert!(
            delta
                .symmetric_power(i)
                .unwrap()
                .is_pure(&Int::ONE.mul_2k(11 * i as u64))
                .unwrap()
        );
    }
    let a = Int::ONE.mul_2k(2048);
    let q = a.square();
    for (t, pure) in [(a.mul_u64(2), true), (a.mul_u64(2).add_u64(1), false)] {
        assert_eq!(
            EulerFactor::new(vec![Int::ONE, -t, q.clone()])
                .unwrap()
                .is_pure(&q)
                .unwrap(),
            pure
        );
    }
}

// Independent criterion. After checking reciprocity, the parameters
// are permuted by α ↦ q/conj(α), including multiplicities. Write V for
// the Vandermonde matrix on the distinct α. The matrix below is V D V*,
// where D is that permutation weighted by multiplicities. V has full
// column rank, so positive semidefiniteness excludes all transpositions.
fn gram_test(f: &EulerFactor, q: &Int) -> bool {
    use puremp::{Matrix, Rational};
    let d = f.degree();
    let p = f.polynomial().coeffs();
    for i in 0..=d {
        if p[d - i].mul(&q.pow(i as u64)) != p[d].mul(&p[i]) {
            return false;
        }
    }
    let s = f.power_sums(d).unwrap();
    let mut m = Matrix::from_fn(d, d, |i, j| {
        Rational::from(q.pow(i.min(j) as u64).mul(&s[i.abs_diff(j)]))
    });
    for k in 0..d {
        let pivot = m.get(k, k).clone();
        if pivot.is_negative() {
            return false;
        }
        if pivot.is_zero() {
            if (k + 1..d).any(|j| !m.get(k, j).is_zero()) {
                return false;
            }
            continue;
        }
        for i in k + 1..d {
            let a = m.get(k, i).div(&pivot);
            for j in i..d {
                let v = m.get(i, j).sub(&m.get(k, j).mul(&a));
                m.set(i, j, v);
            }
        }
    }
    true
}

fn compare(seed: u64, count: usize) {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as i32
    };
    for k in 0..count {
        let q = Int::from((next().unsigned_abs() % 16) + 1);
        let m = k % 5 + 1;
        let mut h: Vec<_> = (0..m).map(|_| Int::from(next() % 20)).collect();
        h.push(Int::ONE);
        let h = Poly::new(h);
        let mut f = EulerFactor::from_real_weil_polynomial(&h, &q).unwrap();
        assert_eq!(f.real_weil_polynomial(&q).unwrap(), h);
        if k % 4 == 1 {
            f = f
                .direct_sum(&EulerFactor::new(vec![Int::ONE, Int::ZERO, -&q]).unwrap())
                .unwrap();
        }
        if k % 3 == 2 {
            f = f.direct_sum(&factor(&[1, next() % 5])).unwrap();
        }
        if k % 7 == 1 {
            let mut v = f.polynomial().coeffs().to_vec();
            v[m] = v[m].add_u64(1);
            f = EulerFactor::new(v).unwrap();
        }
        assert_eq!(
            f.is_pure(&q).unwrap(),
            gram_test(&f, &q),
            "case {k}, q={q}, f={f:?}"
        );
    }
}

#[test]
fn compare_with_exact_gram_matrices() {
    compare(509, 300);
}

#[test]
#[ignore = "extended comparison with the independent Gram criterion"]
fn gram_stress() {
    compare(280701, 100000);
}

//! Composed sums and products, checked by explicit linear factors.
#![cfg(all(feature = "poly", feature = "rational"))]

use puremp::{Error, Int, Poly, Rational as Q};

fn poly(xs: &[Q]) -> Poly<Q> {
    xs.iter().fold(Poly::constant(Q::ONE), |p, x| {
        p.mul(&Poly::new(vec![x.neg(), Q::ONE]))
    })
}

#[test]
fn compositions_preserve_multiplicities_and_zero_roots() {
    let mut state = 2918721u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        Q::new(
            Int::from(((state >> 30) % 13) as i64 - 6),
            Int::from(1 + (state >> 60)),
        )
    };
    for k in 0..120 {
        let mut x = (0..k % 5).map(|_| next()).collect::<Vec<_>>();
        let mut y = (0..(k / 5) % 5).map(|_| next()).collect::<Vec<_>>();
        if k % 7 == 0 {
            x.push(Q::ZERO);
        }
        if k % 11 == 0 {
            y.push(Q::power_of_two(-150));
        }
        if k % 13 == 0 {
            x.extend([Q::MINUS_ONE, Q::MINUS_ONE]);
        }
        let p = poly(&x).scalar_mul(&Q::from(-3));
        let q = poly(&y).scalar_mul(&Q::new(7.into(), 9.into()));
        let mut sums = Vec::new();
        let mut products = Vec::new();
        for a in &x {
            for b in &y {
                sums.push(a.add(b));
                products.push(a.mul(b));
            }
        }
        assert_eq!(p.composed_sum(&q), Ok(poly(&sums)));
        assert_eq!(p.composed_product(&q), Ok(poly(&products)));
        let powers = p.root_power_sums(12).unwrap();
        for (j, t) in powers.iter().enumerate() {
            let expected = x.iter().fold(Q::ZERO, |s, v| s.add(&v.pow(j as i32)));
            assert_eq!(t, &expected);
        }
    }
}

#[test]
fn substitutions_on_nonreal_roots() {
    let p = Poly::new(vec![Q::ONE, Q::ZERO, Q::ONE]);
    assert_eq!(
        p.root_power_sums(5).unwrap(),
        [2, 0, -2, 0, 2, 0].map(Q::from)
    );
    assert_eq!(
        p.composed_sum(&p).unwrap().coeffs(),
        &[0, 0, 4, 0, 1].map(Q::from)
    );
    assert_eq!(
        p.composed_product(&p).unwrap().coeffs(),
        &[1, 0, -2, 0, 1].map(Q::from)
    );
    assert_eq!(p.composed_sum(&Poly::zero()), Err(Error::Domain));
    assert_eq!(Poly::zero().composed_product(&p), Err(Error::Domain));
    assert_eq!(Poly::zero().root_power_sums(0), Err(Error::Domain));
    assert_eq!(p.root_power_sums(usize::MAX), Err(Error::ResourceLimit));
}

#[test]
fn different_degrees_agree_with_root_identities() {
    // For coprime m,n the products of the roots run once through
    // all mn-th roots of a^n b^m.
    let radical = |m: usize, a: &Q| {
        let mut v = vec![Q::ZERO; m + 1];
        v[0] = a.neg();
        v[m] = Q::ONE;
        Poly::new(v)
    };
    let a = Q::new((-25).into(), 17.into());
    let b = Q::new(11.into(), 125.into());
    let (p, q) = (radical(11, &a), radical(13, &b));
    assert_eq!(
        p.composed_product(&q).unwrap(),
        radical(143, &a.pow(13).mul(&b.pow(11)))
    );
    // Trace identity for sums includes all nonreal conjugates.
    let c = p.composed_sum(&q).unwrap();
    assert_eq!(c.degree(), Some(143));
    let powers = c.root_power_sums(24).unwrap();
    assert_eq!(powers[24], a.mul(&b).mul(&Q::from(143 * 2496144)));
}

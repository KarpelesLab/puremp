//! Classical identities and coefficient-level checks for Rankin–Cohen brackets.
#![cfg(feature = "lfunctions")]

use puremp::{Error, Int, Rational, lfunctions::QExpansion};

#[test]
fn classical_cusp_forms_and_normalization() {
    let e4 = QExpansion::eisenstein(4, 200).unwrap();
    let e6 = QExpansion::eisenstein(6, 200).unwrap();
    let delta = QExpansion::discriminant(200).unwrap();
    assert_eq!(
        e4.rankin_cohen(&e6, 4, 6, 1).unwrap(),
        delta.scale(&Rational::from(-3456)).unwrap()
    );
    assert_eq!(
        e4.rankin_cohen(&e4, 4, 4, 2).unwrap(),
        delta.scale(&Rational::from(4800)).unwrap()
    );
    assert_eq!(
        delta.rankin_cohen(&delta, 12, 12, 2).unwrap(),
        delta
            .mul(&delta)
            .unwrap()
            .mul(&e4)
            .unwrap()
            .scale(&Rational::from(-13))
            .unwrap()
    );
    // Weight fourteen has no cusp forms.
    assert!(
        e4.rankin_cohen(&e6, 4, 6, 2)
            .unwrap()
            .coefficients()
            .iter()
            .all(Rational::is_zero)
    );
    // θj = −E₁₄/Δ.
    let j = QExpansion::j_invariant(99).unwrap();
    let b = j.rankin_cohen(&delta, 0, 12, 1).unwrap();
    assert_eq!((b.first_exponent(), b.through()), (-1, 100));
    assert_eq!(b.coefficient(-1), Some(&Rational::ZERO));
    assert_eq!(
        &b.coefficients()[1..],
        QExpansion::eisenstein(14, 100)
            .unwrap()
            .scale(&Rational::from(12))
            .unwrap()
            .coefficients()
    );
}

// Directly evaluate the two-variable homogeneous polynomial weighting
// each pair of input exponents. No θ or series products in the reference.
fn kernel(i: i32, j: i32, k: u32, l: u32, n: u32) -> Int {
    if n == 0 {
        return Int::ONE;
    }
    let n = u64::from(n);
    (0..=n)
        .map(|r| {
            Int::binomial(u64::from(k) + n - 1, n - r)
                * Int::binomial(u64::from(l) + n - 1, r)
                * Int::from(-i).pow(r)
                * Int::from(j).pow(n - r)
        })
        .sum()
}

#[test]
fn rational_laurent_inputs_leading_zeros_and_symmetry() {
    let f = QExpansion::new(
        -3,
        ["0", "-1/2", "1/7", "1/11", "0", "-2/3"]
            .map(|x| x.parse().unwrap())
            .to_vec(),
    )
    .unwrap();
    let g = QExpansion::new(
        -1,
        ["0", "3/10", "-2/13", "5/6", "4/11", "-1"]
            .map(|x| x.parse().unwrap())
            .to_vec(),
    )
    .unwrap();
    for (a, b) in [(&f, &g), (&g, &f), (&g, &g)] {
        let product = a.mul(b).unwrap();
        for (k, l) in [(0, 0), (0, 7), (12, 0), (12, 12), (511, 512)] {
            assert_eq!(a.rankin_cohen(b, k, l, 0).unwrap(), product);
            for n in 1..=6 {
                let actual = a.rankin_cohen(b, k, l, n).unwrap();
                assert_eq!(actual.first_exponent(), product.first_exponent());
                assert_eq!(actual.through(), product.through());
                let reversed = b.rankin_cohen(a, l, k, n).unwrap();
                let sign = if n % 2 == 0 { 1 } else { -1 };
                assert_eq!(actual, reversed.scale(&Rational::from(sign)).unwrap());
                for t in actual.first_exponent()..=actual.through() {
                    let mut expected = Rational::ZERO;
                    for i in a.first_exponent()..=a.through() {
                        if let Some(y) = b.coefficient(t - i) {
                            let c = Rational::from(kernel(i, t - i, k, l, n));
                            expected.addmul(&(a.coefficient(i).unwrap() * y), &c);
                        }
                    }
                    assert_eq!(actual.coefficient(t), Some(&expected));
                }
            }
        }
    }
}

#[test]
fn windows_and_work_limits() {
    let zero = QExpansion::new(-1, vec![Rational::ZERO; 8]).unwrap();
    let q = QExpansion::new(1, vec![Rational::ONE]).unwrap();
    let one = QExpansion::new(0, vec![Rational::ONE]).unwrap();
    assert_eq!(zero.rankin_cohen(&q, 2, 3, 7), zero.mul(&q));
    assert_eq!(
        q.rankin_cohen(&one, 512, 512, 512).unwrap().coefficient(1),
        Some(&Rational::from(Int::binomial(1023, 512)))
    );
    for (k, l, n) in [(513, 4, 0), (0, u32::MAX, 1), (4, 6, u32::MAX)] {
        assert_eq!(q.rankin_cohen(&one, k, l, n), Err(Error::ResourceLimit));
    }
    let high = QExpansion::new(65_536, vec![Rational::ONE]).unwrap();
    assert_eq!(high.rankin_cohen(&q, 4, 6, 1), Err(Error::ResourceLimit));
    let wide = QExpansion::new(0, vec![Rational::ONE; 2048]).unwrap();
    assert_eq!(
        wide.rankin_cohen(&wide, 4, 6, 512),
        Err(Error::ResourceLimit)
    );
}

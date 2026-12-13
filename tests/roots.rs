//! Cross-check the numerical solver against exact factors.
#![cfg(feature = "roots")]

use puremp::{
    Complex, Error, Float, Int, Poly,
    RoundingMode::Nearest,
    roots::{complex_roots, polynomial_roots},
};

const P: u64 = 130;
type C = Complex<Float>;
fn f(n: i64) -> Float {
    Float::from_int(&Int::from(n), P, Nearest)
}
fn t(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, P, Nearest)
}
fn z(re: i64, im: i64) -> C {
    C::new(f(re), f(im))
}
fn poly(v: &[i64]) -> Poly<Float> {
    Poly::new(v.iter().copied().map(f).collect())
}
fn check(mut roots: Vec<C>, expected: &[C]) {
    assert_eq!(roots.len(), expected.len());
    for target in expected {
        let i = roots
            .iter()
            .position(|x| x.sub(target).abs() < t(-111))
            .expect("expected root");
        let root = roots.swap_remove(i);
        assert_eq!(root.re.precision(), P);
        assert_eq!(root.im.precision(), P);
    }
}

#[test]
fn real_and_nonreal_roots() {
    check(
        polynomial_roots(&poly(&[-6, 11, -6, 1]), P, 50).unwrap(),
        &[z(1, 0), z(2, 0), z(3, 0)],
    );
    check(
        polynomial_roots(&poly(&[-1, 0, 0, 0, 1]), P, 50).unwrap(),
        &[z(-1, 0), z(1, 0), z(0, 1), z(0, -1)],
    );
    for n in [3, 5, 7, 12] {
        let mut coeff = vec![f(0); n + 1];
        coeff[0] = f(-2);
        coeff[n] = f(1);
        let roots = polynomial_roots(&Poly::new(coeff), P, 60).unwrap();
        assert_eq!(roots.len(), n);
        for root in roots {
            let power = (0..n).fold(z(1, 0), |a, _| a.mul(&root));
            assert!(power.sub(&z(2, 0)).abs() < t(-110));
        }
    }
}

#[test]
fn exact_multiplicities_and_zero() {
    let a = poly(&[-2, 1]);
    let b = poly(&[1, 0, 1]);
    let p = a.mul(&a).mul(&a).mul(&b).mul(&b).mul(&poly(&[0, 0, 1]));
    let roots = polynomial_roots(&p, P, 40).unwrap();
    check(
        roots,
        &[
            z(0, 0),
            z(0, 0),
            z(2, 0),
            z(2, 0),
            z(2, 0),
            z(0, 1),
            z(0, 1),
            z(0, -1),
            z(0, -1),
        ],
    );
    assert_eq!(
        polynomial_roots(&poly(&[0, 0, 0, -3]), P, 0).unwrap(),
        vec![z(0, 0); 3]
    );
    assert_eq!(
        polynomial_roots(&poly(&[1, 2, 1]), P, 0).unwrap(),
        vec![z(-1, 0); 2]
    );
}

#[test]
fn complex_coefficients_and_multiplicities() {
    let roots = [z(-1, 1), z(2, 3), z(2, 3), z(3, -2), z(0, 1)];
    let mut poly = Poly::new(vec![z(2, 1)]);
    for r in &roots {
        poly = poly.mul(&Poly::new(vec![r.neg(), z(1, 0)]));
    }
    check(complex_roots(&poly, P, 64).unwrap(), &roots);
}

#[test]
fn widely_separated_and_clustered_roots() {
    let a = Poly::new(vec![f(1), -t(4000), f(1)]);
    let roots = polynomial_roots(&a, P, 48).unwrap();
    assert_eq!(roots[0].re, t(-4000));
    assert_eq!(roots[1].re, t(4000));
    for r in roots {
        assert!(r.im.abs() < &r.re * &t(-110));
    }
    let small = t(-48);
    let a = Poly::new(vec![&f(1) + &small, -(&f(2) + &small), f(1)]);
    check(
        polynomial_roots(&a, P, 100).unwrap(),
        &[z(1, 0), C::new(&f(1) + &small, f(0))],
    );
}

#[test]
fn invalid_and_exhausted() {
    assert!(polynomial_roots(&poly(&[4]), P, 0).unwrap().is_empty());
    assert_eq!(polynomial_roots(&poly(&[]), P, 8), Err(Error::Domain));
    assert_eq!(polynomial_roots(&poly(&[1, 1]), 0, 8), Err(Error::Domain));
    assert_eq!(
        polynomial_roots(&poly(&[1, 0, 1]), P, 0),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        polynomial_roots(&poly(&[1, 0, 1]), P, 1),
        Err(Error::NoConvergence)
    );
    assert_eq!(
        polynomial_roots(&Poly::new(vec![Float::nan(P), f(1)]), P, 8),
        Err(Error::Domain)
    );
    assert_eq!(
        polynomial_roots(&poly(&[1, 1]), u64::MAX, 8),
        Err(Error::Overflow)
    );
    assert_eq!(
        polynomial_roots(&poly(&[1, 1]), 1 << 30, 8),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn linear_complex_root_keeps_small_real_component() {
    // The real numerator after multiplying by the conjugate is exactly
    // (m+1)^2 - m(m+2) = 1, despite the nearly orthogonal coefficients.
    let big = |n| Float::from_int(&(Int::ONE.mul_2k(400) + Int::from(n)), 408, Nearest);
    let p = Poly::new(vec![C::new(-big(1), -big(0)), C::new(big(1), -big(2))]);
    let roots = complex_roots(&p, P, 0).unwrap();
    assert_eq!(roots[0].re, t(-801));
    assert_eq!(roots[0].im, f(1));
}

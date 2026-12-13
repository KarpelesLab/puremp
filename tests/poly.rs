//! Tests for generic polynomials.
#![cfg(all(feature = "poly", feature = "int"))]

#[cfg(feature = "rational")]
use puremp::Rational;
use puremp::{Int, Poly};

fn pint(cs: &[i64]) -> Poly<Int> {
    Poly::new(cs.iter().map(|&c| Int::from(c)).collect())
}
#[cfg(feature = "rational")]
fn prat(cs: &[i64]) -> Poly<Rational> {
    Poly::new(cs.iter().map(|&c| Rational::from(c)).collect())
}

#[test]
fn derivative_and_batched_evaluation() {
    let p = Poly::new((0..=255).map(|i| Int::from(i - 17)).collect());
    let expected = Poly::new((1..=255).map(|i| Int::from(i * (i - 17))).collect());
    assert_eq!(p.derivative(), expected);
    let points = (0..129).map(|i| Int::from(i % 13 - 6)).collect::<Vec<_>>();
    for poly in [p, Poly::zero(), pint(&[11])] {
        let reference = points.iter().map(|x| poly.eval(x)).collect::<Vec<_>>();
        assert!(poly.eval_many(&[]).is_empty());
        assert_eq!(poly.eval_many(&points), reference);
        #[cfg(feature = "parallel")]
        for threads in [1, 3, 8] {
            puremp::parallel::with_threads(threads, || {
                assert!(poly.eval_many_parallel(&[]).is_empty());
                assert_eq!(poly.eval_many_parallel(&points), reference);
            });
        }
    }
}

#[test]
fn ring_operations() {
    // (x + 1)(x - 1) = x^2 - 1
    let a = pint(&[1, 1]);
    let b = pint(&[-1, 1]);
    assert_eq!(&a * &b, pint(&[-1, 0, 1]));
    assert_eq!((&a + &b), pint(&[0, 2]));
    assert_eq!(a.degree(), Some(1));
    assert_eq!(Poly::<Int>::zero().degree(), None);

    // eval: (x^2 - 1) at x=3 -> 8
    assert_eq!((&a * &b).eval(&Int::from(3)), Int::from(8));

    // derivative of x^3 + 2x^2 + 1 = 3x^2 + 4x
    assert_eq!(pint(&[1, 0, 2, 1]).derivative(), pint(&[0, 4, 3]));

    // Display
    assert_eq!(pint(&[-1, 0, 1]).to_string(), "1·x^2 + -1");
}

#[cfg(feature = "rational")]
#[test]
fn field_division_and_gcd() {
    // (x^2 - 1) / (x - 1) = x + 1, remainder 0
    let num = prat(&[-1, 0, 1]);
    let den = prat(&[-1, 1]);
    let (q, r) = num.div_rem(&den);
    assert_eq!(q, prat(&[1, 1]));
    assert!(r.is_zero());

    // division with remainder: (x^2 + 1) / (x - 1) = (x + 1) rem 2
    let (q2, r2) = prat(&[1, 0, 1]).div_rem(&prat(&[-1, 1]));
    assert_eq!(q2, prat(&[1, 1]));
    assert_eq!(r2, prat(&[2]));

    // gcd: gcd(x^2-1, x^2-2x+1) = (x-1) monic
    // x^2-1 = (x-1)(x+1); x^2-2x+1 = (x-1)^2  -> gcd x-1
    let g = prat(&[-1, 0, 1]).gcd(&prat(&[1, -2, 1]));
    assert_eq!(g, prat(&[-1, 1])); // monic x - 1
    assert!(g.leading().unwrap().is_one());
}

#[cfg(feature = "rational")]
#[test]
fn real_root_isolation() {
    // (x-1)(x-2)(x-3) = x^3 - 6x^2 + 11x - 6 : three real roots
    let p = prat(&[-6, 11, -6, 1]);
    assert_eq!(p.real_root_count(), 3);
    assert_eq!(p.isolate_real_roots().len(), 3);

    // x^2 - 2 : two irrational roots ±√2
    let p2 = prat(&[-2, 0, 1]);
    assert_eq!(p2.real_root_count(), 2);

    // x^2 + 1 : no real roots
    assert_eq!(prat(&[1, 0, 1]).real_root_count(), 0);

    // count in a sub-interval: (x-1)(x-2)(x-3), roots in (1.5, 3.5] -> 2
    assert_eq!(
        p.count_real_roots_in(
            &Rational::new(3.into(), 2.into()),
            &Rational::new(7.into(), 2.into())
        ),
        2
    );

    // repeated root: (x-1)^2 has one distinct real root
    assert_eq!(prat(&[1, -2, 1]).real_root_count(), 1);
}

#[cfg(feature = "float")]
#[test]
fn real_root_approximation() {
    use puremp::{Float, RoundingMode};
    let n = RoundingMode::Nearest;
    let roots = prat(&[-6, 11, -6, 1]).real_roots(53, n);
    assert_eq!(roots.len(), 3);
    let vals: Vec<f64> = roots.iter().map(Float::to_f64).collect();
    assert_eq!(vals, vec![1.0, 2.0, 3.0]);
    let r = prat(&[-2, 0, 1]).real_roots(60, n);
    assert!((r[0].to_f64() + core::f64::consts::SQRT_2).abs() < 1e-15);
    assert!((r[1].to_f64() - core::f64::consts::SQRT_2).abs() < 1e-15);
    assert!(prat(&[1, 0, 1]).real_roots(30, n).is_empty());
}

#[cfg(feature = "rational")]
#[test]
fn karatsuba_matches_schoolbook_large() {
    // Above the Karatsuba threshold, verify against an independent naive product
    // and the eval homomorphism.
    fn naive(a: &Poly<Rational>, b: &Poly<Rational>) -> Poly<Rational> {
        if a.is_zero() || b.is_zero() {
            return Poly::zero();
        }
        let (ac, bc) = (a.coeffs(), b.coeffs());
        let mut out = vec![Rational::ZERO; ac.len() + bc.len() - 1];
        for (i, x) in ac.iter().enumerate() {
            for (j, y) in bc.iter().enumerate() {
                out[i + j] = out[i + j].add(&x.mul(y));
            }
        }
        Poly::new(out)
    }
    let mut s: u64 = 0x51D_CADE;
    let next = |s: &mut u64| {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*s >> 33) as i64 % 21 - 10
    };
    for &(da, db) in &[
        (30usize, 30usize),
        (64, 40),
        (100, 100),
        (25, 25),
        (23, 200),
    ] {
        let a: Poly<Rational> = Poly::new((0..=da).map(|_| Rational::from(next(&mut s))).collect());
        let b: Poly<Rational> = Poly::new((0..=db).map(|_| Rational::from(next(&mut s))).collect());
        assert_eq!(a.mul(&b), naive(&a, &b), "deg {da}×{db}");
        let x = Rational::new(2.into(), 3.into());
        assert_eq!(a.mul(&b).eval(&x), a.eval(&x).mul(&b.eval(&x)));
    }
}

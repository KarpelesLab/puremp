//! Polynomial reproduction and scaling of finite differences.
#![cfg(feature = "numerics")]
use puremp::{
    Error, FiniteDifference, Float, Rational, RationalScratch, RoundingMode::Nearest,
    finite_difference_weights_exact,
};

fn f(n: i32) -> Float {
    Float::from_f64(n.into(), 144, Nearest)
}
fn q(n: i32) -> Rational {
    Rational::from(i64::from(n))
}

#[test]
fn arbitrary_mesh_exactness_and_float_agreement() {
    let mut scratch = RationalScratch::new();
    for grid in [
        &[3][..],
        &[-2, -1, 0, 1, 2],
        &[5, 3, 1, -1, -3, -5],
        &[2, -1, 7, -8, 11, 0, 5, 1],
    ] {
        let x: Vec<_> = grid.iter().copied().map(f).collect();
        let exact: Vec<_> = grid.iter().copied().map(q).collect();
        for t in [q(0), q(2), q(-1) / q(2)] {
            let point = Float::from_rational(&t, 144, Nearest);
            for order in 0..x.len() {
                let weights = finite_difference_weights_exact(&exact, &t, order).unwrap();
                let plan = FiniteDifference::new(&x, &point, order, 112).unwrap();
                assert_eq!(plan.point(), &point);
                assert_eq!(plan.derivative_order(), order);
                assert_eq!(plan.precision(), 112);
                assert_eq!(plan.nodes(), x);
                for (w, ex) in plan.weights().iter().zip(&weights) {
                    assert!((w - Float::from_rational(ex, 144, Nearest)).abs() < f(1).ldexp(-120));
                }
                for k in 0..x.len() {
                    // Apply each rule to (x - point)^k at point.
                    let values: Vec<_> = exact.iter().map(|v| (v - &t).pow(k as i32)).collect();
                    let y: Vec<_> = values
                        .iter()
                        .map(|v| Float::from_rational(v, 144, Nearest))
                        .collect();
                    let mut sum = Rational::ZERO;
                    scratch.dot_into(&mut sum, &weights, &values).unwrap();
                    let expected = if k == order {
                        (1..=k as i32).product()
                    } else {
                        0
                    };
                    assert_eq!(sum, q(expected));
                    assert!((plan.apply(&y).unwrap() - f(expected)).abs() < f(1).ldexp(-104));
                }
            }
        }
    }
}

#[test]
fn translation_and_extreme_scales() {
    let base = f(1).ldexp(3000);
    let h = f(1).ldexp(-2000);
    let x = [-2, -1, 0, 1, 2].map(|i| base.add(&(f(i) * &h), 5100, Nearest));
    let plan = FiniteDifference::new(&x, &base, 1, 96).unwrap();
    assert_eq!(plan.apply(&x).unwrap(), f(1));
    assert_eq!(plan.apply(&vec![base; 5]).unwrap(), f(0));

    // The product of 300 unscaled distances would exceed the Float
    // exponent range. The first derivative still fits.
    let step = f(1).ldexp(-(1i64 << 55));
    let x: Vec<_> = (-150..=150).map(|j| f(j) * &step).collect();
    let stencil = FiniteDifference::new(&x, &f(0), 1, 96).unwrap();
    assert_eq!(stencil.apply(&x).unwrap(), f(1));
}

#[test]
fn errors_and_callbacks() {
    let xs = [1, 2, 3].map(f);
    let t = f(2);
    for x in [f(1), Float::nan(144), Float::infinity(144)] {
        assert_eq!(
            FiniteDifference::new(&[t.clone(), x, f(1)], &t, 1, 128),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        finite_difference_weights_exact(&[q(1), q(2), q(1)], &q(1), 1),
        Err(Error::Domain)
    );
    for m in [3, usize::MAX] {
        assert_eq!(FiniteDifference::new(&xs, &t, m, 128), Err(Error::Domain));
        assert_eq!(
            finite_difference_weights_exact(&[1, 2, 3].map(q), &q(1), m),
            Err(Error::Domain)
        );
    }
    assert_eq!(FiniteDifference::new(&[], &t, 0, 64), Err(Error::Domain));
    assert_eq!(FiniteDifference::new(&xs, &t, 0, 0), Err(Error::Domain));
    assert_eq!(
        FiniteDifference::new(&xs, &t, 0, u64::MAX),
        Err(Error::Overflow)
    );
    let d = FiniteDifference::new(&xs, &t, 1, 128).unwrap();
    assert_eq!(d.apply(&xs[..2]), Err(Error::Domain));
    assert_eq!(d.differentiate(|_| Float::nan(1)), Err(Error::Domain));
    let mut calls = 0;
    assert_eq!(
        d.differentiate(|x| {
            calls += 1;
            if calls == 2 {
                Err(Error::NoConvergence)
            } else {
                Ok(x.clone())
            }
        }),
        Err(Error::NoConvergence)
    );
    assert_eq!(calls, 2);
    #[cfg(feature = "parallel")]
    {
        let exp = |x: &Float| x.checked_exp(x.precision(), Nearest);
        assert_eq!(d.differentiate_parallel(exp), d.differentiate(exp));
    }
}

//! Embedded quadrature exactness and double exponential endpoint singularities.
#![cfg(feature = "numerics")]
use puremp::{Error, Float, Int, RoundingMode::Nearest, numerics::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}
fn inverse_sqrt(x: &Float) -> Float {
    assert!(x > &f(0.) && x < &f(1.));
    x.recip_sqrt(x.precision(), Nearest)
}
#[test]
fn kronrod_moments() {
    let tol = Float::from_int_exp(&Int::ONE, -160, 192, Nearest);
    for power in 0..=13 {
        let mut calls = 0;
        let z = integrate_gauss_kronrod(
            |x| {
                calls += 1;
                x.pow(&f(power as f64), x.precision(), Nearest)
            },
            &f(0.),
            &f(1.),
            192,
            &tol,
            15,
        )
        .unwrap();
        let expected = Float::from_f64(1., 192, Nearest) / f((power + 1) as f64);
        assert_eq!(z.value, expected);
        assert_eq!(z.evaluations, calls);
        assert_eq!(calls, 15);
        assert!(z.error <= tol);
    }
    let x = integrate_gauss_kronrod(
        |x| x.exp(x.precision(), Nearest),
        &f(1.),
        &f(0.),
        128,
        &f(1e-26),
        4096,
    )
    .unwrap();
    assert!((x.value + f(1.).exp(128, Nearest) - f(1.)).abs() < f(1e-26));
    assert!(x.evaluations > 15);
}
#[test]
fn endpoint_singularities() {
    let mut count = 0;
    let x = integrate_tanh_sinh(
        |x| {
            count += 1;
            inverse_sqrt(x)
        },
        &f(0.),
        &f(1.),
        112,
        &f(1e-24),
        1000,
    )
    .unwrap();
    assert_eq!(x.evaluations, count);
    assert!((x.value - f(2.)).abs() < f(1e-24));
    let x = integrate_tanh_sinh(
        |x| (f(1.) - x).ln(x.precision(), Nearest),
        &f(1.),
        &f(0.),
        112,
        &f(1e-24),
        2000,
    )
    .unwrap();
    assert!((x.value - f(1.)).abs() < f(1e-24));
}
#[test]
fn invalid_inputs_and_budget() {
    let z = integrate_gauss_kronrod(|_| -> Float { panic!() }, &f(1.), &f(1.), 128, &f(1e-20), 0)
        .unwrap();
    assert!(z.value.is_zero());
    assert_eq!(
        integrate_gauss_kronrod(|x| x * x, &f(0.), &f(1.), 128, &f(1e-20), 14),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        integrate_tanh_sinh(|_| Float::nan(100), &f(0.), &f(1.), 128, &f(1e-20), 1),
        Err(Error::Domain)
    );
    assert_eq!(
        integrate_tanh_sinh(|x| x * x, &f(0.), &f(1.), 128, &f(1e-20), 4),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        integrate_gauss_kronrod(|x| x * x, &f(0.), &f(1.), 4, &f(1e-20), 20),
        Err(Error::NoConvergence)
    );
}
#[cfg(feature = "parallel")]
#[test]
fn ordered_parallel_samples() {
    let (a, b, t) = (f(0.), f(1.), f(1e-17));
    let eval = |x: &Float| x.exp(x.precision(), Nearest);
    let k = integrate_gauss_kronrod(eval, &a, &b, 100, &t, 1000).unwrap();
    let t_s = integrate_tanh_sinh(inverse_sqrt, &a, &b, 100, &t, 1000).unwrap();
    for n in [1, 2, 4] {
        puremp::parallel::with_threads(n, || {
            assert_eq!(
                integrate_gauss_kronrod_parallel(eval, &a, &b, 100, &t, 1000).unwrap(),
                k
            );
            assert_eq!(
                integrate_tanh_sinh_parallel(inverse_sqrt, &a, &b, 100, &t, 1000).unwrap(),
                t_s
            );
        });
    }
}

#[test]
fn recursive_kronrod_changes_precision() {
    let (a, b, tol) = (f(0.), f(1.), f(1e-18));
    for bits in [96, 192, 96] {
        let baseline = integrate_gauss_kronrod(|x| x * x, &a, &b, bits, &tol, 15).unwrap();
        let mut calls = 0;
        let actual = integrate_gauss_kronrod(
            |x| {
                if calls == 0 {
                    let inner = integrate_gauss_kronrod(|x| x * x, &a, &b, 256, &tol, 15).unwrap();
                    assert_eq!(inner.evaluations, 15);
                }
                calls += 1;
                x * x
            },
            &a,
            &b,
            bits,
            &tol,
            15,
        )
        .unwrap();
        assert_eq!(calls, 15);
        assert_eq!(baseline, actual);
    }
}

#[test]
fn repeated_tanh_sinh_preserves_order_errors_and_budget() {
    let (a, b, tol) = (f(0.), f(1.), f(1e-18));
    let mut trace = Vec::new();
    let full = integrate_tanh_sinh(
        |x| {
            trace.push(x.clone());
            x * x
        },
        &a,
        &b,
        112,
        &tol,
        2000,
    )
    .unwrap();
    let mut calls = 0;
    let repeated = integrate_tanh_sinh(
        |x| {
            assert_eq!(x, &trace[calls]);
            calls += 1;
            x * x
        },
        &a,
        &b,
        112,
        &tol,
        full.evaluations,
    )
    .unwrap();
    assert_eq!(repeated, full);
    assert_eq!(calls, full.evaluations);
    assert_eq!(
        integrate_tanh_sinh(|x| x * x, &a, &b, 112, &tol, full.evaluations - 1),
        Err(Error::ResourceLimit)
    );
    let mut calls = 0;
    assert_eq!(
        integrate_tanh_sinh(
            |x| {
                calls += 1;
                if calls == 2 {
                    Err(Error::Domain)
                } else {
                    Ok(x * x)
                }
            },
            &a,
            &b,
            112,
            &tol,
            2000
        ),
        Err(Error::Domain)
    );
    assert_eq!(calls, 2);
    let shifted = integrate_tanh_sinh(|_| f(1.), &b, &f(3.), 112, &tol, 2000).unwrap();
    assert!((shifted.value - f(2.)).abs() < tol);
}

#[cfg(feature = "std")]
#[test]
fn tanh_sinh_resumes_partly_cached_mesh_across_widths_and_translations() {
    let run = |lo: &Float, hi: &Float, precision| {
        let mut nodes = Vec::new();
        let result = integrate_tanh_sinh(
            |x| {
                assert!(lo < x && x < hi);
                nodes.push(x.clone());
                let t = (x - lo) / (hi - lo);
                &t * &t
            },
            lo,
            hi,
            precision,
            &f(1.).ldexp(-96),
            10000,
        )
        .unwrap();
        assert_eq!(result.evaluations, nodes.len());
        assert_eq!(result.value, (hi - lo).div(&f(3.), precision, Nearest));
        (nodes, result)
    };
    let a = f(-3.);
    let b = f(4.);
    let baseline = run(&a, &b, 128);
    // Evict the first mesh, then populate a shorter prefix at each
    // level because these endpoints are close on the floating grid.
    run(&f(0.), &f(1.), 144);
    let large = f(1.).ldexp(112);
    run(&large, &(&large + f(1.)), 128);
    assert_eq!(run(&a, &b, 128), baseline);
}

#[test]
fn piecewise_breakpoints_share_one_budget_and_tolerance() {
    let tol = f(1e-27);
    let mut points = [-4., -1., 0., 2.].map(f);
    let split = |x: &Float| {
        assert!(![-4., -1., 0., 2.].map(f).contains(x));
        if x < &f(-1.) {
            f(1.).ldexp(200)
        } else if x < &f(0.) {
            f(1.)
        } else {
            f(-1.5).ldexp(200)
        }
    };
    let forward = integrate_piecewise(split, &points, 112, &tol, 45).unwrap();
    assert_eq!(forward.evaluations, 45);
    assert_eq!(forward.value, f(1.));
    points.reverse();
    let reverse = integrate_piecewise(split, &points, 112, &tol, 45).unwrap();
    assert_eq!(reverse.value, -forward.value);
    assert_eq!(reverse.error, forward.error);
    assert_eq!(
        integrate_piecewise(|_| -> Float { panic!() }, &points, 112, &tol, 44),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn improper_integrals_preserve_tail_origins_and_orientation() {
    let (lo, hi) = (Float::neg_infinity(64), Float::infinity(64));
    let tol = f(1e-24);
    let cauchy = |x: &Float| {
        assert!(x.is_finite());
        f(1.) / (x * x + f(1.))
    };
    let pi = Float::pi(128, Nearest);
    for bounds in [
        vec![lo.clone(), hi.clone()],
        vec![lo.clone(), f(-1.), f(1.), hi.clone()],
        vec![lo.clone(), f(3.), hi.clone()],
    ] {
        let mut calls = 0;
        let result = integrate_piecewise(
            |x| {
                calls += 1;
                cauchy(x)
            },
            &bounds,
            128,
            &tol,
            8192,
        )
        .unwrap();
        assert_eq!(result.evaluations, calls);
        assert!(result.error <= tol);
        assert!((&result.value - &pi).abs() < tol);
        #[cfg(feature = "parallel")]
        puremp::parallel::with_threads(2, || {
            let parallel = integrate_piecewise_parallel(cauchy, &bounds, 128, &tol, 8192).unwrap();
            assert_eq!(result, parallel);
        });
        let rev: Vec<_> = bounds.into_iter().rev().collect();
        assert_eq!(
            integrate_piecewise(cauchy, &rev, 128, &tol, calls)
                .unwrap()
                .value,
            -result.value
        );
    }
    for bound in [lo, hi] {
        let result = integrate_piecewise(
            |x| {
                let t = (x - f(4.)).abs() + f(1.);
                f(1.) / (&t * &t)
            },
            &[f(4.), bound.clone()],
            128,
            &tol,
            15,
        )
        .unwrap();
        assert_eq!(
            result.value,
            if bound.is_sign_negative() {
                f(-1.)
            } else {
                f(1.)
            }
        );
    }
}

#[test]
fn piecewise_errors_and_divergent_tail() {
    let inf = Float::infinity(128);
    for points in [
        vec![],
        vec![f(1.)],
        vec![f(1.), f(1.)],
        vec![f(1.), f(0.), f(2.)],
        vec![f(1.), Float::nan(1)],
        vec![inf.clone(), inf.clone()],
        vec![f(1.), inf.clone(), f(2.)],
    ] {
        assert_eq!(
            integrate_piecewise(|_| -> Float { panic!() }, &points, 64, &f(1e-10), 100),
            Err(Error::Domain)
        );
    }
    let bounds = [f(0.), inf];
    assert_eq!(
        integrate_piecewise(|_| f(1.), &bounds, 64, &f(1e-12), 105),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        integrate_piecewise(
            |_| Err::<Float, _>(Error::Unimplemented),
            &bounds,
            64,
            &f(1e-12),
            15
        ),
        Err(Error::Unimplemented)
    );
}

#[test]
fn refinement_preserves_small_panels_after_a_large_jump() {
    // At the initial midpoint the rule samples just one side of a jump.
    // Once split, the huge opposing halves cancel exactly. A small
    // neighboring panel must still contribute its value and error.
    let big = f(1.).ldexp(1000);
    let points = [f(-1.), f(1.), f(2.)];
    let tol = f(1e-25);
    let step = |x: &Float| {
        if x < &f(0.) {
            big.clone()
        } else if x < &f(1.) {
            -&big
        } else {
            f(1.)
        }
    };
    let value = integrate_piecewise(step, &points, 112, &tol, 60).unwrap();
    assert_eq!(value.evaluations, 60);
    assert_eq!(value.value, f(1.));
    let two_jumps = |x: &Float| if x < &f(1.5) { step(x) } else { f(3.) };
    assert_eq!(
        integrate_piecewise(two_jumps, &points, 112, &tol, 60),
        Err(Error::ResourceLimit)
    );
    let value = integrate_piecewise(two_jumps, &points, 112, &tol, 90).unwrap();
    assert_eq!(value.evaluations, 90);
    assert_eq!(value.value, f(2.));
}

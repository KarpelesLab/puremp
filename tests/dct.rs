//! Definitions, normalization, and edge cases of the cosine transforms.
#![cfg(feature = "fft")]
use puremp::{
    Error, Float, Int,
    RoundingMode::Nearest,
    fft::{DctPlan, dct, idct},
};

const REF: u64 = 224;

fn value(x: i32) -> Float {
    Float::from_int(&Int::from(x), REF, Nearest)
}

fn signal(n: usize, seed: usize) -> Vec<Float> {
    (0..n)
        .map(|j| value(((seed * j + 3) % 23) as i32 - 11))
        .collect()
}

#[test]
fn both_directions_match_their_defining_sums() {
    let tol = value(1).ldexp(-103);
    for n in [
        1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 17, 18, 22, 30, 32, 35, 42, 44, 60,
    ] {
        let x = signal(n, 17);
        let coefficients = signal(n, 7);
        let forward = dct(&x, 120).unwrap();
        let inverse = idct(&coefficients, 120).unwrap();
        let size = value(n as i32);
        let roots = (0..4 * n)
            .map(|k| {
                value(k as i32)
                    .div(&size.ldexp(1), REF, Nearest)
                    .cospi(REF, Nearest)
            })
            .collect::<Vec<_>>();
        let cos = |j: usize, k: usize| &roots[(2 * j + 1) * k % (4 * n)];
        for i in 0..n {
            let mut c = value(0);
            let mut sample = coefficients[0].clone();
            for j in 0..n {
                c = x[j].fma(cos(j, i), &c, REF, Nearest);
                if j != 0 {
                    sample = coefficients[j]
                        .ldexp(1)
                        .fma(cos(i, j), &sample, REF, Nearest);
                }
            }
            sample = sample.div(&size, REF, Nearest);
            assert!((&forward[i] - c).abs() < tol, "forward n={n} i={i}");
            assert!((&inverse[i] - sample).abs() < tol, "inverse n={n} i={i}");
        }
    }
}

#[test]
fn orthogonality_with_dc_weight_one_and_other_weights_two() {
    for n in [1, 2, 3, 8, 17, 64, 257] {
        let x = signal(n, 7);
        let y = signal(n, 13);
        let plan = DctPlan::new(n, 144).unwrap();
        let a = plan.dct(&x).unwrap();
        let b = plan.dct(&y).unwrap();
        let time = Float::dot(&x, &y, REF, Nearest) * value(n as i32);
        let freq = &a[0] * &b[0] + Float::dot(&a[1..], &b[1..], REF, Nearest).ldexp(1);
        assert!((time - freq).abs() < value(1).ldexp(-112), "n={n}");
    }
}

#[test]
fn plans_round_trip_across_scales() {
    for n in [0, 1, 2, 3, 4, 5, 8, 16, 17, 257, 1024] {
        let plan = DctPlan::new(n, 96).unwrap();
        assert_eq!(
            (plan.len(), plan.precision(), plan.is_empty()),
            (n, 96, n == 0)
        );
        for scale in [-5000, 5000] {
            let x = signal(n, 11)
                .into_iter()
                .map(|v| v.ldexp(scale))
                .collect::<Vec<_>>();
            let c = plan.dct(&x).unwrap();
            let y = plan.idct(&c).unwrap();
            assert_eq!((c.len(), y.len()), (n, n));
            assert!(c.iter().chain(&y).all(|v| v.precision() == 96));
            let tol = value(1).ldexp(scale - 76);
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < tol, "n={n} scale={scale}");
            }
        }
    }
}

#[test]
fn validation() {
    assert_eq!(dct(&[], 0), Err(Error::Domain));
    assert_eq!(idct(&[value(1)], u64::MAX), Err(Error::Overflow));
    assert!(matches!(DctPlan::new(usize::MAX, 32), Err(Error::Overflow)));
    assert!(matches!(
        DctPlan::new(1, 1 << 30),
        Err(Error::ResourceLimit)
    ));
    let plan = DctPlan::new(2, 32).unwrap();
    for bad in [
        &[value(1)][..],
        &[value(1), Float::nan(32)],
        &[Float::infinity(16), value(2)],
    ] {
        assert_eq!(plan.dct(bad), Err(Error::Domain));
        assert_eq!(plan.idct(bad), Err(Error::Domain));
    }
    let huge = [
        Float::from_int_exp(&Int::ONE, 1 << 59, REF, Nearest),
        value(0),
    ];
    assert_eq!(plan.dct(&huge), Err(Error::Overflow));
    assert_eq!(plan.idct(&huge), Err(Error::Overflow));
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_matches_serial_exactly() {
    use puremp::fft::{dct_parallel, idct_parallel};
    puremp::parallel::with_threads(3, || {
        for n in [0, 1, 257, 514, 1536, 2048] {
            let x = signal(n, 7);
            let c = dct(&x, 96).unwrap();
            let y = idct(&c, 96).unwrap();
            let plan = DctPlan::new_parallel(n, 96).unwrap();
            assert_eq!(plan.dct_parallel(&x).unwrap(), c);
            assert_eq!(plan.idct_parallel(&c).unwrap(), y);
            assert_eq!(dct_parallel(&x, 96).unwrap(), c);
            assert_eq!(idct_parallel(&c, 96).unwrap(), y);
        }
    });
}

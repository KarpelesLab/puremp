//! Exact direct summands, duals and trace-zero adjoints.
#![cfg(feature = "lfunctions")]
use puremp::{Error, Int, Rational, lfunctions::EulerFactor};

fn factor(cs: &[i64]) -> EulerFactor {
    EulerFactor::new(cs.iter().copied().map(Int::from).collect()).unwrap()
}

fn split(xs: &[i64]) -> EulerFactor {
    EulerFactor::from_parameters(&xs.iter().copied().map(Int::from).collect::<Vec<_>>()).unwrap()
}

#[test]
fn integral_scaling_and_recovery() {
    let x = split(&[2, -3, 5]);
    assert_eq!(x.determinant(), Int::from(-30));
    assert_eq!(split(&[]).determinant(), Int::ONE);
    let a = x.scale_parameters(&Int::from(21)).unwrap();
    let scale = Rational::new(Int::from(-4), Int::from(21));
    assert_eq!(
        a.scale_parameters_rational(&scale),
        Ok(split(&[-8, 12, -20]))
    );
    assert_eq!(x.scale_parameters_rational(&scale), Err(Error::Domain));
    assert_eq!(x.scaled_dual(&Int::ONE), Err(Error::Domain));
    assert_eq!(x.scaled_dual(&Int::from(-30)), Ok(split(&[-15, 10, -6])));
    assert_eq!(x.scaled_dual(&x.determinant()), x.exterior_power(2));
    assert_eq!(
        factor(&[1, 0, -1]).scaled_dual(&Int::ONE),
        Ok(factor(&[1, 0, -1]))
    );
    let q = Int::from(5);
    // c_2=125 does not divide 5², even though it divides 5³.
    assert_eq!(factor(&[1, 0, 125]).scaled_dual(&q), Err(Error::Domain));
    assert_eq!(factor(&[1, 1, 25]).scaled_dual(&q), Err(Error::Domain));
    let y = factor(&[1, 0, 0, 125]);
    assert_eq!(y.scaled_dual(&q), Ok(factor(&[1, 0, 0, 1])));
    assert_eq!(
        y.scale_parameters_rational(&Rational::new(Int::ONE, q)),
        Ok(factor(&[1, 0, 0, 1]))
    );
}

#[test]
fn direct_summand_with_full_remainder_check() {
    for a in [
        split(&[]),
        split(&[-2, 1]),
        factor(&[1, -3, 4]),
        split(&[3, 3, 3, 3]),
    ] {
        for b in [split(&[]), factor(&[1, 0, 7]), split(&[-5]), a.clone()] {
            let c = a.direct_sum(&b).unwrap();
            assert_eq!(c.exact_quotient(&a), Ok(b.clone()));
            assert_eq!(c.exact_quotient(&b), Ok(a.clone()));
        }
    }
    let a = factor(&[1, 3, 2]);
    for b in [factor(&[1, 3, 3]), factor(&[1, 4]), factor(&[1, 1, 1, 1])] {
        assert_eq!(a.exact_quotient(&b), Err(Error::Domain));
    }
    assert_eq!(
        factor(&[1, 1, 2, 3, 7]).exact_quotient(&factor(&[1, 1, 1])),
        Err(Error::Domain)
    );
}

#[test]
fn scaled_adjoint_and_contragredient() {
    assert_eq!(split(&[]).scaled_adjoint(&Int::ONE), Err(Error::Domain));
    assert_eq!(split(&[7]).scaled_adjoint(&Int::ONE), Ok(split(&[])));
    let a = split(&[2, 6]);
    assert_eq!(a.scaled_dual(&Int::from(3)), Err(Error::Domain));
    assert_eq!(a.scaled_adjoint(&Int::from(3)), Ok(split(&[1, 3, 9])));
    assert_eq!(a.scaled_adjoint(&Int::ONE), Err(Error::Domain));
    assert_eq!(a.scaled_adjoint(&Int::ZERO), Ok(split(&[])));
    for q in [-12, -6, 6, 12] {
        let mut ratios = Vec::new();
        for x in [6, 12, -18] {
            for y in [6, 12, -18] {
                ratios.push(x * q / y);
            }
        }
        ratios.remove(0);
        assert_eq!(
            split(&[6, 12, -18]).scaled_adjoint(&Int::from(q)),
            Ok(split(&ratios))
        );
    }
    let delta = EulerFactor::ramanujan(2).unwrap();
    let q = Int::from(2048);
    assert_eq!(delta.scaled_dual(&q), Ok(delta.clone()));
    assert_eq!(delta.scaled_adjoint(&q), delta.symmetric_power(2));
    assert_eq!(
        delta.scaled_adjoint(&q).unwrap().is_pure(&q.square()),
        Ok(true)
    );
    assert_eq!(
        split(&[1; 65]).scaled_adjoint(&Int::ONE),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn newton_reflection_agrees_with_tensor_quotient() {
    for n in 2..=9 {
        for sign in [-1, 1] {
            let mut c = vec![Int::ONE];
            c.extend((1..n).map(|k| Int::from((k * 37 + n * 17) % 11 - 5)));
            c.push(Int::from(3 * sign));
            let x = EulerFactor::new(c).unwrap();
            for q in [-6, 3, 6] {
                let scale = Int::from(q);
                let dual = x.scaled_dual(&scale).unwrap();
                assert_eq!(dual.scaled_dual(&scale), Ok(x.clone()));
                let end = x.tensor(&dual).unwrap();
                let adjoint = x.scaled_adjoint(&scale).unwrap();
                let scalar = split(&[q]);
                assert_eq!(adjoint.degree(), x.degree().pow(2) - 1);
                assert_eq!(adjoint.direct_sum(&scalar), Ok(end.clone()));
                assert_eq!(end.exact_quotient(&scalar), Ok(adjoint));
            }
        }
    }
}

#[test]
#[ignore = "paired timing for trace-zero adjoints and full tensor products"]
fn adjoint_timings() {
    use std::{hint::black_box, time::Instant};
    for n in [2usize, 4, 8, 16, 24, 32] {
        let mut c = vec![Int::ONE];
        c.extend((1..n).map(|i| Int::from(i as i64 % 3 - 1)));
        c.push(Int::ONE);
        let f = EulerFactor::new(c).unwrap();
        let q = Int::ONE;
        let scalar = split(&[1]);
        let eval = |j| {
            if j == 0 {
                f.tensor(&f.scaled_dual(&q).unwrap())
                    .unwrap()
                    .exact_quotient(&scalar)
                    .unwrap()
            } else {
                f.scaled_adjoint(&q).unwrap()
            }
        };
        assert_eq!(eval(0), eval(1));
        let mut samples = [vec![], vec![]];
        let count = (2048 / n.pow(4)).max(1);
        for i in 0..7 {
            for j in [i % 2, 1 - i % 2] {
                let now = Instant::now();
                for _ in 0..count {
                    black_box(eval(j));
                }
                samples[j].push(now.elapsed().as_secs_f64() * 1e6 / count as f64);
            }
        }
        let [a, b] = samples.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[3]
        });
        println!(
            "degree {n}, tensor and quotient {a:.2} µs, symmetric reconstruction {b:.2} µs ({:.2}×)",
            a / b
        );
    }
}

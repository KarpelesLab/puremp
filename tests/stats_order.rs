//! Order statistics against sorted, exact-rational calculations.
#![cfg(feature = "stats")]

use puremp::{
    Error, Float, Int, Rational,
    RoundingMode::*,
    stats::{QuantileMethod as Method, *},
};

fn f(i: i64) -> Float {
    Float::from_int(&Int::from(i), 79, Nearest)
}

// Quantile i/16 of a sorted integer sample, expressed in sixteenths.
fn reference(data: &[i64], i: usize, method: Method) -> Rational {
    let n = data.len();
    let pos = (n - 1) * i;
    let (j, r) = (pos / 16, pos % 16);
    let a = data[j];
    let b = data[pos.div_ceil(16)];
    let scaled = match method {
        Method::Lower => a * 16,
        Method::Higher => b * 16,
        Method::Nearest if r < 8 || r == 8 && j.is_multiple_of(2) => a * 16,
        Method::Nearest => b * 16,
        Method::Midpoint => 8 * (a + b),
        Method::InvertedCdf => 16 * data[(i * n).saturating_sub(1) / 16],
        Method::Linear => 16 * a + r as i64 * (b - a),
    };
    Rational::new(scaled.into(), 16.into())
}

#[test]
fn unsorted_repeated_requests_all_rules_and_rounding_modes() {
    let numerators: Vec<_> = (0..20).map(|i| i * 7 % 17).collect();
    let qs: Vec<_> = numerators.iter().map(|&i| f(i as i64).ldexp(-4)).collect();
    for n in [1, 2, 3, 4, 5, 8, 17, 64, 95, 171] {
        let mut data: Vec<_> = (0..n).map(|i| (i * 41 + n * 5) % 67 - 30).collect();
        let xs: Vec<_> = data.iter().copied().map(f).collect();
        let saved = xs.clone();
        data.sort_unstable();
        for method in [
            Method::Linear,
            Method::Lower,
            Method::Higher,
            Method::Nearest,
            Method::Midpoint,
            Method::InvertedCdf,
        ] {
            for mode in [
                Nearest,
                TowardNegative,
                TowardPositive,
                TowardZero,
                AwayFromZero,
            ] {
                for p in [1, 3, 97] {
                    let got = checked_quantiles(&xs, &qs, method, p, mode).unwrap();
                    assert_eq!(got.len(), qs.len());
                    for ((v, q), &i) in got.iter().zip(&qs).zip(&numerators) {
                        let expected = Float::from_rational(&reference(&data, i, method), p, mode);
                        assert_eq!(v.precision(), p);
                        assert_eq!(v, &expected, "n={n} i={i} method={method:?} mode={mode:?}");
                        assert_eq!(checked_quantile(&xs, q, method, p, mode).unwrap(), expected);
                    }
                }
            }
        }
        assert_eq!(median(&xs, 5), quantile(&xs, &f(1).ldexp(-1), 5));
        assert_eq!(xs, saved);
    }
}

#[test]
fn exact_positions_at_extreme_scales() {
    let q = Float::from_int_exp(&Int::ONE, -(1 << 42), 67, Nearest);
    let xs = [f(-1), Float::from_int_exp(&Int::ONE, 1 << 42, 67, Nearest)];
    let qs = [q.clone(), f(0), f(1)];
    assert_eq!(quantiles(&xs, &qs, 100).unwrap()[0], q);
    assert_eq!(quantile_with(&xs, &q, Method::Higher, 1).unwrap(), xs[1]);
    assert_eq!(quantile_with(&xs, &q, Method::Nearest, 1).unwrap(), xs[0]);
    let h = Float::from_int_exp(&Int::ONE, -1, 4097, Nearest);
    let xs = [0, 8, 16, 24].map(f);
    for method in [Method::InvertedCdf, Method::Nearest] {
        let qs = [h.next_up(), h.clone(), h.next_down()];
        let tie = if method == Method::Nearest { 16 } else { 8 };
        assert_eq!(
            quantiles_with(&xs, &qs, method, 2).unwrap(),
            [16, tie, 8].map(f)
        );
    }
}

#[test]
fn signed_zero_order_and_validation() {
    let xs = [Float::zero(4), Float::neg_zero(8)];
    let qs = [f(1), f(0), f(1).ldexp(-1)];
    let out = quantiles(&xs, &qs, 6).unwrap();
    assert!(!out[0].is_sign_negative());
    assert!(out[1].is_sign_negative());
    assert!(!out[2].is_sign_negative());
    assert_eq!(quantiles(&xs, &[], 6).unwrap(), []);
    assert_eq!(quantiles(&[], &qs, 6), Err(Error::Domain));
    assert_eq!(quantiles(&xs, &qs, 0), Err(Error::Domain));
    assert_eq!(quantiles(&xs, &qs, 1 << 30), Err(Error::ResourceLimit));
    assert_eq!(median(&[], 5), Err(Error::Domain));
    for q in [f(-1), f(1).next_up(), Float::nan(9), Float::infinity(4)] {
        assert_eq!(quantiles(&xs[..1], &[f(1), q], 6), Err(Error::Domain));
    }
    assert_eq!(quantiles(&[Float::nan(7)], &[], 6), Err(Error::Domain));
}

#[test]
fn prefix_collisions_preserve_the_full_order() {
    let mut xs = vec![f(0)];
    for exponent in [-70_000, -32768, -32767, -4, 0, 32766, 32767, 80_000] {
        for p in [1, 47, 48, 49, 65, 128, 513, 1025] {
            let x = Float::from_int_exp(&Int::ONE, exponent, p, Nearest);
            xs.extend([x.next_up(), -x.clone(), x.next_down(), -x.next_up()]);
        }
    }
    // Request every rank with an exactly representable probability.
    let qs: Vec<_> = (0..=256).map(|i| f(i).ldexp(-8)).collect();
    let got = quantiles(&xs, &qs, 1025).unwrap();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(got, xs);
}

#[test]
fn sorted_reversed_and_constant_columns() {
    let qs = [f(1), f(3).ldexp(-2), f(1).ldexp(-1), f(1).ldexp(-2), f(0)];
    for step in [0, 1, -1] {
        let xs: Vec<_> = (-128..=128).map(|i| f(i * step)).collect();
        let expected = [128, 64, 0, -64, -128].map(|v| f(v * step.abs()));
        assert_eq!(quantiles(&xs, &qs, 80).unwrap(), expected);
        assert_eq!(median(&xs, 80).unwrap(), f(0));
    }
}

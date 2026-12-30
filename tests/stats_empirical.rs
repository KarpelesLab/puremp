//! Empirical probabilities and robust statistics with exact reference values.
#![cfg(feature = "stats")]

use puremp::{
    Error, Float, Int, Rational,
    RoundingMode::*,
    stats::{Empirical, QuantileMethod, quantiles_with},
};

fn f(i: i64) -> Float {
    Float::from_int(&Int::from(i), 97, Nearest)
}

fn ratio(n: i64, d: i64) -> Rational {
    Rational::new(Int::from(n), Int::from(d))
}

#[test]
fn sorted_sample_and_probability_mass() {
    let xs = [12, 2, 3, 12, 5, 2, 0].map(f);
    let e = Empirical::new(&xs).unwrap();
    assert_eq!(e, Empirical::from_vec(xs.to_vec()).unwrap());
    assert_eq!(e.min(), &f(0));
    assert_eq!(e.max(), &f(12));
    assert_eq!(e.equal_range(&f(2)).unwrap(), 1..3);
    assert_eq!(e.equal_range(&f(4)).unwrap(), 4..4);
    assert_eq!(e.equal_range(&f(13)).unwrap(), 7..7);
    for x in -1..=14 {
        let v = f(x);
        let n = |pred: fn(&Float, &Float) -> bool| xs.iter().filter(|a| pred(a, &v)).count() as i64;
        for mode in [
            Nearest,
            TowardPositive,
            TowardNegative,
            TowardZero,
            AwayFromZero,
        ] {
            for p in [1, 9, 123] {
                let r = |m| Float::from_rational(&ratio(m, 7), p, mode);
                assert_eq!(e.checked_pmf(&v, p, mode).unwrap(), r(n(|a, b| a == b)));
                assert_eq!(e.checked_cdf(&v, p, mode).unwrap(), r(n(|a, b| a <= b)));
                assert_eq!(e.checked_sf(&v, p, mode).unwrap(), r(n(|a, b| a > b)));
            }
        }
    }
    assert_eq!(e.cdf(&f(5), 1).unwrap(), f(1).ldexp(-1));
    assert_eq!(e.sf(&f(5), 1).unwrap(), f(1).ldexp(-2));
    assert_eq!(e.into_vec(), [0, 2, 2, 3, 5, 12, 12].map(f));
}

#[test]
fn inverse_right_continuous_steps_and_interpolation() {
    let xs = [0, 2, 4, 4, 6, 8, 10, 10].map(f);
    let e = Empirical::new(&xs).unwrap();
    let qs = [
        f(0),
        f(1),
        f(3).ldexp(-3),
        f(1).ldexp(-1),
        f(1).ldexp(-1).next_up(),
        f(1).ldexp(-1).next_down(),
        f(1).ldexp(-5000),
    ];
    assert_eq!(e.quantiles(&qs, 90).unwrap(), [0, 10, 4, 4, 6, 4, 0].map(f));
    assert_eq!(e.isf(&qs[6], 6).unwrap(), f(10));
    for i in 0..=64 {
        let q = f(i).ldexp(-6);
        assert_eq!(e.isf(&q, 90), e.quantile(&(f(1) - &q), 90));
    }
    for method in [
        QuantileMethod::Linear,
        QuantileMethod::Lower,
        QuantileMethod::Higher,
        QuantileMethod::Nearest,
        QuantileMethod::Midpoint,
        QuantileMethod::InvertedCdf,
    ] {
        assert_eq!(
            e.quantiles_with(&qs, method, 91),
            quantiles_with(&xs, &qs, method, 91)
        );
    }
    assert_eq!(
        e.five_number_summary(70).unwrap(),
        [f(0), f(7).ldexp(-1), f(5), f(17).ldexp(-1), f(10)]
    );
    assert_eq!(e.trimmed_mean(2, 80).unwrap(), f(11).ldexp(-1));
    assert_eq!(e.trimmed_mean(4, 80), Err(Error::Domain));
}

fn median(xs: &[Rational]) -> Rational {
    let n = xs.len();
    (&xs[n / 2] + &xs[(n - 1) / 2]) / Rational::from(2)
}

#[test]
fn unrounded_median_deviations_and_quartile_differences() {
    for n in 1..=51 {
        let offset = Int::ONE.mul_2k(401);
        let xs: Vec<_> = (0..n)
            .map(|i| {
                let v = (i * i * 31 - i * 11 + 47 * n) % 37;
                Float::from_int_exp(&(&offset + Int::from(v as i64)), -301, 420, Nearest)
            })
            .collect();
        let e = Empirical::new(&xs).unwrap();
        let mut x: Vec<_> = xs.iter().map(|v| v.to_rational().unwrap()).collect();
        x.sort_unstable();
        let c = median(&x);
        let mut ds: Vec<_> = x.iter().map(|v| (v - &c).abs()).collect();
        ds.sort_unstable();
        let mad = median(&ds);
        let q = |j: usize| {
            let pos = (x.len() - 1) * j;
            let i = pos / 4;
            &x[i] + &((&x[pos.div_ceil(4)] - &x[i]) * ratio((pos % 4) as i64, 4))
        };
        let iqr = q(3) - q(1);
        for p in [1, 3, 53, 512] {
            let rounded = |v: &Rational| Float::from_rational(v, p, Nearest);
            assert_eq!(
                e.median_absolute_deviation(p).unwrap(),
                rounded(&mad),
                "n={n}"
            );
            assert_eq!(e.interquartile_range(p).unwrap(), rounded(&iqr));
            assert_eq!(e.median(p).unwrap(), rounded(&c));
        }
    }
}

#[test]
fn extreme_gaps_signed_zeros_and_invalid_queries() {
    let gap = Float::from_int_exp(&Int::ONE, 1 << 45, 64, Nearest);
    let e = Empirical::new(&[gap.neg(), f(1), f(2), gap]).unwrap();
    assert_eq!(e.median_absolute_deviation(1).unwrap(), e.max().ldexp(-1));
    assert!(matches!(Empirical::new(&[]), Err(Error::Domain)));
    assert!(matches!(
        Empirical::from_vec(vec![Float::nan(1)]),
        Err(Error::Domain)
    ));
    let z = Empirical::new(&[Float::zero(3), Float::neg_zero(9), f(2)]).unwrap();
    assert!(z.min().is_sign_negative());
    assert_eq!(z.equal_range(&f(0)).unwrap(), 0..2);
    assert_eq!(z.pmf(&f(0), 90), z.cdf(&f(0), 90));
    assert!(!z.median_absolute_deviation(12).unwrap().is_sign_negative());
    assert_eq!(z.quantiles(&[], 0), Err(Error::Domain));
    assert_eq!(z.quantile(&f(2), 9), Err(Error::Domain));
    assert_eq!(z.isf(&f(-1), 9), Err(Error::Domain));
    assert_eq!(z.cdf(&Float::infinity(3), 9), Err(Error::Domain));
    assert_eq!(z.trimmed_mean(usize::MAX, 9), Err(Error::Domain));
}

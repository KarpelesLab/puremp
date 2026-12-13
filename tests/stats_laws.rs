//! Extended probability laws tested against exact integer and rational identities.
#![cfg(feature = "stats")]
use puremp::{Error, Float, Int, Rational, RoundingMode::*, SeedRng, stats::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}
#[test]
fn pareto_and_geometric() {
    let pareto = Pareto::new(f(2.), f(3.)).unwrap();
    let g = Geometric::new(f(0.5)).unwrap();
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(pareto.checked_pdf(&f(2.), 96, m), Ok(f(1.5)));
        assert_eq!(pareto.checked_sf(&f(4.), 96, m), Ok(f(0.125)));
        assert_eq!(pareto.checked_isf(&f(0.125), 96, m), Ok(f(4.)));
        assert_eq!(pareto.checked_quantile(&f(0.875), 96, m), Ok(f(4.)));
        assert_eq!(
            pareto.checked_logsf(&f(4.), 96, m),
            f(0.125).checked_ln(96, m)
        );
        assert_eq!(g.checked_cdf(2, 96, m), Ok(f(0.875)));
        assert_eq!(g.checked_sf(2, 96, m), Ok(f(0.125)));
        assert_eq!(g.checked_logpmf(2, 96, m), f(0.125).checked_ln(96, m));
    }
    assert_eq!(pareto.sf(&f(1.), 96), Ok(f(1.)));
    assert!(pareto.quantile(&f(1.), 96).unwrap().is_infinite());
    assert_eq!(g.quantile(&f(0.875)), Ok(2));
    assert_eq!(g.isf(&f(0.125)), Ok(2));
    assert_eq!(g.quantile(&f(1.)), Err(Error::Overflow));
    assert!(Geometric::new(f(0.)).is_err());
    let tiny = Float::from_int_exp(&Int::ONE, -6000, 96, Nearest);
    assert_eq!(Geometric::new(tiny.clone()).unwrap().cdf(0, 96), Ok(tiny));
    let mut rng = SeedRng::new(31);
    assert!(g.sample(96, &mut rng).unwrap() < 80);
    assert!(pareto.sample(96, &mut rng).unwrap() >= f(2.));
}

#[test]
fn hypergeometric_support_and_complements() {
    for n in 0..=9 {
        for s in 0..=n {
            for d in 0..=n {
                let law = Hypergeometric::new(n, s, d).unwrap();
                let den = Int::binomial(n, d);
                let mut acc = Int::ZERO;
                let mut median = None;
                for k in 0..=n {
                    let term = if k > d {
                        Int::ZERO
                    } else {
                        Int::binomial(s, k).mul(&Int::binomial(n - s, d - k))
                    };
                    acc += &term;
                    let val =
                        |x| Float::from_rational(&Rational::new(x, den.clone()), 8, TowardNegative);
                    assert_eq!(law.checked_pmf(k, 8, TowardNegative), Ok(val(term)));
                    assert_eq!(law.checked_cdf(k, 8, TowardNegative), Ok(val(acc.clone())));
                    assert_eq!(law.checked_sf(k, 8, TowardNegative), Ok(val(&den - &acc)));
                    if median.is_none() && acc.mul_u64(2) >= den {
                        median = Some(k);
                    }
                }
                assert_eq!(law.quantile(&f(0.5)).unwrap(), median.unwrap());
                assert_eq!(law.isf(&f(0.5)).unwrap(), median.unwrap());
                let v = law.sample(32, &mut SeedRng::new(122)).unwrap();
                assert!(v <= s.min(d) && v >= d.saturating_sub(n - s));
            }
        }
    }
    let max = u64::MAX;
    let d = Hypergeometric::new(max, max - 1, max - 2).unwrap();
    assert_eq!(d.quantile(&f(0.5)), Ok(max - 3));
    assert_eq!(d.logpmf(0, 96), Ok(Float::neg_infinity(96)));
    assert!(Hypergeometric::new(7, 8, 3).is_err());
}

#[test]
fn multinomial_exact_weights() {
    let law = Multinomial::new(4, vec![f(0.25), f(0.5), f(0.25)]).unwrap();
    assert_eq!(law.pmf(&[1, 2, 1], 96), Ok(f(0.1875)));
    assert_eq!(
        law.logpmf(&[1, 2, 1], 96),
        f(0.1875).checked_ln(96, Nearest)
    );
    assert_eq!(law.pmf(&[1, 1, 1], 96), Ok(f(0.)));
    assert!(law.pmf(&[1, 1], 96).is_err());
    let law = Multinomial::fit_mle(&[1, 2, 0]).unwrap();
    assert_eq!(law.pmf(&[1, 2, 0], 96), Ok(f(4.) / f(9.)));
    assert_eq!(law.pmf(&[1, 1, 1], 96), Ok(f(0.)));
    assert_eq!(law.probabilities(96).unwrap()[0], f(1.) / f(3.));
    let draw = law.sample(96, &mut SeedRng::new(1)).unwrap();
    assert_eq!(draw[2], 0);
    assert_eq!(draw.iter().sum::<u64>(), 3);
    assert!(Multinomial::new(1, vec![f(1.), f(0.001)]).is_err());
    assert!(Multinomial::from_weights(5, &[f(0.), f(0.)]).is_err());
}

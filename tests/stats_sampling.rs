//! Finite resolution sampling on all supported univariate laws.
#![cfg(feature = "stats")]

use puremp::{Error, Float, RoundingMode::Nearest, SeedRng, stats::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 70, Nearest)
}

#[test]
fn continuous_draws_are_reproducible() {
    let mut a = SeedRng::new(71);
    let mut b = a.clone();
    macro_rules! pair {
        ($law:expr, $positive:expr) => {{
            let law = $law.unwrap();
            let v = law.sample(47, &mut a).unwrap();
            assert_eq!(v.precision(), 47);
            assert_eq!(v, law.sample(47, &mut b).unwrap());
            assert!(v.is_finite());
            if $positive {
                assert!(v > f(0.));
            }
            assert_eq!(law.sample(0, &mut a), Err(Error::Domain));
        }};
    }
    pair!(Uniform::new(f(1.), f(5.)), true);
    pair!(Normal::standard(64), false);
    pair!(Exponential::new(f(2.)), true);
    pair!(Gamma::new(f(2.5), f(3.)), true);
    pair!(Gamma::new(f(0.25), f(3.)), true);
    pair!(Beta::new(f(0.5), f(1.)), true);
    pair!(LogNormal::new(f(-1.), f(3.)), true);
    pair!(Weibull::new(f(0.5), f(3.)), true);
    pair!(Cauchy::new(f(1.), f(3.)), false);
    pair!(Logistic::new(f(1.), f(3.)), false);
    pair!(ChiSquared::new(f(1.5)), true);
    pair!(StudentT::new(f(8.)), false);
    pair!(FisherF::new(f(3.), f(7.)), true);
}

#[test]
fn discrete_support_and_atoms() {
    let mut rng = SeedRng::new(19);
    assert_eq!(Poisson::new(f(0.)).unwrap().sample(40, &mut rng), Ok(0));
    assert_eq!(
        NegativeBinomial::new(f(1.2), f(1.))
            .unwrap()
            .sample(40, &mut rng),
        Ok(0)
    );
    for n in [0, 1, 64, 65, 256] {
        assert_eq!(Binomial::new(n, f(1.)).unwrap().sample(40, &mut rng), Ok(n));
        assert_eq!(Binomial::new(n, f(0.)).unwrap().sample(40, &mut rng), Ok(0));
        assert!(
            Binomial::new(n, f(0.5))
                .unwrap()
                .sample(40, &mut rng)
                .unwrap()
                <= n
        );
    }
    assert!(Poisson::new(f(4.)).unwrap().sample(40, &mut rng).unwrap() < 64);
    assert!(
        NegativeBinomial::new(f(1.5), f(0.5))
            .unwrap()
            .sample(40, &mut rng)
            .unwrap()
            < 64
    );
}

#[test]
fn seeded_gamma_moments() {
    let mut rng = SeedRng::new(72);
    for k in [0.5, 2.5] {
        let law = Gamma::new(f(k), f(3.)).unwrap();
        let mut first = 0.;
        let mut second = 0.;
        for _ in 0..256 {
            let x = law.sample(32, &mut rng).unwrap().to_f64();
            first += x / 256.;
            second += x * x / 256.;
        }
        assert!((first - 3. * k).abs() < 0.5 * k.sqrt(), "{k} {first}");
        assert!(
            (second - first * first - 9. * k).abs() < 4.5 * k,
            "{k} {second}"
        );
    }
}

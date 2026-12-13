//! Likelihood equations, independent 65-digit mpmath solutions and exact counts.
#![cfg(feature = "stats")]
use puremp::{Error, Float, RoundingMode::Nearest, stats::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 80, Nearest)
}
fn reference(x: &str) -> Float {
    Float::eval(x, 80, Nearest).unwrap()
}

#[test]
fn continuous_profiles() {
    let xs = [1., 2., 3., 4., 9.].map(f);
    let law = ChiSquared::fit_mle(&xs, 80).unwrap();
    assert_eq!(
        *law.df(),
        reference("3.87572270478587547465674916211884751507836262935778")
    );
    let law = StudentT::fit_mle(&xs, 80).unwrap();
    assert_eq!(
        *law.df(),
        reference("0.75207705447787305099334450684707440219618377935510")
    );
    let law = Weibull::fit_mle(&xs, 80).unwrap();
    assert_eq!(
        *law.shape(),
        reference("1.459998672487546242316379615615911730544945131348657")
    );
    assert_eq!(
        *law.scale(),
        reference("4.227164091902503485475329903226819233939236645481642")
    );
    let law = Pareto::fit_mle(&[f(1.), f(2.), f(4.)], 80).unwrap();
    assert_eq!(*law.minimum(), f(1.));
    assert_eq!(
        *law.shape(),
        Float::eval("1/ln(2)", 180, Nearest)
            .unwrap()
            .round(80, Nearest)
    );
    assert_eq!(
        StudentT::fit_mle(&[f(1.), f(0.)], 80),
        Err(Error::NoConvergence)
    );
    assert!(ChiSquared::fit_mle(&[f(1.), f(0.)], 80).is_err());
    assert!(Weibull::fit_mle(&[f(2.), f(2.)], 80).is_err());
}

#[test]
fn counts() {
    assert_eq!(
        Geometric::fit_mle(&[0, 1, 2], 80).unwrap().probability(),
        &f(0.5)
    );
    for n in 1..16 {
        for d in 1..=n {
            for k in 0..=d {
                let fit = Hypergeometric::fit_mle(n, d, &[k]).unwrap();
                assert_eq!(fit.successes(), (k * (n + 1) / d).min(n));
            }
        }
    }
    assert_eq!(
        Hypergeometric::fit_mle(10, 5, &[0, 5]).unwrap().successes(),
        5
    );
    assert!(Hypergeometric::fit_mle(10, 6, &[0, 6]).is_err());
}

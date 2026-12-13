//! Two-parameter likelihood roots checked with mpmath at 65 decimal digits.
#![cfg(feature = "stats")]
use puremp::{Error, Float, RoundingMode::Nearest, stats::*};
fn f(x: f64) -> Float {
    Float::from_f64(x, 80, Nearest)
}
fn r(x: &str) -> Float {
    Float::eval(x, 80, Nearest).unwrap()
}

#[test]
fn joint_likelihood() {
    let xs = [1., 2., 3., 4., 9.].map(f);
    let c = Cauchy::fit_mle(&xs, 80).unwrap();
    assert_eq!(
        *c.location(),
        r("2.7125371985918412023165117784062890117528242074416159023693290721")
    );
    assert_eq!(
        *c.scale(),
        r("1.1885029261672151417471422495287976670802959690926505134208600545")
    );
    let d = Logistic::fit_mle(&xs, 80).unwrap();
    assert_eq!(
        *d.location(),
        r("3.3366421994639230544100145115998604790030518830847218141742306365")
    );
    assert_eq!(
        *d.scale(),
        r("1.5257464484920892086331708121560915375438995924957101004822440707")
    );
    let b = Beta::fit_mle(&xs.map(|x| x / f(16.)), 80).unwrap();
    assert_eq!(
        *b.alpha(),
        r("1.5330209177973458340942663912797922677332486793732287354587454392")
    );
    assert_eq!(
        *b.beta(),
        r("4.7982111807530371873029816945779649613241900674009987643520455575")
    );
    let law = FisherF::fit_mle(&[0.125, 0.5, 1., 2., 8.].map(f), 80).unwrap();
    let df = r("2.7939099604155224881188905004299718336123947619316953552687722211");
    assert_eq!(law.df(), (&df, &df));
    let law = FisherF::fit_mle(&[0.125, 0.5, 1., 2., 8., 2.].map(f), 80).unwrap();
    assert_eq!(
        law.df(),
        (
            &r("3.1849524000884036582517573389507146175339964093139412973272222085"),
            &r("3.0753615223607470386402832822291689408033623394193714351382640182")
        )
    );
}
#[test]
fn invalid_and_degenerate_samples() {
    assert_eq!(
        Cauchy::fit_mle(&[1., 1., 2., 3.].map(f), 64),
        Err(Error::Domain)
    );
    assert_eq!(
        Cauchy::fit_mle(&[1., 1., 3., 3.].map(f), 64),
        Cauchy::new(f(2.), f(1.))
    );
    assert!(Beta::fit_mle(&[0., 0.25, 0.75].map(f), 64).is_err());
    assert!(FisherF::fit_mle(&[0., 1., 2.].map(f), 64).is_err());
    assert!(Logistic::fit_mle(&[1., 1.].map(f), 64).is_err());
}

#[test]
fn asymmetric_f_information() {
    let xs = [
        3.5625, 3.4375, 1.3125, 2.28125, 0.28125, 2.75, 4.4375, 3.15625, 0.53125, 1.4375,
    ]
    .map(f);
    let law = FisherF::fit_mle(&xs, 80).unwrap();
    assert_eq!(
        law.df(),
        (
            &r("17.971594251550910860248180281768641117478346261639271990538893972"),
            &r("2.8608532058464135110561177415900988570662786459630908207774639738")
        )
    );
}

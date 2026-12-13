//! Reference values evaluated independently at 100 decimal digits.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, Rational, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 128, Nearest)
}

#[test]
fn directed_tails() {
    let a = f(2.5);
    let b = f(3.25);
    let x = f(0.875);
    for p in [1, 19, 53, 113] {
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            for (value, decimal) in [
                (
                    a.checked_gamma_p(&x, p, m),
                    "0.1174586259008540601548997089845622183883671303830208794361897319204506",
                ),
                (
                    a.checked_gamma_q(&x, p, m),
                    "0.8825413740991459398451002910154377816116328696169791205638102680795494",
                ),
                (
                    a.checked_lower_incomplete_gamma(&x, p, m),
                    "0.1561424953500293741304949446700630430107289787349714355668520104607635",
                ),
                (
                    a.checked_upper_incomplete_gamma(&x, p, m),
                    "1.17319789282910764634313066783579584408743311335681891059350383192892",
                ),
                (
                    a.checked_regularized_beta(&b, &x, p, m),
                    "0.9928530530663179597376751544642666498202262007553773018226472883692437",
                ),
                (
                    a.checked_regularized_beta_complement(&b, &x, p, m),
                    "0.007146946933682040262324845535733350179773799244622698177352711630756261",
                ),
                (
                    a.checked_incomplete_beta(&b, &x, p, m),
                    "0.04270651288740178671186125697283058212764875995420949623404325978386361",
                ),
            ] {
                let r = decimal.parse::<Rational>().unwrap();
                assert_eq!(value, Ok(Float::from_rational(&r, p, m)));
            }
        }
    }
}

#[test]
fn exact_small_tails_and_endpoints() {
    let (zero, one) = (f(0.), f(1.));
    let tiny = Float::from_int_exp(&Int::ONE, -1000, 128, Nearest);
    assert_eq!(
        one.checked_regularized_beta_complement(&f(1000.), &f(0.5), 128, Nearest),
        Ok(tiny)
    );
    assert_eq!(
        f(3.).checked_regularized_beta(&f(2.), &f(0.5), 128, TowardPositive),
        Ok(f(0.3125))
    );
    assert_eq!(
        f(0.25).checked_regularized_beta(&f(0.25), &f(0.5), 53, TowardNegative),
        Ok(f(0.5))
    );
    assert_eq!(
        f(2.).checked_incomplete_beta(&f(3.), &one, 128, Nearest),
        Ok(&one / f(12.))
    );
    assert_eq!(
        f(3.).checked_upper_incomplete_gamma(&zero, 128, Nearest),
        Ok(f(2.))
    );
    assert_eq!(
        f(2.).checked_gamma_p(&zero, 128, TowardPositive),
        Ok(zero.clone())
    );
    assert_eq!(
        f(-2.).checked_gamma_p(&one, 128, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        one.checked_regularized_beta(&one, &one.next_up(), 128, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        one.checked_gamma_q(&f(1000.), 128, Nearest),
        Ok(f(-1000.).exp(128, Nearest))
    );
    assert_eq!(
        one.checked_gamma_p(&f(1000.), 128, TowardNegative),
        Ok(one.next_down())
    );
    for m in [Nearest, TowardPositive, TowardNegative] {
        let root = f(4096.).checked_sqrt(128, Nearest).unwrap();
        assert_eq!(
            f(0.5).checked_gamma_q(&f(4096.), 128, m),
            root.checked_erfc(128, m)
        );
    }
}

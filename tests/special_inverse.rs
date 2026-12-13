//! Directed checks against independent 80-digit mpmath roots.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, Rational, RoundingMode::*};

fn f(x: f64) -> Float {
    Float::from_f64(x, 56, Nearest)
}

#[test]
fn inverse_tail_rounding() {
    for mode in [Nearest, TowardPositive, TowardNegative] {
        let reference = |s: &str| Float::from_rational(&s.parse::<Rational>().unwrap(), 64, mode);
        let g = reference("2.69263452888969577075376537782014664319029006965310492517660612");
        let b = reference("0.40284992161448399221804370769874437612998349944614980515509624");
        assert_eq!(f(2.).checked_gamma_p_inv(&f(0.75), 64, mode), Ok(g.clone()));
        assert_eq!(f(2.).checked_gamma_q_inv(&f(0.25), 64, mode), Ok(g));
        assert_eq!(
            f(0.5).checked_regularized_beta_inv(&f(1.5), &f(0.75), 64, mode),
            Ok(b.clone())
        );
        assert_eq!(
            f(0.5).checked_regularized_beta_complement_inv(&f(1.5), &f(0.25), 64, mode),
            Ok(b)
        );
    }
}

#[test]
fn tiny_probabilities_endpoints_and_ties() {
    let t = Float::from_int_exp(&Int::ONE, -1000, 1, Nearest);
    assert_eq!(
        f(1.).checked_gamma_p_inv(&t, 53, TowardPositive),
        Ok(t.round(53, Nearest).next_up())
    );
    assert_eq!(
        f(1.).checked_gamma_q_inv(&t, 53, Nearest),
        Ok(-t.ln(53, Nearest))
    );
    assert_eq!(
        f(2.).checked_regularized_beta_inv(&f(1.), &t, 28, Nearest),
        Ok(Float::from_int_exp(&Int::ONE, -500, 28, Nearest))
    );
    assert_eq!(
        f(1.).checked_regularized_beta_complement_inv(&f(1.), &t, 28, TowardZero),
        Ok(f(1.).round(28, Nearest).next_down())
    );
    assert_eq!(
        f(2.).checked_regularized_beta_inv(&f(1.), &f(0.390625), 2, Nearest),
        Ok(f(0.5))
    );
    assert_eq!(f(2.).checked_gamma_p_inv(&f(0.), 2, Nearest), Ok(f(0.)));
    assert_eq!(
        f(2.).checked_gamma_q_inv(&f(0.), 2, Nearest),
        Ok(Float::infinity(2))
    );
    assert_eq!(
        f(2.).checked_regularized_beta_inv(&f(1.), &f(1.), 2, Nearest),
        Ok(f(1.))
    );
    assert_eq!(
        f(0.).checked_gamma_p_inv(&f(1.), 2, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        f(2.).checked_gamma_q_inv(&f(-1.), 2, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        f(2.).checked_regularized_beta_inv(&f(1.), &f(2.), 2, Nearest),
        Err(Error::Domain)
    );
}

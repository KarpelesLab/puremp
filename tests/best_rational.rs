//! Certified rational approximations and named constant evaluation.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, Rational, RationalApproximation, RealFunction, RoundingMode::*};

#[test]
fn pi_boundaries_and_large_denominators() {
    for (n, expected) in [
        (1, "3"),
        (6, "19/6"),
        (7, "22/7"),
        (112, "333/106"),
        (113, "355/113"),
        (314, "355/113"),
        (16603, "355/113"),
        (16604, "52163/16604"),
    ] {
        assert_eq!(
            Rational::best_pi(&Int::from(n)).unwrap().to_string(),
            expected
        );
    }
    // Python Fraction.limit_denominator on an independent 350-digit prefix.
    let limit = Int::ONE.mul_2k(512).sub(&Int::ONE);
    assert_eq!(
        Rational::best_pi(&limit).unwrap().to_string(),
        concat!(
            "38291490171602308819296695247767106489224676700031800269011209580355091107811427685703712870386046189526857877306978471696227192459548537844462821873951363/",
            "12188559878330470050427739112505395923692191232994444404838701154001603509545999130606287680852647115475874468091052345541044166117690254761697482906031161"
        )
    );
}

#[test]
fn interval_contains_finer_directed_bounds() {
    for (name, expected) in [
        ("pi", "355/113"),
        ("pi_machin", "355/113"),
        ("pi_chudnovsky", "355/113"),
        ("golden_ratio", "377/233"),
        ("e", "685/252"),
        ("ln2", "192/277"),
        ("khinchin", "572/213"),
        ("glaisher", "168/131"),
        ("apery", "351/292"),
        ("euler_gamma", "157/272"),
        ("catalan", "109/119"),
        ("inv_pi", "99/311"),
        ("tau", "710/113"),
        ("sqrt_pi", "296/167"),
    ] {
        let a = RationalApproximation::for_constant(name, &Int::from(314)).unwrap();
        assert_eq!(a.value.to_string(), expected, "{name}");
        let err = |m| {
            Float::eval(name, 224, m)
                .unwrap()
                .to_rational()
                .unwrap()
                .sub(&a.value)
        };
        assert!(a.error_lower <= err(TowardNegative) && err(TowardPositive) <= a.error_upper);
        assert!(a.error_upper.is_negative() || a.error_lower.is_positive());
    }
    for m in [
        TowardNegative,
        TowardPositive,
        Nearest,
        AwayFromZero,
        TowardZero,
    ] {
        for name in ["pi_machin", "pi_chudnovsky"] {
            assert_eq!(Float::eval(name, 131, m), Float::checked_pi(131, m));
        }
    }
}

#[test]
fn invalid_inputs_are_fallible() {
    for n in [Int::ZERO, Int::MINUS_ONE] {
        assert_eq!(Rational::best_pi(&n), Err(Error::Domain));
    }
    assert_eq!(
        Rational::best_pi(&Int::ONE.mul_2k(4096)),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        RealFunction::get("sin").unwrap().best_rational(&Int::ONE),
        Err(Error::Domain)
    );
    assert_eq!(
        RationalApproximation::for_constant("?", &Int::ONE),
        Err(Error::Parse)
    );
}

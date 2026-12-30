//! Additional correctly rounded constants and their explicit budgets.
#![cfg(feature = "float")]
use puremp::{Error, Float, Int, RoundingMode::*};

#[test]
fn elementary_and_zeta_identities() {
    let one = Float::from_int(&Int::ONE, 1, Nearest);
    let three = Float::from_int(&Int::from(3), 2, Nearest);
    let five = Float::from_int(&Int::from(5), 3, Nearest);
    for p in [1, 2, 7, 53, 64, 113, 237, 1024] {
        for m in [
            Nearest,
            TowardZero,
            AwayFromZero,
            TowardPositive,
            TowardNegative,
        ] {
            assert_eq!(Float::tau(p, m), Float::pi(p, m).checked_ldexp(1).unwrap());
            assert_eq!(Float::apery(p, m), three.checked_zeta(p, m).unwrap());
            let w = p + 64;
            let pi = Float::pi(w, Nearest);
            assert_eq!(Float::sqrt_pi(p, m), pi.checked_sqrt(p, m).unwrap());
            assert_eq!(Float::inv_pi(p, m), one.checked_div(&pi, p, m).unwrap());
            let phi = five
                .checked_sqrt(w, Nearest)
                .unwrap()
                .add(&one, w, Nearest)
                .checked_ldexp(-1)
                .unwrap();
            assert_eq!(Float::golden_ratio(p, m), phi.round(p, m));
        }
    }
}

#[test]
fn work_limits_and_adjacent_values() {
    for f in [
        Float::checked_tau_with_limit,
        Float::checked_sqrt_pi_with_limit,
        Float::checked_inv_pi_with_limit,
        Float::checked_apery_with_limit,
        Float::checked_golden_ratio_with_limit,
        Float::checked_glaisher_with_limit,
        Float::checked_khinchin_with_limit,
    ] {
        assert_eq!(f(53, Nearest, 52), Err(Error::ResourceLimit));
        assert_eq!(f(0, Nearest, 0), Err(Error::ResourceLimit));
        assert_eq!(f(u64::MAX, Nearest, u64::MAX), Err(Error::ResourceLimit));
        assert_eq!(f(0, Nearest, 64), f(1, Nearest, 64));
        let lo = f(97, TowardNegative, 160).unwrap();
        let hi = f(97, TowardPositive, 160).unwrap();
        assert_eq!(lo.next_up(), hi);
    }
}

// Independent decimal prefixes, truncated from 370-digit mpmath evaluations.
// The two endpoints must round to the same value in the requested mode.
fn check_prefix(f: fn(u64, puremp::RoundingMode) -> Float, digits: &str) {
    use puremp::Rational;
    let a: Int = digits.parse().unwrap();
    let b = Int::from(10).pow(digits.len() as u64 - 1);
    let hi = Rational::new(a.add_u64(1), b.clone());
    let lo = Rational::new(a, b);
    for p in [1, 2, 7, 53, 113, 256, 1024] {
        for mode in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            let expected = Float::from_rational(&lo, p, mode);
            assert_eq!(Float::from_rational(&hi, p, mode), expected);
            assert_eq!(f(p, mode), expected, "p={p} {mode:?}");
        }
    }
}

#[test]
fn glaisher_enclosure() {
    assert_eq!(
        Float::checked_glaisher(32_769, Nearest),
        Err(Error::ResourceLimit)
    );
    check_prefix(
        Float::glaisher,
        "1282427129100622636875342568869791727767688927325001192063740021740406308858\
         8264611297364919582023743942064612039900074893315779136277528040415907257386\
         1727522143343271434397873350679152573668569078765611466864499977849627545181\
         7431239465276128213808180219264516851546143919901083573730703504903888123418\
         8136749781330509377083368222249411587483734806439997883007012",
    );
}

#[test]
fn khinchin_enclosure() {
    assert_eq!(
        Float::checked_khinchin(32_769, Nearest),
        Err(Error::ResourceLimit)
    );
    check_prefix(
        Float::khinchin,
        "2685452001065306445309714835481795693820382293994462953051152345557218859537\
         1520028011411749318476979951534659052880900828976777164109630517925334832596\
         6838185231542133211949962603932852204481940961806866416642893084778806203607\
         3705350103367263357728904990427070272345170262523702354581068631850103237465\
         5803775026442524852869468234189949157306618987207994137235500",
    );
}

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

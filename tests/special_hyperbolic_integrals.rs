//! Hyperbolic and exponential integrals with directed rounding.
#![cfg(feature = "float")]

use puremp::{Error, Float, Int, RoundingMode, RoundingMode::*};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

fn exact(s: &str) -> Float {
    Float::from_exact_string(s).unwrap()
}

#[test]
fn domains_zeros_and_limits() {
    for z in [Float::zero(3), Float::neg_zero(3)] {
        let s = z.checked_shi(53, Nearest).unwrap();
        assert!(s.is_zero() && s.is_sign_negative() == z.is_sign_negative());
        assert_eq!(s.precision(), 53);
        assert_eq!(z.checked_chi(53, Nearest), Err(Error::Domain));
        assert_eq!(z.checked_shi_chi(53, Nearest), Err(Error::Domain));
    }
    let neg = pow2(0).neg();
    assert_eq!(neg.checked_chi(53, Nearest), Err(Error::Domain));
    assert_eq!(neg.checked_shi_chi(53, Nearest), Err(Error::Domain));
    for (x, p, e) in [
        (Float::nan(4), 53, Error::Domain),
        (Float::infinity(4), 53, Error::Domain),
        (pow2(0), 0, Error::Domain),
        (pow2(0), u64::MAX, Error::ResourceLimit),
        (pow2(65537), 53, Error::ResourceLimit),
        (pow2(-65537), 53, Error::ResourceLimit),
        (pow2(63), 53, Error::Overflow),
    ] {
        for f in [
            Float::checked_ei,
            Float::checked_e1,
            Float::checked_shi,
            Float::checked_chi,
        ] {
            assert_eq!(f(&x, p, Nearest), Err(e));
        }
        assert_eq!(x.checked_shi_chi(p, Nearest), Err(e));
    }
}

#[test]
fn independent_series_and_tail_values() {
    // mpmath at 480 bits, rounded to 166 bits before storage.
    for (x, s, c, ei, e1) in [
        (
            pow2(0),
            "24722782166898521824792877365183004903249463230811p-164@165",
            "19592702497728149512083337012895135190753214927445p-164@164",
            "2769717791539166958554763398629883755875167384891p-160@161",
            "20520318676681489250838161409151478849984993213463p-166@164",
        ),
        (
            Float::from_f64(100., 53, Nearest),
            "18223765983922572084117182832484582818728463490169p-27@164",
            "18223765983922572084117182832484582818728463490169p-27@164",
            "18223765983922572084117182832484582818728463490169p-26@164",
            "49175731653125642797849202961387667853307406579827p-316@166",
        ),
        (
            pow2(60),
            "64690603807178490169560050956805524601409115699815p1663314137230540085@166",
            "64690603807178490169560050956805524601409115699815p1663314137230540085@166",
            "64690603807178490169560050956805524601409115699815p1663314137230540086@166",
            "67621898577496361450864368496242252024883006966337p-1663314137230540537@166",
        ),
    ] {
        let (s, c, ei, e1) = (exact(s), exact(c), exact(ei), exact(e1));
        for m in MODES {
            let p = 100;
            assert_eq!(x.checked_shi_chi(p, m), Ok((s.round(p, m), c.round(p, m))));
            assert_eq!(x.checked_shi(p, m), Ok(s.round(p, m)));
            assert_eq!(x.neg().checked_shi(p, m), Ok(s.neg().round(p, m)));
            assert_eq!(x.checked_chi(p, m), Ok(c.round(p, m)));
            assert_eq!(x.checked_ei(p, m), Ok(ei.round(p, m)));
            assert_eq!(x.checked_e1(p, m), Ok(e1.round(p, m)));
            assert_eq!(x.neg().checked_ei(p, m), Ok(e1.neg().round(p, m)));
        }
    }
}

#[test]
fn zeros_of_chi_and_ei() {
    // The arguments are the nearest 128-bit dyadics to both roots.
    let a = exact("178247584439155322669533330017089363757p-128@128");
    let c = exact("-93212780311837868242319393346510189342679110053069p-295@166");
    let b = exact("63378851718136874800947811024894537261p-127@126");
    let e = exact("-76276460097112190509593181315667013650298353950627p-295@166");
    for m in MODES {
        assert_eq!(a.checked_chi(96, m), Ok(c.round(96, m)));
        assert_eq!(a.checked_shi_chi(96, m).unwrap().1, c.round(96, m));
        assert_eq!(b.checked_ei(96, m), Ok(e.round(96, m)));
    }
}

#[test]
fn tiny_shi_strict_tail() {
    let x = pow2(-65536);
    for p in [1, 2, 53, 113] {
        let leading = x.round(p, Nearest);
        for m in MODES {
            let up = matches!(m, TowardPositive | AwayFromZero);
            let down = matches!(m, TowardNegative | AwayFromZero);
            assert_eq!(
                x.checked_shi(p, m),
                Ok(if up {
                    leading.next_up()
                } else {
                    leading.clone()
                })
            );
            assert_eq!(
                x.neg().checked_shi(p, m),
                Ok(if down {
                    leading.neg().next_down()
                } else {
                    leading.neg()
                })
            );
        }
    }
    let x = Float::from_int_exp(&Int::from(3), -4001, 2, Nearest);
    let p = 8192;
    let two_terms = x.add(
        &Float::from_int_exp(&Int::from(3), -12004, 2, Nearest),
        p,
        Nearest,
    );
    assert_eq!(x.checked_shi(p, TowardPositive), Ok(two_terms.next_up()));
    assert_eq!(x.checked_shi(p, TowardNegative), Ok(two_terms));
}

#[test]
fn exponential_scale_is_restored_after_rounding() {
    let near_limit = |offset: i128| {
        let n = (1i128 << 63) + offset;
        let x = Float::from_int(&Int::from_i128(n), 128, Nearest).mul(
            &Float::ln2(256, Nearest),
            256,
            Nearest,
        );
        (x, n)
    };
    // exp(x) overflows at one bit. Dividing by x rescues the integral.
    let (x, n) = near_limit(32);
    assert_eq!(x.checked_exp(1, Nearest), Err(Error::Overflow));
    // E₁ at the opposite edge fits at 16 bits, but the full exponential
    // at the working precision would have too small a stored exponent.
    let (y, k) = near_limit(-96);
    for m in MODES {
        let leading = pow2(0).div(&x, 1, m).checked_ldexp(n).unwrap();
        assert_eq!(x.checked_ei(1, m), Ok(leading.clone()));
        assert_eq!(x.checked_shi(1, m), Ok(leading.ldexp(-1)));
        assert_eq!(
            y.checked_e1(16, m),
            pow2(0).div(&y, 16, m).checked_ldexp(-k)
        );
        assert_eq!(y.checked_e1(64, m), Err(Error::Overflow));
    }
    let (z, _) = near_limit(80);
    assert_eq!(z.checked_ei(1, Nearest), Err(Error::Overflow));
    assert_eq!(z.checked_shi_chi(1, Nearest), Err(Error::Overflow));
    assert!(z.checked_ei(128, Nearest).is_ok());
}

#[test]
fn transitions_between_expansions() {
    let p = 80;
    let w = 768;
    for edge in [96., 260.] {
        let edge = Float::from_f64(edge, 160, Nearest);
        for x in [edge.next_down(), edge.clone(), edge.next_up()] {
            // Higher precision forces the ascending series on both sides.
            for f in [
                Float::checked_shi,
                Float::checked_chi,
                Float::checked_ei,
                Float::checked_e1,
            ] {
                let lo = f(&x, w, TowardNegative).unwrap();
                let hi = f(&x, w, TowardPositive).unwrap();
                for m in MODES {
                    assert_eq!(lo.round(p, m), hi.round(p, m));
                    assert_eq!(f(&x, p, m), Ok(lo.round(p, m)));
                }
            }
        }
    }
}

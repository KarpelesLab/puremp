//! mpmath 1.4.1 stieltjes at 103 decimal digits.
#![cfg(feature = "float")]
use puremp::{Error, Float, Rational, RoundingMode::*};

#[test]
fn laurent_coefficients() {
    let values = [
        (
            0,
            "1/1",
            "0.57721566490153286060651209008240243104215933593992359880576723488486772677766467",
        ),
        (
            1,
            "1/1",
            "-0.072815845483676724860586375874901319137736338334337952599006559741401433571511485",
        ),
        (
            2,
            "1/1",
            "-0.0096903631928723184845303860352125293590658061013407498807013654518507553822804142",
        ),
        (
            3,
            "1/1",
            "0.0020538344203033458661600465427533842857158044454106182454814833369138344921129701",
        ),
        (
            4,
            "1/1",
            "0.0023253700654673000574681701775260680009044694137848509907580409071248410053155219",
        ),
        (
            5,
            "1/1",
            "0.0007933238173010627017533348774444448307315394045848870757342562698231482118017152",
        ),
        (
            8,
            "1/1",
            "-0.0003521233538030395096020521650012087417291805337923503566573315073642817765060653",
        ),
        (
            16,
            "1/1",
            "-0.00019969685830896977470778456320324039191576497403406127985966716255438059474138584",
        ),
        (
            2,
            "1/3",
            "3.6191639096189636298871822161859417032940833514269198071762368700291607640924694",
        ),
        (
            3,
            "1/3",
            "-3.9823947994711618761887403562922223395995165828183690398915189385233814008463247",
        ),
        (
            8,
            "1/3",
            "6.3661305714156424311447412336924107255901555140539082624170695286366262820108599",
        ),
        (
            12,
            "3/4",
            "-0.00019595623284418041161724966441022854614268148844228318707501869632329125524602967",
        ),
        (
            16,
            "11/4",
            "0.0001913337390379028717399692881629538073123146144316087075468725543566578853151939",
        ),
        (
            32,
            "1/1",
            "-0.025703729108420401793487883780349916554084202137092729960405534880733739250929152",
        ),
    ];
    for (p, m) in [
        (7, TowardZero),
        (41, TowardPositive),
        (67, TowardNegative),
        (93, AwayFromZero),
        (129, Nearest),
    ] {
        let batch = Float::checked_stieltjes_constants(32, p, m).unwrap();
        assert_eq!(batch.len(), 33);
        assert_eq!(batch[0], Float::checked_euler_gamma(p, m).unwrap());
        for (n, offset, expected) in values {
            let a = offset.parse::<Rational>().unwrap();
            let reference = Float::from_rational(&expected.parse::<Rational>().unwrap(), p, m);
            assert_eq!(
                Float::checked_generalized_stieltjes_rational(n, &a, p, m),
                Ok(reference.clone()),
                "order={n} offset={a} p={p}"
            );
            if a == Rational::ONE {
                assert_eq!(batch[n as usize], reference);
            }
        }
    }
}

#[test]
fn offsets_and_batches() {
    let p = 103;
    for a in [0.125, 0.75, 2.75, 10000.] {
        let a = Float::from_f64(a, 64, Nearest);
        let b = a
            .checked_generalized_stieltjes_constants(10, p, Nearest)
            .unwrap();
        assert_eq!(b[0], a.checked_digamma(p, Nearest).unwrap().neg());
        assert_eq!(
            a.checked_generalized_stieltjes(10, p, Nearest),
            Ok(b[10].clone())
        );
        #[cfg(feature = "complex")]
        assert_eq!(
            b[1],
            Float::from_f64(1., 64, Nearest)
                .checked_hurwitz_zeta_regularized_derivative(&a, p, Nearest)
                .unwrap()
                .neg()
        );
    }
    let r = "1/3".parse::<Rational>().unwrap();
    let v = Float::checked_generalized_stieltjes_constants_rational(8, &r, p, Nearest).unwrap();
    for (i, x) in v.iter().enumerate() {
        assert_eq!(
            Float::checked_generalized_stieltjes_rational(i as u64, &r, p, Nearest),
            Ok(x.clone())
        );
    }
}

#[test]
fn errors() {
    let r = Float::zero(64);
    assert_eq!(
        r.checked_generalized_stieltjes(0, 64, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(Float::checked_stieltjes(1, 0, Nearest), Err(Error::Domain));
    assert_eq!(
        Float::checked_stieltjes_constants(257, 51, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Float::checked_stieltjes(0, u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Float::checked_generalized_stieltjes_rational(4, &Rational::ZERO, 83, Nearest),
        Err(Error::Domain)
    );
}

#[test]
fn high_orders_and_tiny_offsets() {
    let p = 97;
    let values = Float::checked_stieltjes_constants(128, p, Nearest).unwrap();
    for (j, t) in [
        (
            64,
            "-1303180.7125325198085735782609087776780449483325700671299634214218480295930416415",
        ),
        (
            128,
            "-7131871952276205603520603540.7476934363402171702501335621897947060522083480497111",
        ),
    ] {
        assert_eq!(
            values[j],
            Float::from_rational(&t.parse::<Rational>().unwrap(), p, Nearest)
        );
    }
    let one = Float::from_f64(1., p, Nearest);
    let small = one.checked_ldexp(-12000).unwrap();
    let large = one.checked_ldexp(12000).unwrap();
    assert_eq!(
        small.checked_generalized_stieltjes(0, p, TowardPositive),
        Ok(large.next_up())
    );
    let batch = small
        .checked_generalized_stieltjes_constants(2, p, TowardNegative)
        .unwrap();
    assert_eq!(batch[0], large);
    // 1/a=80 is exactly halfway between the two-bit numbers 64 and 96.
    let a = "1/80".parse::<Rational>().unwrap();
    assert_eq!(
        Float::checked_generalized_stieltjes_rational(0, &a, 2, Nearest),
        Ok(Float::from_f64(96., 2, Nearest))
    );
}

#[test]
fn largest_cauchy_radius() {
    // The last coefficient agrees with mpmath 1.4.1 at 110 and
    // 160 decimal digits. The batch uses radius 32, while individual
    // coefficients through order 255 use radius 16 or smaller.
    let p = 151;
    let m = TowardNegative;
    let a = "1/3".parse::<Rational>().unwrap();
    let batch = Float::checked_generalized_stieltjes_constants_rational(256, &a, p, m).unwrap();
    let reference = "10664735383146867493037504931114689023562493335539851727810137633920786004858579387.975972684"
        .parse::<Rational>().unwrap();
    assert_eq!(batch[256], Float::from_rational(&reference, p, m));
    for n in [0, 127, 255] {
        assert_eq!(
            Float::checked_generalized_stieltjes_rational(n, &a, p, m),
            Ok(batch[n as usize].clone())
        );
    }
}

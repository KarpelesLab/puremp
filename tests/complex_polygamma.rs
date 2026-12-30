//! mpmath 1.4.1 references evaluated at 115 decimal digits.
#![cfg(all(feature = "float", feature = "complex"))]
use puremp::{Complex, Error, Float, Int, Rational, RoundingMode::*};

fn z(x: f64, y: f64) -> Complex<Float> {
    Complex::new(
        Float::from_f64(x, 60, Nearest),
        Float::from_f64(y, 60, Nearest),
    )
}

#[test]
fn independent_values() {
    for (s, n, x, y) in [
        (
            z(0., 1.),
            0,
            "0.09465032062247697727187848272191072247626297176354162323298972411890511475928065",
            "2.07667404746858117413405079475000049044565626640381666557506248439015424791831",
        ),
        (
            z(0.5, -0.75),
            1,
            "0.1741795891101645472699258117326780496160417830697326984365512517608816069390549",
            "1.577971602233103355109073984023016610684686701055042640944791694814254923983633",
        ),
        (
            z(-3.5, 0.125),
            0,
            "1.389351612311152650726735176967909929938813684375288166190624179733924379092642",
            "1.142884485960554187760866895610442918511201496932286553247185579569669260189511",
        ),
        (
            z(-3., 0.125),
            2,
            "-0.07974733963730173923672873376408271932476143264819668018794132402811841809552682",
            "-1022.45908293809136054651229871396486906122288190718364584868860811692834503721",
        ),
        (
            z(1.25, 1.75),
            7,
            "3.218758052794322903834292440610652669945169402047529567250513305678824432675491",
            "-9.603455666108830245749626456574134092152640639225927783777366700001150470227617",
        ),
        (
            z(200., -200.),
            12,
            "0.0000000000000000000001545545665122356321135178408104783006221098274348421283364865184937220023906495",
            "0.000000000000000000000002308801574619396401693361289293657468417384582390817132465094853789556959631311",
        ),
    ] {
        for (p, m) in [
            (13, TowardZero),
            (39, AwayFromZero),
            (102, TowardPositive),
            (103, TowardNegative),
            (157, Nearest),
        ] {
            let f = |a: &str| Float::from_rational(&a.parse::<Rational>().unwrap(), p, m);
            let expected = Complex::new(f(x), f(y));
            assert_eq!(
                s.checked_polygamma(n, p, m),
                Ok(expected.clone()),
                "z={s:?}, n={n}, p={p}"
            );
            if n == 0 {
                assert_eq!(s.checked_digamma(p, m), Ok(expected));
            }
        }
    }
}

#[test]
fn axis_limits() {
    let mut a = z(1.5, -0.);
    for n in [0, 1, 4, 15] {
        let x = a.checked_polygamma(n, 117, Nearest).unwrap();
        assert_eq!(x.re, a.re.checked_polygamma(n, 117, Nearest).unwrap());
        assert!(x.im.is_zero() && x.im.is_sign_negative());
    }
    // The complex step recovers the next derivative far below
    // the unit in the last place of the real component.
    a.im = Float::from_int_exp(&Int::ONE, -15000, 1, Nearest);
    for n in [0, 1, 5] {
        let v = a.checked_polygamma(n, 99, Nearest).unwrap();
        assert_eq!(v.re, a.re.checked_polygamma(n, 99, Nearest).unwrap());
        assert_eq!(
            v.im.checked_ldexp(15000).unwrap(),
            a.re.checked_polygamma(n + 1, 99, Nearest).unwrap()
        );
    }
    let x = z(2., 512.);
    let v = x.checked_polygamma(32, 71, Nearest).unwrap();
    assert_eq!(
        v.conj(),
        x.conj().checked_polygamma(32, 71, Nearest).unwrap()
    );
}

#[test]
fn errors() {
    assert_eq!(z(-2., 0.).checked_digamma(61, Nearest), Err(Error::Domain));
    assert_eq!(
        z(0., -0.).checked_polygamma(3, 61, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(z(2., 1.).checked_digamma(0, Nearest), Err(Error::Domain));
    assert_eq!(
        z(1., 1.).checked_polygamma(u64::MAX, 61, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        z(-1025., 1.).checked_digamma(61, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        z(1., f64::NAN).checked_digamma(61, Nearest),
        Err(Error::Domain)
    );
}

#[test]
fn small_component_on_the_half_line() {
    // mpmath at 10|t|+400 bits through height 64. At the two
    // larger heights use π² sech²(πt)/2 and π³ sech²(πt) tanh(πt).
    for (n, t, e, significand) in [
        (
            1,
            512.,
            -4636,
            "0.56105224593712193574934564460898594953228033833087375899845650394888673290106259",
        ),
        (
            2,
            -1024.,
            -9275,
            "-0.80157972692328668947016145434859745604266400322575211014702392408072326058587232",
        ),
        (
            7,
            64.,
            -559,
            "-0.52481137022111332308429294006701094708511465869789900537362332332099238777233021",
        ),
        (
            9,
            14.125,
            -102,
            "0.69533845714241856170872256467767308023184285805348330913523522641951712540217426",
        ),
        (
            4,
            12.,
            -96,
            "-0.69777665850307176948728673397639823853211449059310335976814197458735838949867644",
        ),
    ] {
        let r = significand.parse::<Rational>().unwrap();
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            let p = 131;
            let a = z(0.5, t).checked_polygamma(n, p, m).unwrap();
            let component = if n % 2 == 0 { a.im } else { a.re };
            assert_eq!(
                component.checked_ldexp(-e).unwrap(),
                Float::from_rational(&r, p, m)
            );
        }
    }
}

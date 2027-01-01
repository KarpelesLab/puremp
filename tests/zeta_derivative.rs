//! Independent mpmath 1.4.1 references at 130 decimal digits.
//! At one use the negative first Stieltjes constant.
#![cfg(all(feature = "float", feature = "complex"))]
use puremp::{
    Complex, Error, Float, Int, Rational,
    RoundingMode::{self, *},
};

fn z(a: f64, b: f64) -> Complex<Float> {
    Complex::new(
        Float::from_f64(a, 64, Nearest),
        Float::from_f64(b, 64, Nearest),
    )
}
fn reference(x: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&x.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn complex_derivatives() {
    for (s, shift, plain, regular) in [
        (
            z(0.5, 3.),
            "1",
            (
                "0.191759884092721366859213225393687110847212738872986944483265379786328867129124",
                "-0.073135728865928932271704972703436099032584460466053998225877349721468021997502",
            ),
            (
                "0.0894954575039704537839758258319632247990023663382900854620820342786590351349678",
                "-0.0380736397497857620744807214251307666731980470255865037043287741188383653137913",
            ),
        ),
        (
            z(-2.25, -1.5),
            "1/3",
            (
                "-0.0635500499875902158689544274308618466557788305675047621551703494012147316279071",
                "-0.0044233169838498841332864385955986843809753041227962282992356186193638550913003",
            ),
            (
                "-0.0129135241101363193787700133915995028128282059393072606679603553500547078325472",
                "-0.0638165353062770108435779317544327117456391946641406661338578672808748604452563",
            ),
        ),
        (
            z(2., 1.),
            "3/4",
            (
                "0.506954217932826434068587217458507140405072051736757297630233921735334279168538",
                "0.65016244353968031594116597973867101731904591621732963318792572413425344228903",
            ),
            (
                "0.506954217932826434068587217458507140405072051736757297630233921735334279168538",
                "0.15016244353968031594116597973867101731904591621732963318792572413425344228903",
            ),
        ),
    ] {
        let a = shift.parse().unwrap();
        for (p, m) in [
            (23, TowardNegative),
            (71, TowardZero),
            (97, AwayFromZero),
            (125, TowardPositive),
            (173, Nearest),
        ] {
            let expected = |(x, y)| Complex::new(reference(x, p, m), reference(y, p, m));
            assert_eq!(
                s.checked_hurwitz_zeta_derivative_rational(&a, p, m),
                Ok(expected(plain))
            );
            assert_eq!(
                s.checked_hurwitz_zeta_regularized_derivative_rational(&a, p, m),
                Ok(expected(regular))
            );
            if shift == "1" {
                assert_eq!(s.checked_zeta_derivative(p, m), Ok(expected(plain)));
                assert_eq!(
                    s.checked_zeta_regularized_derivative(p, m),
                    Ok(expected(regular))
                );
            }
        }
    }
}

#[test]
fn real_values_and_negative_integers() {
    let f = |x| Float::from_f64(x, 63, Nearest);
    let p = 151;
    let close = f(1.).add(
        &Float::from_int_exp(&Int::ONE, -30, 1, Nearest),
        64,
        Nearest,
    );
    for m in [
        Nearest,
        TowardZero,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
    ] {
        let r = |v| Ok(reference(v, p, m));
        assert_eq!(
            f(-2.).checked_zeta_derivative(p, m),
            r("-0.0304484570583932707802515304711547766470004835449739362529718898590378179449369")
        );
        assert_eq!(
            f(0.).checked_hurwitz_zeta_derivative(&f(0.5), p, m),
            r("-0.346573590279972654708616060729088284037750067180127627060340004746696810984847")
        );
        assert_eq!(
            f(0.).checked_hurwitz_zeta_regularized_derivative(&f(0.5), p, m),
            r("0.653426409720027345291383939270911715962249932819872372939659995253303189015153")
        );
        assert_eq!(
            f(1.).checked_zeta_regularized_derivative(p, m),
            r("0.0728158454836767248605863758749013191377363383343379525990065597414014335715115")
        );
        assert_eq!(
            f(1.).checked_hurwitz_zeta_regularized_derivative_rational(
                &"1/3".parse().unwrap(),
                p,
                m
            ),
            r("3.25955751591791019525087458267655925797647220439943004811797486738979370149547")
        );
        assert_eq!(
            close.checked_zeta_regularized_derivative(p, m),
            r("0.0728158454746518708619507507208702228212220700245504152802638804259022185196662")
        );
        assert_eq!(
            close.checked_zeta_derivative(p, m),
            r("-1152921504606846975.92718415452534812913804924927912977717877792997544958471974")
        );
    }
}

#[test]
fn tiny_step_at_one() {
    let p = 91;
    let power = |n| Float::from_int_exp(&Int::ONE, n, p, Nearest);
    let s = Complex::new(power(0), power(-12000));
    let d = s.checked_zeta_derivative(p, TowardPositive).unwrap();
    // ζ′(1+it) = 1/t² − γ₁ + i γ₂ t + O(t²).
    assert_eq!(d.re, power(24000).next_up());
    assert_eq!(
        d.im.checked_ldexp(12000).unwrap(),
        reference(
            "-0.009690363192872318484530386035212529359065806101340749880701365451850755382280414172",
            p,
            TowardPositive
        )
    );
    assert_eq!(
        s.checked_zeta(p, TowardPositive).unwrap().im,
        power(12000).neg().next_up()
    );
    assert_eq!(
        s.checked_zeta_derivative(p, Nearest).unwrap().re,
        power(24000)
    );
}
#[test]
fn domains() {
    let one = z(1., 0.);
    assert_eq!(one.checked_zeta_derivative(31, Nearest), Err(Error::Domain));
    assert_eq!(
        one.checked_hurwitz_zeta_regularized_derivative(&one.im, 31, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        one.checked_hurwitz_zeta_regularized_derivative_rational(&Rational::ONE, 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        z(0., 65537.).checked_zeta_derivative(31, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn large_imaginary_arguments() {
    for (height, re, im) in [
        (
            2000.,
            "-59.8304015528738138966737735156985464364786017266165193373637622013452338670213",
            "11.5522267308688015613817332263408319251179342782956636883966782156721381725346",
        ),
        (
            4096.,
            "-70.5733306895615979020399687136897340249475271747129951647219721876110177471077",
            "238.704451255291224789188114937073902519481453081857390999185889753041896968459",
        ),
        (
            65536.,
            "1199.6025336705415537274684040619434888838568733499816677149060848889862477118147",
            "548.59628555742507493592882024767485144409813399504480156935047473107501368033703",
        ),
    ] {
        for (p, m) in [(31, Nearest), (113, TowardPositive), (173, TowardNegative)] {
            assert_eq!(
                z(0., height).checked_zeta_derivative(p, m),
                Ok(Complex::new(reference(re, p, m), reference(im, p, m)))
            );
        }
    }
}

#[test]
fn tiny_steps_at_zero() {
    let p = 123;
    let t = Float::from_int_exp(&Int::ONE, -12000, 1, Nearest);
    let square = t.checked_ldexp(-12000).unwrap();
    let half = Float::from_f64(0.5, p, Nearest);
    // For s = x+it with x of order t², the quadratic term in the
    // real part competes with the linear term. The two functions
    // can approach their dyadic limits from different sides.
    for (x, plain_above, regular_above) in [
        (Float::zero(1), true, true),
        (square.clone(), true, true),
        (square.neg(), true, false),
        (square.checked_ldexp(1).unwrap(), false, true),
        (t.clone(), false, true),
        (t.neg(), true, false),
    ] {
        let s = Complex::new(x, t.clone());
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            let near = |a: Float, above: bool| {
                let up = match m {
                    TowardPositive => true,
                    TowardZero => a.is_sign_negative(),
                    AwayFromZero => !a.is_sign_negative(),
                    _ => false,
                };
                if m == Nearest || above != up {
                    a
                } else if above {
                    a.next_up()
                } else {
                    a.next_down()
                }
            };
            let imag = |v| reference(v, p, m).checked_ldexp(-12000).unwrap();
            let plain = s.checked_zeta(p, m).unwrap();
            let regular = s.checked_zeta_regularized(p, m).unwrap();
            assert_eq!(plain.re, near(half.neg(), plain_above));
            assert_eq!(regular.re, near(half.clone(), regular_above));
            assert_eq!(
                plain.im,
                imag("-0.9189385332046727417803297364056176398613974736377834128171515404827657")
            );
            assert_eq!(
                regular.im,
                imag("0.0810614667953272582196702635943823601386025263622165871828484595172343")
            );
        }
    }
}

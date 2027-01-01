//! mpmath 1.4.1 references at 120 digits via the full-period Hurwitz
//! formula. At 1 the finite parts use digamma and Stieltjes constants.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Float, Int, Rational, RoundingMode::*, lfunctions::DirichletCharacter as Chi,
};
fn z(x: f64, y: f64) -> Complex<Float> {
    Complex::new(
        Float::from_f64(x, 62, Nearest),
        Float::from_f64(y, 62, Nearest),
    )
}
fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

#[test]
fn primitive_and_induced() {
    for (chi, s, re, im) in [
        (
            quartic(),
            z(1., 0.),
            "0.15455633174545896654216402988318223319631324458044547300163728974820141631788998",
            "-0.044165112009574090456600976895440363441452510557633301323198673727737607692241468",
        ),
        (
            quartic(),
            z(-1., 0.),
            "0.7936696457597476931793895324467674424332039157876464830151194456575793935790975",
            "0.33826618316955068675222471350596970465394480648737696889998252424410673662880561",
        ),
        (
            quartic(),
            z(0.5, 3.),
            "-0.82421213361769856285753479514970988819330872033755558716879061349015382486931717",
            "-0.37073487895615719957310202572183247007519221901465117940878586760816479131028466",
        ),
        (
            quartic().induce(10).unwrap(),
            z(-0.5, 0.75),
            "-0.3928389673804505174117538346726730623800622165021474762046867715285642857015123",
            "-0.42782484122916450927068103484764783650357139362858343438552263691255385676598006",
        ),
        (
            quartic().induce(55).unwrap(),
            z(0., 0.),
            "1.438737163679022326437166146779077579893024112362450305131140625478344174347942",
            "0.47957905455967410881238871559302585996434137078748343504371354182611472478264734",
        ),
        (
            Chi::principal(6).unwrap(),
            z(2., 1.25),
            "0.10370527538619707837256583501582900158095166322459944950070461613288454876756313",
            "0.043845725107841260085388022366494660480655189274187033837707579530156779079434584",
        ),
    ] {
        for (p, m) in [
            (23, TowardZero),
            (63, TowardNegative),
            (91, TowardPositive),
            (121, AwayFromZero),
            (159, Nearest),
        ] {
            let f = |x: &str| Float::from_rational(&x.parse::<Rational>().unwrap(), p, m);
            assert_eq!(
                chi.checked_complex_l_derivative(&s, p, m),
                Ok(Complex::new(f(re), f(im)))
            );
        }
    }
}

#[test]
fn real_derivatives() {
    let beta = Chi::quadratic(-4).unwrap();
    for (chi, x, expected) in [
        (
            beta.clone(),
            1.,
            "0.19290131679691242936318976402803278524509686762000752717134922744360570359277877",
        ),
        (
            beta.induce(12).unwrap(),
            1.,
            "-0.030414268872716982635232029947463423435886679092131034588565413778914677242967033",
        ),
        (
            Chi::quadratic(5).unwrap(),
            0.,
            "0.48121182505960344749775891342436842313518433438566051966101816884016386760822177",
        ),
        (
            Chi::principal(4).unwrap(),
            0.,
            "-0.346573590279972654708616060729088284037750067180127627060340004746696810984847",
        ),
        (Chi::principal(6).unwrap(), 0., "0"),
        (Chi::quadratic(5).unwrap().induce(55).unwrap(), 0., "0"),
    ] {
        let p = 109;
        for m in [
            Nearest,
            TowardZero,
            AwayFromZero,
            TowardNegative,
            TowardPositive,
        ] {
            let v = Float::from_rational(&expected.parse::<Rational>().unwrap(), p, m);
            let s = z(x, 0.);
            assert_eq!(chi.checked_l_derivative(&s.re, p, m), Ok(v.clone()));
            assert_eq!(
                chi.checked_complex_l_derivative(&s, p, m),
                Ok(Complex::new(v, Float::zero(p)))
            );
        }
    }
    let s = Complex::new(
        z(1., 0.).re,
        Float::from_int_exp(&Int::ONE, -12000, 53, Nearest),
    );
    assert_eq!(
        beta.checked_complex_l_derivative(&s, 83, Nearest)
            .unwrap()
            .re,
        beta.checked_l_derivative(&s.re, 83, Nearest).unwrap()
    );
}

#[test]
fn poles_and_limits() {
    let one = z(1., 0.);
    let principal = Chi::principal(3).unwrap();
    assert_eq!(
        principal.checked_complex_l_derivative(&one, 71, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        quartic().checked_l_derivative(&one.re, 71, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        quartic().checked_complex_l_derivative(&one, 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        quartic().checked_complex_l_derivative(&z(1., 65537.), 71, Nearest),
        Err(Error::ResourceLimit)
    );
    let s = z(0.5, 3.);
    assert_eq!(
        Chi::principal(1)
            .unwrap()
            .checked_complex_l_derivative(&s, 73, Nearest),
        s.checked_zeta_derivative(73, Nearest)
    );
}

#[test]
fn principal_pole_and_regular_parts() {
    // For L(1+z)=R/z+c₀+c₁z+c₂z²+..., calculate c₀ and 2c₂
    // independently from Stieltjes constants and the first three
    // derivatives of each Euler factor at 1.
    let p = 113;
    let tiny = Float::from_int_exp(&Int::ONE, -12000, 1, Nearest);
    let s = Complex::new(z(1., 0.).re, tiny);
    for (q, finite, slope) in [
        (
            2,
            "0.635181422730739085011872105770289499558829735150089426463223622189130674374",
            "-0.0375314778758854588153688927117067912938269776471249785892640000283348713717",
        ),
        (
            6,
            "0.606556329931844338573788943333947283813801583070517859597931470399002831786",
            "-0.121689787422661076858433225861625570770296548953839868203309319108507635213",
        ),
        (
            210,
            "0.582022131675415693765131151363562373240911057381103209298709655403081878722",
            "-0.230921047983341661348333151966443047831318547197021256556697995354465333231",
        ),
        (
            65521,
            "0.577376115906798717502620175715098561541662698309966344765004075173256091465",
            "-0.00380989742852657482000581853915905899961778811216296054287242719993584931006",
        ),
    ] {
        let chi = Chi::principal(q).unwrap();
        for m in [Nearest, TowardPositive, TowardNegative] {
            let f = |s: &str| Float::from_rational(&s.parse::<Rational>().unwrap(), p, m);
            let value = chi.checked_complex_l(&s, p, m).unwrap();
            let d = chi.checked_complex_l_derivative(&s, p, m).unwrap();
            assert_eq!(value.re, f(finite));
            assert_eq!(d.im.checked_ldexp(12000).unwrap(), f(slope));
            if q == 2 {
                let lead = Float::from_int_exp(&Int::ONE, 11999, p, Nearest).neg();
                let dlead = Float::from_int_exp(&Int::ONE, 23999, p, Nearest);
                assert_eq!(
                    value.im,
                    if m == TowardPositive {
                        lead.next_up()
                    } else {
                        lead
                    }
                );
                assert_eq!(
                    d.re,
                    if m == TowardPositive {
                        dlead.next_up()
                    } else {
                        dlead
                    }
                );
            }
        }
    }
}

#[test]
fn tiny_missing_euler_factors() {
    // At t=0, L_q(s) = c₀ s^r + c₁ s^(r+1) + ... with r distinct
    // prime divisors of q. The completion has a zero of order r−1.
    let p = 109;
    let s = Complex::new(
        Float::zero(1),
        Float::from_int_exp(&Int::ONE, -12000, 1, Nearest),
    );
    for (q, r, c0, c1, a0, a1) in [
        (
            2,
            1,
            "-0.3465735902799726547086160607290882840377500671801276270603400047466968",
            "-0.5168463999191602389318360170167455432490204036182755718367485769299751",
            "-0.6931471805599453094172321214581765680755001343602552541206800094933936",
            "-0.6771384550070454653869133450176197438661858675373189939347683789219793",
        ),
        (
            6,
            2,
            "-0.3807500052094044932145613584182519428211508116761814389254822144344973",
            "-0.3586654889883124549367032021158618513492400339547597936352607084713728",
            "-0.7615000104188089864291227168365038856423016233523628778509644288689946",
            "-0.7439126278004780390553519730087551944851708336332305363567052538098587",
        ),
        (
            30,
            3,
            "-0.6127934935434968102133053587657458910777860974490311631171788039098662",
            "-0.0841232953585829767488614459106642699944721922662288238373282565295840",
            "-1.2255869870869936204266107175314917821555721948980623262343576078197324",
            "-1.1972811867205672781775229002529625012356243733860579747644852926467628",
        ),
    ] {
        let chi = Chi::principal(q).unwrap();
        for m in [Nearest, TowardNegative, TowardPositive] {
            let expected = |n: i64, v: &str, w: &str, derivative: bool| {
                let term = |coef: &str, k: i64| {
                    let mut x = coef.parse::<Rational>().unwrap();
                    if derivative {
                        x = x.mul(&Rational::from(k + 1));
                    }
                    if k % 4 >= 2 {
                        x = x.neg();
                    }
                    Float::from_rational(&x, p, m)
                        .checked_ldexp(-12000 * k)
                        .unwrap()
                };
                let (a, b) = (term(v, n), term(w, n + 1));
                if n % 2 == 0 {
                    Complex::new(a, b)
                } else {
                    Complex::new(b, a)
                }
            };
            assert_eq!(
                chi.checked_complex_l(&s, p, m),
                Ok(expected(r, c0, c1, false))
            );
            assert_eq!(
                chi.checked_complex_l_derivative(&s, p, m),
                Ok(expected(r - 1, c0, c1, true))
            );
            assert_eq!(
                chi.checked_completed_l(&s, p, m),
                Ok(expected(r - 1, a0, a1, false))
            );
        }
    }
}

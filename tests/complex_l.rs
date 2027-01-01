//! Independent references generated at 105 decimal digits with mpmath 1.4.1.
//! At 1 use the finite digamma sum. At the trivial zero −1 take the
//! derivative of the Dirichlet function and the residue of gamma.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Error, Float, Rational,
    RoundingMode::{self, *},
    lfunctions::{DirichletCharacter, checked_completed_zeta, checked_gamma_c, checked_gamma_r},
};

type C = Complex<Float>;
fn z(x: f64, y: f64) -> C {
    C::new(
        Float::from_f64(x, 60, Nearest),
        Float::from_f64(y, 60, Nearest),
    )
}
fn quartic() -> DirichletCharacter {
    DirichletCharacter::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}
fn cubic() -> DirichletCharacter {
    DirichletCharacter::from_exponents(
        7,
        3,
        &[None, Some(0), Some(2), Some(1), Some(1), Some(2), Some(0)],
    )
    .unwrap()
}
fn reference(x: &str, y: &str, p: u64, m: RoundingMode) -> C {
    let f = |s: &str| Float::from_rational(&s.parse::<Rational>().unwrap(), p, m);
    C::new(f(x), f(y))
}

#[test]
fn archimedean_factors() {
    let s = z(-2.25, 1.5);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
        TowardZero,
    ] {
        let p = 115;
        assert_eq!(
            checked_gamma_r(&s, p, m),
            Ok(reference(
                "1.828101779807623554232158229427404546716571031409004305801770030147621441921",
                "1.576869216096544505984035297236156644097162001775437338341514033057851876165",
                p,
                m
            ))
        );
        assert_eq!(
            checked_gamma_c(&s, p, m),
            Ok(reference(
                "-3.788117391400788273911474753838999530992474604418120796913654943582786371084",
                "1.509771512997717093216962318638810361989933215043921607191557747929029245127",
                p,
                m
            ))
        );
        assert_eq!(
            checked_completed_zeta(&s, p, m),
            Ok(reference(
                "0.07830738865582106978431941065857589782019669897068560026565518431751337749145",
                "0.08586765807100128429687475215153799225640435168826940642723582491513419401934",
                p,
                m
            ))
        );
        assert_eq!(checked_gamma_r(&z(1., 0.), p, m), Ok(z(1., 0.)));
    }
}
#[test]
fn nonreal_characters() {
    let chi = quartic();
    for (c, s, l, completed) in [
        (
            chi.clone(),
            z(1., 0.),
            (
                "0.8648062659772099672311820658586233370382855569022839962132095739893327093412",
                "0.2041530661383851461940023066482593028631653683642405897934536823902884403379",
            ),
            (
                "1.376381920471173538207209581910887679525899336008158663365675765619095193767",
                "0.3249196962329063261558714122151344649549034715214751003078047191366729009607",
            ),
        ),
        (
            chi.clone(),
            z(2., 1.25),
            (
                "1.085749388927445303583435946365515545774533111182982179883800233451290083708",
                "0.1794351168414097308042344092096416461913864333034021784691457257089994315499",
            ),
            (
                "1.436821533677383818722935983756693580566843698981111526337416811609517306337",
                "0.8004551013416212629859168668570054359748238286318821671707133561985209896469",
            ),
        ),
        (
            chi.clone(),
            z(-1., 0.),
            ("0", "0"),
            (
                "1.587339291519495386358779064893534884866407831575292966030238891315158787158",
                "0.6765323663391013735044494270119394093078896129747539377999650484882134732576",
            ),
        ),
        (
            chi.clone(),
            z(-2.25, 1.5),
            (
                "-3.895715673824103343521347421848433411498707288240682531534808584224573767731",
                "1.505214746083841213786881774263766849251072390351601111031514374995498722882",
            ),
            (
                "2.498013051109140294280135997668637097261587867867264133976544363365535104973",
                "-0.6448671378249892168452381182740772971638249684567954600977026851358515375639",
            ),
        ),
        (
            chi.induce(10).unwrap(),
            z(-0.5, 0.75),
            (
                "0.9079455810942658948836522352347574925092519084155701095734261835315521608999",
                "-0.2151867020656729872378201822706111507858709634394776839065315239681093915346",
            ),
            (
                "1.514603932395641157618237914791706935748226124835800035597325845696402469101",
                "-1.743092384739757916643127647865122633436115949178501191718155430123410693882",
            ),
        ),
        (
            cubic(),
            z(2.5, 0.125),
            (
                "0.8643085641528449969380588829836581810631771103538720338765140949346277666907",
                "-0.0727523405975801140752299327641964256236265051067995381266688861251081285037",
            ),
            (
                "2.132757834099682414729775053107831362904315305064155624195046209488839956727",
                "-0.1025883073031064233781744290094780892833554242959205220587121120183128920378",
            ),
        ),
        (
            cubic(),
            z(-1., 0.),
            (
                "-0.7142857142857142857142857142857142857142857142857142857142857142857142857143",
                "0.2474358296526967562182066202151246238489721791157686611508295684931332881298",
            ),
            (
                "1.69630058817675135540660756849909004284619240880719393930743197979779841562",
                "-0.5876157607262207462762728216154070945243876450490098993743123412816034192301",
            ),
        ),
    ] {
        for (p, m) in [(17, Nearest), (91, TowardPositive), (103, TowardNegative)] {
            assert_eq!(
                c.checked_complex_l(&s, p, m),
                Ok(reference(l.0, l.1, p, m)),
                "L, s={s:?}, χ={c:?}, p={p}"
            );
            assert_eq!(
                c.checked_completed_l(&s, p, m),
                Ok(reference(completed.0, completed.1, p, m)),
                "Λ, s={s:?}, χ={c:?}, p={p}"
            );
        }
    }
}

#[test]
fn real_critical_line_and_reflection() {
    let s = z(0.5, 2.);
    let p = 109;
    let beta = DirichletCharacter::quadratic(-4).unwrap();
    assert_eq!(
        checked_completed_zeta(&s, p, Nearest),
        Ok(reference(
            "-0.2132234627354993464951908432982248536856286946504172835280143883208971028749",
            "0",
            p,
            Nearest
        ))
    );
    assert_eq!(
        beta.checked_complex_l(&s, p, Nearest),
        Ok(reference(
            "1.078868793767935177593547562066592045568538341866517013129913455656691665495",
            "0.4012751953958702614343107493010067991075098812624130870471671022413315002651",
            p,
            Nearest
        ))
    );
    assert_eq!(
        beta.checked_completed_l(&s, p, Nearest),
        Ok(reference(
            "0.7121411678085325609025045706992289356091683584426865245332339969314398112849",
            "0",
            p,
            Nearest
        ))
    );
    let lhs = checked_completed_zeta(&z(-2., 0.), p, Nearest).unwrap();
    assert_eq!(lhs, checked_completed_zeta(&z(3., 0.), p, Nearest).unwrap());
    let left = beta.checked_completed_l(&z(-3., 0.), p, Nearest).unwrap();
    assert_eq!(
        left,
        beta.checked_completed_l(&z(4., 0.), p, Nearest).unwrap()
    );
}

#[test]
fn zero_and_one() {
    let zero = z(0., 0.);
    let one = z(1., 0.);
    let p = 73;
    let beta = DirichletCharacter::quadratic(-4).unwrap();
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(beta.checked_completed_l(&zero, p, m), Ok(one.clone()));
        assert_eq!(beta.checked_completed_l(&one, p, m), Ok(one.clone()));
        assert_eq!(
            beta.induce(12).unwrap().checked_completed_l(&one, p, m),
            Ok(z(4., 0.))
        );
        assert_eq!(
            quartic().checked_complex_l(&zero, p, m),
            Ok(reference("0.6", "0.2", p, m))
        );
        assert_eq!(
            DirichletCharacter::principal(6)
                .unwrap()
                .checked_completed_l(&zero, p, m),
            Ok(zero.clone())
        );
        assert_eq!(
            DirichletCharacter::principal(9)
                .unwrap()
                .checked_completed_l(&zero, p, m),
            Ok(reference(
                "-1.098612288668109691395245236922525704647490557822749451734694333637494293219",
                "0",
                p,
                m
            ))
        );
        assert_eq!(
            beta.induce(20).unwrap().checked_completed_l(&zero, p, m),
            Ok(zero.clone())
        );
    }
}

#[test]
fn invalid_arguments_and_work_limits() {
    let one = z(1., 0.);
    assert_eq!(
        checked_completed_zeta(&z(0., 0.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        checked_completed_zeta(&one, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        DirichletCharacter::principal(4)
            .unwrap()
            .checked_completed_l(&one, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        checked_gamma_r(&z(-2., 0.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        checked_gamma_c(&z(-1., 0.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        quartic().checked_complex_l(&one, 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        quartic().checked_complex_l(&z(f64::NAN, 1.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        checked_completed_zeta(&one, 8193, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        quartic().checked_complex_l(&z(0., 65537.), 53, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn exact_sixth_root_combinations() {
    let sextic = DirichletCharacter::from_exponents(
        7,
        6,
        &[None, Some(0), Some(2), Some(1), Some(4), Some(5), Some(3)],
    )
    .unwrap();
    // −Σ a χ(a)/7 = (4 + 2√3 i)/7
    for m in [Nearest, TowardPositive, TowardNegative] {
        let p = 117;
        assert_eq!(
            sextic.checked_complex_l(&z(0., 0.), p, m),
            Ok(reference(
                "4/7",
                "0.494871659305393512436413240430249247697944358231537322301659136986266576259657",
                p,
                m
            ))
        );
    }
}

#[test]
fn archimedean_factors_at_tiny_height() {
    let p = 101;
    let t = z(0., 1.).im.checked_ldexp(-12000).unwrap();
    let zero = C::new(Float::zero(p), t.clone());
    let one = C::new(Float::from_f64(1., p, Nearest), t);
    for m in [Nearest, TowardPositive, TowardNegative] {
        let r = |s: &str| Float::from_rational(&s.parse::<Rational>().unwrap(), p, m);
        let pole = one.re.neg().checked_ldexp(12001).unwrap();
        let im = if m == TowardPositive {
            pole.next_up()
        } else {
            pole
        };
        let real = checked_gamma_r(&zero, p, m).unwrap();
        let complex = checked_gamma_c(&zero, p, m).unwrap();
        assert_eq!(real.im, im);
        assert_eq!(complex.im, im);
        assert_eq!(
            real.re,
            r("-1.7219455507509330347499394414354611426894541488552351703193903063570055")
        );
        assert_eq!(
            complex.re,
            r("-4.8301854626217566883343431257872754215299085664309808488801406317007982")
        );
        let regular = checked_gamma_r(&one, p, m).unwrap();
        assert_eq!(
            regular.re,
            if m == TowardNegative {
                one.re.next_down()
            } else {
                one.re.clone()
            }
        );
        assert_eq!(
            regular.im.checked_ldexp(12000).unwrap(),
            r("-1.5541199559354118267922018421759071394202272087878728392803751626718964")
        );
    }
}

#[test]
fn principal_completed_poles() {
    let p = 123;
    let t = z(0., 1.).im.checked_ldexp(-12000).unwrap();
    let s = C::new(Float::from_f64(1., p, Nearest), t);
    for (q, residue, finite) in [
        (
            1,
            1.,
            "-0.97690429103387896618568975209350470837806787284794924047460792778702864352",
        ),
        (
            4,
            1.,
            "0.40939007008601165264877449082284842777293239587256126776675209119975860042",
        ),
        (
            9,
            2.,
            "1.34202828393657114181435620658056769718633592777234987425486714533842559261",
        ),
        (
            36,
            2.,
            "4.11461700617635237948328469241327396948833646521337089073758718331200008049",
        ),
        (
            900,
            8.,
            "32.55284714904641326394073210191497227320935940353866078207682764798979019903",
        ),
    ] {
        let chi = DirichletCharacter::principal(q).unwrap();
        for m in [Nearest, TowardPositive, TowardNegative] {
            let value = chi.checked_completed_l(&s, p, m).unwrap();
            let lead = Float::from_f64(-residue, p, Nearest)
                .checked_ldexp(12000)
                .unwrap();
            assert_eq!(
                value.re,
                Float::from_rational(&finite.parse::<Rational>().unwrap(), p, m)
            );
            assert_eq!(
                value.im,
                if m == TowardPositive {
                    lead.next_up()
                } else {
                    lead
                }
            );
            if q == 1 {
                assert_eq!(
                    checked_completed_zeta(&C::new(Float::zero(1), s.im.neg()), p, m),
                    Ok(value)
                );
            }
        }
    }
}

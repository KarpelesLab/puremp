//! Dirichlet eta and beta limits, continuation and rounding.
#![cfg(feature = "lfunctions")]

use puremp::{
    Complex, Error, Float, Int, Rational, RoundingMode, RoundingMode::*,
    lfunctions::DirichletCharacter,
};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    AwayFromZero,
    TowardZero,
];

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

fn pow2(e: i64) -> Float {
    Float::from_int_exp(&Int::ONE, e, 1, Nearest)
}

fn reference(s: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&s.parse::<Rational>().unwrap(), p, m)
}

#[test]
fn special_values_and_negative_integers() {
    for m in MODES {
        for p in [1, 2, 53, 113] {
            assert_eq!(f(1.).checked_dirichlet_eta(p, m), Float::checked_ln2(p, m));
            assert_eq!(
                f(1.).checked_dirichlet_beta(p, m),
                Float::checked_pi(p, m).unwrap().checked_ldexp(-2)
            );
            assert_eq!(
                f(2.).checked_dirichlet_beta(p, m),
                Float::checked_catalan(p, m)
            );
            for (s, e, b) in [
                (0., "1/2", "1/2"),
                (-0., "1/2", "1/2"),
                (-1., "1/4", "0"),
                (-2., "0", "-1/2"),
                (-3., "-1/8", "0"),
                (-4., "0", "5/2"),
                (-5., "1/4", "0"),
                (-6., "0", "-61/2"),
            ] {
                let z = Complex::new(f(s), Float::neg_zero(2));
                let eta = z.checked_dirichlet_eta(p, m).unwrap();
                let beta = z.checked_dirichlet_beta(p, m).unwrap();
                assert_eq!(eta.re, reference(e, p, m));
                assert_eq!(beta.re, reference(b, p, m));
                for v in [eta.im, beta.im] {
                    assert!(v.is_zero() && v.is_sign_negative());
                    assert_eq!(v.precision(), p);
                }
            }
        }
    }
}

#[test]
fn strict_corrections_around_zero_and_positive_infinity() {
    for op in [Float::checked_dirichlet_eta, Float::checked_dirichlet_beta] {
        for p in [1, 2, 29, 113] {
            let half = f(0.5).round(p, Nearest);
            let one = f(1.).round(p, Nearest);
            let tiny = pow2(-65536);
            for m in MODES {
                let up = matches!(m, TowardPositive | AwayFromZero);
                let down = matches!(m, TowardNegative | TowardZero);
                assert_eq!(
                    op(&tiny, p, m),
                    Ok(if up { half.next_up() } else { half.clone() })
                );
                assert_eq!(
                    op(&tiny.neg(), p, m),
                    Ok(if down { half.next_down() } else { half.clone() })
                );
                assert_eq!(
                    op(&pow2(4096), p, m),
                    Ok(if down { one.next_down() } else { one.clone() })
                );
                assert_eq!(op(&Float::infinity(1), p, m), Ok(one.clone()));
            }
        }
    }
}

#[test]
fn independent_real_values() {
    // Direct mpmath.altzeta and mpmath.dirichlet at 160 decimal digits.
    let near_one = f(1.).add(&pow2(-100), 101, Nearest);
    for (s, e, b) in [
        (
            f(0.5),
            "0.604898643421630370247265914235955499759762545130247380378546648082187253",
            "0.667691457189609176658690929300248482251597829742937097749798657321761609",
        ),
        (
            f(-0.75),
            "0.31587614535655431286637187789821177214099775799842381291566662593461987",
            "0.142516563487821572834412726031794480246310493978995718372675799036118842",
        ),
        (
            f(2.125),
            "0.834743849415501409999961391069257759042575556509688399152069703721371216",
            "0.925601223464038753881614710116350692916195829341671539860501313052293012",
        ),
        (
            near_one,
            "0.693147180559945309417232121458302682403623079258580777976229435510768426",
            "0.785398163397448309615660845820027893356679087352301235111520437061330641",
        ),
    ] {
        for m in MODES {
            assert_eq!(s.checked_dirichlet_eta(139, m), Ok(reference(e, 139, m)));
            assert_eq!(s.checked_dirichlet_beta(139, m), Ok(reference(b, 139, m)));
        }
    }
    // Independently cross-check Chebyshev moments against Euler–Maclaurin.
    let chi = DirichletCharacter::quadratic(-4).unwrap();
    for s in [f(0.125), f(1.5), f(8.), f(33.)] {
        assert_eq!(
            s.checked_dirichlet_beta(96, Nearest),
            chi.checked_l(&s, 96, Nearest)
        );
    }
}

#[test]
fn complex_values_and_cancellation() {
    // The last imaginary argument is a binary64 approximation to 2π/ln 2,
    // close to a zero of the factor in eta.
    for (s, e1, e2, b1, b2) in [
        (
            Complex::new(f(0.5), f(1.)),
            "0.639861913936747431136431313775932351632758749153409048480165900452677539",
            "0.19351446604549376608100296630404819103749090064111211820725929627868946",
            "0.770086024473604985745676846751942157136232739960160171331812604022034106",
            "0.265659088611371403871022854931820934486144788923486069356658951798905441",
        ),
        (
            Complex::new(f(-0.75), f(2.)),
            "0.423079971681277566750112568540311413838733125565249704898674863148069463",
            "0.607718061011470086468629207353915273302695369900613042974212257061432994",
            "0.846070313178354005207504050221517844937676348975582106564559191056634998",
            "1.25306652675136108554865174317844265468322140763537768703878978963574005",
        ),
        (
            Complex::new(f(1.), pow2(-80)),
            "0.693147180559945309417232121458176568075500134360277618992155037953000312",
            "0.000000000000000000000000132240457725845069706584502356616264398317807949941832374435823056142371",
            "0.785398163397448309615660845819875721049292349843829189267596306161277909",
            "0.000000000000000000000000159564229390355669738879574641828897165769940598315920304327836457341185",
        ),
        (
            Complex::new(f(1.), f(9.064720283654388)),
            "-0.000000000000000052677632217544746711873097518321260796468348542860107247125675297173156",
            "0.000000000000000645546022595975553528071796776346746720611485569630106229945250013416791",
            "1.24806373662077585029860357887815406678624599444468091194070679543797689",
            "-0.523680994879057574041606704954259643304068181751707494889832555073358629",
        ),
    ] {
        for m in MODES {
            let z = |a, b| Complex::new(reference(a, 79, m), reference(b, 79, m));
            assert_eq!(s.checked_dirichlet_eta(79, m), Ok(z(e1, e2)));
            assert_eq!(s.checked_dirichlet_beta(79, m), Ok(z(b1, b2)));
        }
    }
}

#[test]
fn eta_near_the_removable_singularity() {
    // At s = 1+i·2⁻⁴⁰⁹⁶, Im η(s) / 2⁻⁴⁰⁹⁶ has the leading bits of η'(1).
    let s = Complex::new(f(1.), pow2(-4096));
    let derivative = "0.159868903742430971756947870324916570496222023756458742670824529639657002";
    for m in MODES {
        let y = s.checked_dirichlet_eta(91, m).unwrap();
        assert_eq!(y.re, Float::ln2(91, m));
        assert_eq!(
            y.im.checked_ldexp(4096).unwrap(),
            reference(derivative, 91, m)
        );
    }
}

#[test]
fn upper_height() -> puremp::Result<()> {
    // mpmath at 80 decimal digits, rounded to binary64.
    let s = Complex::new(f(0.5), f(4096.));
    assert_eq!(
        s.checked_dirichlet_eta(53, Nearest)?,
        Complex::new(f(-2.4233191437942776), f(-3.7729678182862187))
    );
    assert_eq!(
        s.checked_dirichlet_beta(53, Nearest)?,
        Complex::new(f(2.609479814470215), f(-1.6641970210161856))
    );
    Ok(())
}

#[test]
fn domains_and_work_limits() {
    for op in [Float::checked_dirichlet_eta, Float::checked_dirichlet_beta] {
        for (x, p, e) in [
            (Float::nan(3), 53, Error::Domain),
            (Float::neg_infinity(3), 53, Error::Domain),
            (f(1.), 0, Error::Domain),
            (f(0.25), u64::MAX, Error::ResourceLimit),
            (f(-512.5), 53, Error::ResourceLimit),
            (f(-256.5), 53, Error::ResourceLimit),
        ] {
            assert_eq!(op(&x, p, Nearest), Err(e));
        }
    }
    for op in [
        Complex::checked_dirichlet_eta,
        Complex::checked_dirichlet_beta,
    ] {
        assert_eq!(
            op(&Complex::new(f(1.), Float::nan(2)), 53, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(
            op(&Complex::new(f(1.), f(65537.)), 53, Nearest),
            Err(Error::ResourceLimit)
        );
    }
}

#[test]
fn analytic_derivatives() {
    // 118-digit mpmath Hurwitz references. At 1 use the Laurent coefficients
    // of zeta and the Hurwitz functions at 1/4 and 3/4.
    let p = 119;
    for (x, eta, beta) in [
        (
            0.,
            "0.225791352644727432363097614947441071785897339277528158696471530989372074",
            "0.391594392706836776471945346899111028090210115770026648305330959355694322512",
        ),
        (
            1.,
            "0.159868903742430971756947870324916570496222023756458742670824529639657002",
            "0.192901316796912429363189764028032785245096867620007527171349227443605703",
        ),
        (
            -2.,
            "0.213139199408752895461760713298083436529003384814817553770803229013264726",
            "0.251895363151088860270289533414657878874428468919641506145245945246781059",
        ),
    ] {
        for m in MODES {
            let z = Complex::new(f(x), Float::neg_zero(2));
            let e = reference(eta, p, m);
            let b = reference(beta, p, m);
            assert_eq!(z.re.checked_dirichlet_eta_derivative(p, m), Ok(e.clone()));
            assert_eq!(z.re.checked_dirichlet_beta_derivative(p, m), Ok(b.clone()));
            let de = z.checked_dirichlet_eta_derivative(p, m).unwrap();
            let db = z.checked_dirichlet_beta_derivative(p, m).unwrap();
            assert_eq!(de.re, e);
            assert_eq!(db.re, b);
            for y in [de.im, db.im] {
                assert!(y.is_zero() && y.is_sign_negative());
                assert_eq!(y.precision(), p);
            }
        }
    }
    let s = Complex::new(f(2.), f(1.25));
    let t = Complex::new(f(1.), pow2(-12000));
    for m in MODES {
        let c = |x, y| Ok(Complex::new(reference(x, p, m), reference(y, p, m)));
        assert_eq!(
            s.checked_dirichlet_eta_derivative(p, m),
            c(
                "0.0864327252773549440861502792110723340643973791569738700187043878916289611",
                "-0.0630735826386862228323029731918625446704056325674983178935730411527384038"
            )
        );
        assert_eq!(
            s.checked_dirichlet_beta_derivative(p, m),
            c(
                "0.0352769617790487003102159769704298682883873835284595864714186622341333474",
                "-0.0795923206793543615185604155115494528287608178181377493029433390865113258"
            )
        );
        let de = t.checked_dirichlet_eta_derivative(p, m).unwrap();
        let db = t.checked_dirichlet_beta_derivative(p, m).unwrap();
        assert_eq!(de.re, t.re.checked_dirichlet_eta_derivative(p, m).unwrap());
        assert_eq!(db.re, t.re.checked_dirichlet_beta_derivative(p, m).unwrap());
        assert_eq!(
            de.im.checked_ldexp(12000).unwrap(),
            reference(
                "-0.065372592558898599146207399388201053228588149192909207297826634604818987",
                p,
                m
            )
        );
        assert_eq!(
            db.im.checked_ldexp(12000).unwrap(),
            reference(
                "-0.154141724429335883403954139823812548326959616281644897608647559271779727",
                p,
                m
            )
        );
    }
}

#[test]
fn rapidly_convergent_derivatives() {
    // Scale the sums before conversion. At s=1024 both derivatives
    // are outside the normal range of binary64.
    let p = 137;
    for (x, eta, scale, beta) in [
        (
            70,
            "0.693147180559427158444632857089911717507115233507649647579332453612602515",
            110,
            "0.569713020607421479573640824068364693918827936301177419796800806900163876",
        ),
        (
            257,
            "0.693147180559945309417232121458176568075500133750169512372478006221871207",
            407,
            "0.87074346726292541199897367314638223917612682368149634851618323123794881",
        ),
        (
            1024,
            "0.693147180559945309417232121458176568075500134360255254120680009493393622",
            1623,
            "1.0973940023093372439117964311739027046224727177572935220502176015789582",
        ),
    ] {
        for m in MODES {
            let s = f(x as f64);
            let de = s.checked_dirichlet_eta_derivative(p, m).unwrap();
            let db = s.checked_dirichlet_beta_derivative(p, m).unwrap();
            assert_eq!(de.checked_ldexp(x).unwrap(), reference(eta, p, m));
            assert_eq!(db.checked_ldexp(scale).unwrap(), reference(beta, p, m));
        }
    }
    for m in MODES {
        let large = pow2(20).checked_dirichlet_eta_derivative(p, m).unwrap();
        assert_eq!(large.checked_ldexp(1 << 20), Float::checked_ln2(p, m));
    }
    for op in [
        Float::checked_dirichlet_eta_derivative,
        Float::checked_dirichlet_beta_derivative,
    ] {
        assert_eq!(op(&Float::infinity(1), p, Nearest), Ok(Float::zero(p)));
        assert_eq!(op(&Float::neg_infinity(1), p, Nearest), Err(Error::Domain));
        assert_eq!(op(&f(1.), 0, Nearest), Err(Error::Domain));
        assert_eq!(op(&f(-257.), p, Nearest), Err(Error::ResourceLimit));
        assert_eq!(op(&pow2(49), p, Nearest), Err(Error::ResourceLimit));
    }
}

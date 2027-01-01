//! Independent mpmath 1.4.1 references at 164 decimal digits or more.
#![cfg(all(feature = "float", feature = "complex"))]
#[cfg(feature = "lfunctions")]
use puremp::lfunctions::DirichletCharacter as Chi;
use puremp::{
    Complex, Error, Float, Int, Rational,
    RoundingMode::{self, *},
};

fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

fn z(x: f64, y: f64) -> Complex<Float> {
    Complex::new(f(x), f(y))
}

fn reference(s: &str, p: u64, m: RoundingMode) -> Float {
    Float::from_rational(&s.parse::<Rational>().unwrap(), p, m)
}

const MODES: [(u64, RoundingMode); 5] = [
    (1, TowardZero),
    (23, AwayFromZero),
    (79, TowardPositive),
    (113, TowardNegative),
    (181, Nearest),
];

#[test]
fn zeta_quotients() {
    for (s, x, y) in [
        (
            z(0., 0.),
            "1.837877066409345483560659472811235279722794947275566825634303080965531391854520795389",
            "0",
        ),
        (
            z(2., 0.),
            "-0.5699609930945328063998643600197300024034822808069309795581973604379172773667406067879",
            "0",
        ),
        (
            z(-3.25, 2.5),
            "0.3143595415975595629006554307394679945195883764069509097546586728113901108286215352377",
            "-0.9464677591307581907551092270914410167095126738372102605550472246824633071552367848491",
        ),
        (
            z(0.5, 1024.),
            "-2.546797349726835564307855146081556638792447538370047073307522781408970458509405350207",
            "0.045501188082142616255853526815636727259597121979805029007136103840651109321223686546",
        ),
    ] {
        for (p, m) in MODES {
            let expected = Complex::new(reference(x, p, m), reference(y, p, m));
            if s.im.is_zero() {
                assert_eq!(
                    s.re.checked_zeta_log_derivative(p, m),
                    Ok(expected.re.clone())
                );
            }
            assert_eq!(s.checked_zeta_log_derivative(p, m), Ok(expected));
        }
    }
}

#[test]
fn near_a_nontrivial_zero() {
    // One neighbor at spacing 2^(-144) of the 127th zero. The real
    // component is much smaller than the imaginary component.
    let t: Int = "6299182551849136959859394389560400681584993702"
        .parse()
        .unwrap();
    let s = Complex::new(f(0.5), Float::from_int_exp(&t, -144, 160, Nearest));
    let p = 157;
    let value = s.checked_zeta_log_derivative(p, Nearest).unwrap();
    assert_eq!(
        value.re,
        reference(
            "-1.902838733383346437910897892772412592721945382855242740004842992473957546175780872591",
            p,
            Nearest
        )
    );
    assert_eq!(
        value.im,
        reference(
            "35858501045636289999980199383532657507814737.62422656364650290890050619647564212272818",
            p,
            Nearest
        )
    );
}

#[test]
fn tiny_vertical_steps_at_a_pole_and_a_zero() {
    let p = 104;
    let h = Float::from_int_exp(&Int::ONE, -12000, 1, Nearest);
    for (x, sign, finite) in [
        (
            1.,
            1.,
            "0.5772156649015328606065120900824024310421593359399235988057672348848677267776646709369",
        ),
        (
            -2.,
            -1.,
            "1.079915413469155584353664957693112775787963863637893695311815653126686078497762818235",
        ),
    ] {
        let lead = Float::from_f64(sign, p, Nearest)
            .checked_ldexp(12000)
            .unwrap();
        let s = Complex::new(f(x), h.clone());
        // The imaginary correction is negative in both cases.
        for (m, imag) in [
            (Nearest, lead.clone()),
            (TowardPositive, lead.clone()),
            (TowardNegative, lead.next_down()),
        ] {
            let v = s.checked_zeta_log_derivative(p, m).unwrap();
            assert_eq!(v.re, reference(finite, p, m));
            assert_eq!(v.im, imag);
        }
    }
}

#[test]
fn domains_and_signed_zeros() {
    for x in [1., -2., -256., f64::NAN, f64::NEG_INFINITY] {
        assert_eq!(
            f(x).checked_zeta_log_derivative(53, Nearest),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        f(2.).checked_zeta_log_derivative(0, Nearest),
        Err(Error::Domain)
    );
    for (s, p) in [(z(1., 65537.), 53), (z(-257., 1.), 53), (z(0., 1.), 8161)] {
        assert_eq!(
            s.checked_zeta_log_derivative(p, Nearest),
            Err(Error::ResourceLimit)
        );
    }
    let s = Complex::new(f(-1.), Float::neg_zero(53));
    let v = s.checked_zeta_log_derivative(75, Nearest).unwrap();
    assert!(v.im.is_zero() && v.im.is_sign_negative());
}

#[cfg(feature = "lfunctions")]
#[test]
fn quartic_and_imprimitive_characters() {
    let chi = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap();
    let induced = chi.induce(30).unwrap();
    for (c, s, x, y) in [
        (
            &chi,
            z(1., 0.),
            "0.1578645354481835065490848544446656102780860431476876130602707231094795188931028295709",
            "-0.08833613256665016765955933283174271715379877435428804197022317384181628964225441993166",
        ),
        (
            &chi,
            z(0., 0.),
            "0.6477902834285944630173273752227844609612668857992850894671517012667406120314248721254",
            "-0.08833613256665016765955933283174271715379877435428804197022317384181628964225441993166",
        ),
        (
            &induced,
            z(2., 3.),
            "0.006192747814578000567889657245480213969430260666527517636237847550422693784203815816036",
            "-0.02289829963482729961749515485750637986608769469213564852790631736421654545193850655269",
        ),
        (
            &induced,
            z(-7.25, -0.125),
            "-6.605542763970787234034966289958978624897728082522971003161184112055002452442851176097",
            "1.69166120602266550007516924696483476491839748716933183162311480384138752356758563152",
        ),
    ] {
        for (p, m) in MODES {
            let expected = Complex::new(reference(x, p, m), reference(y, p, m));
            assert_eq!(c.checked_complex_l_log_derivative(&s, p, m), Ok(expected));
        }
    }
    let real = Chi::quadratic(5).unwrap();
    for (p, m) in MODES {
        let a = reference(
            "0.827679476715504887991046989677373646753863952674968954645315283129753161566116855651",
            p,
            m,
        );
        assert_eq!(real.checked_l_log_derivative(&f(1.), p, m), Ok(a));
        assert_eq!(
            chi.checked_l_log_derivative(&f(1.), p, m),
            Err(Error::Domain)
        );
    }
}

#[cfg(feature = "lfunctions")]
#[test]
fn zeros_from_primitive_and_missing_factors() {
    let chi = Chi::quadratic(5).unwrap();
    let p = 125;
    let h = Float::from_int_exp(&Int::ONE, -12000, 1, Nearest);
    for (c, n, finite, positive) in [
        (
            chi.clone(),
            1.,
            "-0.02202465783872691842463476000992357551451102372799625211789285875597205092589226615553",
            false,
        ),
        (
            chi.induce(55).unwrap(),
            2.,
            "-1.220972294237912190455606548992488225425364450696704839727176713156990319470024476699",
            true,
        ),
        (
            Chi::principal(30).unwrap(),
            3.,
            "0.1372783755782677958540411270077903235984989240498056117502919632405601661886364437356",
            true,
        ),
    ] {
        assert_eq!(
            c.checked_l_log_derivative(&f(0.), p, Nearest),
            Err(Error::Domain)
        );
        let lead = Float::from_f64(n, p, Nearest).checked_ldexp(12000).unwrap();
        let vertical = Complex::new(f(0.), h.clone());
        let v = c
            .checked_complex_l_log_derivative(&vertical, p, Nearest)
            .unwrap();
        assert_eq!(v.im, lead.neg());
        assert_eq!(v.re, reference(finite, p, Nearest));
        let diagonal = Complex::new(h.clone(), h.clone());
        let half = lead.checked_ldexp(-1).unwrap();
        let lo = c
            .checked_complex_l_log_derivative(&diagonal, p, TowardNegative)
            .unwrap();
        let hi = c
            .checked_complex_l_log_derivative(&diagonal, p, TowardPositive)
            .unwrap();
        assert_eq!(lo.re.next_up(), hi.re);
        assert_eq!(lo.im.next_up(), hi.im);
        assert_eq!(
            if finite.starts_with('-') {
                hi.re
            } else {
                lo.re
            },
            half
        );
        assert_eq!(if positive { lo.im } else { hi.im }, half.neg());
    }
}

#[cfg(feature = "lfunctions")]
#[test]
fn character_domains() {
    for (chi, x) in [
        (Chi::principal(30).unwrap(), 1.),
        (Chi::principal(30).unwrap(), -2.),
        (Chi::quadratic(-3).unwrap(), -1.),
        (Chi::quadratic(-3).unwrap().induce(21).unwrap(), 0.),
        (Chi::quadratic(5).unwrap(), -256.),
    ] {
        assert_eq!(
            chi.checked_complex_l_log_derivative(&z(x, 0.), 97, Nearest),
            Err(Error::Domain)
        );
    }
    let s = z(0.5, 3.);
    assert_eq!(
        Chi::principal(1)
            .unwrap()
            .checked_complex_l_log_derivative(&s, 129, TowardPositive),
        s.checked_zeta_log_derivative(129, TowardPositive)
    );
}

#[cfg(feature = "lfunctions")]
#[test]
fn unequal_displacements_from_a_zero() {
    // For this character, L′/L = 1/s + a + b s + O(s²) with
    // a = −0.02202… and b = −0.25538… . At s=h+i h², the imaginary
    // part is −1 + (1+b) h² + O(h³), strictly greater than −1.
    let c = Chi::quadratic(5).unwrap();
    let h = Float::from_int_exp(&Int::ONE, -12000, 1, Nearest);
    let square = h.checked_ldexp(-12000).unwrap();
    let p = 117;
    let one = Float::from_f64(1., p, Nearest);
    let lead = one.checked_ldexp(12000).unwrap();
    let horizontal = Complex::new(h.clone(), square.clone());
    let vertical = Complex::new(square, h);
    for (s, lim) in [(horizontal, one.neg()), (vertical, lead.neg())] {
        let lo = c
            .checked_complex_l_log_derivative(&s, p, TowardNegative)
            .unwrap();
        let hi = c
            .checked_complex_l_log_derivative(&s, p, TowardPositive)
            .unwrap();
        assert_eq!(lo.im, lim);
        assert_eq!(hi.im, lim.next_up());
        assert_eq!(lo.re.next_up(), hi.re);
    }
}

#[cfg(feature = "lfunctions")]
#[test]
#[ignore = "paired timings for one shared evaluation and two separate calls"]
fn logarithmic_derivative_timings() {
    use std::{hint::black_box, time::Instant};
    let quartic = Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap();
    println!("q  Re(s) Im(s) bits  split (µs)  direct (µs) speedup");
    for (c, s, p) in [
        (Chi::principal(1).unwrap(), z(0.5, 14.), 96),
        (Chi::principal(1).unwrap(), z(0.5, 1024.), 192),
        (quartic.clone(), z(1., 0.), 96),
        (quartic.induce(30).unwrap(), z(2., 3.), 96),
        (Chi::quadratic(29).unwrap(), z(0.5, 64.), 192),
    ] {
        let run = |shared| {
            if shared {
                c.checked_complex_l_log_derivative(&s, p, Nearest).unwrap()
            } else {
                let v = c.checked_complex_l(&s, p + 32, Nearest).unwrap();
                let d = c.checked_complex_l_derivative(&s, p + 32, Nearest).unwrap();
                d.checked_div(&v, p, Nearest).unwrap()
            }
        };
        assert_eq!(run(false), run(true));
        let mut times = [Vec::with_capacity(9), Vec::with_capacity(9)];
        for i in 0..9 {
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                black_box(run(j == 1));
                times[j].push(start.elapsed().as_micros());
            }
        }
        let [a, b] = times.map(|mut t| {
            t.sort_unstable();
            t[4] as f64
        });
        println!(
            "{:>2} {:>5} {:>5} {p:>4} {a:>11.0} {b:>12.0} {:>6.2}x",
            c.modulus(),
            s.re.to_f64(),
            s.im.to_f64(),
            a / b
        );
    }
}

#[cfg(feature = "lfunctions")]
#[test]
fn sign_and_prime_power_weights_agree_with_the_formal_series() {
    use puremp::lfunctions::DirichletSeries;

    // At s=32 the absolute tail beyond N=128 is bounded by
    // ∑_{n>N} ln(n) n^(-32) < ∫_N^∞ x^(-31) dx < 2^(-210).
    // Enclose the independent prime sum using directed arithmetic.
    let w = 256;
    let tail = Float::from_int_exp(&Int::ONE, -210, w, Nearest);
    let s = f(32.);
    for c in [
        Chi::principal(1).unwrap(),
        Chi::quadratic(-4).unwrap(),
        Chi::quadratic(5).unwrap(),
        Chi::principal(30).unwrap(),
    ] {
        let series = DirichletSeries::from_euler_product(128, |p| c.euler_factor(p)).unwrap();
        let b = series.log_derivative_coefficients().unwrap();
        let (mut lo, mut hi) = (tail.neg(), tail.clone());
        for (j, coefficient) in b.iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            let n = j + 1;
            let p = (2..=n).find(|&p| n.is_multiple_of(p)).unwrap();
            let prime = Float::from_int(&Int::from(p), w, Nearest);
            let den = Float::from_int(&Int::from(n).pow(32), w, Nearest);
            let term = |m| {
                prime
                    .checked_ln(w, m)
                    .unwrap()
                    .checked_div(&den, w, m)
                    .unwrap()
            };
            let a = term(TowardNegative);
            let d = term(TowardPositive);
            // b gives the coefficients of −L′/L before multiplying
            // by ln p, including when n is a higher power of p.
            if coefficient == &Int::ONE {
                lo = lo.sub(&d, w, TowardNegative);
                hi = hi.sub(&a, w, TowardPositive);
            } else {
                assert_eq!(*coefficient, -Int::ONE);
                lo = lo.add(&a, w, TowardNegative);
                hi = hi.add(&d, w, TowardPositive);
            }
        }
        for (_, m) in MODES {
            let expected = lo.round(96, m);
            assert_eq!(expected, hi.round(96, m));
            assert_eq!(c.checked_l_log_derivative(&s, 96, m), Ok(expected));
        }
    }
}

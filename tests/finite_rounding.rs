//! Near-zero finite Dirichlet polynomials. Scaled reference values use
//! mpmath 1.4.1 at 220 decimal digits and exact powers of two.
#![cfg(feature = "lfunctions")]
use puremp::{
    Complex, Float, Int, Rational,
    RoundingMode::{self, *},
    lfunctions::DirichletSeries,
};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardZero,
    TowardNegative,
    TowardPositive,
    AwayFromZero,
];
const LN_2: &str = "0.6931471805599453094172321214581765680755001343602552541206800094933936219696947156058633269964186875";

fn step(k: i64) -> Float {
    Float::from_int_exp(&Int::ONE, -k, 1, Nearest)
}

fn polynomial(a: &[i32]) -> DirichletSeries {
    DirichletSeries::new(a.iter().copied().map(Int::from).collect()).unwrap()
}

fn product(factors: &[usize]) -> Vec<Int> {
    let mut v = vec![Int::ONE];
    for &n in factors {
        let len = v.len();
        v.resize(n * len, Int::ZERO);
        for j in (1..=len).rev() {
            let c = v[j - 1].clone();
            v[n * j - 1] -= c;
        }
    }
    v
}

fn scaled(a: &DirichletSeries, s: Complex<Float>, re: (i64, &str), im: (i64, &str)) {
    for m in MODES {
        let p = 149;
        let r = |v: &str| Float::from_rational(&v.parse::<Rational>().unwrap(), p, m);
        let got = a.checked_complex_partial_sum(&s, p, m).unwrap();
        assert_eq!(got.re.checked_ldexp(re.0).unwrap(), r(re.1), "real {m:?}");
        assert_eq!(
            got.im.checked_ldexp(im.0).unwrap(),
            r(im.1),
            "imaginary {m:?}"
        );
    }
}

#[test]
fn one_plus_two_to_a_tiny_power() {
    let a = polynomial(&[1, 1]);
    let p = 113;
    let two = Float::from_f64(2., p, Nearest);
    for k in [512, 6000, 65536] {
        let t = step(k);
        for m in MODES {
            // Re(1+2^(-it)) is strictly below 2.
            let below = if matches!(m, TowardZero | TowardNegative) {
                two.next_down()
            } else {
                two.clone()
            };
            let above = if matches!(m, AwayFromZero | TowardPositive) {
                two.next_up()
            } else {
                two.clone()
            };
            let z = Complex::new(Float::zero(1), t.neg());
            let v = a.checked_complex_partial_sum(&z, p, m).unwrap();
            assert_eq!(v.re, below);
            assert_eq!(
                v.im.checked_ldexp(k).unwrap(),
                Float::from_rational(&LN_2.parse().unwrap(), p, m)
            );
            assert_eq!(a.checked_partial_sum(&t, p, m), Ok(below));
            assert_eq!(a.checked_partial_sum(&t.neg(), p, m), Ok(above));
            let real = Complex::new(t.clone(), Float::from_f64(-0., 1, Nearest));
            let v = a.checked_complex_partial_sum(&real, p, m).unwrap();
            assert!(v.im.is_zero() && v.im.is_sign_negative());
        }
    }
}

#[test]
fn integer_midpoints_and_wide_constants() {
    let t = step(6000);
    for k in [16, 18] {
        let a = polynomial(&[k, 1]);
        let f = |j| Float::from_f64(f64::from(j), 4, Nearest);
        // k+1 is exactly halfway between consecutive 4-bit results.
        assert_eq!(a.checked_partial_sum(&t, 4, Nearest), Ok(f(k)));
        assert_eq!(a.checked_partial_sum(&t.neg(), 4, Nearest), Ok(f(k + 2)));
    }
    let a = DirichletSeries::new(vec![Int::ONE.mul_2k(16384), Int::ONE]).unwrap();
    let base = step(-16384).round(97, Nearest);
    for m in MODES {
        let want = if matches!(m, TowardPositive | AwayFromZero) {
            base.next_up()
        } else {
            base.clone()
        };
        assert_eq!(a.checked_partial_sum(&t, 97, m), Ok(want));
    }
}

#[test]
fn correction_crosses_a_boundary_of_a_wide_integer() {
    let p = 113;
    let h = Int::ONE.mul_2k(16384);
    // This tie rounds up in magnitude. The perturbed sum rounds down.
    let midpoint = h.add(&Int::from(3).mul_2k(16384 - p));
    let b = Int::ONE.mul_2k(6001);
    let t = step(6000);
    for base in [h, midpoint] {
        for sign in [1, -1] {
            // F(0) = sign·(base+1). At t the change is approximately
            // −sign·2 ln 2, so |F(t)| is between base−1 and base.
            let a = DirichletSeries::new(vec![
                base.add_u64(1).sub(&b).mul(&Int::from(sign)),
                b.mul(&Int::from(sign)),
            ])
            .unwrap();
            let inside = base.sub_u64(1).mul(&Int::from(sign));
            for m in MODES {
                assert_eq!(
                    a.checked_partial_sum(&t, p, m),
                    Ok(Float::from_int(&inside, p, m)),
                    "{sign} {m:?}"
                );
            }
        }
    }
}

#[test]
fn vanished_logarithmic_moments() {
    // ∏(1−p^(-it)), using 2i sin(t ln(p)/2) exp(−it ln(p)/2)
    // to obtain references without subtracting nearly equal values.
    for (factors, x, y) in [
        (
            &[2][..],
            "0.2402265069591007123335512631633324858652764757972727934334320668118326911299172360999741317219634955",
            LN_2,
        ),
        (
            &[2, 3],
            "-0.7615000104188089864291227168365038856423016233523628778509644288689945830303387995046304650300893342",
            "0.6822124272425817713157180627634281632943245628832858955934043591576493202933857810701219103277968927",
        ),
        (
            &[2, 3, 5, 7, 11],
            "22.14566466502815406913163346519792408859065521517491627015939337915708494582448293031706550873727213",
            "5.718697649786554838640883309134725445074254432271638543759314194307258443678278804405043416787476672",
        ),
        (
            &[2; 12],
            "0.012300011926378439844143737537370825397498395822413744886802205282139719333507520775074567088014101",
            "-0.05115431152573750304831695204895675250531116295156148926099031574503448027612369753635751921895684661",
        ),
    ] {
        let a = DirichletSeries::new(product(factors)).unwrap();
        let k = factors.len() as i64;
        scaled(
            &a,
            Complex::new(Float::zero(1), step(6000)),
            ((k + k % 2) * 6000, x),
            ((k + 1 - k % 2) * 6000, y),
        );
    }
    // M₂ vanishes even though M₁ does not. Re F starts at t⁴.
    scaled(
        &polynomial(&[3, -4, 0, 1]),
        Complex::new(Float::zero(1), step(6000)),
        (
            24000,
            "0.1154175492915417259437488588839063857591581462792654118880783986185335552527979898131563286157959937",
        ),
        (
            6000,
            "1.386294361119890618834464242916353136151000268720510508241360018986787243939389431211726653992837375",
        ),
    );
}

#[test]
fn dense_moments_include_prime_squares_and_skip_zero_coefficients() {
    // Through 17² with a(17) = 0. The constant is zero and at this t
    // the scaled components round like −M₂/2 and −M₁ respectively.
    let mut a: Vec<i32> = (1..=289).map(|j| j % 7 - 3).collect();
    a[0] = 1;
    assert_eq!(a.iter().sum::<i32>(), 0);
    scaled(
        &polynomial(&a),
        Complex::new(Float::zero(1), step(6000)),
        (
            12000,
            "31.09904300841536755826865521507387500111531480992653105796655494744645924513231718998175842195487507",
        ),
        (
            6000,
            "9.613090156115813909026653706494785418116049666976966593897495667727107975163528283435367847869341211",
        ),
    );
}

#[test]
fn small_residual_after_exact_grouping() {
    // (1−2^−s)(1−3^−s)(1+2^9000(1−5^−s)). The mixed coefficient
    // of ln(2) ln(3) survives cancellation of 9000-bit weights.
    let mut v = product(&[2, 3, 5]);
    for a in &mut v {
        *a = a.mul_2k(9000);
    }
    for (a, b) in v.iter_mut().zip(product(&[2, 3])) {
        *a += b;
    }
    scaled(
        &DirichletSeries::new(v).unwrap(),
        Complex::new(Float::zero(1), step(12000)),
        (
            24000,
            "-0.7615000104188089864291227168365038856423016233523628778509644288689945830303387995046304650300893342",
        ),
        (
            27000,
            "-1.225586987086993620426610717531491782155572194898062326234357607819732438418299544193178430922761375",
        ),
    );
}

#[test]
fn mixed_directions() {
    let a = polynomial(&[1, -1]);
    scaled(
        &a,
        Complex::new(step(1000), step(65000)),
        (1000, LN_2),
        (65000, LN_2),
    );
    // The linear and quadratic terms have comparable real parts.
    scaled(
        &a,
        Complex::new(step(12001).neg(), step(6000)),
        (
            12000,
            "-0.1063470833208719423750647975657557981724735913828548336269079379348641198549301217029575317762458483",
        ),
        (6000, LN_2),
    );
    // Re(s²) vanishes exactly on this diagonal, leaving a cubic term.
    let t = Float::from_int_exp(&Int::ONE.mul_2k(90).add_u64(1), -6090, 91, Nearest);
    scaled(
        &polynomial(&[1, -2, 0, 1]),
        Complex::new(t.clone(), t),
        (
            18000,
            "0.6660493039778589594377071668375521173794105091131153455716619263922168834700170949652939032357722373",
        ),
        (
            12000,
            "0.9609060278364028493342050542057573589134738155623304579556797225831110539832692910476604176338443783",
        ),
    );
}

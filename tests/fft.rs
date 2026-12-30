//! Numerical transforms compared with a direct, higher-precision DFT.
#![cfg(feature = "fft")]

use puremp::{
    Complex, Error, Float, Int,
    RoundingMode::Nearest,
    fft::{convolve, convolve_real, fft, ifft},
};

type C = Complex<Float>;
const P: u64 = 128;
const REF: u64 = 200;
fn num(i: i64) -> Float {
    Float::from_int(&Int::from(i), REF, Nearest)
}
fn signal(n: usize) -> Vec<C> {
    (0..n)
        .map(|i| C::new(num((11 * i % 13) as i64 - 6), num((7 * i % 11) as i64 - 5)))
        .collect()
}
fn close(z: &C, target: &C) {
    let tol = Float::from_int_exp(&Int::ONE, -108, P, Nearest);
    assert_eq!(z.re.precision(), P);
    assert_eq!(z.im.precision(), P);
    assert!(z.re.sub(&target.re, REF, Nearest).abs() < tol);
    assert!(z.im.sub(&target.im, REF, Nearest).abs() < tol);
}

#[test]
fn forward_matches_direct_dft() {
    for n in [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 16, 17, 19, 21, 22, 23, 25, 27, 29, 31, 35, 37, 42,
        44, 49, 60, 105, 121, 143, 183, 296, 366,
    ] {
        let x = signal(n);
        let y = fft(&x, P).unwrap();
        let step =
            Float::pi(REF, Nearest)
                .mul(&num(-2), REF, Nearest)
                .div(&num(n as i64), REF, Nearest);
        let roots: Vec<_> = (0..n)
            .map(|k| {
                let angle = step.mul(&num(k as i64), REF, Nearest);
                C::new(angle.cos(REF, Nearest), angle.sin(REF, Nearest))
            })
            .collect();
        assert_eq!(y.len(), n);
        for (k, z) in y.iter().enumerate() {
            let mut direct = C::new(num(0), num(0));
            for (j, v) in x.iter().enumerate() {
                direct += v.mul(&roots[k * j % n]);
            }
            close(z, &direct);
        }
    }
}

#[test]
fn inverse_normalization() {
    for n in [
        1, 2, 4, 7, 16, 21, 32, 67, 128, 289, 361, 384, 514, 529, 625, 729, 841, 961, 1000, 1536,
    ] {
        let x = signal(n);
        let y = ifft(&fft(&x, P).unwrap(), P).unwrap();
        for (a, b) in y.iter().zip(x) {
            close(a, &b);
        }
    }
}

#[test]
fn convolution_is_linear() {
    for (m, n) in [(1, 1), (1, 7), (3, 5), (7, 11), (13, 4)] {
        let (a, b) = (signal(m), signal(n));
        let mut expected = vec![C::new(num(0), num(0)); m + n - 1];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                expected[i + j] += x.mul(y);
            }
        }
        let result = convolve(&a, &b, P).unwrap();
        assert_eq!(result.len(), expected.len());
        for (z, t) in result.iter().zip(expected) {
            close(z, &t);
        }
    }
    let actual = convolve_real(&[num(2), num(1)], &[num(3), num(-5), num(4)], P).unwrap();
    assert_eq!(actual, [num(6), num(-7), num(3), num(4)]);
}

#[test]
fn tiny_signal_and_large_exponents() {
    for exponent in [-5000, 5000] {
        let x = Float::from_int_exp(&Int::ONE, exponent, P, Nearest);
        let data = [C::new(x.clone(), num(0)), C::new(num(0), num(0))];
        let y = fft(&data, P).unwrap();
        assert_eq!(y[0].re, x);
        assert_eq!(y[1].re, x);
    }
}

#[test]
fn empty_and_invalid_inputs() {
    assert!(fft(&[], P).unwrap().is_empty());
    assert!(ifft(&[], P).unwrap().is_empty());
    assert!(convolve(&[], &signal(2), P).unwrap().is_empty());
    assert!(convolve_real(&[num(1)], &[], P).unwrap().is_empty());
    assert_eq!(fft(&signal(1), 0), Err(Error::Domain));
    assert_eq!(fft(&signal(1), u64::MAX), Err(Error::Overflow));
    for invalid in [Float::nan(P), Float::infinity(P), Float::neg_infinity(P)] {
        let bad = [C::new(num(1), invalid)];
        assert_eq!(fft(&bad, P), Err(Error::Domain));
        assert_eq!(ifft(&bad, P), Err(Error::Domain));
        assert_eq!(convolve(&signal(1), &bad, P), Err(Error::Domain));
    }
}

#[test]
fn extreme_precision_and_exponents_are_rejected() {
    assert_eq!(fft(&signal(1), 1 << 30), Err(Error::ResourceLimit));
    assert_eq!(
        convolve(&signal(1), &signal(2), 1 << 30),
        Err(Error::ResourceLimit)
    );
    for e in [i64::MIN, i64::MAX] {
        let x = Float::from_int_exp(&Int::ONE, e, 1, Nearest);
        let input = [C::new(x.clone(), num(0))];
        assert_eq!(fft(&input, P), Err(Error::Overflow));
        assert_eq!(ifft(&input, P), Err(Error::Overflow));
        assert_eq!(convolve_real(&[num(1)], &[x], P), Err(Error::Overflow));
    }
}

#[test]
fn reuse_plans_and_scratch_without_carrying_samples() {
    use puremp::{FftPlan, FftWorkspace};
    let mut work = FftWorkspace::new();
    for n in [0, 1, 2, 8, 73, 22, 17, 4, 3, 44, 50, 105, 183, 366, 71] {
        let plan = FftPlan::new(n, P).unwrap();
        assert_eq!(plan.len(), n);
        assert_eq!(plan.precision(), P);
        assert_eq!(plan.is_empty(), n == 0);
        assert_eq!(plan.workspace_len() == 0, n == 0 || n.is_power_of_two());
        for scale in [1, -1, 0] {
            let mut data = signal(n);
            for z in &mut data {
                z.re = z.re.mul(&num(scale), REF, Nearest);
                z.im = z.im.mul(&num(scale), REF, Nearest);
            }
            let original = data.clone();
            let expected = plan.fft(&data).unwrap();
            let before = work.capacity();
            plan.fft_in_place(&mut data, &mut work).unwrap();
            assert_eq!(data, expected);
            assert!(work.capacity() >= plan.workspace_len());
            if before >= plan.workspace_len() {
                assert_eq!(work.capacity(), before);
            }
            plan.ifft_in_place(&mut data, &mut work).unwrap();
            assert_eq!(data, plan.ifft(&expected).unwrap());
            for (x, y) in data.iter().zip(original) {
                close(x, &y);
            }
        }
    }
}

#[test]
fn workspace_size_tracks_the_selected_algorithm() {
    use puremp::FftPlan;
    for (n, needed) in [
        (0, 0),
        (128, 0),
        (3, 3),
        (75, 75),
        (210, 210),
        (2400, 2400),
        (11, 11),
        (22, 22),
        (31, 31),
        (37, 128),
        (74, 256),
        (143, 143),
        (148, 512), // a packed row cannot hold a 128-point convolution
        (183, 183), // 3 convolutions of length 128 followed by a radix-three stage
        (296, 296), // radix-two stages after 8 convolutions
        (366, 366), // packed real transform drops the final radix-two stage
        (257, 1024),
    ] {
        let plan = FftPlan::new(n, 93).unwrap();
        assert_eq!(plan.workspace_len(), needed, "n={n}");
        let mut work = plan.workspace();
        let before = work.capacity();
        let mut data = signal(n);
        plan.fft_in_place(&mut data, &mut work).unwrap();
        plan.ifft_in_place(&mut data, &mut work).unwrap();
        assert_eq!(work.capacity(), before);
        if needed == n {
            let x = signal(n).into_iter().map(|z| z.re).collect::<Vec<_>>();
            let (mut bins, mut back) = (Vec::new(), Vec::new());
            plan.rfft_into(&x, &mut bins, &mut work).unwrap();
            plan.irfft_into(&bins, &mut back, &mut work).unwrap();
            assert_eq!(work.capacity(), before);
            assert!(
                x.iter()
                    .zip(back)
                    .all(|(a, b)| (a - b).abs() < num(1).ldexp(-75))
            );
        }
    }
}

#[test]
fn plan_checks_before_mutation() {
    use puremp::FftPlan;
    assert!(matches!(FftPlan::new(usize::MAX, P), Err(Error::Overflow)));
    let plan = FftPlan::new(3, P).unwrap();
    let mut work = plan.workspace();
    let mut data = signal(2);
    let original = data.clone();
    assert_eq!(plan.fft_in_place(&mut data, &mut work), Err(Error::Domain));
    assert_eq!(data, original);
    data.push(C::new(num(0), Float::infinity(P)));
    let original = data.clone();
    assert_eq!(plan.ifft_in_place(&mut data, &mut work), Err(Error::Domain));
    assert_eq!(data, original);
}

#[cfg(feature = "poly")]
#[test]
fn exact_fft_polynomials_match_schoolbook() {
    use puremp::Poly;
    let inputs = |n: usize, shift: u64| {
        Poly::new(
            (0..n)
                .map(|k| {
                    let signed = Int::from((k * 137 % 503) as i64 - 250);
                    signed.mul_2k(shift).add_u64(k as u64)
                })
                .collect(),
        )
    };
    for (m, n, bits) in [
        (0, 2, 8),
        (1, 1, 10),
        (2, 3, 0),
        (17, 19, 45),
        (65, 109, 217),
        (9, 13, 1024),
    ] {
        let (a, b) = (inputs(m, bits), inputs(n, bits));
        assert_eq!(a.mul_fft(&b).unwrap(), a.mul_no_hook(&b));
    }
}

#[cfg(feature = "poly")]
#[test]
fn real_and_complex_fft_polynomials() {
    use puremp::Poly;
    let a = Poly::new(signal(15));
    let b = Poly::new(signal(9));
    let c = a.mul_fft(&b, P).unwrap();
    let d = a.mul_no_hook(&b);
    assert_eq!(c.degree(), d.degree());
    for (x, y) in c.coeffs().iter().zip(d.coeffs()) {
        close(x, y);
    }
    let a = Poly::new(vec![
        num(1),
        num(-1),
        Float::from_int_exp(&Int::ONE, -4000, P, Nearest),
    ]);
    let c = a.mul_fft(&a, P).unwrap();
    let d = a.mul_no_hook(&a);
    assert_eq!(c.degree(), Some(4));
    assert_eq!(c.leading(), d.leading());
    for (x, y) in c.coeffs().iter().zip(d.coeffs()) {
        assert!((x - y).abs() < Float::from_int_exp(&Int::ONE, -108, P, Nearest));
    }
    assert_eq!(a.mul_fft(&Poly::zero(), P).unwrap(), Poly::zero());
    assert_eq!(a.mul_fft(&a, 0), Err(Error::Domain));
}

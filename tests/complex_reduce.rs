//! Single-rounding operations compared with rational complex arithmetic.
#![cfg(all(feature = "float", feature = "complex"))]

use puremp::{Complex, Error, Float, Int, Rational, RoundingMode::*};

type C = Complex<Float>;

fn f(n: i64, e: i64) -> Float {
    Float::from_int_exp(&Int::from(n), e, 64, Nearest)
}

#[test]
fn rational_reference_for_each_component_and_mode() {
    let mut seed = 472015701u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut value = || {
        Float::from_int_exp(
            &Int::from(random() as i64),
            (random() % 301) as i64 - 150,
            random() % 270 + 1,
            Nearest,
        )
    };
    let rational = |z: &C| Complex::new(z.re.to_rational().unwrap(), z.im.to_rational().unwrap());
    let mut sample = || {
        (0..17)
            .map(|_| C::new(value(), value()))
            .collect::<Vec<_>>()
    };
    let (xs, ys) = (sample(), sample());
    let mut sum = Complex::new(Rational::ZERO, Rational::ZERO);
    let mut dot = sum.clone();
    let mut inner = sum.clone();
    for (i, (x, y)) in xs.iter().zip(&ys).enumerate() {
        let (a, b) = (rational(x), rational(y));
        let product = a.mul(&b);
        sum = sum.add(&a);
        dot = dot.add(&product);
        inner = inner.add(&a.conj().mul(&b));
        let fused = product.add(&a);
        let v = &xs[..=i];
        let w = &ys[..=i];
        let parts = v
            .iter()
            .flat_map(|z| [z.re.clone(), z.im.clone()])
            .collect::<Vec<_>>();
        for p in [1, 2, 24, 53, 64, 127, 256] {
            for mode in [
                Nearest,
                TowardZero,
                TowardPositive,
                TowardNegative,
                AwayFromZero,
            ] {
                let check = |z: C, target: &Complex<Rational>| {
                    assert_eq!(z.re, Float::from_rational(&target.re, p, mode));
                    assert_eq!(z.im, Float::from_rational(&target.im, p, mode));
                    assert_eq!((z.re.precision(), z.im.precision()), (p, p));
                };
                check(x.checked_mul(y, p, mode).unwrap(), &product);
                check(x.checked_fma(y, x, p, mode).unwrap(), &fused);
                check(C::checked_sum(v, p, mode).unwrap(), &sum);
                check(C::checked_dot(v, w, p, mode).unwrap(), &dot);
                check(C::checked_inner_product(v, w, p, mode).unwrap(), &inner);
                assert_eq!(
                    C::checked_squared_norm(v, p, mode),
                    Float::checked_dot(&parts, &parts, p, mode)
                );
                assert_eq!(
                    C::checked_norm(v, p, mode),
                    Float::checked_norm(&parts, p, mode)
                );
            }
        }
    }
}

#[test]
fn preserve_residuals_across_extreme_cancellation() {
    let huge = Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest);
    let small = f(1, -3000);
    let x = C::new(huge.clone(), small.clone());
    let y = C::new(f(1, 0), f(1, 0));
    let z = C::new(huge.neg(), huge.neg());
    // (H + it)(1 + i) - (H + iH) = -t + it.
    assert_eq!(
        x.checked_fma(&y, &z, 64, Nearest).unwrap(),
        C::new(small.neg(), small)
    );
    let xs = [x.clone(), y.clone(), x.neg()];
    let scale = C::new(huge.clone(), f(0, 0));
    let ys = [scale.clone(), y.clone(), scale.clone()];
    assert_eq!(C::checked_sum(&xs, 64, Nearest).unwrap(), y);
    assert_eq!(
        C::checked_dot(&xs, &ys, 64, Nearest).unwrap(),
        C::new(f(0, 0), f(2, 0))
    );
    assert_eq!(
        C::checked_inner_product(&xs, &ys, 64, Nearest).unwrap(),
        C::new(f(2, 0), f(0, 0))
    );
    assert_eq!(
        C::checked_norm(core::slice::from_ref(&scale), 1, Nearest).unwrap(),
        huge
    );
    assert_eq!(
        C::checked_squared_norm(&[scale], 64, Nearest),
        Err(Error::Overflow)
    );
}

#[test]
fn validation_empty_inputs_and_signed_zeros() {
    let z = C::new(f(0, 0), f(0, 0));
    let x = C::new(f(1, 0), f(1, 0));
    for mode in [Nearest, TowardNegative] {
        assert_eq!(C::checked_sum(&[], 53, mode).unwrap(), z);
        assert!(
            !C::checked_inner_product(&[], &[], 53, mode)
                .unwrap()
                .im
                .is_sign_negative()
        );
        assert!(!C::checked_norm(&[], 53, mode).unwrap().is_sign_negative());
        let square = x.checked_mul(&x, 0, mode).unwrap();
        assert_eq!(square.re.precision(), 1);
        assert!(square.re.is_zero());
        assert_eq!(square.re.is_sign_negative(), mode == TowardNegative);
    }
    let a = [x.clone()];
    assert_eq!(C::checked_dot(&a, &[], 80, Nearest), Err(Error::Domain));
    assert_eq!(
        C::checked_inner_product(&[], &a, 80, Nearest),
        Err(Error::Domain)
    );
    for v in [Float::nan(64), Float::infinity(64), Float::neg_infinity(64)] {
        let b = [C::new(f(0, 0), v)];
        assert_eq!(x.checked_mul(&b[0], 80, Nearest), Err(Error::Domain));
        assert_eq!(z.checked_fma(&x, &b[0], 80, Nearest), Err(Error::Domain));
        assert_eq!(C::checked_dot(&b, &a, 80, Nearest), Err(Error::Domain));
        assert_eq!(
            C::checked_inner_product(&a, &b, 80, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(C::checked_sum(&b, 80, Nearest), Err(Error::Domain));
        assert_eq!(C::checked_norm(&b, 80, Nearest), Err(Error::Domain));
    }
}

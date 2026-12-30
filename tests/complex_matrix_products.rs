//! Exact products of complex matrices, with and without a conjugate transpose.
#![cfg(all(feature = "matrix", feature = "float", feature = "complex"))]
use puremp::{Complex, Error, Float, Int, Matrix, RoundingMode::*};

type C = Complex<Float>;
type M = Matrix<C>;

fn sample(m: usize, n: usize) -> M {
    Matrix::from_fn(m, n, |i, j| {
        let k = (9 * i + 17 * j) as i64;
        C::new(
            Float::from_int_exp(&Int::from(k % 19 - 9), k % 31 - 15, 53, Nearest),
            Float::from_int_exp(&Int::from(k % 23 - 11), k % 75 - 38, 160, Nearest),
        )
    })
}

#[test]
fn rectangular_rational_reference() {
    let a = sample(11, 7);
    let b = sample(11, 3);
    let exact = |x: &M| {
        Matrix::from_fn(x.rows(), x.cols(), |i, j| {
            let z = x.get(i, j);
            Complex::new(z.re.to_rational().unwrap(), z.im.to_rational().unwrap())
        })
    };
    assert_eq!(a.adjoint().adjoint(), a);
    let expected = exact(&a).adjoint().mul(&exact(&b));
    for mode in [
        Nearest,
        TowardZero,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
    ] {
        for p in [1, 17, 53, 130] {
            let product = a.checked_adjoint_mul(&b, p, mode).unwrap();
            assert_eq!(
                product,
                a.adjoint().checked_complex_mul(&b, p, mode).unwrap()
            );
            assert_eq!((product.rows(), product.cols()), (7, 3));
            for (z, value) in product.as_slice().iter().zip(expected.as_slice()) {
                assert_eq!(z.re, Float::from_rational(&value.re, p, mode));
                assert_eq!(z.im, Float::from_rational(&value.im, p, mode));
                assert_eq!((z.re.precision(), z.im.precision()), (p, p));
            }
        }
    }
    let gram = a.checked_adjoint_mul(&a, 128, Nearest).unwrap();
    assert_eq!(gram, gram.adjoint());
}

#[test]
fn dimensions_precision_and_special_values() {
    let empty = sample(3, 0);
    let zeros = empty
        .checked_complex_mul(&sample(0, 2), 97, Nearest)
        .unwrap();
    assert_eq!((zeros.rows(), zeros.cols()), (3, 2));
    assert!(
        zeros
            .as_slice()
            .iter()
            .all(|z| z.re.is_zero() && z.im.is_zero() && z.re.precision() == 97)
    );
    let tall = sample(usize::MAX, 0);
    assert_eq!(tall.adjoint(), sample(0, usize::MAX));
    assert_eq!(
        tall.checked_complex_mul(&sample(0, 2), 64, Nearest),
        Err(Error::Overflow)
    );
    let mut a = sample(3, 2);
    assert_eq!(a.checked_complex_mul(&a, 64, Nearest), Err(Error::Domain));
    assert_eq!(a.checked_adjoint_mul(&a, 0, Nearest), Err(Error::Domain));
    assert_eq!(
        a.checked_adjoint_mul(&a, 1 << 30, Nearest),
        Err(Error::ResourceLimit)
    );
    a.as_mut_slice()[0].im = Float::nan(97);
    assert_eq!(
        a.checked_adjoint_mul(&empty, 64, Nearest),
        Err(Error::Domain)
    );
}

#[test]
#[cfg(feature = "parallel")]
fn parallel_matches_full_serial_sum() {
    use puremp::parallel::with_threads;
    let (a, b) = (sample(49, 36), sample(49, 27));
    let adj = a.adjoint();
    let serial = a.checked_adjoint_mul(&b, 73, TowardPositive).unwrap();
    for n in [1, 2, 5] {
        with_threads(n, || {
            assert_eq!(
                a.checked_adjoint_mul_parallel(&b, 73, TowardPositive)
                    .unwrap(),
                serial
            );
            assert_eq!(
                adj.checked_complex_mul_parallel(&b, 73, TowardPositive)
                    .unwrap(),
                serial
            );
        });
    }
}

#[test]
#[cfg(feature = "linalg")]
fn triangular_residual_retains_the_small_rhs() {
    use puremp::linalg::ComplexCholesky;
    let power = |e| Float::from_int_exp(&Int::ONE, e, 80, Nearest);
    let z = C::new(Float::zero(80), Float::zero(80));
    let one = C::new(power(0), Float::zero(80));
    let a = C::new(power(1000), power(1001));
    let tiny = C::new(power(-3000), power(-3001));
    let l = Matrix::from_rows(vec![
        vec![one.clone(), z.clone(), z.clone()],
        vec![z.clone(), one.clone(), z],
        vec![a.clone(), a.neg(), one.clone()],
    ]);
    let rhs = [one.clone(), one, tiny.clone()];
    let solution = ComplexCholesky { l }.solve(&rhs, 80).unwrap();
    assert_eq!(solution[2], tiny);
}

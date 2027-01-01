//! Check dense arithmetic against scalar reductions, including word boundaries.
#![cfg(all(feature = "int", feature = "matrix"))]
use puremp::{Int, Matrix, Ring};

fn verify<T: Ring + Send + Sync + core::fmt::Debug>(a: &Matrix<T>, b: &Matrix<T>) {
    let exact = Matrix::from_fn(a.rows(), b.cols(), |i, j| {
        (0..a.cols()).fold(a.get(i, 0).zero(), |s, k| {
            s + a.get(i, k).clone() * b.get(k, j).clone()
        })
    });
    assert_eq!(a.mul(b), exact);
    #[cfg(feature = "parallel")]
    puremp::parallel::with_threads(4, || assert_eq!(a.mul_parallel(b), exact));
}

#[test]
fn negative_extremes_and_cancellation() {
    for (m, k, n) in [(3, 4, 4), (4, 4, 4), (5, 7, 6), (4, 8, 11), (32, 35, 29)] {
        for bits in [0, 29, 30, 31, 60, 61, 62, 63, 64, 190] {
            let x = Int::ONE.mul_2k(bits);
            let y = x.sub(&Int::ONE);
            let a = Matrix::from_fn(m, k, |i, j| match i {
                0 => x.neg(),
                1 => y.clone(),
                2 => Int::ZERO,
                _ if (i + j) % 2 == 0 => x.clone(),
                _ => y.neg(),
            });
            let b = Matrix::from_fn(k, n, |i, j| match j {
                0 => x.neg(),
                1 => y.clone(),
                2 => Int::ZERO,
                _ if (i + j) % 2 == 0 => y.clone(),
                _ => y.neg(),
            });
            verify(&a, &b);
        }
    }
}

#[cfg(feature = "rational")]
#[test]
fn denominator_clearing_rectangles() {
    use puremp::Rational as Q;
    for bits in [0, 1, 13, 64, 160, 511, 513] {
        let d = Int::ONE.mul_2k(bits);
        let mut next = 27u64;
        let mut value = |i: usize, j: usize| {
            next = next.wrapping_mul(6364136223846793005).wrapping_add(1);
            if i == 1 || j == 2 {
                return Q::ZERO;
            }
            let a = Int::from((next >> 48) as i64 - 32768);
            let q = match bits {
                0 => Int::ONE,
                1 => Int::from(1 + (next >> 16) % 21),
                13 => Int::from(1 + (next >> 16) % 8191),
                _ => d.clone(),
            };
            Q::new(a, q)
        };
        for (m, k, n) in [(4, 6, 7), (8, 11, 5), (7, 9, 15)] {
            let a = Matrix::from_fn(m, k, &mut value);
            let b = Matrix::from_fn(k, n, &mut value);
            verify(&a, &b);
        }
    }
    let x = Matrix::from_fn(29, 24, |i, j| Q::new(Int::from(i), Int::from(j + 1)));
    verify(&x, &x.transpose());
}

#[cfg(feature = "rational")]
#[test]
fn large_shared_denominators_and_mixed_scales() {
    use puremp::Rational as Q;
    let d = Int::ONE.mul_2k(1536).sub(&Int::ONE);
    let a = Matrix::from_fn(6, 8, |i, j| {
        if i == 0 || j == 4 {
            return Q::ZERO;
        }
        let n = Int::from(i * 11 + j + 1);
        Q::new(n, d.mul(&Int::from(i + j + 1)))
    });
    let b = Matrix::from_fn(8, 7, |i, j| {
        let n = Int::from(i * 13 + j + 2);
        if j == 1 {
            return Q::ZERO;
        }
        Q::new(n, d.mul(&Int::from((i + j) % 3 + 1)))
    });
    verify(&a, &b);
    verify(&b.transpose(), &a.transpose());
    let c = Matrix::from_fn(8, 7, |i, j| Q::from((i + j) as i64 - 5));
    verify(&a, &c);
    verify(&c.transpose(), &a.transpose());

    // Unrelated denominators force the scalar path for the whole block.
    let varied = Matrix::from_fn(4, 6, |i, j| {
        Q::new(Int::ONE, d.add(&Int::from(i * 6 + j + 2)))
    });
    verify(&varied, &varied.transpose());
}

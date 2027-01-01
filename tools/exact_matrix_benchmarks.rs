//! Paired workloads for tools/benchmarks.py --exact-matrix.
use puremp::{Int, Matrix, Rational as Q, Ring};
use std::hint::black_box;
mod benchmark_measure;
use benchmark_measure::measure;

fn product<T: Ring + std::fmt::Debug>(name: &str, a: &Matrix<T>) {
    let b = a.transpose();
    let run = || black_box(a).mul(black_box(&b));
    let expected = Matrix::from_fn(a.rows(), a.rows(), |i, j| {
        (0..a.cols()).fold(a.get(i, 0).zero(), |s, k| {
            s + a.get(i, k).clone() * a.get(j, k).clone()
        })
    });
    assert_eq!(run(), expected);
    measure(name, run);
}

fn system(name: &str, a: &Matrix<Q>) {
    let n = a.rows();
    let b = (0..n)
        .map(|i| (0..n).fold(Q::ZERO, |s, j| s + a.get(i, j).clone()))
        .collect::<Vec<_>>();
    let rank = || black_box(a).rank();
    let solve = || black_box(a).solve(black_box(&b)).unwrap();
    let inverse = || black_box(a).inverse().unwrap();
    assert_eq!(rank(), n);
    assert_eq!(solve(), vec![Q::ONE; n]);
    assert_eq!(a.mul(&inverse()), Matrix::<Q>::identity(n));
    measure(&format!("rank, {name}"), rank);
    measure(&format!("solve, {name}"), solve);
    measure(&format!("inverse, {name}"), inverse);

    // One repeated column forces exact rank determination on singular inputs.
    let deficient = Matrix::from_fn(n, n, |i, j| a.get(i, j % (n - 1)).clone());
    let singular_rank = || black_box(&deficient).rank();
    assert_eq!(singular_rank(), n - 1);
    measure(&format!("rank, {name}, repeated column"), singular_rank);
}

fn main() {
    let mut seed = 23_u64;
    let a = Matrix::from_fn(32, 32, |_, _| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        Int::from((seed >> 56) as i32 - 128)
    });
    product("integer Gram product, 32 by 32, 8-bit entries", &a);
    for shift in [40, 160] {
        let wide = Matrix::from_fn(32, 32, |i, j| a.get(i, j).mul_2k(shift));
        product(
            &format!("integer Gram product, 32 by 32, shift {shift}"),
            &wide,
        );
    }
    let q = Matrix::from_fn(32, 32, |i, j| {
        Q::new(a.get(i, j).clone(), Int::from(1 + (i * 19 + j * 11) % 29))
    });
    product("rational Gram product, 32 by 32, small denominators", &q);

    let h = Matrix::from_fn(16, 16, |i, j| Q::new(Int::ONE, Int::from(1 + i + j)));
    system("Hilbert 16 by 16", &h);
    // Cyclically permute a strictly diagonally dominant matrix. Force the
    // leading element to vanish so solving requires a row interchange.
    let pivot = Matrix::from_fn(16, 16, |i, j| {
        if i == 0 && j == 0 {
            Q::ZERO
        } else if (i + 1) % 16 == j {
            Q::from(2048)
        } else {
            q.get(i, j).clone()
        }
    });
    system("rational 16 by 16, row pivot", &pivot);
}

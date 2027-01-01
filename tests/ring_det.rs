//! Division-free determinant & characteristic polynomial (Samuelson–Berkowitz)
//! over commutative rings — including non-field rings where Bareiss/Gaussian
//! cannot be used.
#![cfg(all(feature = "matrix", feature = "int"))]

use puremp::{Int, Matrix, RingMatrix};

fn im(rows: &[&[i64]]) -> Matrix<Int> {
    Matrix::from_rows(
        rows.iter()
            .map(|r| r.iter().map(|&x| Int::from_i64(x)).collect())
            .collect(),
    )
}

#[test]
fn berkowitz_matches_bareiss_over_int() {
    let cases: &[&[&[i64]]] = &[
        &[&[5]],
        &[&[1, 2], &[3, 4]],
        &[&[2, 0, 1], &[3, 1, 4], &[1, 5, 9]],
        &[&[1, 2, 3, 4], &[5, 6, 0, 8], &[9, 1, 2, 3], &[4, 5, 6, 0]],
        &[&[0, 0, 0], &[1, 2, 3], &[4, 5, 6]], // singular
    ];
    for rows in cases {
        let m = im(rows);
        assert_eq!(
            RingMatrix::det(&m),
            m.determinant(),
            "det mismatch for {rows:?}"
        );
    }
}

#[test]
fn charpoly_known_values() {
    // [[1,2],[3,4]] → x² − 5x − 2, low-to-high [-2, -5, 1]
    let m = im(&[&[1, 2], &[3, 4]]);
    assert_eq!(
        m.charpoly(),
        vec![Int::from_i64(-2), Int::from_i64(-5), Int::from_i64(1)]
    );
    assert_eq!(RingMatrix::det(&m), Int::from_i64(-2));
    // 1×1 → x − 7
    let m1 = im(&[&[7]]);
    assert_eq!(m1.charpoly(), vec![Int::from_i64(-7), Int::from_i64(1)]);
    assert_eq!(RingMatrix::det(&m1), Int::from_i64(7));
}

#[test]
fn determinant_over_composite_modint() {
    use puremp::ModInt;
    let m6 = Int::from_i64(6); // composite → ℤ/6ℤ is NOT a field
    let e = |v: i64| ModInt::new(Int::from_i64(v), m6.clone());
    let m = Matrix::from_rows(vec![
        vec![e(2), e(3), e(1)],
        vec![e(4), e(0), e(5)],
        vec![e(1), e(2), e(3)],
    ]);
    // det is a ring homomorphism: computing over ℤ then reducing mod 6 must agree.
    let int_det = im(&[&[2, 3, 1], &[4, 0, 5], &[1, 2, 3]]).determinant();
    assert_eq!(RingMatrix::det(&m), ModInt::new(int_det, m6));
}

#[cfg(feature = "poly")]
#[test]
fn determinant_over_polynomial_ring() {
    use puremp::Poly;
    let x = Poly::new(vec![Int::from_i64(0), Int::from_i64(1)]); // x
    let one = Poly::new(vec![Int::from_i64(1)]);
    // det [[x,1],[1,x]] = x² − 1
    let m = Matrix::from_rows(vec![vec![x.clone(), one.clone()], vec![one, x]]);
    assert_eq!(
        RingMatrix::det(&m),
        Poly::new(vec![Int::from_i64(-1), Int::from_i64(0), Int::from_i64(1)])
    );
}

#[cfg(feature = "rational")]
#[test]
fn berkowitz_matches_bareiss_over_rational() {
    use puremp::Rational;
    let r = |n: i64, d: i64| Rational::new(Int::from_i64(n), Int::from_i64(d));
    let m = Matrix::from_rows(vec![vec![r(1, 2), r(1, 3)], vec![r(1, 4), r(2, 3)]]);
    assert_eq!(RingMatrix::det(&m), m.determinant());
}

#[test]
fn weighted_cycles_paths_and_triangular_blocks() {
    // Two cycles with weights -6 and 20, one path to a cycle,
    // one isolated vertex and a fixed point with weight -2.
    let a = Matrix::from_fn(8, 8, |i, j| {
        let (target, w) = [
            (3, 3),
            (7, 5),
            (0, 7),
            (0, -2),
            (4, -2),
            (5, 0),
            (2, 1),
            (1, 4),
        ][i];
        Int::from(if j == target { w } else { 0 })
    });
    // X³(X+2)(X²+6)(X²-20)
    let expected = [0, 0, 0, -240, -120, -28, -14, 2, 1].map(Int::from);
    assert_eq!(a.charpoly(), expected);
    assert_eq!(a.transpose().charpoly(), expected);
    let b = Matrix::from_fn(5, 5, |i, j| {
        Int::from(if i == j {
            i as i32 - 2
        } else if j > i {
            19
        } else {
            0
        })
    });
    let expected = [0, 4, 0, -5, 0, 1].map(Int::from);
    assert_eq!(b.charpoly(), expected);
    assert_eq!(b.transpose().charpoly(), expected);
    let m = Int::from(6);
    let cycle = Matrix::from_fn(4, 4, |i, j| {
        puremp::ModInt::new(
            Int::from(if j == (i + 1) % 4 { [1, 2, 1, 3][i] } else { 0 }),
            m.clone(),
        )
    });
    assert_eq!(
        cycle.charpoly(),
        [0, 0, 0, 0, 1].map(|x| puremp::ModInt::new(x.into(), m.clone()))
    );
}

#[test]
fn dense_integer_polynomials_match_fraction_free_determinants() {
    for n in [6, 9, 13] {
        let a = Matrix::from_fn(n, n, |i, j| {
            // Force a row and column swap and a multi-prime signed lift.
            if i == 1 && j == 0 {
                return Int::ZERO;
            }
            let v = ((i + 4) * (j + 7) * (i + j + 5) % 97) as i64 - 48;
            if i == n - 1 {
                Int::from(v) * Int::from(2).pow(138)
            } else {
                Int::from(v)
            }
        });
        let c = a.charpoly();
        assert_eq!(c, a.charpoly_berkowitz());
        #[cfg(feature = "poly")]
        assert_eq!(c, a.characteristic_polynomial().coeffs());
        for offset in 0..=n {
            let t = Int::from(offset as i64 - 5);
            let value = c.iter().rev().fold(Int::ZERO, |acc, x| acc.mul(&t) + x);
            let m = Matrix::from_fn(n, n, |i, j| {
                if i == j {
                    &t - a.get(i, j)
                } else {
                    -a.get(i, j)
                }
            });
            assert_eq!(m.determinant(), value);
        }
    }
}

#[test]
#[cfg(feature = "rational")]
fn dense_rational_polynomials_clear_rows_and_fall_back_for_large_denominators() {
    use puremp::Rational as Q;
    for n in [5, 8, 11] {
        let a = Matrix::from_fn(n, n, |i, j| {
            let x = ((i + 1) * (j + 9) * (i + j + 7) % 43) as i64 - 21;
            Q::new(Int::from(x), Int::from(1 + (i * j + 1) % 11))
        });
        let c = a.charpoly();
        assert_eq!(c, a.charpoly_berkowitz());
        for offset in 0..=n {
            let t = Q::from(offset as i64 - 3);
            let value = c.iter().rev().fold(Q::ZERO, |acc, x| acc.mul(&t).add(x));
            let m = Matrix::from_fn(n, n, |i, j| {
                if i == j {
                    t.sub(a.get(i, j))
                } else {
                    a.get(i, j).neg()
                }
            });
            assert_eq!(m.determinant(), value);
        }
        if n == 5 {
            let mut big = a;
            big.set(1, 0, Q::new(Int::ONE, Int::from(2).pow(513)));
            assert_eq!(big.charpoly(), big.charpoly_berkowitz());
        }
    }
}

//! Exact two-sided equations compared to a full linear system.
#![cfg(all(feature = "matrix", feature = "rational", feature = "poly"))]
use puremp::{Matrix, Rational as Q};
type M = Matrix<Q>;

// Assemble the mn scalar equations for an m-by-n unknown, row-major.
fn direct(a: &M, b: &M, c: &M, stein: bool) -> Option<M> {
    let (m, n) = (a.rows(), b.rows());
    let w = M::from_fn(m * n, m * n, |r, s| {
        let (i, j) = (r / n, r % n);
        let (k, l) = (s / n, s % n);
        if stein {
            Q::from(i64::from(r == s)).sub(&a.get(i, k).mul(b.get(l, j)))
        } else {
            let mut q = Q::ZERO;
            if i == k {
                q = q.add(b.get(l, j));
            }
            if j == l {
                q = q.add(a.get(i, k));
            }
            q
        }
    });
    Some(M::new(m, n, w.solve(c.as_slice())?))
}

#[test]
fn rectangular_equations_against_expanded_systems() {
    for m in 1..=4 {
        for n in 1..=4 {
            for seed in 0..12 {
                let build = |size: usize, shift: usize, form: usize| {
                    M::from_fn(size, size, |i, j| {
                        if (form == 1 && i < j) || (form == 2 && i > j) {
                            return Q::ZERO;
                        }
                        let t = i * 73 + j * 31 + shift * 7 + seed * 11 + i * j * 5;
                        Q::new(((t % 13) as i64 - 6).into(), ((t % 3 + 1) as i64).into())
                    })
                };
                let a = build(m, 0, seed % 3);
                let b = build(n, 1, seed / 3);
                let c = M::from_fn(m, n, |i, j| Q::from((i * 3 + 2 * j + seed) as i64 - 2));
                assert_eq!(a.solve_sylvester(&b, &c), direct(&a, &b, &c, false));
                assert_eq!(a.solve_stein(&b, &c), direct(&a, &b, &c, true));
            }
        }
    }
}

#[test]
fn covariance_and_stationarity() {
    let q = M::identity(3);
    let a = M::from_rows(vec![
        vec![Q::from(-3), Q::ONE, Q::ZERO],
        vec![Q::ZERO, Q::from(-2), Q::ONE],
        vec![Q::ONE, Q::ZERO, Q::from(-4)],
    ]);
    let x = a.solve_continuous_lyapunov(&q).unwrap();
    assert_eq!(x, x.transpose());
    assert_eq!(a.mul(&x).add(&x.mul(&a.transpose())), q.neg());
    let b = a.scalar_mul(&Q::new(1.into(), 8.into()));
    let y = b.solve_discrete_lyapunov(&q).unwrap();
    assert_eq!(y, y.transpose());
    assert_eq!(b.mul(&y).mul(&b.transpose()).add(&q), y);
    let nil = M::new(2, 2, vec![Q::ZERO, Q::from(2), Q::ZERO, Q::ZERO]);
    let c = M::identity(2);
    assert_eq!(
        nil.solve_discrete_lyapunov(&c),
        Some(c.add(&nil.mul(&nil.transpose())))
    );
}

#[test]
fn singular_and_empty_equations() {
    let rot = M::new(2, 2, vec![Q::ZERO, Q::ONE, Q::MINUS_ONE, Q::ZERO]);
    let c = M::zeros(2, 2);
    for rhs in [c.clone(), M::identity(2)] {
        assert_eq!(rot.solve_continuous_lyapunov(&rhs), None);
        assert_eq!(rot.solve_discrete_lyapunov(&rhs), None);
        assert_eq!(M::identity(2).solve_discrete_lyapunov(&rhs), None);
        assert_eq!(c.solve_continuous_lyapunov(&rhs), None);
    }
    let empty = M::zeros(0, 0);
    let b = M::zeros(0, 2);
    assert_eq!(empty.solve_sylvester(&rot, &b), Some(b.clone()));
    assert_eq!(rot.solve_stein(&empty, &b.transpose()), Some(b.transpose()));
    assert_eq!(b.solve_sylvester(&rot, &b), None);
    assert_eq!(c.solve_stein(&b, &c), None);
    assert_eq!(rot.solve_discrete_lyapunov(&b), None);
    assert_eq!(empty.solve_continuous_lyapunov(&empty), Some(empty));
}

//! Sine diagonalization checked against the original five-point equations.
#![cfg(all(feature = "numerics", feature = "fft", feature = "matrix"))]
use puremp::{Dirichlet2Plan, Error, Float, Matrix, RoundingMode::Nearest, poisson2};

fn f(n: i32) -> Float {
    Float::from_f64(n.into(), 128, Nearest)
}
fn close(a: &Float, b: &Float) {
    assert_eq!(a.precision(), 112);
    assert!((a - b).abs() < f(1).ldexp(-96), "{a} vs {b}");
}

#[test]
fn independent_stencil_for_rectangles_and_lines() {
    for (m, n) in [(1, 1), (1, 13), (6, 1), (2, 3), (5, 8), (10, 12), (31, 31)] {
        let (dy, dx) = (f(2), f(1).ldexp(-1));
        let plan = Dirichlet2Plan::new(m, n, &dy, &dx, 112).unwrap();
        assert_eq!((plan.rows(), plan.cols(), plan.precision()), (m, n, 112));
        let exact = |i: usize, j: usize| {
            if i == 0 || i > m || j == 0 || j > n {
                f(0)
            } else {
                f(((i * j * 7 + 3 * j + i * 11) % 23) as i32 - 11)
            }
        };
        let mut work = plan.workspace();
        for shift in [0, 3] {
            let mut rhs = Matrix::filled(f(0), m, n);
            for i in 1..=m {
                for j in 1..=n {
                    let u = exact(i, j);
                    let dyy = (&u + &u - exact(i - 1, j) - exact(i + 1, j)).ldexp(-2);
                    let dxx = (&u + &u - exact(i, j - 1) - exact(i, j + 1)).ldexp(2);
                    rhs.set(i - 1, j - 1, dxx + dyy + u * f(shift));
                }
            }
            let result = plan.solve_shifted(&rhs, &f(shift)).unwrap();
            for i in 0..m {
                for j in 0..n {
                    close(result.get(i, j), &exact(i + 1, j + 1));
                }
            }
            if shift == 0 {
                assert_eq!(result, poisson2(&rhs, &dy, &dx, 112).unwrap());
                plan.solve_in_place(&mut rhs, &mut work).unwrap();
                assert_eq!(rhs, result);
            }
        }
    }
}

#[test]
fn nonzero_dirichlet_boundaries_and_cancellation() {
    let (dy, dx) = (f(2), f(1));
    // u(x,y)=x²+3xy−2y is reproduced by centered second differences.
    for (m, n) in [(1, 1), (1, 6), (4, 1), (4, 7)] {
        let u = |i: usize, j: usize| {
            let (x, y) = (j as i32, i as i32 * 2);
            f(x * x + 3 * x * y - 2 * y)
        };
        let horiz = |i| (1..=n).map(|j| u(i, j)).collect::<Vec<_>>();
        let vert = |j| (1..=m).map(|i| u(i, j)).collect::<Vec<_>>();
        let plan = Dirichlet2Plan::new(m, n, &dy, &dx, 112).unwrap();
        let sol = plan
            .solve_with_boundary(
                &Matrix::filled(f(-2), m, n),
                &horiz(0),
                &horiz(m + 1),
                &vert(0),
                &vert(n + 1),
            )
            .unwrap();
        for i in 0..m {
            for j in 0..n {
                close(sol.get(i, j), &u(i + 1, j + 1));
            }
        }
    }
    let plan = Dirichlet2Plan::new(1, 1, &dx, &dx, 112).unwrap();
    let sol = plan
        .solve_with_boundary(
            &Matrix::filled(f(4), 1, 1),
            &[f(1).ldexp(1500)],
            &[f(-1).ldexp(1500)],
            &[f(0)],
            &[f(0)],
        )
        .unwrap();
    assert_eq!(sol.as_slice(), &[f(1)]);
}

#[test]
fn heat_eigenmodes_and_semigroup() {
    let plan = Dirichlet2Plan::new(2, 3, &f(2), &f(1), 112).unwrap();
    // Eigenvalues are 3/4 for [1,-1] and 2 for [1,0,-1].
    let initial = Matrix::new(2, 3, [1, 0, -1, -1, 0, 1].map(f).to_vec());
    let expected = f(-11).ldexp(-2).exp(112, Nearest);
    let result = plan.heat(&initial, &f(1)).unwrap();
    for (a, b) in result.as_slice().iter().zip(initial.as_slice()) {
        close(a, &(b * &expected));
    }
    let t = f(1).ldexp(-2);
    let first = plan.heat(&initial, &t).unwrap();
    let next = plan.heat(&first, &(f(1) - t)).unwrap();
    for (a, b) in result.as_slice().iter().zip(next.as_slice()) {
        close(a, b);
    }
    assert_eq!(plan.heat(&initial, &f(0)).unwrap(), initial);
}

#[test]
fn invalid_and_scaled_grids() {
    for h in [f(0), f(-1), Float::nan(32), Float::infinity(32)] {
        assert!(matches!(
            Dirichlet2Plan::new(3, 4, &f(1), &h, 96),
            Err(Error::Domain)
        ));
    }
    for (m, n, p) in [(0, 1, 32), (1, 0, 32), (1, 1, 0)] {
        assert!(matches!(
            Dirichlet2Plan::new(m, n, &f(1), &f(1), p),
            Err(Error::Domain)
        ));
    }
    assert!(matches!(
        Dirichlet2Plan::new(usize::MAX, 2, &f(1), &f(1), 80),
        Err(Error::Overflow)
    ));
    for shift in [-5000, 0, 5000] {
        let h = f(1).ldexp(shift);
        let plan = Dirichlet2Plan::new(1, 2, &h, &h, 112).unwrap();
        let rhs = Matrix::filled(f(3), 1, 2);
        assert_eq!(
            plan.solve(&rhs).unwrap(),
            Matrix::filled(f(1).ldexp(2 * shift), 1, 2)
        );
        let mut bad = rhs.transpose();
        assert_eq!(
            plan.solve_in_place(&mut bad, &mut plan.workspace()),
            Err(Error::Domain)
        );
        assert_eq!(bad, rhs.transpose());
        assert_eq!(
            plan.solve_with_boundary(&rhs, &[], &[], &[], &[]),
            Err(Error::Domain)
        );
        assert_eq!(plan.solve_shifted(&rhs, &f(-1)), Err(Error::Domain));
        assert_eq!(plan.heat(&rhs, &f(-1)), Err(Error::Domain));
        assert_eq!(
            plan.solve(&Matrix::filled(Float::nan(1), 1, 2)),
            Err(Error::Domain)
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_matches_and_workspace_is_reusable() {
    puremp::parallel::with_threads(3, || {
        let plan = Dirichlet2Plan::new(15, 32, &f(1), &f(3), 112).unwrap();
        let x = Matrix::new(15, 32, (0..480).map(|i| f(i % 23 - 6)).collect());
        let mut output = x.clone();
        let mut work = plan.workspace();
        let y = plan.solve(&x).unwrap();
        plan.solve_in_place_parallel(&mut output, &mut work)
            .unwrap();
        assert_eq!(output, y);
        let capacity = (work.capacity(), work.real_capacity());
        plan.solve_in_place_parallel(&mut output, &mut work)
            .unwrap();
        assert_eq!(capacity, (work.capacity(), work.real_capacity()));
        assert_eq!(output, plan.solve_parallel(&y).unwrap());
        assert_eq!(
            plan.solve_shifted_parallel(&x, &f(1)),
            plan.solve_shifted(&x, &f(1))
        );
        assert_eq!(plan.heat_parallel(&x, &f(2)), plan.heat(&x, &f(2)));
    });
}

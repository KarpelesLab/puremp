//! Exact simplex, including infeasible systems and degenerate pivot paths.
#![cfg(feature = "simplex")]

use puremp::{
    Int, Matrix, Rational,
    simplex::{LinearProgram, LpResult::*, Relation::*, simplex},
};

fn v(values: &[i64]) -> Vec<Rational> {
    values.iter().copied().map(Rational::from).collect()
}

#[test]
fn equality_bounds_and_repeated_solves() {
    let mut lp = LinearProgram::new(v(&[1, 2]));
    lp.add_constraint(v(&[1, 1]), Eq, Rational::from(7));
    lp.add_constraint(v(&[-2, -2]), Eq, Rational::from(-14));
    lp.add_constraint(v(&[-1, 0]), Le, Rational::from(-3));
    lp.add_constraint(v(&[0, 1]), Ge, Rational::ONE);
    assert_eq!(
        lp.maximize(),
        Optimal {
            solution: v(&[3, 4]),
            value: Rational::from(11)
        }
    );
    assert_eq!(
        lp.minimize(),
        Optimal {
            solution: v(&[6, 1]),
            value: Rational::from(8)
        }
    );
    lp.add_constraint(v(&[1, 0]), Ge, Rational::from(7));
    assert_eq!(lp.maximize(), Infeasible);
}

#[test]
fn rational_precision_and_degenerate_phase_one() {
    let mut lp = LinearProgram::new(v(&[1, 1]));
    // A zero basic artificial variable with a negative pivot coefficient.
    lp.add_constraint(v(&[-1, 0]), Eq, Rational::ZERO);
    lp.add_constraint(v(&[0, 0]), Eq, Rational::ZERO);
    let tiny = Rational::power_of_two(-200);
    lp.add_constraint(v(&[1, 1]), Le, tiny.clone());
    assert_eq!(
        lp.maximize(),
        Optimal {
            solution: vec![Rational::ZERO, tiny.clone()],
            value: tiny.clone()
        }
    );
    lp.add_constraint(v(&[0, 1]), Ge, tiny.add(&Rational::power_of_two(-600)));
    assert_eq!(lp.maximize(), Infeasible);
}

#[test]
fn empty_shapes_and_unbounded_rays() {
    assert_eq!(
        simplex(&Matrix::new(1, 0, vec![]), &v(&[-1]), &[]),
        Infeasible
    );
    assert_eq!(
        simplex(&Matrix::new(0, 0, vec![]), &[], &[]),
        Optimal {
            solution: vec![],
            value: Rational::ZERO
        }
    );
    assert_eq!(
        simplex(&Matrix::new(0, 1, vec![]), &[], &v(&[1])),
        Unbounded {
            point: v(&[0]),
            ray: v(&[1])
        }
    );
    let mut lp = LinearProgram::new(v(&[0, -1]));
    lp.add_constraint(v(&[1, -2]), Eq, Rational::ONE);
    lp.add_constraint(v(&[0, 1]), Ge, Rational::from(3));
    let Unbounded { point, ray } = lp.minimize() else {
        panic!()
    };
    assert_eq!(
        point[0].sub(&point[1].mul(&Rational::from(2))),
        Rational::ONE
    );
    assert!(point[1] >= Rational::from(3));
    assert_eq!(ray[0], ray[1].mul(&Rational::from(2)));
    assert!(ray[1].is_positive());
    assert_eq!(
        lp.maximize(),
        Optimal {
            solution: v(&[7, 3]),
            value: Rational::from(-3)
        }
    );
}

#[test]
fn cycling_example() {
    // Beale's cycling example, scaling the first two rows by two.
    let a = Matrix::from_rows(vec![
        v(&[1, -11, -5, 18]),
        v(&[1, -3, -1, 2]),
        v(&[1, 0, 0, 0]),
    ]);
    assert_eq!(
        simplex(&a, &v(&[0, 0, 1]), &v(&[10, -57, -9, -24])),
        Optimal {
            solution: v(&[1, 0, 1, 0]),
            value: Rational::ONE
        }
    );
}

#[test]
fn vertex_enumeration_reference() {
    // Vary objective and constraints deterministically. Include box bounds
    // so every nonempty feasible set contains a vertex attaining the optimum.
    let mut state = 13u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        i64::from((state >> 8) % 13) - 6
    };
    for _ in 0..100 {
        let (cx, cy) = (next(), next());
        let mut rows = vec![(1, 0, 5), (0, 1, 5), (-1, 0, 0), (0, -1, 0)];
        rows.extend((0..3).map(|_| (next(), next(), next())));
        let mut best = None;
        for &(a, b, c) in &rows {
            for &(u, w, t) in &rows {
                let d = a * w - b * u;
                if d <= 0 {
                    continue;
                }
                let (x, y) = (c * w - b * t, a * t - c * u);
                if rows.iter().all(|(l, m, r)| l * x + m * y <= r * d) {
                    let val = Rational::new(Int::from(cx * x + cy * y), Int::from(d));
                    best = best.max(Some(val));
                }
            }
        }
        let a = Matrix::from_rows(rows.iter().map(|&(a, b, _)| v(&[a, b])).collect());
        let b: Vec<_> = rows.iter().map(|&(_, _, r)| Rational::from(r)).collect();
        match simplex(&a, &b, &v(&[cx, cy])) {
            Infeasible => assert!(best.is_none()),
            Optimal { solution, value } => {
                let x = &solution[0];
                let y = &solution[1];
                assert!(rows.iter().all(|&(l, m, r)| {
                    x.mul(&Rational::from(l)).add(&y.mul(&Rational::from(m))) <= Rational::from(r)
                }));
                assert_eq!(
                    value,
                    x.mul(&Rational::from(cx)).add(&y.mul(&Rational::from(cy)))
                );
                assert_eq!(Some(value), best);
            }
            Unbounded { .. } => panic!("box bounds imply finite optimum"),
        }
    }
}

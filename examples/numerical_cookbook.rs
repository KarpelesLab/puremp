//! Short numerical recipes. Run with `cargo run --example numerical_cookbook`.
//! See docs/cookbook.md for the choice of precision and algorithm.
use puremp::{
    ChiSquared, Complex, Float, FloatScratch, Int, Jacobi, Matrix, Poly, Rational, Result,
    RoundingMode::*,
    SparseMatrix, dual, gmres_preconditioned, isolate_complex_roots,
    linalg::{matrix_powi, matrix_sqrt, solve_refined},
    matrix_exp, matrix_log, minimize_bounded,
    numerics::ode_dopri5,
};

const P: u64 = 128;

fn number(x: i32) -> Float {
    Float::from_int(&Int::from(x), P, Nearest)
}

fn cancellation() -> Result<()> {
    // (1 + d)(1 − d) − 1 = −d². Rounding the first product loses d².
    let d = Float::from_int_exp(&Int::ONE, -100, P, Nearest);
    let x = [number(1) + &d, number(-1)];
    let y = [number(1) - &d, number(1)];
    let mut scratch = FloatScratch::new();
    let (mut product, mut sum) = (number(0), number(0));
    for (a, b) in x.iter().zip(&y) {
        scratch.mul_into(&mut product, a, b, Nearest)?;
        sum.add_assign_round(&product, Nearest)?;
    }
    assert!(sum.is_zero());
    let direction = scratch.dot_into(&mut sum, &x, &y, Nearest)?;
    assert_eq!(direction, core::cmp::Ordering::Equal);
    assert_eq!(sum, -(&d * &d));
    println!("Dot product with one final rounding ≈ {sum:e}");
    Ok(())
}

fn enclose() -> Result<()> {
    // Two directed evaluations bound the same exact input.
    let x = Float::eval("3 / 2", P, Nearest)?;
    let lo = x.checked_gamma(P, TowardNegative)?;
    let hi = x.checked_gamma(P, TowardPositive)?;
    assert!(lo < hi);
    println!("Gamma(3/2) lies between {lo} and {hi}");
    Ok(())
}

fn tail() -> Result<()> {
    // With two degrees of freedom the survival probability is exp(−x/2).
    let law = ChiSquared::new(number(2))?;
    let q = Float::from_int_exp(&Int::ONE, -200, P, Nearest);
    let rounded = number(1) - &q;
    assert_eq!(rounded, number(1));
    assert!(law.checked_quantile(&rounded, P, Nearest)?.is_infinite());
    let x = law.checked_isf(&q, P, Nearest)?;
    // The lower-tail input needs 200 bits to retain the same information.
    let cdf = number(1).sub(&q, 200, Nearest);
    assert_eq!(law.checked_quantile(&cdf, P, Nearest)?, x);
    assert_eq!(law.checked_sf(&x, 96, Nearest)?, q);
    println!("The upper-tail cutoff for 2^(-200) is {x}");
    Ok(())
}

fn minimize() -> Result<()> {
    // Minimize (x−3)² + (y+2)² in a box with x ≤ 1.
    let objective = |z: &[Float]| {
        dual::reverse_gradient(
            |v| {
                let x = v[0] - v[0].constant(number(3));
                let y = v[1] + v[1].constant(number(2));
                x.pow(2) + y.pow(2)
            },
            z,
        )
    };
    let start = [number(0), number(0)];
    let bounds = [(number(-1), number(1)), (number(-3), number(3))];
    let tol = Float::eval("1e-22", P, Nearest)?;
    let fit = minimize_bounded(objective, &start, &bounds, P, &tol, 100)?;
    assert_eq!(fit.point[0], number(1));
    assert!((&fit.point[1] + number(2)).abs() < tol);
    println!(
        "Constrained minimum at ({}, {})",
        fit.point[0], fit.point[1]
    );
    Ok(())
}

fn decay() -> Result<()> {
    // y′ = −2 t y, y(0) = 1 has the exact solution exp(−t²).
    let tol = Float::eval("1e-10", P, Nearest)?;
    let result = ode_dopri5(
        |t, y| -(t + t) * y,
        &number(0),
        &number(1),
        &number(1),
        P,
        &tol,
        2000,
    )?;
    assert!(result.error <= tol);
    assert!((&result.value - number(-1).checked_exp(P, Nearest)?).abs() < tol);
    println!(
        "y(1) = {} after {} evaluations",
        result.value.to_decimal_string(9),
        result.evaluations
    );
    Ok(())
}

fn sparse() -> Result<()> {
    let a = SparseMatrix::new(
        3,
        3,
        [
            (0, 0, 4),
            (0, 1, -1),
            (1, 0, 1),
            (1, 1, 5),
            (1, 2, 1),
            (2, 1, 2),
            (2, 2, 6),
        ]
        .map(|(i, j, x)| (i, j, number(x))),
    );
    let b = [3, 14, 22].map(number);
    let preconditioner = Jacobi::new(&a)?;
    let tol = Float::eval("1e-26", P, Nearest)?;
    let answer = gmres_preconditioned(&a, &b, P, &tol, 12, 3, |v, w| preconditioner.solve(v, w))?;
    assert!(answer.residual <= tol);
    // For this small system we can also afford a verified dense solve.
    let check = solve_refined(&a.to_dense_like(&b[0]), &b, P, 3)?;
    assert!(check.error_bound < tol && check.residual_bound < tol);
    let bound = check.error_bound.to_rational().unwrap();
    for (i, n) in [73, 115, 178].into_iter().enumerate() {
        let exact = Rational::new(Int::from(n), Int::from(59));
        let reference = &check.solution[i];
        assert!(exact.sub(&reference.to_rational().unwrap()).abs() <= bound);
        assert!((&answer.solution[i] - reference).abs() < tol);
    }
    println!(
        "Sparse residual {:e}, dense error bound {:e}",
        answer.residual, check.error_bound
    );
    Ok(())
}

fn evolution() -> Result<()> {
    // A² = 0, so exp(A) = I + A.
    let a = Matrix::new(2, 2, [0, 3, 0, 0].map(number).to_vec());
    let transition = matrix_exp(&a, P)?;
    assert_eq!(transition.get(0, 1), &number(3));
    let half_step = matrix_sqrt(&transition, P, 32)?;
    assert_eq!(half_step.get(0, 1), &Float::eval("3/2", P, Nearest)?);
    assert_eq!(matrix_powi(&half_step, 2, P)?, transition);
    let generator = matrix_log(&transition, P, 32)?;
    assert_eq!(generator, a);
    println!("Recovered the generator of a shear from its exponential");
    Ok(())
}

fn roots() -> Result<()> {
    // Coefficients in ascending order, for (x² + 2)².
    let polynomial = Poly::new(
        [4, 0, 4, 0, 1]
            .map(|n| Complex::new(number(n), number(0)))
            .to_vec(),
    );
    let disks = isolate_complex_roots(&polynomial, 100, 64)?;
    assert_eq!(disks.len(), 2);
    assert!(disks[0].disjoint(&disks[1]));
    for disk in disks {
        assert_eq!(disk.multiplicity, 2);
        assert!(disk.radius <= Rational::power_of_two(-100));
        println!(
            "Root of multiplicity {} with radius ≤ 2^-100",
            disk.multiplicity
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    cancellation()?;
    enclose()?;
    tail()?;
    minimize()?;
    decay()?;
    sparse()?;
    evolution()?;
    roots()
}

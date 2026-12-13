//! Six short numerical recipes. Run with `cargo run --example numerical_cookbook`.
//! See docs/cookbook.md for the choice of precision and algorithm.
use puremp::{
    ChiSquared, Complex, Float, Int, Jacobi, Matrix, Poly, Rational, Result, RoundingMode::*,
    SparseMatrix, dual, gmres_preconditioned, isolate_complex_roots, matrix_exp, matrix_log,
    minimize_bounded,
};

const P: u64 = 128;

fn number(x: i32) -> Float {
    Float::from_int(&Int::from(x), P, Nearest)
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
    assert_eq!(&number(1) - &q, number(1));
    let x = law.isf(&q, P)?;
    assert_eq!(law.sf(&x, 96)?, q);
    println!("The upper-tail cutoff for 2^(-200) is {x}");
    Ok(())
}

fn minimize() -> Result<()> {
    // Minimize (x−3)² + (y+2)² in a box with x ≤ 1.
    let objective = |z: &[Float]| {
        dual::gradient(
            |v| {
                let x = v[0].clone() - puremp::Dual::constant(number(3));
                let y = v[1].clone() + puremp::Dual::constant(number(2));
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
    let b = [2, 14, 22].map(number);
    let preconditioner = Jacobi::new(&a)?;
    let tol = Float::eval("1e-26", P, Nearest)?;
    let answer = gmres_preconditioned(&a, &b, P, &tol, 12, 3, |v, w| preconditioner.solve(v, w))?;
    assert!(answer.residual <= tol);
    for (x, want) in answer.solution.iter().zip([1, 2, 3].map(number)) {
        assert!((x - want).abs() < tol);
    }
    println!("Sparse solve residual {}", answer.residual);
    Ok(())
}

fn evolution() -> Result<()> {
    // A² = 0, so exp(A) = I + A.
    let a = Matrix::new(2, 2, [0, 3, 0, 0].map(number).to_vec());
    let transition = matrix_exp(&a, P)?;
    assert_eq!(transition.get(0, 1), &number(3));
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
    enclose()?;
    tail()?;
    minimize()?;
    sparse()?;
    evolution()?;
    roots()
}

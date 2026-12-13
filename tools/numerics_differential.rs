//! Exact binary outputs for the optional mpmath numerical solver check.
//! Each request is a precision followed by either zero or 18 integers.
use puremp::{
    Complex, Float, Matrix, Result,
    RoundingMode::Nearest,
    SparseMatrix,
    linalg::{
        complex_generalized_eigen, complex_matrix_exp, complex_matrix_log, complex_matrix_sqrt,
        generalized_hermitian_eigen, generalized_symmetric_eigen, hermitian_eigen,
    },
    numerics::{
        Constraint, constrained_least_squares, minimize_trust_region, ode_bdf2, ode_dopri5_dense,
        ode_sdirk2,
    },
    sparse::SparseRefiner,
};
use std::io::{self, BufRead};

type C = Complex<Float>;

fn emit(case: usize, name: &str, values: &[Float]) {
    print!("{case} {name}");
    for x in values {
        print!(" {}", x.to_rational().expect("expected finite output"));
    }
    println!();
}

fn emit_complex(case: usize, name: &str, values: &[C]) {
    let components: Vec<_> = values
        .iter()
        .flat_map(|z| [z.re.clone(), z.im.clone()])
        .collect();
    emit(case, name, &components);
}

fn matrices(case: usize, p: u64, inputs: &[i32]) -> Result<()> {
    assert_eq!(inputs.len(), 18);
    let f = |v| Float::from_f64(v, p, Nearest);
    let z = Matrix::new(
        3,
        3,
        inputs
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| C::new(f(f64::from(pair[0]) / 8.), f(f64::from(pair[1]) / 8.)))
            .collect(),
    );
    let adj = Matrix::new(3, 3, z.transpose().as_slice().iter().map(C::conj).collect());
    let id = Matrix::identity_like(&C::new(f(1.), f(0.)), 3);
    let a = z.add(&id.scalar_mul(&C::new(f(4.), f(0.))));
    let h = z.add(&adj);
    let b = id.add(&z.mul(&adj));
    emit_complex(
        case,
        "complex_matrix_exp",
        complex_matrix_exp(&a, p)?.as_slice(),
    );
    emit_complex(
        case,
        "complex_matrix_sqrt",
        complex_matrix_sqrt(&a, p, 512)?.as_slice(),
    );
    emit_complex(
        case,
        "complex_matrix_log",
        complex_matrix_log(&a, p, 512)?.as_slice(),
    );
    emit(
        case,
        "hermitian_eigen",
        &hermitian_eigen(&h, p, 128)?.values,
    );
    emit(
        case,
        "generalized_hermitian_eigen",
        &generalized_hermitian_eigen(&h, &b, p, 128)?.values,
    );
    emit_complex(
        case,
        "complex_generalized_eigen",
        &complex_generalized_eigen(&a, &b, p, 512)?.values,
    );
    let real =
        |m: &Matrix<C>| Matrix::new(3, 3, m.as_slice().iter().map(|v| v.re.clone()).collect());
    let (hr, br) = (real(&h), real(&b));
    emit(
        case,
        "generalized_symmetric_eigen",
        &generalized_symmetric_eigen(&hr, &br, p, 128)?.values,
    );
    let sp = SparseMatrix::from_dense(&br);
    let solve = SparseRefiner::new(&sp, p)?;
    let result = solve.solve(&[f(1.), f(-2.), f(3.)], p, 3)?;
    emit(case, "sparse_refinement", &result.solution);
    Ok(())
}

fn solvers(case: usize, p: u64) -> Result<()> {
    let f = |v| Float::from_f64(v, p, Nearest);
    let tol = f(1.).checked_ldexp(8 - p as i64)?;
    let stationary = minimize_trust_region(
        |x| {
            let x = &x[0];
            let x2 = x * x;
            (
                &x2 * &x2 * f(0.25) - x * f(2.),
                vec![&x2 * x - f(2.)],
                Matrix::new(1, 1, vec![x2 * f(3.)]),
            )
        },
        &[f(0.5)],
        &f(1.),
        p,
        &tol,
        256,
    )?;
    emit(case, "minimize_trust_region", &stationary.point);
    let projection = constrained_least_squares(
        |x| {
            let (x, y) = (&x[0], &x[1]);
            (
                vec![x - f(2.), y - f(3.)],
                Matrix::new(2, 2, vec![f(1.), f(0.), f(0.), f(1.)]),
                vec![Constraint::LessEqual(
                    x * x + y * y - f(1.),
                    vec![x + x, y + y],
                )],
            )
        },
        &[f(0.), f(0.)],
        p,
        &tol,
        20_000,
    )?;
    emit(case, "constrained_least_squares", &projection.point);
    let path = ode_dopri5_dense(|t, _| vec![t + t], &f(0.), &f(2.), &[f(0.)], p, &tol, 7)?;
    let roots = path.component_roots(0, &f(2.), p + 12, 4096)?;
    assert_eq!(roots.len(), 1);
    emit(
        case,
        "component_roots",
        &[Float::from_rational(&roots[0].midpoint, p, Nearest)],
    );
    let stiff = |t: &Float, y: &Float| (f(128.) * (t * t - y), f(-128.));
    let ode_tol = f(1.).checked_ldexp(-18)?;
    let bdf = ode_bdf2(stiff, &f(0.), &f(1.), &f(0.), p, &ode_tol, 100_000)?;
    let dirk = ode_sdirk2(stiff, &f(0.), &f(1.), &f(0.), p, &ode_tol, 100_000)?;
    emit(case, "ode_bdf2", &[bdf.value]);
    emit(case, "ode_sdirk2", &[dirk.value]);
    Ok(())
}

fn main() -> Result<()> {
    for (case, line) in io::stdin().lock().lines().enumerate() {
        let line = line.unwrap();
        let mut fields = line.split_ascii_whitespace();
        let p = fields.next().unwrap().parse().unwrap();
        let inputs: Vec<i32> = fields.map(|v| v.parse().unwrap()).collect();
        if inputs.is_empty() {
            solvers(case, p)?;
        } else {
            matrices(case, p, &inputs)?;
        }
    }
    Ok(())
}

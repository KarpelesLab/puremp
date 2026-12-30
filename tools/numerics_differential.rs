//! Exact binary outputs for the optional mpmath numerical solver check.
//! After the precision, zero integers select solvers and 18 select matrices.
//! Four integers select L-functions at (real + i·imag) / 2^shift by modulus.
//! Transform requests have odd length after the precision. They start with
//! 2, rows, cols for complex matrices, 1 for a pair of real data sets
//! or 3, input length, output length for periodic signal operations.
use puremp::{
    BarycentricInterpolator, ChebyshevPlan, Complex, CubicSpline, Dirichlet2Plan, FiniteDifference,
    Float, GaussRule, Matrix, Result,
    RoundingMode::{self, Nearest},
    SparseMatrix, correlate_real, dct, dct2, dst_i, dst_i2, dst_ii, dst_ii2, fft2, idct, idct2,
    idst_i, idst_i2, idst_ii, idst_ii2, ifft2, integrate_piecewise, irfft, irfft2,
    lfunctions::{DirichletCharacter, checked_completed_zeta, checked_gamma_c, checked_gamma_r},
    linalg::{
        complex_cholesky, complex_condition_number, complex_generalized_eigen,
        complex_generalized_schur, complex_least_squares, complex_matrix_exp, complex_matrix_log,
        complex_matrix_sqrt, complex_pseudoinverse, complex_qr, complex_ridge_least_squares,
        complex_singular_values, complex_svd, generalized_hermitian_eigen,
        generalized_symmetric_eigen, hermitian_eigen, pivoted_qr, tridiagonal_eigenvalues,
    },
    numerics::{
        Constraint, automatic_jacobian, brent_root, constrained_least_squares,
        finite_difference_jacobian, integrate_gauss_kronrod, integrate_tanh_sinh, minimize_brent,
        minimize_trust_region, ode_bdf2, ode_dopri5_dense, ode_sdirk2,
    },
    rfft, rfft2, ridge_least_squares, singular_values,
    sparse::{SparseRefiner, lanczos},
    svd, tridiagonal_lu,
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

fn l_functions(case: usize, p: u64, inputs: &[i32]) -> Result<()> {
    let [q, re, im, shift] = *inputs else {
        unreachable!()
    };
    let part = |x| Float::from_f64(f64::from(x), p, Nearest).checked_ldexp(-i64::from(shift));
    let s = C::new(part(re)?, part(im)?);
    let check = |name, eval: &dyn Fn(RoundingMode) -> Result<C>| -> Result<()> {
        // Match BINARY in tools/differential.py. Fractions retain the values
        // exactly, so also check the requested precision before conversion.
        let mut values = Vec::new();
        for mode in [
            Nearest,
            RoundingMode::TowardZero,
            RoundingMode::TowardPositive,
            RoundingMode::TowardNegative,
            RoundingMode::AwayFromZero,
        ] {
            let z = eval(mode)?;
            assert_eq!((z.re.precision(), z.im.precision()), (p, p));
            values.push(z);
        }
        emit_complex(case, name, &values);
        Ok(())
    };
    if q == 1 {
        check("gamma_r", &|mode| checked_gamma_r(&s, p, mode))?;
        check("gamma_c", &|mode| checked_gamma_c(&s, p, mode))?;
        return check("completed_zeta", &|mode| {
            checked_completed_zeta(&s, p, mode)
        });
    }
    let chi = match q {
        4 => DirichletCharacter::quadratic(-4)?,
        8 => DirichletCharacter::quadratic(8)?,
        5 | 10 => {
            let quartic = DirichletCharacter::from_exponents(
                5,
                4,
                &[None, Some(0), Some(1), Some(3), Some(2)],
            )?;
            if q == 5 { quartic } else { quartic.induce(10)? }
        }
        7 => DirichletCharacter::from_exponents(
            7,
            3,
            &[None, Some(0), Some(2), Some(1), Some(1), Some(2), Some(0)],
        )?,
        _ => panic!("invalid L-function request"),
    };
    if im == 0 {
        check("real_dirichlet_l", &|mode| {
            Ok(C::new(chi.checked_l(&s.re, p, mode)?, Float::zero(p)))
        })?;
    } else {
        check("complex_dirichlet_l", &|mode| {
            chi.checked_complex_l(&s, p, mode)
        })?;
    }
    check("completed_l", &|mode| chi.checked_completed_l(&s, p, mode))
}

fn transforms(case: usize, p: u64, inputs: &[i32]) -> Result<()> {
    let f = |v: i32| Float::from_f64(f64::from(v) / 8., p, Nearest);
    match inputs {
        [3, n, m, values @ ..] => {
            let (n, m) = (*n as usize, *m as usize);
            let (pairs, tail) = values.as_chunks::<2>();
            assert!(tail.is_empty() && pairs.len() == 2 * n);
            let samples = pairs
                .iter()
                .map(|&[a, b]| C::new(f(a), f(b)))
                .collect::<Vec<_>>();
            let (a, b) = samples.split_at(n);
            let x = a.iter().map(|z| z.re.clone()).collect::<Vec<_>>();
            let y = puremp::resample_real(&x, m, p)?;
            let analytic = puremp::analytic_signal(&x, p)?;
            let corr = puremp::correlate(a, &b[1..], p)?;
            let auto = puremp::autocorrelate(a, p)?;
            emit(case, &format!("resample_{n}_{m}"), &y);
            emit_complex(case, &format!("complex_analytic_{n}"), &analytic);
            emit_complex(case, &format!("complex_correlate_{n}"), &corr);
            emit_complex(case, &format!("complex_autocorrelate_{n}"), &auto);
        }
        [2, rows, cols, values @ ..] => {
            let (rows, cols) = (*rows as usize, *cols as usize);
            let (pairs, tail) = values.as_chunks::<2>();
            assert!(tail.is_empty());
            let data = pairs.iter().map(|&[x, y]| C::new(f(x), f(y))).collect();
            let z = Matrix::new(rows, cols, data);
            // Feed the same arbitrary data to both directions. A round trip
            // alone would miss a shared indexing or normalization mistake.
            for (name, result) in [("fft2", fft2(&z, p)?), ("ifft2", ifft2(&z, p)?)] {
                assert_eq!((result.rows(), result.cols()), (rows, cols));
                let label = format!("complex_{name}_{rows}x{cols}");
                emit_complex(case, &label, result.as_slice());
            }
            let x = Matrix::new(rows, cols, pairs.iter().map(|&[a, _]| f(a)).collect());
            let y = Matrix::new(rows, cols, pairs.iter().map(|&[_, b]| f(b)).collect());
            let half = rfft2(&x, p)?;
            let width = cols / 2 + 1;
            assert_eq!((half.rows(), half.cols()), (rows, width));
            emit_complex(
                case,
                &format!("complex_rfft2_{rows}x{cols}"),
                half.as_slice(),
            );

            // Project arbitrary complex entries onto Hermitian symmetry,
            // independently of the forward transform.
            let mut bins = Vec::with_capacity(rows * width);
            for u in 0..rows {
                for v in 0..width {
                    let reflected = z.get((rows - u) % rows, (cols - v) % cols);
                    bins.push(z.get(u, v).add(&reflected.conj()));
                }
            }
            let spectrum = Matrix::new(rows, width, bins);
            for (name, result) in [
                ("irfft2", irfft2(&spectrum, cols, p)?),
                ("dct2", dct2(&x, p)?),
                ("dst_i2", dst_i2(&x, p)?),
                ("idst_i2", idst_i2(&y, p)?),
                ("dst_ii2", dst_ii2(&x, p)?),
                ("idst_ii2", idst_ii2(&y, p)?),
                ("idct2", idct2(&y, p)?),
            ] {
                assert_eq!((result.rows(), result.cols()), (rows, cols));
                emit(case, &format!("{name}_{rows}x{cols}"), result.as_slice());
            }
        }
        [1, values @ ..] => {
            let n = values.len() / 2;
            assert!(n >= 2 && n.is_multiple_of(2) && values.len() == 2 * n);
            let (signal, spectrum) = values.split_at(n);
            let signal: Vec<_> = signal.iter().copied().map(f).collect();
            emit_complex(case, &format!("complex_rfft_{n}"), &rfft(&signal, p)?);
            let modes: Vec<_> = spectrum.iter().copied().map(f).collect();
            for (name, result) in [
                ("dst_i", dst_i(&signal, p)?),
                ("idst_i", idst_i(&modes, p)?),
                ("dst_ii", dst_ii(&signal, p)?),
                ("idst_ii", idst_ii(&modes, p)?),
            ] {
                emit(case, &format!("{name}_{n}"), &result);
            }
            // Independent half spectrum. Only DC and Nyquist are real.
            let mut bins = vec![C::new(f(spectrum[0]), f(0))];
            for pair in spectrum[1..n - 1].chunks_exact(2) {
                bins.push(C::new(f(pair[0]), f(pair[1])));
            }
            bins.push(C::new(f(spectrum[n - 1]), f(0)));
            emit(case, &format!("irfft_{n}"), &irfft(&bins, n, p)?);
        }
        _ => panic!("invalid transform request"),
    }
    Ok(())
}

fn matrices(case: usize, p: u64, inputs: &[i32]) -> Result<()> {
    assert_eq!(inputs.len(), 18);
    let f = |v| Float::from_f64(v, p, Nearest);
    // Reuse the same dyadic data as a signed tridiagonal matrix and
    // two short signals. The DCT lengths exercise radix two and radix three.
    let data: Vec<_> = inputs.iter().map(|&v| f(f64::from(v) / 8.)).collect();
    let (a, b) = data.split_at(9);
    let diagonal: Vec<_> = a.iter().map(|x| x + f(2.)).collect();
    let upper: Vec<_> = b[..8].iter().rev().cloned().collect();
    let lu = tridiagonal_lu(&b[..8], &diagonal, &upper, p)?;
    emit(case, "tridiagonal_solve", &lu.solve(b)?);
    emit(case, "tridiagonal_transpose", &lu.solve_transpose(b)?);
    emit(case, "tridiagonal_determinant", &[lu.determinant()?]);

    let grid = [-3., -2.75, -1., 0., 0.25, 1.5, 2., 2.5, 4.].map(f);
    let design = Matrix::new(
        grid.len(),
        3,
        grid.iter()
            .flat_map(|x| [f(1.), x.clone(), x * x])
            .collect(),
    );
    let (mut fit, norm) = pivoted_qr(&design, p)?.solve_with_residual_norm(a)?;
    fit.push(norm);
    emit(case, "pivoted_qr_fit", &fit);

    emit(case, "singular_values", &singular_values(&design, p, 32)?);
    let factors = svd(&design, p + 48, 32)?;
    emit(case, "svd_fit", &factors.solve(a, p)?);
    emit(
        case,
        "ridge_fit",
        &ridge_least_squares(&design, a, p, 32, &f(0.5))?,
    );
    let block = Matrix::new(
        9,
        2,
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| [x.clone(), y.clone()])
            .collect(),
    );
    emit(
        case,
        "ridge_batch",
        factors.solve_matrix_ridge(&block, p, &f(0.5))?.as_slice(),
    );

    let plan = Dirichlet2Plan::new(3, 3, &f(2.), &f(0.5), p)?;
    let values = Matrix::new(3, 3, a.to_vec());
    emit(case, "poisson2", plan.solve(&values)?.as_slice());
    emit(
        case,
        "screened_poisson2",
        plan.solve_shifted(&values, &f(0.5))?.as_slice(),
    );
    emit(case, "heat2", plan.heat(&values, &f(0.125))?.as_slice());

    // Check each order separately so high derivatives cannot mask errors
    // in lower orders. Evaluate both at a node and inside an interval.
    let points = [grid[4].clone(), f(0.75)];
    for d in [0, 2, 5, 8] {
        let fit = BarycentricInterpolator::floater_hormann(&grid, a, d, p)?;
        let mut results = Vec::new();
        for t in [&grid[0], &points[0], &points[1], &grid[8]] {
            let (value, slope) = fit.eval_with_derivative(t)?;
            results.extend([value, slope]);
        }
        emit(case, &format!("barycentric_{d}"), &results);
    }
    for order in 0..grid.len() {
        let values = points
            .iter()
            .map(|t| FiniteDifference::new(&grid, t, order, p)?.apply(a))
            .collect::<Result<Vec<_>>>()?;
        emit(case, &format!("finite_difference_{order}"), &values);
    }
    let mut cyclic = a.to_vec();
    cyclic[8] = a[0].clone();
    for (name, s) in [
        ("natural", CubicSpline::natural(&grid, a, p)?),
        ("clamped", CubicSpline::clamped(&grid, a, &b[0], &b[8], p)?),
        ("periodic", CubicSpline::periodic(&grid, &cyclic, p)?),
        ("not_a_knot", CubicSpline::not_a_knot(&grid, a, p)?),
        ("akima", CubicSpline::akima(&grid, a, p)?),
        ("makima", CubicSpline::makima(&grid, a, p)?),
    ] {
        let mut values = Vec::new();
        for pair in grid.windows(2) {
            let t = &pair[0] + (&pair[1] - &pair[0]) * f(0.375);
            values.extend([s.eval(&t)?, s.derivative(&t)?, s.second_derivative(&t)?]);
        }
        values.push(s.integral(&grid[0], &grid[8])?);
        emit(case, &format!("spline_{name}"), &values);
    }
    emit(
        case,
        "tridiagonal_eigenvalues",
        &tridiagonal_eigenvalues(a, &b[..8], p, 64)?,
    );
    emit(case, "dct", &dct(a, p)?);
    emit(case, "idct", &idct(&b[..8], p)?);
    emit(case, "correlate_real", &correlate_real(a, &b[..8], p)?);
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
    let adj = z.adjoint();
    let id = Matrix::identity_like(&C::new(f(1.), f(0.)), 3);
    let a = z.add(&id.scalar_mul(&C::new(f(4.), f(0.))));
    let h = z.add(&adj);
    let b = id.add(&z.checked_complex_mul(&adj, p, Nearest)?);
    let qr = complex_qr(&a, p)?;
    let svd = complex_svd(&a, p, 128)?;
    let chol = complex_cholesky(&b, p)?;
    // Use independent references for the column products and norms.
    // Reconstruct QR so the check is insensitive to column phases.
    emit_complex(
        case,
        "complex_gram",
        a.checked_adjoint_mul(&a, p, Nearest)?.as_slice(),
    );
    emit_complex(
        case,
        "complex_qr_product",
        qr.q.checked_complex_mul(&qr.r, p, Nearest)?.as_slice(),
    );
    emit_complex(
        case,
        "complex_qr_orthogonality",
        qr.q.checked_adjoint_mul(&qr.q, p, Nearest)?.as_slice(),
    );
    emit(case, "svd_complex", &svd.singular_values);
    emit(
        case,
        "values_complex",
        &complex_singular_values(&a, p, 128)?,
    );
    emit(
        case,
        "condition_complex",
        &[complex_condition_number(&a, p, 128)?],
    );
    emit_complex(
        case,
        "complex_row_gram",
        a.checked_mul_adjoint(&a, p, Nearest)?.as_slice(),
    );
    let design = Matrix::from_fn(3, 2, |i, j| a.get(i, j).clone());
    let data = (0..3).map(|i| a.get(i, 2).clone()).collect::<Vec<_>>();
    emit_complex(
        case,
        "complex_fit",
        &complex_least_squares(&design, &data, p, 128)?,
    );
    emit_complex(
        case,
        "complex_ridge",
        &complex_ridge_least_squares(&design, &data, p, 128, &f(0.5))?,
    );
    emit_complex(
        case,
        "complex_pinv",
        complex_pseudoinverse(&design.adjoint(), p, 128)?.as_slice(),
    );
    emit_complex(
        case,
        "complex_cholesky_solve",
        &chol.solve(&a.as_slice()[..3], p)?,
    );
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
    // Here B = I + Z Z* is positive definite, so all ratios are finite.
    let qz = complex_generalized_schur(&a, &b, p, 512)?;
    let spectrum = (0..3)
        .map(|i| qz.s.get(i, i).checked_div(qz.t.get(i, i), p, Nearest))
        .collect::<Result<Vec<_>>>()?;
    emit_complex(case, "complex_generalized_schur", &spectrum);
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
    let zero = f(0.);
    let one = f(1.);
    // Interpolate arbitrary sample vectors so every mode, including
    // the last one on the endpoint grid, can contribute.
    for (name, grid) in [
        ("fejer_first", ChebyshevPlan::new(16, &f(-2.), &f(4.), p)?),
        (
            "clenshaw_curtis",
            ChebyshevPlan::lobatto(17, &f(-2.), &f(4.), p)?,
        ),
    ] {
        let samples: Vec<_> = (0..grid.order())
            .map(|j| f(((j * j + 2 * j) % 13) as f64 - 5.))
            .collect();
        let s = grid.interpolate_values(&samples)?;
        let derivative = s.derivative()?;
        let primitive = s.antiderivative(&f(7.))?;
        let mut out = vec![s.integral()?, s.integral_between(&f(-0.5), &f(3.25))?];
        for x in [-2., -0.5, 0., 1., 3.25, 4.].map(f) {
            out.extend([s.eval(&x)?, derivative.eval(&x)?, primitive.eval(&x)?]);
        }
        emit(case, &format!("chebyshev_{name}"), &out);
        emit(case, name, &grid.quadrature_weights()?);
    }
    let root = brent_root(
        |x| x.cos(x.precision(), Nearest) - x,
        &zero,
        &one,
        p,
        &tol,
        4096,
    )?;
    emit(case, "brent_root", &[root.value]);
    let minimum = minimize_brent(
        |x| {
            let y = x * x - f(2.);
            &y * &y
        },
        &zero,
        &f(2.),
        p,
        &tol,
        4096,
    )?;
    emit(case, "minimize_brent", &[minimum.value]);
    // |x|^13 is polynomial on each half. Splitting at zero exercises
    // adaptive subdivision even at high precision without huge budgets.
    let gauss = integrate_gauss_kronrod(
        |x| x.abs().pow(&f(13.), x.precision(), Nearest),
        &f(-1.),
        &one,
        p,
        &tol,
        45,
    )?;
    emit(case, "integrate_gauss_kronrod", &[gauss.value]);
    let tails = integrate_piecewise(
        |x| {
            let t = &one + x.abs();
            &one / (&t * &t)
        },
        &[Float::neg_infinity(p), zero.clone(), Float::infinity(p)],
        p,
        &tol,
        90,
    )?;
    emit(case, "integrate_piecewise", &[tails.value]);
    // The two highest even/odd moments of ten-node Gaussian rules.
    for (name, rule, k) in [
        ("gauss_legendre", GaussRule::legendre(10, p)?, 18.),
        ("gauss_normal", GaussRule::standard_normal(10, p)?, 18.),
        (
            "gauss_beta",
            GaussRule::beta(10, &f(0.25), &f(1.5), p)?,
            19.,
        ),
        ("gauss_gamma", GaussRule::gamma(10, &f(0.5), p)?, 19.),
        (
            "gauss_jacobi",
            GaussRule::jacobi(10, &f(-0.75), &f(-0.25), p)?,
            19.,
        ),
        (
            "gauss_laguerre",
            GaussRule::generalized_laguerre(10, &f(-0.25), p)?,
            19.,
        ),
    ] {
        let moment = rule.integrate(|x| x.checked_pow(&f(k), x.precision(), Nearest))?;
        emit(case, name, &[moment]);
    }
    let tanh = integrate_tanh_sinh(
        |x| (x * (&one - x)).recip_sqrt(x.precision(), Nearest),
        &zero,
        &one,
        p,
        &tol,
        32768,
    )?;
    emit(case, "integrate_tanh_sinh", &[tanh.value]);
    let x = [f(0.75), f(-1.5)];
    let (_, ad) = automatic_jacobian(|x| {
        vec![
            (x[0].clone() * x[1].clone()).exp(),
            (x[0].clone() + x[1].clone()).sin(),
        ]
    })(&x)?;
    emit(case, "automatic_jacobian", ad.as_slice());
    let (_, fd) = finite_difference_jacobian(
        |x| {
            let w = x[0].precision();
            vec![
                (&x[0] * &x[1]).exp(w, Nearest),
                (&x[0] + &x[1]).sin(w, Nearest),
            ]
        },
        &x,
        p,
    )?;
    emit(case, "finite_difference_jacobian", fd.as_slice());
    // Discrete Dirichlet Laplacian on six interior points.
    let mut entries = Vec::new();
    for i in 0..6 {
        entries.push((i, i, f(2.)));
        if i > 0 {
            entries.extend([(i - 1, i, f(-1.)), (i, i - 1, f(-1.))]);
        }
    }
    let mut seed = vec![zero; 6];
    seed[0] = one;
    let eig = lanczos(&SparseMatrix::new(6, 6, entries), &seed, 3, p, &tol, 6)?;
    emit(case, "lanczos", &eig.values);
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
        match inputs.len() {
            0 => solvers(case, p)?,
            4 => l_functions(case, p, &inputs)?,
            18 => matrices(case, p, &inputs)?,
            _ => transforms(case, p, &inputs)?,
        }
    }
    Ok(())
}

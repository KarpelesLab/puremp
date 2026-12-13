#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{
    Float, Int, Matrix, Rational,
    RoundingMode::Nearest,
    linalg::solve_refined,
    numerics::{ode_dopri5_system, solve_ivp},
};

// A signed, strictly row diagonally dominant integer matrix is nonsingular.
// Permute rows to exercise pivoting, then verify both reported bounds with
// an exact rational solve and exact residuals of the *rounded* solution.
fn linear(flags: u8, bits: u8, data: &[u8]) {
    let n = usize::from(flags % 4) + 1;
    let p = u64::from(bits % 96) + 1;
    let mut values = data.iter().copied().cycle();
    let mut next = || i32::from(values.next().unwrap() as i8);
    let float = |v| Float::from_int(&Int::from(v), 16, Nearest);
    let mut rows = Vec::with_capacity(n * n);
    let mut b = Vec::with_capacity(n);
    for i in 0..n {
        let mut row: Vec<_> = (0..n).map(|_| next() % 11).collect();
        let sign = if row[i] < 0 { -1 } else { 1 };
        row[i] = sign * (1 + row.iter().map(|x| x.abs()).sum::<i32>());
        rows.extend(row.into_iter().map(float));
        b.push(float(next()));
    }
    rows.rotate_left((usize::from(flags >> 2) % n) * n);
    let a = Matrix::new(n, n, rows);
    let limit = usize::from(flags >> 6);
    let got = solve_refined(&a, &b, p, limit).unwrap();
    assert!(got.iterations <= limit);
    assert_eq!(got.solution.len(), n);
    let q = |x: &Float| x.to_rational().unwrap();
    let aq = Matrix::new(n, n, a.as_slice().iter().map(q).collect());
    let bq: Vec<Rational> = b.iter().map(q).collect();
    let exact = aq.solve(&bq).unwrap();
    let x: Vec<_> = got.solution.iter().map(q).collect();
    for i in 0..n {
        assert_eq!(got.solution[i].precision(), p);
        assert!(exact[i].sub(&x[i]).abs() <= q(&got.error_bound));
        let r = x
            .iter()
            .enumerate()
            .fold(bq[i].clone(), |r, (j, v)| r.sub(&aq.get(i, j).mul(v)));
        assert!(r.abs() <= q(&got.residual_bound));
    }
}

// Constant acceleration has a quadratic solution. All exact coordinates
// fit in 32 bits, including fractions for the two dyadic endpoints.
fn motion(flags: u8, bits: u8, data: &[u8]) {
    let p = 32 + u64::from(bits % 65);
    let mut values = data.iter().copied().cycle();
    let mut next = || i64::from(values.next().unwrap() as i8);
    let (a, b, s, v, g) = (next(), next(), next(), next(), next());
    let h = b - a;
    let f = |n, e| Float::from_int_exp(&Int::from(n), e, p, Nearest);
    let initial = [f(s, 0), f(v, 0)];
    let expected = [
        f(512 * s + 32 * v * h + g * h * h, -9),
        f(16 * v + g * h, -4),
    ];
    let tol = f(1i64, 18 - p as i64);
    let mut calls = 0;
    let rhs = |_: &Float, y: &[Float]| {
        calls += 1;
        vec![y[1].clone(), f(g, 0)]
    };
    let result = if flags & 1 == 0 {
        solve_ivp(rhs, &f(a, -4), &f(b, -4), &initial, p, &tol, 64)
    } else {
        ode_dopri5_system(rhs, &f(a, -4), &f(b, -4), &initial, p, &tol, 64)
    }
    .unwrap();
    assert_eq!(result.evaluations, calls);
    assert!(calls <= 64 && result.error <= tol);
    assert_eq!(result.value.len(), 2);
    for (x, y) in result.value.iter().zip(&expected) {
        assert_eq!(x.precision(), p);
        assert!(x.sub(y, p, Nearest).abs() <= tol);
    }
}

fuzz_target!(|bytes: &[u8]| {
    let &[flags, bits, ref data @ ..] = bytes else {
        return;
    };
    if data.is_empty() {
        return;
    }
    if flags & 32 == 0 {
        linear(flags, bits, data);
    } else {
        motion(flags, bits, data);
    }
});

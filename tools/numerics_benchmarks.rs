//! Paired numerical workloads for tools/benchmarks.py --numerics.
//! Keep both revisions on exactly the same inputs and public APIs.
use puremp::{
    Float, Rational, RoundingMode::Nearest, SparseMatrix, Taylor, convolve_real, lanczos, rfft,
};
use std::hint::black_box;
mod benchmark_measure;
use benchmark_measure::measure;

fn main() {
    signals();
    series();
    spectrum();
}

fn signals() {
    let p = 128;
    let f = |x: i32| Float::from_f64(f64::from(x), p, Nearest);
    let samples = |m: i32| (0..2048).map(|j| f(j % m - m / 2)).collect::<Vec<_>>();
    let (a, b) = (samples(23), samples(31));
    let spectrum = rfft(&a, p).unwrap();
    assert_eq!(spectrum.len(), 1025);
    assert_eq!(spectrum[0].re, Float::sum(&a, p, Nearest));
    assert!(spectrum[0].im.is_zero());
    measure("2048-point real FFT, 128 bits", || {
        rfft(black_box(&a), p).unwrap()
    });
    for (name, other) in [("real convolution", &b), ("real self-convolution", &a)] {
        let product = convolve_real(&a, other, p).unwrap();
        assert_eq!(product.len(), 4095);
        let reversed: Vec<_> = other.iter().rev().cloned().collect();
        assert_eq!(product[2047], Float::dot(&a, &reversed, p, Nearest));
        measure(&format!("{name}, 2048 by 2048, 128 bits"), || {
            convolve_real(black_box(&a), black_box(other), p).unwrap()
        });
    }
}

fn series() {
    // The truncated geometric series G has G(tG(t)) = 1 + t/(1-2t).
    let n = 128;
    let geom = Taylor::new(vec![Rational::ONE; n + 1]);
    let mut inner = vec![Rational::ONE; n + 1];
    inner[0] = Rational::ZERO;
    let inner = Taylor::new(inner);
    assert_eq!(geom.mul(&geom).coefficients()[n], Rational::from(129));
    assert_eq!(
        geom.compose(&inner).unwrap().coefficients()[n],
        Rational::from(2).pow(127)
    );
    measure("rational series product, order 128", || {
        black_box(&geom).mul(&geom)
    });
    measure("rational composition, order 128", || {
        black_box(&geom).compose(&inner).unwrap()
    });
    let convert = |x: &Taylor<Rational>| {
        Taylor::new(
            x.coefficients()
                .iter()
                .map(|v| Float::from_rational(v, 128, Nearest))
                .collect(),
        )
    };
    let (outer, inner) = (convert(&geom), convert(&inner));
    assert_eq!(
        outer.compose(&inner).unwrap().coefficients()[n],
        Float::from_f64(1., 128, Nearest).ldexp(127)
    );
    measure("float composition, order 128, 128 bits", || {
        black_box(&outer).compose(&inner).unwrap()
    });
    let x = Taylor::variable(Rational::ONE, 256);
    let y = x.sqrt().unwrap();
    assert_eq!(y.mul(&y), x);
    measure("rational sqrt(1+t), order 256", || {
        black_box(&x).sqrt().unwrap()
    });
}

fn spectrum() {
    let p = 112;
    let f = |x| Float::from_f64(x, p, Nearest);
    let n = 32;
    let mut entries = vec![];
    for i in 0..n {
        entries.push((i, i, f(2.)));
        if i > 0 {
            entries.extend([(i - 1, i, f(-1.)), (i, i - 1, f(-1.))]);
        }
    }
    let a = SparseMatrix::new(n, n, entries);
    let mut seed = vec![f(0.); n];
    seed[0] = f(1.);
    let tol = f(1.).ldexp(-90);
    let solve = || lanczos(black_box(&a), &seed, 3, p, &tol, n).unwrap();
    let solution = solve();
    assert_eq!(solution.values.len(), 3);
    for (j, value) in solution.values.iter().enumerate() {
        let angle = f((j + 1) as f64) / f((n + 1) as f64);
        let expected = f(2.) + angle.cospi(p, Nearest).ldexp(1);
        assert!((value - expected).abs() < tol);
    }
    measure("sparse Lanczos, order 32, 112 bits", solve);
}

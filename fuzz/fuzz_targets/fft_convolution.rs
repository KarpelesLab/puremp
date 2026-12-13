#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Complex, Float, Int, RoundingMode::Nearest, convolve_real, fft, ifft};

// Small signed inputs give exact i64 reference coefficients. The forward
// and inverse pair exercises non-power-of-two lengths as well.
fuzz_target!(|bytes: &[u8]| {
    let data: Vec<_> = bytes.iter().take(24).map(|&x| i64::from(x as i8)).collect();
    if data.is_empty() {
        return;
    }
    let p = 96;
    let real = |v| Float::from_int(&Int::from(v), p, Nearest);
    let x: Vec<_> = data.iter().copied().map(real).collect();
    let z: Vec<_> = x
        .iter()
        .map(|v| Complex::new(v.clone(), Float::zero(p)))
        .collect();
    let tol = Float::from_int_exp(&Int::ONE, -60, p, Nearest);
    let y = ifft(&fft(&z, p).unwrap(), p).unwrap();
    assert_eq!(y.len(), x.len());
    for (a, b) in y.iter().zip(&x) {
        assert!((&a.re - b).abs() < tol);
        assert!(a.im.abs() < tol);
    }
    let mut direct = vec![0i64; 2 * data.len() - 1];
    for (i, a) in data.iter().enumerate() {
        for (j, b) in data.iter().enumerate() {
            direct[i + j] += a * b;
        }
    }
    let result = convolve_real(&x, &x, p).unwrap();
    assert_eq!(result.len(), direct.len());
    for (got, expected) in result.into_iter().zip(direct) {
        assert!((got - real(expected)).abs() < tol);
    }
});

#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Float, Int, Matrix, RoundingMode::Nearest, linalg::matrix_exp_frechet};

fuzz_target!(|bytes: &[u8]| {
    let &[bits, u, a, b, c, d, ..] = bytes else {
        return;
    };
    let p = 32 + u64::from(bits % 96);
    let [u, a, b, c, d] = [u, a, b, c, d].map(|x| i64::from((x as i8) % 16));
    let f = |x: i64| Float::from_int(&Int::from(x), p, Nearest);
    let matrix = |xs: [i64; 4]| Matrix::new(2, 2, xs.map(f).to_vec());
    let n = matrix([0, u, 0, 0]);
    let e = matrix([6 * a, 6 * b, 6 * c, 6 * d]);
    let got = matrix_exp_frechet(&n, &e, p).unwrap();
    // N² = 0, hence D exp(N)[E] = E + (NE+EN)/2 + NEN/6.
    // Make E divisible by six so every reference entry is an integer.
    let expected = matrix([
        6 * a + 3 * u * c,
        6 * b + 3 * u * (a + d) + u * u * c,
        6 * c,
        6 * d + 3 * u * c,
    ]);
    let tolerance = Float::from_int_exp(&Int::ONE, 18 - p as i64, p, Nearest);
    for (v, w) in got.as_slice().iter().zip(expected.as_slice()) {
        assert_eq!(v.precision(), p);
        assert!(v.sub(w, p, Nearest).abs() <= tolerance);
    }
});

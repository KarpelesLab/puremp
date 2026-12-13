#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Rational, Ring, Taylor};

// Formal power series with zero constant admit exact exp and sin/cos
// expansions over the rationals. Bound the order to limit coefficient growth.
fuzz_target!(|bytes: &[u8]| {
    let mut coefficients = vec![Rational::ZERO];
    coefficients.extend(
        bytes
            .iter()
            .take(9)
            .map(|&x| Rational::from(i64::from(x as i8))),
    );
    let x = Taylor::new(coefficients);
    let y = &x + &x.one();
    assert_eq!(x.exp().unwrap().ln().unwrap(), x);
    assert_eq!(y.sqrt().unwrap().pow(2), y);
    assert_eq!(y.checked_recip().unwrap() * y, x.one());
    let (s, c) = x.sin_cos().unwrap();
    assert_eq!(s.pow(2) + c.pow(2), x.one());
    assert_eq!(
        x.antiderivative(Rational::ONE)
            .unwrap()
            .differentiate()
            .unwrap(),
        x
    );
});

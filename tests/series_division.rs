//! Truncated quotients at block boundaries and in different characteristics.
#![cfg(feature = "series")]

use puremp::{Error, Field, Int, ModInt, Rational, Ring, Taylor};

// Reference recurrence independent of polynomial multiplication.
fn school<T: Field>(a: &Taylor<T>, b: &Taylor<T>) -> Taylor<T> {
    let inv = b.value().inv().unwrap();
    let mut q: Vec<T> = Vec::new();
    for (n, x) in a.coefficients().iter().enumerate() {
        let mut v = x.clone();
        for k in 1..=n {
            v = v - b.coefficients()[k].clone() * q[n - k].clone();
        }
        q.push(v * inv.clone());
    }
    Taylor::new(q)
}

#[test]
fn reciprocals_and_quotients_across_block_boundaries() {
    for n in [31, 62, 63, 64, 65, 96, 126, 127, 128, 129, 171] {
        let a = Taylor::new((0..=n).map(|i| Rational::from(i % 11 - 5)).collect());
        let b = Taylor::new((0..=n).map(|i| Rational::from(i * i % 13 - 2)).collect());
        let inverse = b.checked_recip().unwrap();
        assert_eq!(inverse, school(&b.one(), &b));
        assert_eq!(&inverse * &b, b.one());
        assert_eq!(a.checked_div(&b).unwrap(), school(&a, &b));
        assert_eq!(b.checked_div(&b).unwrap(), b.one());
        assert_eq!(a.zero().checked_div(&b).unwrap(), a.zero());
    }
}

#[test]
fn sparse_answers_and_fractional_denominators() {
    let t = Taylor::variable(Rational::ZERO, 129);
    let exp = t.exp().unwrap();
    assert_eq!(exp.checked_recip().unwrap(), (-t.clone()).exp().unwrap());
    assert_eq!(exp.ln().unwrap(), t);

    let mut x = vec![Rational::ZERO; 130];
    x[77] = Rational::new(Int::from(19), Int::from(3));
    x[129] = Rational::from(-7);
    let x = Taylor::new(x);
    assert_eq!((&x * &exp).checked_div(&exp).unwrap(), x);
}

#[test]
fn even_moduli_and_noninvertible_constant() {
    for modulus in [2, 4, 17] {
        let z = ModInt::new(Int::ZERO, Int::from(modulus));
        let b = Taylor::new((0..=135).map(|i| z.of(Int::from(i % 7 + 1))).collect());
        let a = Taylor::new((0..=135).map(|i| z.of(Int::from(i % 5))).collect());
        assert_eq!(b.checked_recip().unwrap(), school(&b.one(), &b));
        assert_eq!(a.checked_div(&b).unwrap(), school(&a, &b));
    }
    let nonunit = ModInt::new(Int::from(2), Int::from(4));
    assert_eq!(
        Taylor::new(vec![nonunit; 130]).checked_recip(),
        Err(Error::Domain)
    );
}

#[cfg(feature = "float")]
#[test]
fn rounded_division_preserves_recurrence_and_precision() {
    use puremp::{Float, RoundingMode::Nearest};
    let b = Taylor::new(
        (0..=98)
            .map(|i| Float::from_int(&Int::from(i % 7 + 3), 20 + i % 13, Nearest))
            .collect(),
    );
    let a = b.one();
    let actual = b.checked_recip().unwrap();
    let expected = school(&a, &b);
    assert_eq!(actual, expected);
    for (x, y) in actual.coefficients().iter().zip(expected.coefficients()) {
        assert_eq!(x.precision(), y.precision());
    }
}

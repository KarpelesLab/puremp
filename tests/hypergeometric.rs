//! Generalized hypergeometric series and continuation.
#![cfg(feature = "float")]
use puremp::{
    Error, Float,
    RoundingMode::{self, *},
};
const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardPositive,
    TowardNegative,
    TowardZero,
    AwayFromZero,
];
fn f(x: f64) -> Float {
    Float::from_f64(x, 53, Nearest)
}

#[test]
fn generalized_in_all_modes() {
    // mpmath 1.4.1, 100 decimal digits. The stored inputs are exact.
    for (upper, lower, x, value) in [
        (
            vec![],
            vec![-1.25, 0.5],
            -2.,
            "9.93906116925459827433251369984655479259147879688887543032841937641686346005609657879",
        ),
        (
            vec![-0.5, 3.25],
            vec![0.25, 1.25],
            -1.,
            "4.7793194849136470630699308636019695833166301125052689994040058421652935937372637953",
        ),
        (
            vec![1.5, 2., 0.25],
            vec![0.75, 3.],
            0.5,
            "1.2589329472072894908025857534316494133485790097937638813895174838503932251719785949",
        ),
        (
            vec![1.],
            vec![-1.5, 1.25],
            3.,
            "16.22526701082481449447608296023412713936466445009869034475328734401721967031534640",
        ),
        (
            vec![-0.5],
            vec![],
            -4.,
            "2.2360679774997896964091736687312762354406183596115257242708972454105209256378048994",
        ),
    ] {
        let a = upper.into_iter().map(f).collect::<Vec<_>>();
        let b = lower.into_iter().map(f).collect::<Vec<_>>();
        for m in MODES {
            assert_eq!(
                f(x).checked_hypergeometric_pfq(&a, &b, 144, m),
                Float::eval(value, 144, m)
            );
        }
    }
}

#[test]
fn exact_polynomials_and_cancellations() {
    let x = f(2.);
    for m in MODES {
        // ₃F₀(−1,2,3,x) = 1−6x, even though the nonterminating
        // series with three upper parameters would diverge.
        assert_eq!(
            x.checked_hypergeometric_pfq(&[f(-1.), f(2.), f(3.)], &[], 3, m),
            Ok(f(-11.).round(3, m))
        );
        assert_eq!(
            x.checked_hypergeometric_pfq(&[f(2.), f(1.)], &[f(1.), f(2.)], 53, m),
            x.checked_exp(53, m)
        );
        assert_eq!(
            x.checked_hypergeometric_pfq(&[], &[], 53, m),
            x.checked_exp(53, m)
        );
    }
    assert_eq!(
        x.checked_hypergeometric_pfq(&[f(1.), f(2.)], &[], 32, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x.checked_hypergeometric_pfq(&[f(-1.)], &[f(-1.)], 32, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        x.checked_hypergeometric_pfq(&[f(-4097.)], &[], 32, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        x.checked_hypergeometric_pfq(&[], &vec![f(2.); 65], 32, Nearest),
        Err(Error::ResourceLimit)
    );
}

//! Ordered, per-input certification in parallel batches.
#![cfg(all(feature = "parallel", feature = "float"))]
use puremp::{Error, Float, RoundingMode::*, parallel};

#[test]
fn real_batches_keep_errors_and_rounding() {
    let mut inputs: Vec<_> = (1..=16)
        .map(|k| Float::from_f64(k as f64 / 4., 120, Nearest))
        .collect();
    inputs[2] = Float::zero(80);
    inputs[8] = inputs[8].neg();
    let eval = |x: &Float| x.checked_gamma(96, TowardNegative);
    let serial = inputs.iter().map(eval).collect::<Vec<_>>();
    for n in [1, 2, 4, 32] {
        let (batch, first) = parallel::with_threads(n, || {
            (
                parallel::map(&inputs, eval),
                parallel::try_map(&inputs, eval),
            )
        });
        assert_eq!(batch, serial);
        assert_eq!(first, Err(Error::Domain));
    }
}

#[cfg(feature = "complex")]
#[test]
fn complex_batches_keep_component_order() {
    use puremp::Complex;
    let inputs: Vec<_> = (-5..=5)
        .map(|k| {
            Complex::new(
                Float::from_f64(k as f64 / 4., 80, Nearest),
                Float::from_f64(0.5, 80, Nearest),
            )
        })
        .collect();
    let eval = |z: &Complex<Float>| z.checked_bessel_j(2, 113, AwayFromZero);
    let serial = inputs
        .iter()
        .map(eval)
        .collect::<puremp::Result<Vec<_>>>()
        .unwrap();
    let batch = parallel::with_threads(4, || parallel::try_map(&inputs, eval)).unwrap();
    assert_eq!(batch, serial);
}

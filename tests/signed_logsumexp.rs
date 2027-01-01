//! Cancellation and directed rounding of signed exponential sums.
#![cfg(feature = "float")]
use puremp::{Error, Float as F, Result, RoundingMode, RoundingMode::*};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardPositive,
    TowardNegative,
    TowardZero,
    AwayFromZero,
];
fn f(x: f64) -> F {
    F::from_f64(x, 96, Nearest)
}

#[test]
fn equal_logits_cancel_before_shifting() -> Result<()> {
    let huge = f(1.).ldexp(5000);
    let x = [
        huge.clone(),
        f(2.),
        huge.clone(),
        huge.clone(),
        huge.clone(),
    ];
    let w = [huge.clone(), f(-1.), f(1.), huge.neg(), f(-1.)];
    for m in MODES {
        assert_eq!(
            F::checked_signed_logsumexp(&x, &w, 80, m)?,
            Some((f(2.), -1))
        );
        assert_eq!(
            F::checked_weighted_logsumexp(&x, &w, 80, m),
            Err(Error::Domain)
        );
        let w = [huge.clone(), f(0.), f(1.), huge.neg(), f(-1.)];
        assert_eq!(F::checked_signed_logsumexp(&x, &w, 80, m)?, None);
    }
    Ok(())
}

#[test]
fn tiny_residuals_at_both_signs_of_one() -> Result<()> {
    for exponent in [-180, -8192, -60000] {
        let tiny = f(1.).ldexp(exponent);
        for sign in [1, -1] {
            let x = [f(0.), f(0.)];
            let w = [
                f(sign as f64),
                if sign > 0 { tiny.clone() } else { tiny.neg() },
            ];
            for m in MODES {
                let expected = tiny.checked_log1p(96, m)?;
                assert_eq!(
                    F::checked_signed_logsumexp(&x, &w, 96, m)?,
                    Some((expected, sign))
                );
            }
        }
    }
    Ok(())
}

#[test]
fn close_and_widely_separated_exponents() -> Result<()> {
    for x in [f(0.), f(1.), f(-1.), f(1.5)] {
        for y in [f(-2.), f(-12000.), f(-0.125), f(-1.).ldexp(-30000)] {
            if x <= y {
                continue;
            }
            for m in MODES {
                let pair = [x.clone(), y.clone()];
                let diff = x.checked_logsubexp(&y, 96, m)?;
                assert_eq!(
                    F::checked_weighted_logsumexp(&pair, &[f(1.), f(-1.)], 96, m)?,
                    diff
                );
                assert_eq!(
                    F::checked_signed_logsumexp(&pair, &[f(-1.), f(1.)], 96, m)?,
                    Some((diff, -1))
                );
                assert_eq!(
                    F::checked_weighted_logsumexp(&pair, &[f(1.), f(1.)], 96, m)?,
                    x.checked_logaddexp(&y, 96, m)?
                );
            }
        }
    }
    Ok(())
}

#[test]
fn arbitrary_weights_and_permutations() -> Result<()> {
    let x = [f(-4.), f(-3.), f(1.25), f(0.5), f(0.125)];
    let w = [f(-1.25), f(8.25), f(1.75), f(-12.), f(3.)];
    let exp = x.each_ref().map(|a| a.exp(512, Nearest));
    let sum = F::dot(&w, &exp, 512, Nearest);
    assert!(sum.is_sign_negative());
    let reference = sum.abs().ln(512, Nearest);
    for m in MODES {
        for p in [1, 24, 53, 128, 384] {
            let mut x = x.clone();
            let mut w = w.clone();
            for _ in 0..x.len() {
                assert_eq!(
                    F::checked_signed_logsumexp(&x, &w, p, m)?,
                    Some((reference.round(p, m), -1))
                );
                x.rotate_left(1);
                w.rotate_left(1);
            }
        }
    }
    Ok(())
}

#[test]
fn domain_and_precision() {
    assert_eq!(F::checked_signed_logsumexp(&[], &[], 96, Nearest), Ok(None));
    assert_eq!(
        F::checked_signed_logsumexp(&[f(0.)], &[f(-0.)], 96, Nearest),
        Ok(None)
    );
    assert_eq!(
        F::checked_weighted_logsumexp(&[], &[], 96, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_signed_logsumexp(&[f(1.)], &[], 96, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_signed_logsumexp(&[f(1.)], &[f(f64::INFINITY)], 96, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_signed_logsumexp(&[f(f64::NAN)], &[f(0.)], 96, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_signed_logsumexp(&[f(1.)], &[f(1.)], 1 << 25, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[cfg(feature = "parallel")]
#[test]
fn worker_counts_preserve_rounding() -> Result<()> {
    let xs: Vec<_> = (0..512).map(|i| f(f64::from(i % 103) / 16.)).collect();
    let w: Vec<_> = (0..512).map(|i| f(f64::from(i % 8 - 3) / 8.)).collect();
    for m in MODES {
        let serial = F::checked_signed_logsumexp(&xs, &w, 96, m)?;
        for n in [1, 2, 4] {
            let actual = puremp::parallel::with_threads(n, || {
                F::checked_signed_logsumexp_parallel(&xs, &w, 96, m)
            })?;
            assert_eq!(actual, serial);
        }
    }
    Ok(())
}

#[test]
fn second_finite_difference_survives_linear_cancellation() -> Result<()> {
    let h = f(1.).ldexp(-60000);
    let x = [f(0.), h.clone(), h.ldexp(1)];
    let w = [f(1.), f(-2.), f(1.)];
    // ln((exp(h)-1)²) is between 2 ln h and 2 ln h + 2 h.
    let lo = h.checked_ln(256, TowardNegative)?.ldexp(1);
    let hi = h.checked_ln(256, TowardPositive)?.ldexp(1).next_up();
    for m in MODES {
        assert_eq!(lo.round(96, m), hi.round(96, m));
        assert_eq!(
            F::checked_weighted_logsumexp(&x, &w, 96, m)?,
            lo.round(96, m)
        );
    }
    Ok(())
}

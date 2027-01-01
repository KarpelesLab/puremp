//! Exact support, one-sided derivatives and algebraic rounding.
#![cfg(feature = "float")]
use puremp::{Error, Float as F, Result, RoundingMode, RoundingMode::*};

const MODES: [RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];
fn f(x: f64) -> F {
    F::from_f64(x, 80, Nearest)
}

#[test]
fn projection_and_inactive_target() -> Result<()> {
    let x = [1., 0.5, -2.].map(f);
    let v = [-1., 2., 4.].map(f);
    for m in MODES {
        let p = F::checked_sparsemax(&x, 64, m)?;
        assert_eq!(p, [0.75, 0.25, 0.].map(f));
        assert_eq!(F::checked_sparsemax_loss(&x, 0, 64, m)?, f(0.0625));
        let (loss, grad) = F::checked_sparsemax_loss_with_gradient(&x, 2, 64, m)?;
        assert_eq!(loss, f(3.0625));
        assert_eq!(grad, [0.75, 0.25, -1.].map(f));
        let j = F::checked_sparsemax_jvp(&x, &v, 64, m)?;
        assert_eq!(j, [-1.5, 1.5, 0.].map(f));
        assert_eq!(
            F::checked_sparsemax_directional_derivative(&x, &v, 64, m)?,
            j
        );
    }
    Ok(())
}

#[test]
fn support_changes() -> Result<()> {
    let v = [0., 3., 2., 1.].map(f);
    let x = [1., 0., 0., 0.].map(f);
    let y = [2., 0., 0., 0.].map(f);
    for m in MODES {
        let q = |a| f(a).div(&f(3.), 53, m);
        assert_eq!(F::checked_sparsemax_jvp(&x, &v, 53, m), Err(Error::Domain));
        assert_eq!(
            F::checked_sparsemax_directional_derivative(&x, &v, 53, m)?,
            [-5., 4., 1., 0.].map(q)
        );
        let neg = v.clone().map(|z| z.neg());
        assert_eq!(
            F::checked_sparsemax_directional_derivative(&x, &neg, 53, m)?,
            [0.; 4].map(f)
        );
        assert_eq!(
            F::checked_sparsemax_loss_with_gradient(&x, 0, 53, m)?,
            (f(0.), vec![f(0.); 4])
        );
        assert_eq!(F::checked_entmax15(&y, 53, m)?, x);
        assert_eq!(F::checked_entmax15_jvp(&y, &v, 53, m)?, [0.; 4].map(f));
        assert_eq!(
            F::checked_entmax15_loss_with_gradient(&y, 1, 53, m)?,
            (f(2.), vec![f(1.), f(-1.), f(0.), f(0.)])
        );
    }
    Ok(())
}

#[test]
fn rational_and_irrational_entmax() -> Result<()> {
    // At [1,1,0,0,0,0] the active square roots are 2/3 and 1/6.
    let x = [1., 1., 0., 0., 0., 0.].map(f);
    let v = [1., -1., 0., 0., 0., 0.].map(f);
    let y = [1., 0.].map(f);
    let s = f(7.).sqrt(640, Nearest);
    let gap = s.ldexp(-3);
    let slope = f(0.75).div(&s, 640, Nearest);
    for p in [1, 2, 53, 128, 512] {
        for m in MODES {
            let r = |a, b| f(a).div(&f(b), p, m);
            let mut expected = vec![r(1., 36.); 6];
            expected[..2].fill(r(4., 9.));
            assert_eq!(F::checked_entmax15(&x, p, m)?, expected);
            expected[0] = r(-5., 9.);
            assert_eq!(
                F::checked_entmax15_loss_with_gradient(&x, 0, p, m)?,
                (r(11., 27.), expected)
            );
            assert_eq!(F::checked_entmax15_loss(&x, 0, p, m)?, r(11., 27.));
            assert_eq!(
                F::checked_entmax15_jvp(&x, &v, p, m)?,
                [2., -2., 0., 0., 0., 0.].map(|z| r(z, 3.))
            );
            assert_eq!(
                F::checked_entmax15(&y, p, m)?,
                [f(0.5).add(&gap, p, m), f(0.5).sub(&gap, p, m)]
            );
            assert_eq!(
                F::checked_entmax15_jvp(&y, &y, p, m)?,
                [slope.round(p, m), slope.neg().round(p, m)]
            );
        }
    }
    Ok(())
}

#[test]
fn nearly_saturated_target_and_translations() -> Result<()> {
    let eps = f(1.).ldexp(-20000);
    let x = [f(2.).sub(&eps, 20002, Nearest), f(0.)];
    // With x₀ = 2−t, p₁ = t²/4 − t³/8 + O(t⁴),
    // the loss is t³/12 + O(t⁴) and the slope approaches t/2 from below.
    for m in MODES {
        let below = |z: F| {
            let t = z.round(53, Nearest);
            if matches!(m, TowardNegative | TowardZero) {
                t.next_down()
            } else {
                t
            }
        };
        let bound = eps.ldexp(-20002);
        let probs = F::checked_entmax15(&x, 53, m)?;
        assert_eq!(probs, [below(f(1.)), below(bound.clone())]);
        let (loss, g) = F::checked_entmax15_loss_with_gradient(&x, 0, 53, m)?;
        assert_eq!(loss, eps.ldexp(-40000).div(&f(12.), 53, m));
        let neg = bound.neg().round(53, Nearest);
        let ng = if matches!(m, TowardPositive | TowardZero) {
            neg.next_up()
        } else {
            neg
        };
        assert_eq!(g, [ng, below(bound)]);
        assert_eq!(
            F::checked_entmax15_jvp(&x, &[f(1.), f(0.)], 53, m)?[0],
            below(eps.ldexp(-1))
        );
        let row = [0.5, 1., -2.].map(f);
        let shifted = row
            .clone()
            .map(|z| z.add(&f(1.).ldexp(10000), 10004, Nearest));
        for op in [
            F::checked_entmax15_loss_with_gradient,
            F::checked_sparsemax_loss_with_gradient,
        ] {
            assert_eq!(op(&row, 2, 53, m)?, op(&shifted, 2, 53, m)?);
        }
    }
    Ok(())
}

#[test]
fn invalid_inputs_and_limits() {
    let x = [f(1.)];
    for op in [F::checked_sparsemax, F::checked_entmax15] {
        assert_eq!(op(&[], 53, Nearest), Err(Error::Domain));
        assert_eq!(op(&[F::infinity(8)], 53, Nearest), Err(Error::Domain));
        assert_eq!(op(&x, u64::MAX, Nearest), Err(Error::ResourceLimit));
        assert_eq!(
            op(&[f(1.).ldexp(-(1 << 20))], 53, Nearest),
            Err(Error::ResourceLimit)
        );
        assert_eq!(op(&x, 0, Nearest).unwrap()[0].precision(), 1);
    }
    for op in [
        F::checked_sparsemax_jvp,
        F::checked_sparsemax_directional_derivative,
        F::checked_entmax15_jvp,
    ] {
        assert_eq!(op(&x, &[], 53, Nearest), Err(Error::Domain));
        assert_eq!(op(&x, &[F::nan(80)], 53, Nearest), Err(Error::Domain));
    }
    for op in [F::checked_sparsemax_loss, F::checked_entmax15_loss] {
        assert_eq!(op(&x, 1, 53, Nearest), Err(Error::Domain));
    }
}

//! Gaussian and logistic gates, derivatives and directed rounding.
#![cfg(feature = "float")]
use puremp::{Error, Float as F, Result, RoundingMode::*};

fn f(x: f64) -> F {
    F::from_f64(x, 53, Nearest)
}

#[test]
fn gates_and_gradients() -> Result<()> {
    for (x, v, d, g, h) in [
        (
            -20.,
            -4.122307236380407e-8,
            -3.9161918660646786e-8,
            -5.507248237212468e-88,
            -1.1014360483133464e-86,
        ),
        (
            -1.,
            -0.2689414213699951,
            0.07232948812851327,
            -0.15865525393145705,
            -0.0833154705876863,
        ),
        (
            1.,
            0.7310585786300049,
            0.9276705118714867,
            0.8413447460685429,
            1.0833154705876864,
        ),
        (
            4.,
            3.928055160151634,
            1.052664614891073,
            3.9998733150326675,
            1.0005036496612265,
        ),
    ] {
        let x = f(x);
        assert_eq!(x.checked_silu_and_derivative(53, Nearest)?, (f(v), f(d)));
        assert_eq!(x.checked_gelu_and_derivative(53, Nearest)?, (f(g), f(h)));
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            assert_eq!(
                x.checked_silu_and_derivative(99, m)?,
                (x.checked_silu(99, m)?, x.checked_silu_derivative(99, m)?)
            );
            assert_eq!(
                x.checked_gelu_and_derivative(99, m)?,
                (x.checked_gelu(99, m)?, x.checked_gelu_derivative(99, m)?)
            );
        }
    }
    assert_eq!(
        f(-1.278464542761074).checked_silu_derivative(53, Nearest)?,
        f(-2.452007938935708e-17)
    );
    assert_eq!(
        f(-0.7517915246935645).checked_gelu_derivative(53, Nearest)?,
        f(-6.453751729367753e-18)
    );
    Ok(())
}

#[test]
fn signed_zero_and_extreme_tails() -> Result<()> {
    for gate in [
        F::checked_silu_and_derivative,
        F::checked_gelu_and_derivative,
    ] {
        for z in [0., -0.] {
            let (y, d) = gate(&f(z), 100, TowardNegative)?;
            assert!(y.is_zero());
            assert_eq!(y.is_sign_negative(), z.is_sign_negative());
            assert_eq!(d, f(0.5));
        }
        for x in [f(128.), f(1000.), f(1.).ldexp(80000)] {
            let (y, d) = gate(&x, 53, TowardNegative)?;
            assert_eq!(y, x.next_down());
            assert_eq!(d, f(1.));
            assert_eq!(gate(&x, 53, TowardPositive)?, (x, f(1.).next_up()));
        }
        let tiny = f(1.).ldexp(-50000);
        for x in [tiny.clone(), tiny.neg()] {
            let half = x.ldexp(-1);
            assert_eq!(gate(&x, 53, TowardPositive)?.0, half.next_up());
            assert_eq!(gate(&x, 53, TowardNegative)?.0, half);
        }
        assert_eq!(gate(&tiny, 53, TowardPositive)?.1, f(0.5).next_up());
        assert_eq!(gate(&tiny.neg(), 53, TowardNegative)?.1, f(0.5).next_down());
        assert_eq!(gate(&F::nan(1), 53, Nearest), Err(Error::Domain));
        assert_eq!(gate(&F::infinity(1), 53, Nearest), Err(Error::Domain));
        assert_eq!(gate(&tiny, u64::MAX, Nearest), Err(Error::ResourceLimit));
    }
    Ok(())
}

#[test]
fn expressions() -> Result<()> {
    for (s, y) in [
        ("gelu(1)", 0.8413447460685429),
        ("silu(-1)", -0.2689414213699951),
        ("gelu_derivative(1)", 1.0833154705876864),
        ("silu_derivative(0)", 0.5),
    ] {
        assert_eq!(F::eval(s, 53, Nearest)?, f(y));
    }
    Ok(())
}

#[test]
fn binary_loss_and_logistic_derivative() -> Result<()> {
    let zero = f(0.);
    let one = f(1.);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        for x in [-10000., -2., 0., 1., 10000.].map(f) {
            for (label, index) in [(zero.clone(), 1), (one.clone(), 0)] {
                let (loss, g) =
                    x.checked_binary_cross_entropy_with_logits_and_gradient(&label, 64, m)?;
                let (l, row) = F::checked_softmax_cross_entropy_with_gradient(
                    &[x.clone(), zero.clone()],
                    index,
                    64,
                    m,
                )?;
                assert_eq!(loss, l);
                assert_eq!(g, row[0]);
            }
            let (l, g) =
                x.checked_binary_cross_entropy_with_logits_and_gradient(&f(0.25), 53, m)?;
            assert_eq!(
                l,
                x.checked_binary_cross_entropy_with_logits(&f(0.25), 53, m)?
            );
            assert_eq!(
                l,
                x.neg()
                    .checked_binary_cross_entropy_with_logits(&f(0.75), 53, m)?
            );
            if m == Nearest {
                let (_, h) = x
                    .neg()
                    .checked_binary_cross_entropy_with_logits_and_gradient(&f(0.75), 53, m)?;
                assert_eq!(g, h.neg());
            }
            assert_eq!(
                x.checked_sigmoid_derivative(53, m)?,
                x.neg().checked_sigmoid_derivative(53, m)?
            );
        }
    }
    assert_eq!(f(0.).checked_sigmoid_derivative(1, Nearest)?, f(0.25));
    assert!(f(10000.).checked_sigmoid_derivative(53, Nearest)? > zero);
    assert_eq!(
        f(1.).checked_sigmoid_derivative(53, Nearest)?,
        f(0.19661193324148185)
    );
    let tiny = one.ldexp(-10000);
    assert_eq!(
        tiny.checked_sigmoid_derivative(53, TowardNegative)?,
        f(0.25).next_down()
    );
    assert_eq!(
        tiny.checked_binary_cross_entropy_with_logits_and_gradient(&f(0.5), 53, Nearest)?
            .1,
        tiny.ldexp(-2)
    );
    assert_eq!(
        tiny.checked_binary_cross_entropy_with_logits_and_gradient(&f(0.25), 53, TowardPositive)?
            .1,
        f(0.25).next_up()
    );
    assert_eq!(
        f(10000.).checked_binary_cross_entropy_with_logits_and_gradient(
            &f(0.5),
            53,
            TowardNegative
        )?,
        (f(5000.), f(0.5).next_down())
    );
    assert_eq!(
        F::eval("binary_cross_entropy_with_logits(0, 0.25)", 53, Nearest)?,
        f(2.).checked_ln(53, Nearest)?
    );
    for bad in [F::nan(1), f(-0.1), f(2.)] {
        assert_eq!(
            one.checked_binary_cross_entropy_with_logits(&bad, 53, Nearest),
            Err(Error::Domain)
        );
    }
    Ok(())
}

//! Accuracy and conditioning of categorical operations on logits.
#![cfg(feature = "float")]
use puremp::{Error, Float as F, Result, RoundingMode::*};

fn f(x: f64) -> F {
    F::from_f64(x, 113, Nearest)
}

#[test]
fn three_classes() -> Result<()> {
    let x = [f(1.), f(2.), f(3.)];
    let p = F::checked_softmax(&x, 53, Nearest)?;
    assert_eq!(
        p.iter().map(F::to_f64).collect::<Vec<_>>(),
        [0.09003057317038046, 0.24472847105479764, 0.6652409557748219,]
    );
    let log = F::checked_log_softmax(&x, 53, Nearest)?;
    assert_eq!(
        log.iter().map(F::to_f64).collect::<Vec<_>>(),
        [-2.40760596444438, -1.4076059644443804, -0.4076059644443803,]
    );
    let (loss, grad) = F::checked_softmax_cross_entropy_with_gradient(&x, 2, 53, Nearest)?;
    assert_eq!(loss, log[2].neg());
    assert_eq!(&grad[..2], &p[..2]);
    assert_eq!(grad[2].to_f64(), -0.3347590442251781);
    assert_eq!(
        F::checked_softmax_entropy(&x, 53, Nearest)?.to_f64(),
        0.8323955818399389
    );
    let y = [f(3.), f(2.), f(1.)];
    assert_eq!(
        F::checked_softmax_kl_divergence(&x, &y, 53, Nearest)?.to_f64(),
        1.150420765208883
    );
    Ok(())
}

#[test]
fn binary_reductions_and_directed_tails() -> Result<()> {
    for x in [0., 1., -3., -1e4, 1e4].map(f) {
        let xs = [x.clone(), f(0.)];
        for m in [
            Nearest,
            TowardZero,
            TowardPositive,
            TowardNegative,
            AwayFromZero,
        ] {
            let probs = F::checked_softmax(&xs, 64, m)?;
            let logs = F::checked_log_softmax(&xs, 64, m)?;
            for (i, t) in [x.clone(), x.neg()].iter().enumerate() {
                assert_eq!(probs[i], t.checked_sigmoid(64, m)?);
                assert_eq!(logs[i], t.checked_log_sigmoid(64, m)?);
                let (loss, grad) = F::checked_softmax_cross_entropy_with_gradient(&xs, i, 64, m)?;
                assert_eq!(loss, t.neg().checked_softplus(64, m)?);
                assert_eq!(grad[1 - i], probs[1 - i]);
                assert!(grad[i] < f(0.));
                assert_eq!(loss, F::checked_softmax_cross_entropy(&xs, i, 64, m)?);
            }
        }
    }
    let xs = [f(1e4), f(0.), f(1e4)];
    for target in [0, 2] {
        let (loss, grad) =
            F::checked_softmax_cross_entropy_with_gradient(&xs, target, 53, TowardNegative)?;
        assert_eq!(loss, f(2.).checked_ln(53, TowardNegative)?);
        assert_eq!(grad[target], f(-0.5).round(53, Nearest).next_down());
        assert_eq!(grad[2 - target], f(0.5).round(53, Nearest).next_down());
    }
    Ok(())
}

#[test]
fn uniform_and_shift_invariance() -> Result<()> {
    let h = f(1.).checked_ldexp(50000)?;
    let xs = [h.clone(), h.clone(), h.clone(), h];
    let y = [f(-4.); 1];
    assert_eq!(
        F::checked_softmax(&xs, 1, Nearest)?,
        [f(0.25), f(0.25), f(0.25), f(0.25)]
    );
    assert_eq!(
        F::checked_softmax_entropy(&xs, 97, Nearest)?,
        f(4.).checked_ln(97, Nearest)?
    );
    assert_eq!(F::checked_softmax(&y, 4, Nearest)?, [f(1.)]);
    assert_eq!(F::checked_log_softmax(&y, 9, TowardNegative)?, [f(0.)]);
    let (loss, grad) = F::checked_softmax_cross_entropy_with_gradient(&y, 0, 53, TowardPositive)?;
    assert_eq!(loss, f(0.));
    assert_eq!(grad, [f(0.)]);
    let x = [f(1.), f(2.), f(-4.)];
    let offset = f(1.).checked_ldexp(500)?;
    let z = x.clone().map(|v| v.add(&offset, 600, Nearest));
    assert_eq!(
        F::checked_log_softmax(&x, 137, Nearest)?,
        F::checked_log_softmax(&z, 137, Nearest)?
    );
    assert_eq!(
        F::checked_softmax(&x, 137, Nearest)?,
        F::checked_softmax(&z, 137, Nearest)?
    );
    assert_eq!(
        F::checked_softmax_kl_divergence(&x, &z, 113, Nearest)?,
        f(0.)
    );
    Ok(())
}

#[test]
fn jacobian_products() -> Result<()> {
    let x = [f(0.), f(0.), f(0.)];
    let v = [f(1.), f(2.), f(3.)];
    let third = f(1.).checked_div(&f(3.), 83, Nearest)?;
    assert_eq!(
        F::checked_softmax_jvp(&x, &v, 83, Nearest)?,
        [third.neg(), f(0.), third]
    );
    assert_eq!(
        F::checked_log_softmax_jvp(&x, &v, 83, Nearest)?,
        [f(-1.), f(0.), f(1.)]
    );
    let x = [f(15.), f(1.), f(-9.)];
    assert_eq!(
        F::checked_softmax_jvp(&x, &[f(3.), f(3.), f(3.)], 90, TowardNegative)?,
        [f(0.), f(0.), f(0.)]
    );
    let v = [f(0.), f(1.), f(0.)];
    let col = F::checked_log_softmax_jvp(&x, &v, 100, Nearest)?;
    let p = F::checked_softmax(&x, 100, Nearest)?;
    assert_eq!(col[0], p[1].neg());
    assert_eq!(col[0], col[2]);
    let (_, grad) = F::checked_softmax_cross_entropy_with_gradient(&x, 1, 100, Nearest)?;
    assert_eq!(col[1], grad[1].neg());
    Ok(())
}

#[test]
fn jacobian_cancellation() -> Result<()> {
    let x = [f(2.), f(1.), f(1.)];
    let v = [f(0.), f(1.), f(-1.)];
    for mode in [Nearest, TowardNegative, TowardPositive] {
        assert_eq!(F::checked_log_softmax_jvp(&x, &v, 53, mode)?, v);
        assert_eq!(F::checked_softmax_jvp(&x, &v, 53, mode)?[0], f(0.));
    }
    let x = [f(1e4), f(0.)];
    let v = [f(0.), f(1.)];
    let grad = F::checked_log_softmax_jvp(&x, &v, 53, TowardNegative)?;
    assert_eq!(grad[1], f(1.).round(53, Nearest).next_down());
    assert!(grad[0] < f(0.));
    Ok(())
}

#[test]
fn errors() {
    let x = [f(1.)];
    assert_eq!(F::checked_softmax(&[], 53, Nearest), Err(Error::Domain));
    assert_eq!(
        F::checked_softmax_jvp(&x, &[], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_log_softmax(&[F::infinity(1)], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_softmax_entropy(&[F::nan(1)], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_softmax_cross_entropy(&x, 1, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_softmax_kl_divergence(&x, &[], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_softmax(&x, u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn grouped_and_interleaved_logits() -> Result<()> {
    let grouped = [1., 1., 1., 3., 3., -1., -1., -1.].map(f);
    let shuffled = [3., 1., -1., 1., -1., 3., -1., 1.].map(f);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        for p in [1, 53, 128] {
            let e = F::checked_softmax_entropy(&grouped, p, m)?;
            assert_eq!(e, F::checked_softmax_entropy(&shuffled, p, m)?);
            let ce = F::checked_softmax_cross_entropy(&grouped, 1, p, m)?;
            assert_eq!(ce, F::checked_softmax_cross_entropy(&shuffled, 1, p, m)?);
            assert_eq!(
                ce,
                F::checked_softmax_cross_entropy_with_gradient(&grouped, 1, p, m)?.0
            );
            let order = [1, 3, 7, 0, 5, 2, 4, 6];
            let probabilities = F::checked_softmax(&grouped, p, m)?;
            let other = F::checked_softmax(&shuffled, p, m)?;
            for (i, &j) in order.iter().enumerate() {
                assert_eq!(probabilities[i], other[j]);
                let (loss, gradient) =
                    F::checked_softmax_cross_entropy_with_gradient(&grouped, i, p, m)?;
                let (reference, rotated) =
                    F::checked_softmax_cross_entropy_with_gradient(&shuffled, j, p, m)?;
                assert_eq!(loss, reference);
                for (k, &l) in order.iter().enumerate() {
                    assert_eq!(gradient[k], rotated[l]);
                }
            }
            let log = F::checked_log_softmax(&grouped, p, m)?;
            assert_eq!(log[7], F::checked_log_softmax(&shuffled, p, m)?[2]);
        }
    }
    Ok(())
}

#[test]
fn soft_labels_and_counts() -> Result<()> {
    let x = [f(1.), f(0.), f(3.)];
    let w = [f(0.), f(0.), f(9.)];
    let mix = [f(1.), f(3.), f(0.)];
    let uniform = [f(0.), f(0.), f(0.)];
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(
            F::checked_softmax_weighted_cross_entropy_with_gradient(&x, &w, 53, m)?,
            F::checked_softmax_cross_entropy_with_gradient(&x, 2, 53, m)?
        );
        let (loss, grad) =
            F::checked_softmax_weighted_cross_entropy_with_gradient(&uniform, &mix, 53, m)?;
        assert_eq!(loss, f(3.).checked_ln(53, m)?);
        let expected = [1., -5., 4.].map(|y| f(y).checked_div(&f(12.), 53, m).unwrap());
        assert_eq!(grad, expected);
        let scale = mix.clone().map(|a| a.ldexp(50000));
        assert_eq!(
            F::checked_softmax_weighted_cross_entropy_with_gradient(&x, &mix, 53, m)?,
            F::checked_softmax_weighted_cross_entropy_with_gradient(&x, &scale, 53, m)?
        );
    }
    assert_eq!(
        F::checked_softmax_weighted_cross_entropy(&x, &uniform, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_softmax_weighted_cross_entropy(&x, &mix[..2], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_softmax_weighted_cross_entropy(&x, &[f(1.), f(-1.), f(3.)], 53, Nearest),
        Err(Error::Domain)
    );
    Ok(())
}

#[test]
fn soft_targets_at_extreme_logits() -> Result<()> {
    let x = [f(10000.), f(10000.), f(0.)];
    let w = [f(2.), f(1.), f(1.)];
    let (loss, g) =
        F::checked_softmax_weighted_cross_entropy_with_gradient(&x, &w, 53, TowardNegative)?;
    assert!(loss > f(2500.));
    assert!(g[0] < f(0.) && g[0] > f(-1.).ldexp(-14000));
    assert_eq!(g[1], f(0.25).round(53, Nearest).next_down());
    assert_eq!(g[2], f(-0.25));
    let y = F::checked_softmax_weighted_cross_entropy_with_gradient(&x, &w, 53, TowardPositive)?.1;
    assert_eq!(y[1], f(0.25));
    assert_eq!(y[2], f(-0.25).round(53, Nearest).next_up());
    Ok(())
}

const MODES: [puremp::RoundingMode; 5] = [
    Nearest,
    TowardNegative,
    TowardPositive,
    TowardZero,
    AwayFromZero,
];

#[test]
fn log_softmax_pullback() -> Result<()> {
    for m in MODES {
        for p in [1, 5, 53, 173] {
            for x in [
                [1., 0., 3.],
                [0.; 3],
                [10000., 0., 0.],
                [10000., 10000., 0.],
            ] {
                let x = x.map(f);
                for i in 0..x.len() {
                    let mut v = [0.; 3].map(f);
                    v[i] = f(-1.);
                    assert_eq!(
                        F::checked_log_softmax_vjp(&x, &v, p, m)?,
                        F::checked_softmax_cross_entropy_with_gradient(&x, i, p, m)?.1
                    );
                }
                let v = [1., 2., -3.].map(f);
                assert_eq!(
                    F::checked_log_softmax_vjp(&x, &v, p, m)?,
                    v.map(|z| z.round(p, m))
                );
            }
            let x = [0.; 3].map(f);
            let v = [6., 3., -2.].map(|z| f(z).ldexp(50000));
            let expected = [11., 2., -13.].map(|z| f(z).div(&f(3.), p, m).ldexp(50000));
            assert_eq!(F::checked_log_softmax_vjp(&x, &v, p, m)?, expected);
        }
    }
    let v = [1., 0.5, 0.5].map(f);
    let x = [10000., 10000., 0.].map(f);
    let g = F::checked_log_softmax_vjp(&x, &v, 53, TowardNegative)?;
    assert!(g[0] > f(0.) && g[0] < f(1.).ldexp(-14000));
    assert_eq!(g[1], f(-0.5));
    assert_eq!(g[2], f(0.5).round(53, Nearest).next_down());
    Ok(())
}

#[test]
fn entropy_and_kl_gradients() -> Result<()> {
    let x = [1., 3., 0., 1.].map(f);
    let y = [3., 1., 1., 0.].map(f);
    for m in MODES {
        for p in [2, 53, 144] {
            let (h, g) = F::checked_softmax_entropy_with_gradient(&x, p, m)?;
            assert_eq!(h, F::checked_softmax_entropy(&x, p, m)?);
            assert_eq!(
                g,
                F::checked_softmax_jvp(&x, &x.clone().map(|z| z.neg()), p, m)?
            );
            let (kl, dx, dy) = F::checked_softmax_kl_divergence_with_gradients(&x, &y, p, m)?;
            assert_eq!(kl, F::checked_softmax_kl_divergence(&x, &y, p, m)?);
            let diff = [f(-2.), f(2.), f(-1.), f(1.)];
            assert_eq!(dx, F::checked_softmax_jvp(&x, &diff, p, m)?);
            let a = F::checked_softmax(&x, 300, Nearest)?;
            let b = F::checked_softmax(&y, 300, Nearest)?;
            for i in 0..x.len() {
                assert_eq!(dy[i], b[i].sub(&a[i], p, m));
            }
            let shifted = [4., 6., 3., 4.].map(f);
            let zeros = vec![F::zero(p); 4];
            assert_eq!(
                F::checked_softmax_kl_divergence_with_gradients(&x, &shifted, p, m)?,
                (F::zero(p), zeros.clone(), zeros)
            );
            let permuted = [4., 3., 6., 4.].map(f);
            let (_, _, grad) =
                F::checked_softmax_kl_divergence_with_gradients(&x, &permuted, p, m)?;
            assert_eq!(grad[0], F::zero(p));
            assert!(!grad[0].is_sign_negative());
            assert_eq!(grad[3], F::zero(p));
        }
    }
    Ok(())
}

#[test]
fn kl_small_probability_differences() -> Result<()> {
    let x = [10000., 10000., 0.].map(f);
    let y = [10000., 10000., 1.].map(f);
    for m in MODES {
        let (d, dx, dy) = F::checked_softmax_kl_divergence_with_gradients(&x, &y, 53, m)?;
        assert!(d > f(0.) && d < f(1.).ldexp(-14000));
        assert!(dx[0] > f(0.) && dx[2] < f(0.));
        assert!(dy[0] < f(0.) && dy[2] > f(0.));
        assert_eq!(dy[0], dy[1]);
        assert_eq!(d, F::checked_softmax_kl_divergence(&x, &y, 53, m)?);
        let (h, g) = F::checked_softmax_entropy_with_gradient(&[f(10000.), f(0.)], 53, m)?;
        assert!(h > f(0.) && g[0] < f(0.) && g[1] > f(0.));
    }
    Ok(())
}

#[test]
fn gradient_validation() {
    let x = [f(1.)];
    let bad = [F::nan(50)];
    for y in [&[][..], &bad] {
        assert_eq!(
            F::checked_log_softmax_vjp(&x, y, 53, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(
            F::checked_softmax_entropy_with_gradient(y, 53, Nearest),
            Err(Error::Domain)
        );
        assert_eq!(
            F::checked_softmax_kl_divergence_with_gradients(&x, y, 53, Nearest),
            Err(Error::Domain)
        );
    }
    assert_eq!(
        F::checked_log_softmax_vjp(&x, &x, u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn relative_entropy_of_nearly_identical_distributions() -> Result<()> {
    let tiny = f(1.).ldexp(-20000);
    for p in [1, 53, 144, 512] {
        for m in MODES {
            let x = [0.; 3].map(f);
            let y = [f(0.), f(0.), tiny.clone()];
            let (kl, dx, dy) = F::checked_softmax_kl_divergence_with_gradients(&x, &y, p, m)?;
            assert_eq!(kl, F::checked_softmax_kl_divergence(&x, &y, p, m)?);
            // D = t²/9 + O(t³), dy = −dx + O(t²). The non-dyadic
            // leading terms are more than t/10 relative to a breakpoint.
            assert_eq!(kl, tiny.ldexp(-20000).div(&f(9.), p, m));
            let ninths = |a: f64| f(a).ldexp(-20000).div(&f(9.), p, m);
            assert_eq!(dx, [1., 1., -2.].map(ninths));
            assert_eq!(dy, [-1., -1., 2.].map(ninths));
            // With two equal teacher logits the leading terms are
            // exact breakpoints, approached from below in magnitude.
            for t in [tiny.clone(), tiny.neg()] {
                let y = [f(0.), t.clone()];
                let (value, dx, dy) =
                    F::checked_softmax_kl_divergence_with_gradients(&x[..2], &y, p, m)?;
                let bound = f(1.).ldexp(-40003).round(p, Nearest);
                let down = matches!(m, TowardZero | TowardNegative);
                assert_eq!(value, if down { bound.next_down() } else { bound });
                let z = t.ldexp(-2);
                assert_eq!(dx, [z.clone(), z.neg()]);
                assert_eq!(dy, [t.neg(), t].map(|u| u.ldexp(-1).tanh(p, m).ldexp(-1)));
            }
        }
    }
    Ok(())
}

#[test]
fn kl_rounds_from_the_correct_side_at_saturation() -> Result<()> {
    let x = [10000., 0.].map(f);
    let y = [0., 10000.].map(f);
    for p in [53, 127, 512] {
        for m in MODES {
            let (kl, dx, dy) = F::checked_softmax_kl_divergence_with_gradients(&x, &y, p, m)?;
            let d = f(10000.).round(p, Nearest);
            // D = d tanh(d/2), and the second student derivative
            // equals tanh(d/2). Both approach the limit from below.
            let down = matches!(m, TowardNegative | TowardZero);
            assert_eq!(kl, if down { d.next_down() } else { d });
            assert_eq!(kl, F::checked_softmax_kl_divergence(&x, &y, p, m)?);
            let one = f(1.).round(p, Nearest);
            assert_eq!(dy[1], if down { one.next_down() } else { one });
            assert!(dx[0] > f(0.) && dx[1] < f(0.));

            // The leading student difference 1/12−1/3 is dyadic
            // although neither probability is.
            let mut u = [0.; 12].map(f);
            u[..3].fill(f(10000.));
            let (_, _, dy) =
                F::checked_softmax_kl_divergence_with_gradients(&u, &[0.; 12].map(f), p, m)?;
            let bound = f(-0.25).round(p, Nearest);
            let up = matches!(m, TowardPositive | TowardZero);
            assert_eq!(dy[0], if up { bound.next_up() } else { bound });
        }
    }
    Ok(())
}

#[test]
fn kl_gradient_cancels_two_exponential_orders() -> Result<()> {
    // z = exp(-5000). The teacher partition is 2+4z+z²+5z³.
    // The derivative at class 2 is 1250 + 23750 z³ + O(z⁴).
    let at = |k: i32| f(-5000. * f64::from(k));
    let mut x = [3, 2, 0, 1, 3, 1, 3, 1, 3, 3, 0, 1].map(at).to_vec();
    let mut y = [1, 0, 3, 3, 1, 3, 1, 3, 1, 0, 2, 3].map(at).to_vec();
    // Adding distinct terms of order z⁴ or smaller leaves the z³
    // coefficient intact and exercises the grouped tail enclosure.
    for extra in [0, 72] {
        x.extend((0..extra).map(|i| f(-20000. - f64::from(i))));
        y.extend((0..extra).map(|i| f(-20000. - f64::from(i))));
        for m in MODES {
            let (_, dx, _) = F::checked_softmax_kl_divergence_with_gradients(&x, &y, 53, m)?;
            let bound = f(1250.).round(53, Nearest);
            let up = matches!(m, TowardPositive | AwayFromZero);
            assert_eq!(dx[2], if up { bound.next_up() } else { bound });
        }
    }
    Ok(())
}

#[test]
fn kl_cancels_mean_against_partition_change() -> Result<()> {
    let x = [0., -10000., -20000.].map(f);
    let y = [-20000., -30001., 0.].map(f);
    // With z=exp(-10000), the order-z correction cancels and
    // D=20000−40000.5 z²+O(z³).
    for m in MODES {
        let d = f(20000.).round(53, Nearest);
        let expected = if matches!(m, TowardNegative | TowardZero) {
            d.next_down()
        } else {
            d
        };
        let (kl, _, _) = F::checked_softmax_kl_divergence_with_gradients(&x, &y, 53, m)?;
        assert_eq!(kl, expected);
        assert_eq!(F::checked_softmax_kl_divergence(&x, &y, 53, m)?, expected);
    }
    Ok(())
}

#[test]
fn kl_teacher_tail_beyond_the_first_64_groups() -> Result<()> {
    // z=exp(-5000), with r=2 and K=8 at index 1. Choose the
    // centered gaps so the linear coefficient at z^j cancels
    // 8 times its multiplicity in t². The first surviving term
    // has positive coefficient in the numerator subtracted from 2.
    for irregular in [false, true] {
        let mut x = vec![f(0.), f(0.)];
        let mut y = vec![f(0.), f(-8.)];
        let count = |i| if irregular && i % 3 == 0 { 2 } else { 1 };
        for j in 1..=72 {
            let pairs: i32 = (1..j).map(|i| count(i) * count(j - i)).sum();
            for m in 0..count(j) {
                let v = -5000. * f64::from(j);
                x.push(f(v));
                y.push(f(if m == 0 { v + 2. * f64::from(pairs) } else { v }));
            }
        }
        let two = f(2.).round(53, Nearest);
        for m in MODES {
            let (v, dx, _) = F::checked_softmax_kl_divergence_with_gradients(&x, &y, 53, m)?;
            assert_eq!(v, F::checked_softmax_kl_divergence(&x, &y, 53, m)?);
            let down = matches!(m, TowardZero | TowardNegative);
            assert_eq!(dx[1], if down { two.next_down() } else { two.clone() });
        }
    }
    Ok(())
}

#[test]
fn kl_shared_maximum_cancels_mixed_weight_products() -> Result<()> {
    // r=1, s=2. For t=z+4k z^(k+2), u=4(z+...+z^k),
    // 4t−u+tu starts with +4 z^(k+1). The derivative at
    // the shared maximum is just above −1/2. Include offsets
    // so matches require comparing the shifted exponents.
    for k in [2, 73] {
        let mut x = vec![f(23.), f(23. - 5000.)];
        let mut y = vec![f(-47.), f(-47.)];
        for i in 1..=k {
            for _ in 0..4 {
                x.push(f(23. - 5000. * f64::from(k + 2)));
                y.push(f(-47. - 5000. * f64::from(i)));
            }
        }
        let bound = f(-0.5).round(53, Nearest);
        for m in MODES {
            let (_, _, dy) = F::checked_softmax_kl_divergence_with_gradients(&x, &y, 53, m)?;
            let up = matches!(m, TowardPositive | TowardZero);
            assert_eq!(dy[0], if up { bound.next_up() } else { bound.clone() });
        }
    }
    Ok(())
}

#[test]
fn interleaved_classes_agree_with_contiguous_runs() -> Result<()> {
    // Include unique and tied maxima, with the target both inside and
    // outside the top level. Test non-adjacent copies of the target.
    for maxima in [1, 2, 3, 4, 9] {
        let mut xs = (0..256)
            .map(|i| f(-1. - (i % 7) as f64))
            .collect::<Vec<_>>();
        for i in 0..maxima {
            xs[1 + 27 * i] = f(if maxima == 3 { 1.25 } else { 8000. });
        }
        let mut order = (0..xs.len()).collect::<Vec<_>>();
        order.sort_unstable_by(|&i, &j| xs[i].partial_cmp(&xs[j]).unwrap());
        let sorted = order.iter().map(|&i| xs[i].clone()).collect::<Vec<_>>();
        let compare = |a: Vec<F>, b: Vec<F>| {
            assert_eq!(a.len(), xs.len());
            assert_eq!(b.len(), xs.len());
            for (i, &j) in order.iter().enumerate() {
                assert_eq!(a[j], b[i]);
            }
        };
        for (p, m) in [
            (3, Nearest),
            (53, TowardNegative),
            (64, TowardPositive),
            (80, AwayFromZero),
            (113, TowardZero),
        ] {
            compare(
                F::checked_softmax(&xs, p, m)?,
                F::checked_softmax(&sorted, p, m)?,
            );
            compare(
                F::checked_log_softmax(&xs, p, m)?,
                F::checked_log_softmax(&sorted, p, m)?,
            );
            assert_eq!(
                F::checked_softmax_entropy(&xs, p, m)?,
                F::checked_softmax_entropy(&sorted, p, m)?
            );
            for target in [1, 28, 101, 255] {
                let t = order.iter().position(|&j| j == target).unwrap();
                let (a, da) = F::checked_softmax_cross_entropy_with_gradient(&xs, target, p, m)?;
                let (b, db) = F::checked_softmax_cross_entropy_with_gradient(&sorted, t, p, m)?;
                assert_eq!(a, b);
                assert_eq!(a, F::checked_softmax_cross_entropy(&xs, target, p, m)?);
                compare(da, db);
            }
        }
    }
    Ok(())
}

#[test]
fn tied_maxima_leave_second_order_directional_corrections() -> Result<()> {
    // With t = exp(-100000), the last derivative is
    // (1+t)/(2+t)^2 = 1/4 - t²/(4(2+t)^2).
    let x = [f(0.), f(-100000.), f(0.)];
    let v = [f(0.), f(0.), f(1.)];
    let up = F::checked_softmax_jvp(&x, &v, 113, TowardPositive)?;
    let down = F::checked_softmax_jvp(&x, &v, 113, TowardNegative)?;
    assert_eq!(up[0], f(-0.25).next_up());
    assert_eq!(down[0], f(-0.25));
    assert_eq!(up[2], f(0.25));
    assert_eq!(down[2], f(0.25).next_down());
    let up = F::checked_log_softmax_jvp(&x, &v, 113, TowardPositive)?;
    let down = F::checked_log_softmax_jvp(&x, &v, 113, TowardNegative)?;
    assert_eq!(up[0], f(-0.5).next_up());
    assert_eq!(down[0], f(-0.5));
    assert_eq!(up[2], f(0.5).next_up());
    assert_eq!(down[2], f(0.5));
    Ok(())
}

//! Fused softmax(Q Kᵀ / √d) V without a rounded weight matrix.
#![cfg(all(feature = "matrix", feature = "float"))]
use puremp::{AttentionMask::*, Error, Float as F, Matrix, Result, RoundingMode::*};
fn f(x: f64) -> F {
    F::from_f64(x, 53, Nearest)
}
fn matrix(cols: usize, data: &[f64]) -> Matrix<F> {
    Matrix::new(
        data.len() / cols,
        cols,
        data.iter().copied().map(f).collect(),
    )
}

#[test]
fn scaled_scores_and_masks() -> Result<()> {
    let q = matrix(2, &[1., 0., -1., 0., 0., 0.]);
    let k = matrix(2, &[1., 0., 2., 1., -3., 4.]);
    let v = matrix(2, &[1., -4., 0., 1., 4., 2.]);
    let w = q.checked_attention_weights(&k, Full, 53, Nearest)?;
    assert_eq!(
        w,
        matrix(
            3,
            &[
                0.3239159386507471,
                0.6569387679719837,
                0.01914529337726922,
                0.05431270769692245,
                0.026779895710253722,
                0.9189073965928238,
                1. / 3.,
                1. / 3.,
                1. / 3.
            ]
        )
    );
    let y = q.checked_scaled_dot_product_attention(&k, &v, Full, 53, Nearest)?;
    assert_eq!(
        y,
        matrix(
            2,
            &[
                0.400497112159824,
                -0.6004343998764662,
                3.7299422940682176,
                1.6473438581082116,
                5. / 3.,
                -1. / 3.
            ]
        )
    );
    let explicit = Matrix::from_fn(3, 3, |i, j| j <= i);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let masked = q.checked_scaled_dot_product_attention(&k, &v, Causal { offset: 0 }, 91, m)?;
        assert_eq!(
            masked,
            q.checked_scaled_dot_product_attention(&k, &v, Explicit(&explicit), 91, m)?
        );
        assert_eq!(masked.get(0, 0), v.get(0, 0));
        assert_eq!(masked.get(0, 1), v.get(0, 1));
        let cached = q.checked_attention_weights(&k, Causal { offset: 1 }, 80, m)?;
        assert!(cached.get(0, 2).is_zero());
        assert!(cached.get(1, 2) > &f(0.));
    }
    Ok(())
}

#[test]
fn common_offset_and_cancellation() -> Result<()> {
    let q = matrix(2, &[1., 1.]);
    let v = matrix(2, &[1., -4., 0., 1., 4., 2.]);
    // A dot product first rounded even to 8192 bits would lose every
    // differing bit. The exact differences have size at most five.
    let h = f(1.).ldexp(12000);
    let k = Matrix::new(3, 2, vec![h.clone(), f(1.), h.clone(), f(2.), h, f(-3.)]);
    let y = q.checked_scaled_dot_product_attention(&k, &v, Full, 53, Nearest)?;
    assert_eq!(y, matrix(2, &[0.400497112159824, -0.6004343998764662]));
    let keys = matrix(2, &[2., 1., 3., 0., -1., 0., 1., -2.]);
    let values = matrix(2, &[1., 8., -1., -7., 4., 1., -4., 0.]);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let y = q.checked_scaled_dot_product_attention(&keys, &values, Full, 1, m)?;
        assert_eq!(y, matrix(2, &[0., 0.5]));
    }
    Ok(())
}

#[test]
fn uniform_attention_is_an_exact_mean() -> Result<()> {
    let q = matrix(1, &[0., 1.]);
    let large = f(1.).ldexp(500);
    let one = f(1.);
    let tiny = one.ldexp(-700);
    for n in [3, 4, 7, 8] {
        let keys = Matrix::filled(f(-3.), n, 1);
        let v = Matrix::from_fn(n, 2, |i, j| match (i, j) {
            (0, 0) => tiny.clone(),
            (1, 0) => large.clone(),
            (2, 0) => large.neg(),
            (0, 1) => f(-7.),
            _ => f(0.),
        });
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            for p in [1, 53, 177] {
                let mean = |x: &F| x.div(&f(n as f64), p, m);
                let y = q.checked_scaled_dot_product_attention(&keys, &v, Full, p, m)?;
                assert_eq!(
                    y,
                    Matrix::from_fn(2, 2, |_, j| if j == 0 {
                        mean(&tiny)
                    } else {
                        mean(&f(-7.))
                    })
                );
                assert_eq!(
                    q.checked_attention_weights(&keys, Full, p, m)?,
                    Matrix::filled(mean(&one), 2, n)
                );
            }
        }
    }
    Ok(())
}

#[test]
fn extreme_corrections() -> Result<()> {
    let q = matrix(1, &[1.]);
    let k = matrix(1, &[0., 10000., 10000.]);
    let v = matrix(2, &[0., 2., 1., 0., 1., 0.]);
    let w = q.checked_attention_weights(&k, Full, 53, TowardNegative)?;
    assert_eq!(w.get(0, 1), &f(0.5).next_down());
    assert_eq!(w.get(0, 1), w.get(0, 2));
    let y = q.checked_scaled_dot_product_attention(&k, &v, Full, 53, TowardNegative)?;
    assert_eq!(y.get(0, 0), &f(1.).next_down());
    assert!(y.get(0, 1) > &f(0.));
    assert_eq!(y.get(0, 1), &w.get(0, 0).ldexp(1));
    Ok(())
}

#[test]
fn invalid_data() -> Result<()> {
    let q = matrix(1, &[1., 2.]);
    let k = matrix(1, &[2., -1.]);
    let v = matrix(1, &[4., 3.]);
    let mask = Matrix::filled(false, 2, 2);
    assert_eq!(
        q.checked_attention_weights(&k, Explicit(&mask), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        q.checked_attention_weights(&k, Full, 0, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        q.checked_attention_weights(&k, Full, u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        q.checked_attention_weights(&k.transpose(), Full, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        q.checked_scaled_dot_product_attention(&k, &v.transpose(), Full, 53, Nearest),
        Err(Error::Domain)
    );
    let bad = Matrix::new(2, 1, vec![f(0.), F::nan(1)]);
    assert_eq!(
        q.checked_scaled_dot_product_attention(&k, &bad, Full, 53, Nearest),
        Err(Error::Domain)
    );
    let empty = Matrix::new(0, 1, vec![]);
    assert_eq!(
        empty
            .checked_scaled_dot_product_attention(&k, &v, Full, 53, Nearest)?
            .rows(),
        0
    );
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn same_across_worker_counts() -> Result<()> {
    use puremp::parallel::with_threads;
    let q = Matrix::from_fn(31, 5, |i, j| f(((i * 17 + j * 7) % 9) as f64));
    let v = Matrix::from_fn(31, 3, |i, j| f(((i * 23 + j * 31) % 19) as f64));
    let mask = Causal { offset: 0 };
    let y = q.checked_scaled_dot_product_attention(&q, &v, mask, 81, TowardNegative)?;
    for n in [1, 2, 5] {
        let actual = with_threads(n, || {
            q.checked_scaled_dot_product_attention_parallel(&q, &v, mask, 81, TowardNegative)
        })?;
        assert_eq!(actual, y);
    }
    Ok(())
}

#[test]
fn simultaneous_direction() -> Result<()> {
    // At a zero query P=(1/2,1/2), dP=(1/4,-1/4). At a
    // nonzero query the key direction also enters the score.
    let q = matrix(1, &[0., 1.]);
    let k = matrix(1, &[2., 1.]);
    let v = matrix(2, &[4., -3., 8., 1.]);
    let dq = matrix(1, &[1., -1.]);
    let dk = matrix(1, &[1., 0.]);
    let dv = matrix(2, &[1., 2., 3., 4.]);
    let visible = Matrix::from_fn(2, 2, |i, j| j <= i);
    let jvp =
        |mask, m| q.checked_scaled_dot_product_attention_jvp(&k, &v, (&dq, &dk, &dv), mask, 53, m);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let y = jvp(Full, m)?;
        assert_eq!(y.get(0, 0), &f(1.));
        assert_eq!(y.get(0, 1), &f(2.));
        let base = q.checked_scaled_dot_product_attention(&k, &dv, Full, 53, m)?;
        assert_eq!(&y.as_slice()[2..], &base.as_slice()[2..]);
        let causal = jvp(Causal { offset: 0 }, m)?;
        assert_eq!(&causal.as_slice()[..2], &dv.as_slice()[..2]);
        assert_eq!(causal, jvp(Explicit(&visible), m)?);
    }
    assert_eq!(
        q.checked_scaled_dot_product_attention_jvp(&k, &v, (&k, &dk, &dk), Full, 53, Nearest),
        Err(Error::Domain)
    );
    Ok(())
}

#[test]
fn derivative_at_saturation_and_constant_columns() -> Result<()> {
    let q = matrix(1, &[1.]);
    let k = matrix(1, &[0., 10000.]);
    let v = matrix(1, &[1., 0.]);
    let dk = matrix(1, &[0., 0.]);
    let ones = matrix(1, &[1., 1.]);
    let apply =
        |v, dv, m| q.checked_scaled_dot_product_attention_jvp(&k, v, (&q, &dk, dv), Full, 53, m);
    let tiny = apply(&v, &dk, Nearest)?;
    assert!(tiny.get(0, 0) < &f(0.) && tiny.get(0, 0) > &f(-1.).ldexp(-14000));
    assert_eq!(
        apply(&v, &ones, TowardNegative)?.get(0, 0),
        &f(1.).next_down()
    );
    assert_eq!(apply(&v, &ones, TowardPositive)?.get(0, 0), &f(1.));
    assert_eq!(apply(&ones, &ones, TowardNegative)?, q);
    Ok(())
}

#[test]
fn reverse_agrees_with_direction() -> Result<()> {
    let q = matrix(2, &[1., -1., 2., 1., 0., 0.]);
    let k = matrix(2, &[1., 0., 0., 0., -1., 0.]);
    let v = matrix(2, &[1., -3., 4., -5., 9., 0.]);
    let dq = matrix(2, &[3., -1., -1., 1., 2., 1.]);
    let dk = matrix(2, &[0., 0., 2., -1., 3., 1.]);
    let dv = matrix(2, &[4., 0., 1., 0., -1., 2.]);
    let g = matrix(2, &[2., 3., 1., 1., 4., -2.]);
    let visible = Matrix::from_fn(3, 3, |i, j| j != i);
    let dot =
        |x: &Matrix<F>, y: &Matrix<F>| F::checked_dot(x.as_slice(), y.as_slice(), 160, Nearest);
    for mask in [Full, Causal { offset: 0 }, Explicit(&visible)] {
        let dy = q.checked_scaled_dot_product_attention_jvp(
            &k,
            &v,
            (&dq, &dk, &dv),
            mask,
            128,
            Nearest,
        )?;
        let (a, b, c) =
            q.checked_scaled_dot_product_attention_vjp(&k, &v, &g, mask, 128, Nearest)?;
        let lhs = dot(&dy, &g)?;
        let rhs = dot(&a, &dq)?
            .add(&dot(&b, &dk)?, 160, Nearest)
            .add(&dot(&c, &dv)?, 160, Nearest);
        assert!(lhs.sub(&rhs, 160, Nearest).abs() < f(1.).ldexp(-119));
    }
    assert_eq!(
        q.checked_scaled_dot_product_attention_vjp(&k, &v, &q.transpose(), Full, 80, Nearest),
        Err(Error::Domain)
    );
    Ok(())
}

#[test]
fn reverse_symmetry_and_exact_rational_sums() -> Result<()> {
    // Complementary softmax rows for opposite queries and two keys.
    let q = matrix(1, &[1., -1.]);
    let k = matrix(1, &[3., -4.]);
    let v = matrix(1, &[7., -2.]);
    let g = matrix(1, &[1., 1.]);
    let zeros = matrix(1, &[0., 0.]);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        let (a, b, c) = q.checked_scaled_dot_product_attention_vjp(&k, &v, &g, Full, 53, m)?;
        assert_eq!(a.get(0, 0), a.get(1, 0));
        assert_eq!(b, zeros);
        assert_eq!(c, g);
        // Three exact thirds per value row. Several non-dyadic
        // addends can sum to an exact rounding boundary.
        let uniform = matrix(1, &[1., 1., 1.]);
        let values = matrix(1, &[1., 0., -1.]);
        let (a, b, c) = uniform
            .checked_scaled_dot_product_attention_vjp(&uniform, &values, &uniform, Full, 3, m)?;
        assert!(a.as_slice().iter().all(F::is_zero));
        assert_eq!(b, values);
        assert_eq!(c, uniform);
    }
    Ok(())
}

#[test]
fn reverse_mask_and_saturation() -> Result<()> {
    let q = matrix(1, &[1.]);
    let k = matrix(1, &[0., 10000., 10001.]);
    let v = matrix(1, &[1., 0., 3.]);
    let visible = Matrix::new(1, 3, vec![true, true, false]);
    let (a, b, c) = q.checked_scaled_dot_product_attention_vjp(
        &k,
        &v,
        &q,
        Explicit(&visible),
        53,
        TowardNegative,
    )?;
    assert!(a.get(0, 0) < &f(0.));
    assert!(b.get(0, 0) > &f(0.) && b.get(1, 0) < &f(0.));
    assert_eq!(c.get(1, 0), &f(1.).next_down());
    assert!(b.get(2, 0).is_zero() && c.get(2, 0).is_zero());
    let empty = Matrix::new(0, 1, vec![]);
    let (a, b, c) =
        empty.checked_scaled_dot_product_attention_vjp(&k, &v, &empty, Full, 53, Nearest)?;
    assert_eq!(a.rows(), 0);
    assert!(b.as_slice().iter().chain(c.as_slice()).all(F::is_zero));
    Ok(())
}

#[test]
fn wide_integer_weights_and_sparse_exponents() -> Result<()> {
    let q = matrix(1, &[1.]);
    let k = matrix(1, &[0., -1., -10000.]);
    let large = f(1.).ldexp(258).add(&f(17.), 300, Nearest);
    let small = f(-1.).ldexp(-321);
    let v = Matrix::new(
        3,
        2,
        vec![
            f(0.),
            f(0.),
            large.neg(),
            large.clone(),
            small.clone(),
            small.neg(),
        ],
    );
    let w = q.checked_attention_weights(&k, Full, 960, Nearest)?;
    for p in [1, 53, 129, 512] {
        for m in [
            Nearest,
            TowardNegative,
            TowardPositive,
            TowardZero,
            AwayFromZero,
        ] {
            let y = q.checked_scaled_dot_product_attention(&k, &v, Full, p, m)?;
            for j in 0..2 {
                let col = (0..3).map(|i| v.get(i, j).clone()).collect::<Vec<_>>();
                let expected = F::checked_dot(w.as_slice(), &col, p, m)?;
                assert_eq!(y.get(0, j), &expected);
            }
        }
    }
    Ok(())
}

#[test]
fn streaming_and_transposed_reverse_reductions_agree() -> Result<()> {
    // Repeating the query and upstream direction 256 times crosses
    // the coefficient storage limit. Only two keys are visible.
    let n = 257;
    let keys = Matrix::from_fn(n, 2, |j, c| f((j + c) as f64 / 128.));
    let values = Matrix::from_fn(n, 1, |j, _| f(j as f64));
    let run = |r, m| {
        let q = Matrix::from_fn(r, 2, |_, c| f(1. + c as f64));
        let g = Matrix::filled(f(-3.), r, 1);
        let mask = Matrix::from_fn(r, n, |_, j| j == 0 || j == n - 1);
        q.checked_scaled_dot_product_attention_vjp(&keys, &values, &g, Explicit(&mask), 53, m)
    };
    for m in [Nearest, TowardNegative, TowardPositive] {
        let (q, k, v) = run(1, m)?;
        let (dq, dk, dv) = run(256, m)?;
        #[cfg(feature = "parallel")]
        {
            let repeated = Matrix::from_fn(256, 2, |_, c| f(1. + c as f64));
            let g = Matrix::filled(f(-3.), 256, 1);
            let mask = Matrix::from_fn(256, n, |_, j| j == 0 || j == n - 1);
            let plan = puremp::AttentionPlan::new(&keys, &values)?;
            let (a, b, c) = puremp::parallel::with_threads(3, || {
                plan.vjp_parallel(&repeated, &g, Explicit(&mask), 53, m)
            })?;
            assert_eq!((&a, &b, &c), (&dq, &dk, &dv));
        }
        for row in dq.as_slice().as_chunks::<2>().0 {
            assert_eq!(row, q.as_slice());
        }
        for (a, b) in [(k, dk), (v, dv)] {
            for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
                assert_eq!(&x.ldexp(8), y);
            }
        }
    }
    Ok(())
}

#[test]
fn cached_attention_and_sliding_windows() -> Result<()> {
    use puremp::AttentionPlan;
    let q = matrix(2, &[1., 0., -1., 0., 0., 0.]);
    let k = matrix(2, &[1., 0., 2., 1., -3., 4., 5., 6., 0., -2.]);
    let v = matrix(
        3,
        &[1., -4., 0., 1., 4., 2., 0., 9., 1., 3., 2., 7., -1., 2., 0.],
    );
    let plan = AttentionPlan::new(&k, &v)?;
    assert_eq!(
        (plan.key_count(), plan.key_width(), plan.value_width()),
        (5, 2, 3)
    );
    for (p, m) in [
        (1, Nearest),
        (53, TowardPositive),
        (113, AwayFromZero),
        (256, TowardNegative),
        (80, TowardZero),
    ] {
        for offset in 0..=2 {
            for width in [1, 2, 3, 5, usize::MAX] {
                let visible = Matrix::from_fn(q.rows(), k.rows(), |i, j| {
                    j <= offset + i && offset + i - j < width
                });
                let mask = Explicit(&visible);
                let expected = q.checked_scaled_dot_product_attention(&k, &v, mask, p, m)?;
                assert_eq!(plan.apply_window(&q, offset, width, p, m)?, expected);
                assert_eq!(plan.apply(&q, mask, p, m)?, expected);
                let dense = q.checked_attention_weights(&k, mask, p, m)?;
                assert_eq!(plan.weights(&q, mask, p, m)?, dense);
                let compact = plan.weights_window(&q, offset, width, p, m)?;
                let expected_weights = Matrix::from_fn(q.rows(), width.min(k.rows()), |i, j| {
                    let key = (i + offset + 1).saturating_sub(width) + j;
                    if key >= k.rows() {
                        F::zero(p)
                    } else {
                        dense.get(i, key).clone()
                    }
                });
                assert_eq!(compact, expected_weights);
                #[cfg(feature = "parallel")]
                {
                    assert_eq!(
                        plan.apply_window_parallel(&q, offset, width, p, m)?,
                        expected
                    );
                    assert_eq!(
                        plan.weights_window_parallel(&q, offset, width, p, m)?,
                        compact
                    );
                }
                if width >= 5 {
                    assert_eq!(plan.apply(&q, Causal { offset }, p, m)?, expected);
                    #[cfg(feature = "parallel")]
                    assert_eq!(plan.apply_parallel(&q, Causal { offset }, p, m)?, expected);
                }
            }
        }
    }
    let expected = q.checked_scaled_dot_product_attention(&k, &v, Full, 64, Nearest)?;
    drop((k, v));
    assert_eq!(plan.apply(&q, Full, 64, Nearest)?, expected);
    assert_eq!(
        plan.apply(&q, Causal { offset: usize::MAX }, 64, Nearest)?,
        expected
    );
    assert_eq!(
        plan.apply_window(&q, usize::MAX, 1, 64, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(plan.apply_window(&q, 5, 1, 64, Nearest), Err(Error::Domain));
    // Past the end of the key table a window can shrink at the right edge.
    let end = plan.weights_window(&q, 4, 3, 64, Nearest)?;
    assert_eq!(end.get(2, 0), &f(1.));
    assert_eq!(end.get(2, 1), &f(0.));
    assert_eq!(end.get(2, 2), &f(0.));
    assert_eq!(
        plan.weights_window(&q, 5, 1, 64, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        plan.weights_window(&q, 0, 0, 64, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(plan.apply_window(&q, 0, 0, 64, Nearest), Err(Error::Domain));
    assert_eq!(plan.apply(&q, Full, 0, Nearest), Err(Error::Domain));
    assert_eq!(
        plan.weights(&q, Explicit(&Matrix::filled(true, 2, 2)), 64, Nearest),
        Err(Error::Domain)
    );
    let empty = Matrix::new(0, 2, vec![]);
    assert_eq!(plan.apply_window(&empty, 0, 1, 64, Nearest)?.cols(), 3);
    assert!(matches!(AttentionPlan::new(&q, &empty), Err(Error::Domain)));
    assert!(matches!(
        AttentionPlan::new(&empty, &empty),
        Err(Error::Domain)
    ));
    Ok(())
}

#[test]
fn cached_attention_derivatives() -> Result<()> {
    use puremp::AttentionPlan;
    let q = matrix(2, &[1., 0., -1., 0., 0., 0.]);
    let k = matrix(
        2,
        &[0., 2., 4., 6., 0., 4., -2., 0., 2., 4., 2., 4., 0., 2.],
    );
    let v = matrix(1, &[1., 3., 5., -2., -2., 0., 4.]);
    let dq = matrix(2, &[0.25, 2., 0., -1., 3., 1.]);
    let dk = Matrix::from_fn(k.rows(), 2, |i, j| f((i + 2 * j) as f64 / 32.));
    let dv = matrix(1, &[0., 0.5, 1., -2., 3., 2., -1.]);
    let g = matrix(1, &[1., -0.25, 2.]);
    let dir = (&dq, &dk, &dv);
    for keys in [&k, &Matrix::filled(f(0.), k.rows(), 2)] {
        let plan = AttentionPlan::new(keys, &v)?;
        for (p, m) in [
            (3, Nearest),
            (53, TowardPositive),
            (113, AwayFromZero),
            (24, TowardNegative),
            (64, TowardZero),
        ] {
            for (offset, width) in [(0, 1), (0, 3), (3, 2), (5, 3), (1, usize::MAX)] {
                let visible = Matrix::from_fn(q.rows(), k.rows(), |i, j| {
                    j <= offset + i && offset + i - j < width
                });
                let mask = Explicit(&visible);
                let forward =
                    q.checked_scaled_dot_product_attention_jvp(keys, &v, dir, mask, p, m)?;
                let reverse =
                    q.checked_scaled_dot_product_attention_vjp(keys, &v, &g, mask, p, m)?;
                assert_eq!(plan.jvp_window(&q, dir, offset, width, p, m)?, forward);
                assert_eq!(plan.vjp_window(&q, &g, offset, width, p, m)?, reverse);
                for j in 0..keys.rows() {
                    if (0..q.rows()).all(|i| !visible.get(i, j)) {
                        assert!((0..keys.cols()).all(|c| reverse.1.get(j, c).is_zero()));
                        assert!(reverse.2.get(j, 0).is_zero());
                        assert_eq!(reverse.2.get(j, 0).precision(), p);
                    }
                }
                #[cfg(feature = "parallel")]
                {
                    assert_eq!(
                        plan.weights_parallel(&q, mask, p, m)?,
                        plan.weights(&q, mask, p, m)?
                    );
                    assert_eq!(
                        plan.jvp_window_parallel(&q, dir, offset, width, p, m)?,
                        forward
                    );
                    assert_eq!(plan.jvp_parallel(&q, dir, mask, p, m)?, forward);
                    assert_eq!(
                        plan.vjp_window_parallel(&q, &g, offset, width, p, m)?,
                        reverse
                    );
                    assert_eq!(plan.vjp_parallel(&q, &g, mask, p, m)?, reverse);
                }
            }
        }
    }
    let plan = AttentionPlan::new(&k, &v)?;
    assert_eq!(
        plan.jvp_window(&q, dir, 7, 1, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        plan.vjp_window(&q, &g, 7, 1, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        plan.jvp_window(&q, dir, 0, 0, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        plan.vjp_window(&q, &g, usize::MAX, 1, 53, Nearest),
        Err(Error::Overflow)
    );
    assert_eq!(
        plan.jvp(&q, (&dq, &q, &dv), Full, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(plan.vjp(&q, &v, Full, 53, Nearest), Err(Error::Domain));
    let tiny = Matrix::filled(f(1.).checked_ldexp(-(1 << 20))?, 7, 2);
    assert_eq!(
        plan.jvp(&q, (&dq, &tiny, &dv), Full, 53, Nearest),
        Err(Error::ResourceLimit)
    );
    let e = Matrix::new(0, 2, vec![]);
    let eg = Matrix::new(0, 1, vec![]);
    assert_eq!(plan.jvp_window(&e, (&e, &dk, &dv), 1, 1, 53, Nearest)?, eg);
    let (a, b, c) = plan.vjp_window(&e, &eg, 1, 1, 53, Nearest)?;
    assert_eq!(a, e);
    assert_eq!(b, Matrix::filled(f(0.), 7, 2));
    assert_eq!(c, Matrix::filled(f(0.), 7, 1));
    Ok(())
}

#[test]
fn incremental_attention_prefixes_and_slices() -> Result<()> {
    use puremp::AttentionPlan;
    let k = matrix(
        2,
        &[
            0., 0., 0., 0., 8., -4., 2., -2., 0.25, 0.5, 0.0625, 0., 2., 4.,
        ],
    );
    let v = matrix(1, &[4., -6., 0., 0., 0., 0.125, -1.]);
    let q = matrix(2, &[1., 0., -1., 0.]);
    let g = matrix(1, &[0.25, 2.]);
    let copy = |a: &Matrix<F>, i, n| Matrix::from_fn(n, a.cols(), |j, c| a.get(i + j, c).clone());
    let fresh = |i, n| AttentionPlan::new(&copy(&k, i, n), &copy(&v, i, n));
    let mut plan = fresh(0, 1)?;
    let mut prefix = 1;
    for count in [1, 2, 1, 2] {
        let rows = copy(&k, prefix, count);
        let values = copy(&v, prefix, count);
        let fork = plan.extended(&rows, &values)?;
        assert_eq!(plan.key_count(), prefix);
        plan.append(&rows, &values)?;
        prefix += count;
        let expected = fresh(0, prefix)?;
        for p in [&fork, &plan] {
            assert_eq!(p.key_count(), prefix);
            for mode in [
                Nearest,
                TowardPositive,
                TowardNegative,
                TowardZero,
                AwayFromZero,
            ] {
                assert_eq!(
                    p.apply(&q, Full, 53, mode)?,
                    expected.apply(&q, Full, 53, mode)?
                );
                assert_eq!(
                    p.weights_window(&q, prefix - 2, 2, 53, mode)?,
                    expected.weights_window(&q, prefix - 2, 2, 53, mode)?
                );
                assert_eq!(
                    p.vjp(&q, &g, Full, 53, mode)?,
                    expected.vjp(&q, &g, Full, 53, mode)?
                );
                let dk = copy(&k, 0, prefix);
                let dv = copy(&v, 0, prefix);
                let dir = (&q, &dk, &dv);
                assert_eq!(
                    p.jvp(&q, dir, Full, 53, mode)?,
                    expected.jvp(&q, dir, Full, 53, mode)?
                );
            }
        }
    }
    for start in 0..prefix {
        for count in 1..=prefix - start {
            let mut slice = plan.slice(start, count)?;
            let expected = fresh(start, count)?;
            assert_eq!(
                slice.apply(&q, Full, 80, Nearest)?,
                expected.apply(&q, Full, 80, Nearest)?
            );
            let n = prefix - start - count;
            slice.append(&copy(&k, start + count, n), &copy(&v, start + count, n))?;
            assert_eq!(
                slice.apply(&q, Full, 80, Nearest)?,
                fresh(start, prefix - start)?.apply(&q, Full, 80, Nearest)?
            );
        }
    }
    assert!(matches!(plan.slice(0, 0), Err(Error::Domain)));
    assert!(matches!(plan.slice(1, prefix), Err(Error::Domain)));
    assert!(matches!(plan.slice(1, usize::MAX), Err(Error::Overflow)));
    Ok(())
}

#[test]
fn failed_append_leaves_both_matrices_intact() -> Result<()> {
    use puremp::AttentionPlan;
    let q = matrix(1, &[1., -1.]);
    let one = matrix(1, &[1.]);
    let zero = matrix(1, &[0.]);
    let k = matrix(1, &[2., 1.]);
    let v = matrix(1, &[4., 8.]);
    let mut plan = AttentionPlan::new(&k, &v)?;
    let before = plan.apply(&q, Full, 64, Nearest)?;
    let tiny = Matrix::filled(f(1.).checked_ldexp(-(1 << 20))?, 1, 1);
    let smaller = matrix(1, &[0.125]);
    assert_eq!(plan.append(&smaller, &tiny), Err(Error::ResourceLimit));
    assert_eq!(plan.append(&tiny, &smaller), Err(Error::ResourceLimit));
    assert_eq!(plan.append(&one, &q), Err(Error::Domain));
    assert_eq!(plan.append(&one, &matrix(2, &[1., 2.])), Err(Error::Domain));
    assert_eq!(
        plan.append(&one, &matrix(1, &[f64::INFINITY])),
        Err(Error::Domain)
    );
    assert_eq!(plan.key_count(), 2);
    assert_eq!(plan.apply(&q, Full, 64, Nearest)?, before);
    plan.append(&one, &zero)?;
    assert_eq!(plan.apply(&zero, Full, 53, Nearest)?, matrix(1, &[4.]));
    // An all-zero prefix imposes no scale, in either direction.
    let mut plan = AttentionPlan::new(&zero, &zero)?;
    plan.append(&tiny, &tiny)?;
    assert_eq!(plan.apply_window(&one, 1, 1, 53, Nearest)?, tiny);
    let mut zeros = plan.slice(0, 1)?;
    zeros.append(&one, &one)?;
    assert_eq!(zeros.apply(&zero, Full, 53, Nearest)?, matrix(1, &[0.5]));
    // A removed tiny value must no longer consume the alignment budget.
    let edge = Matrix::filled(f(1.).checked_ldexp(1 - (1 << 20))?, 1, 1);
    let mut current = AttentionPlan::new(&one, &one)?;
    current.append(&edge, &edge)?;
    let big = matrix(1, &[2.]);
    assert_eq!(current.append(&big, &one), Err(Error::ResourceLimit));
    let mut cropped = current.slice(0, 1)?;
    cropped.append(&big, &big)?;
    assert_eq!(cropped.apply(&zero, Full, 53, Nearest)?, matrix(1, &[1.5]));
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn independent_key_reductions_match_serial_gradients() -> Result<()> {
    use puremp::{AttentionPlan, parallel};
    // More than 2048 active pairs exercise both parallel phases,
    // with a mixture of uniform and nonuniform probability rows.
    let data = |rows, cols, seed: usize| {
        Matrix::from_fn(rows, cols, |i, j| {
            f((((i + seed) * 37 + j * 13) % 101) as f64 / 64. - 0.75)
        })
    };
    let q = Matrix::from_fn(37, 2, |i, j| {
        if i % 8 == 0 {
            f(0.)
        } else {
            f((i + 3 * j + 1) as f64 / 16.)
        }
    });
    let (k, v, g) = (data(64, 2, 1), data(64, 3, 2), data(37, 3, 3));
    let plan = AttentionPlan::new(&k, &v)?;
    let expected = plan.vjp(&q, &g, Full, 64, Nearest)?;
    let compare = || -> Result<()> {
        let result = plan.vjp_parallel(&q, &g, Full, 64, Nearest)?;
        assert_eq!(result, expected);
        Ok(())
    };
    parallel::with_threads(4, compare)?;
    #[cfg(feature = "parallel-pool")]
    parallel::ThreadPool::new(3)?.install(compare)?;
    Ok(())
}

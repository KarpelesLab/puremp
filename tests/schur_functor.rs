//! Schur polynomial identities without choosing any reciprocal roots.
#![cfg(feature = "lfunctions")]

use puremp::{Error, Int, Result, lfunctions::EulerFactor};

fn local(c: &[i32]) -> EulerFactor {
    EulerFactor::new(c.iter().copied().map(Int::from).collect()).unwrap()
}

#[test]
fn zero_space_and_full_columns() -> Result<()> {
    let zero = local(&[1]);
    let unit = local(&[1, -1]);
    for f in [zero.clone(), unit, local(&[1, -3, 5]), local(&[1, 0, 2, 3])] {
        let n = f.degree();
        for k in 0..=5 {
            assert_eq!(f.schur_functor(&[k, 0, 0])?, f.symmetric_power(k)?);
            assert_eq!(f.schur_functor(&vec![1; k])?, f.exterior_power(k)?);
        }
        assert_eq!(f.schur_functor(&vec![2; n + 1])?, zero);
        assert_eq!(f.schur_trace(&vec![2; n + 1])?, Int::ZERO);
        assert_eq!(f.schur_trace(&[])?, Int::ONE);
    }
    let f = local(&[1, 0, 2, 3]);
    let det = Int::from(-3);
    for k in 1..=4 {
        let scale = det.pow(k as u64);
        assert_eq!(f.schur_trace(&[k; 3])?, scale);
        assert_eq!(
            f.schur_functor(&[k + 2, k + 1, k])?,
            f.schur_functor(&[2, 1])?.scale_parameters(&scale)?
        );
        assert_eq!(
            f.schur_trace(&[k + 2, k + 1, k])?,
            f.schur_trace(&[2, 1])?.mul(&scale)
        );
    }
    Ok(())
}

#[test]
fn adding_one_box_gives_the_tensor_product() -> Result<()> {
    // Pieri's rule: tensoring with the defining representation adds
    // one box in every row preserving the partition inequalities.
    for f in [
        local(&[1, -1, 1, -2]),
        local(&[1, 0, -2, 0, 5]),
        local(&[1, -2, 0, 3, 1]),
    ] {
        for parts in [&[2, 1][..], &[2, 1, 1], &[2, 2], &[3, 2], &[2, 2, 1]] {
            let expected = f.tensor(&f.schur_functor(parts)?)?;
            let mut sum = local(&[1]);
            let mut trace = Int::ZERO;
            for i in 0..=parts.len() {
                if i > 0 && parts.get(i) == parts.get(i - 1) {
                    continue;
                }
                let mut add = parts.to_vec();
                add.push(0);
                add[i] += 1;
                sum = sum.direct_sum(&f.schur_functor(&add)?)?;
                trace += &f.schur_trace(&add)?;
            }
            assert_eq!(sum, expected);
            assert_eq!(trace, expected.power_sums(1)?[1]);
        }
    }
    Ok(())
}

#[test]
fn traces_commute_with_unramified_base_change() -> Result<()> {
    for f in [local(&[1, 3, 0, -1, 1]), local(&[1, -1, -3, -2, 1, 1])] {
        for part in [&[2, 1][..], &[2, 1, 1], &[3, 2, 1], &[2, 2, 2, 1]] {
            let transformed = f.schur_functor(part)?;
            let traces = transformed.power_sums(7)?;
            for (m, trace) in traces.iter().enumerate().skip(1) {
                assert_eq!(*trace, f.base_change(m)?.schur_trace(part)?);
            }
            assert_eq!(
                transformed.base_change(2)?,
                f.base_change(2)?.schur_functor(part)?
            );
        }
    }
    Ok(())
}

#[test]
fn single_trace_can_bypass_the_degree_limit() -> Result<()> {
    let f = EulerFactor::from_parameters(&vec![Int::ONE; 32])?;
    // s_(2,1)(1^n) = n(n²−1)/3. This is the dimension of the
    // representation even though its denominator is too large.
    assert_eq!(f.schur_trace(&[2, 1])?, Int::from(10912));
    assert_eq!(f.schur_functor(&[2, 1]), Err(Error::ResourceLimit));
    for bad in [&[1, 2][..], &[1, 0, 1], &[0, usize::MAX]] {
        assert_eq!(f.schur_functor(bad), Err(Error::Domain));
        assert_eq!(f.schur_trace(bad), Err(Error::Domain));
    }
    assert_eq!(f.schur_functor(&[usize::MAX]), Err(Error::ResourceLimit));
    assert_eq!(
        f.schur_trace(&[usize::MAX])?,
        f.coefficient(usize::MAX as u64)?
    );
    for huge in [&[usize::MAX, 1][..], &[4096, 4096]] {
        assert_eq!(f.schur_functor(huge), Err(Error::ResourceLimit));
        assert_eq!(f.schur_trace(huge), Err(Error::ResourceLimit));
    }
    let g = local(&[1, -3, -1]);
    assert_eq!(g.schur_functor(&[usize::MAX; 2])?, local(&[1, 1]));
    assert_eq!(g.schur_trace(&[usize::MAX; 2])?, -Int::ONE);
    assert_eq!(
        local(&[1, 3, 2]).schur_trace(&[usize::MAX; 2]),
        Err(Error::ResourceLimit)
    );
    Ok(())
}

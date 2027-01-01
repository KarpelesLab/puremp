//! Exact reductions for vectors and their derivatives.
#![cfg(feature = "float")]
use puremp::{Error, Float as F, Result, RoundingMode::*};

fn f(x: f64) -> F {
    F::from_f64(x, 80, Nearest)
}

#[test]
fn offset_and_scale_invariance() -> Result<()> {
    let x = [f(-1.), f(0.), f(1.)];
    let offset = f(1.).checked_ldexp(8192)?;
    let shifted = x.clone().map(|x| offset.add(&x, 8200, Nearest));
    let zero = f(0.);
    for m in [
        Nearest,
        TowardZero,
        TowardNegative,
        TowardPositive,
        AwayFromZero,
    ] {
        assert_eq!(
            F::checked_layer_norm(&shifted, &zero, 23, m)?,
            F::checked_rms_norm(&x, &zero, 23, m)?
        );
        let normalized = F::checked_layer_norm(&shifted, &f(1.), 107, m)?;
        assert_eq!(normalized[2], f(3.).checked_sqrt_ratio(&f(5.), 107, m)?);
        assert_eq!(normalized[1], zero);
        assert_eq!(
            F::checked_layer_norm_jvp(&shifted, &x, &zero, 10, m)?,
            [f(0.), f(0.), f(0.)]
        );
        assert_eq!(
            F::checked_rms_norm_jvp(&x, &x, &zero, 10, m)?,
            [f(0.), f(0.), f(0.)]
        );
    }
    let x = [f(3.), f(4.)];
    let far = x.clone().map(|x| x.ldexp(i64::MAX - 4));
    let small = x.clone().map(|x| x.ldexp(i64::MIN + 140));
    let normalized = F::checked_l2_normalize(&far, 53, Nearest)?;
    assert_eq!(normalized[0].to_f64(), 0.6);
    assert_eq!(normalized[1].to_f64(), 0.8);
    assert_eq!(F::checked_l2_normalize(&small, 53, Nearest)?, normalized);
    assert_eq!(
        F::checked_cosine_similarity(&far, &small, 1, Nearest)?,
        f(1.)
    );
    Ok(())
}

#[test]
fn vector_derivatives() -> Result<()> {
    let x = [f(3.), f(4.)];
    let y = [f(-4.), f(3.)];
    let (c, dx, dy) = F::checked_cosine_similarity_with_gradients(&x, &y, 53, Nearest)?;
    assert_eq!(c, f(0.));
    assert_eq!(dx.iter().map(F::to_f64).collect::<Vec<_>>(), [-0.16, 0.12]);
    assert_eq!(dy.iter().map(F::to_f64).collect::<Vec<_>>(), [0.12, 0.16]);
    assert_eq!(
        F::checked_l2_normalize_jvp(&x, &x, 53, Nearest)?,
        [f(0.), f(0.)]
    );
    let tangent = F::checked_l2_normalize_jvp(&x, &y, 73, Nearest)?;
    assert_eq!(tangent, F::checked_l2_normalize(&y, 73, Nearest)?);
    let (_, dx, dy) = F::checked_cosine_similarity_with_gradients(&x, &x, 53, Nearest)?;
    assert_eq!(dx, [f(0.), f(0.)]);
    assert_eq!(dx, dy);
    Ok(())
}

#[test]
fn constant_vectors_and_epsilon() -> Result<()> {
    let zero = [f(0.), f(0.)];
    let c = [f(2.), f(2.)];
    let v = [f(0.), f(2.)];
    for x in [&zero, &c] {
        assert_eq!(F::checked_layer_norm(x, &f(4.), 53, Nearest)?, zero);
        assert_eq!(
            F::checked_layer_norm_jvp(x, &v, &f(4.), 53, Nearest)?,
            [f(-0.5), f(0.5)]
        );
    }
    assert_eq!(
        F::checked_rms_norm_jvp(&zero, &v, &f(4.), 53, Nearest)?,
        [f(0.), f(1.)]
    );
    let tiny = f(1.).checked_ldexp(-1401)?;
    assert_eq!(
        F::checked_layer_norm_jvp(&zero, &v, &tiny, 80, Nearest)?[1],
        f(1.).checked_sqrt_ratio(&tiny, 80, Nearest)?
    );
    Ok(())
}

#[test]
fn invalid() {
    let x = [f(1.)];
    let z = [f(0.)];
    assert_eq!(
        F::checked_cosine_similarity(&x, &z, 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_cosine_similarity(&x, &[], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(F::checked_l2_normalize(&z, 53, Nearest), Err(Error::Domain));
    assert_eq!(
        F::checked_layer_norm(&x, &f(0.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_rms_norm_jvp(&x, &[], &f(0.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_rms_norm(&x, &f(-1.), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_layer_norm(&x, &F::nan(1), 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_l2_normalize(&[F::infinity(1)], 53, Nearest),
        Err(Error::Domain)
    );
    assert_eq!(
        F::checked_l2_normalize(&x, u64::MAX, Nearest),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        F::checked_l2_normalize(&[f(1.), f(1.).ldexp(-2000000)], 53, Nearest),
        Err(Error::ResourceLimit)
    );
}

#[test]
fn aligned_dot_grows_past_a_signed_double_word() -> Result<()> {
    let a = f(-1.).ldexp(63);
    // The sum of the first two squares is 2^127. An odd entry
    // prevents the common scale from removing that high bit.
    let x = [a.clone(), a.clone(), a.clone(), a.clone(), f(1.)];
    let y = [a.clone(), a.clone(), a.neg(), a.neg(), f(1.)];
    let denominator = f(1.).ldexp(128).add(&f(1.), 129, Nearest);
    for m in [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ] {
        assert_eq!(
            F::checked_cosine_similarity(&x, &y, 125, m)?,
            f(1.).div(&denominator, 125, m)
        );
    }
    Ok(())
}

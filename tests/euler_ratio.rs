//! Independent checks of rational local factors and their Euler products.
#![cfg(feature = "lfunctions")]
use puremp::{
    Error, Int, Result,
    lfunctions::{DirichletSeries, EulerFactor, EulerProductPlan, EulerRatio},
};

fn ints(a: &[i64]) -> Vec<Int> {
    a.iter().copied().map(Int::from).collect()
}

fn ratio(a: &[i64], b: &[i64]) -> EulerRatio {
    EulerRatio::new(ints(a), ints(b)).unwrap()
}

#[test]
fn expansion_and_signed_traces() -> Result<()> {
    let f = ratio(&[1, -3], &[1, -2]);
    assert_eq!(f.coefficients(4)?, ints(&[1, -1, -2, -4, -8]));
    assert_eq!(f.power_sums(4)?, ints(&[0, -1, -5, -19, -65]));
    assert_eq!(f.reciprocal().coefficient(95)?, Int::from(3).pow(94));
    assert_eq!(f.to_euler_factor(), Err(Error::Domain));
    let a = EulerFactor::from_parameters(&ints(&[1, 2, 3]))?;
    let b = EulerFactor::from_parameters(&ints(&[3, 1]))?;
    let r = a.quotient(&b);
    assert_eq!(
        r.to_euler_factor()?,
        EulerFactor::from_parameters(&ints(&[2]))?
    );
    assert_eq!(r.reduced()?, ratio(&[1], &[1, -2]));
    assert_eq!(r.reduced()?.power_sums(20)?, r.power_sums(20)?);
    let num = ratio(&[1, -1, -6], &[1, -4, 3]);
    assert_eq!(num.reduced()?, ratio(&[1, 2], &[1, -1]));
    assert_eq!(num.reciprocal().reduced()?, num.reduced()?.reciprocal());
    assert_eq!(num.mul(&num.reciprocal())?.reduced()?, ratio(&[1], &[1]));
    Ok(())
}

#[test]
fn compare_with_convolution_and_recurring_terms() -> Result<()> {
    let mut state = 1212137_u64;
    let mut sample = |n| {
        let mut out = vec![Int::ONE];
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push(Int::from((state >> 32) as i64 % 11 - 5));
        }
        out
    };
    for i in 0..90 {
        let a = sample(i % 34);
        let b = sample(i % 8);
        let r = EulerRatio::new(a.clone(), b.clone())?;
        let c = r.coefficients(150)?;
        for j in 0..=150 {
            let mut x = Int::ZERO;
            for k in 0..=j.min(b.len() - 1) {
                x.addmul(&b[k], &c[j - k]);
            }
            assert_eq!(&x, a.get(j).unwrap_or(&Int::ZERO));
        }
        let reduced = r.reduced()?;
        assert_eq!(reduced.coefficients(150)?, c);
        let sums = r.power_sums(150)?;
        for j in [0, 1, 3, 17, 24, 25, 26, 27, 34, 67, 91, 128, 149, 150] {
            assert_eq!(r.coefficient(j as u64)?, c[j], "{i}, {j}");
            assert_eq!(r.power_sum(j as u64)?, sums[j]);
        }
    }
    Ok(())
}

#[test]
fn virtual_operations() -> Result<()> {
    let a = ratio(&[1, 2], &[1, -5, 6]);
    let b = ratio(&[1, -1, 3], &[1, -1]);
    let tensor = a.tensor(&b)?;
    let product = a.mul(&b)?;
    let quotient = a.div(&b)?;
    let fourth = a.base_change(4)?;
    let scale = b.scale_parameters(&Int::from(-3))?;
    for j in 0..=40 {
        let x = a.power_sum(j)?;
        let y = b.power_sum(j)?;
        assert_eq!(tensor.power_sum(j)?, x.mul(&y));
        assert_eq!(product.power_sum(j)?, x.add(&y));
        assert_eq!(quotient.power_sum(j)?, x.sub(&y));
        assert_eq!(fourth.power_sum(j)?, a.power_sum(4 * j)?);
        assert_eq!(
            scale.coefficient(j)?,
            b.coefficient(j)?.mul(&Int::from(-3).pow(j))
        );
    }
    assert_eq!(b.base_change(0), Err(Error::Domain));
    assert_eq!(a.substitute_power(0), Err(Error::Domain));
    Ok(())
}

#[test]
fn huge_indices_and_limits() -> Result<()> {
    let a = ratio(&[1, 1], &[1, -1]);
    assert_eq!(a.coefficient(u64::MAX)?, Int::from(2));
    assert_eq!(a.power_sum(u64::MAX)?, Int::from(2));
    let step = a.substitute_power(15)?;
    assert_eq!(step.coefficient(u64::MAX)?, Int::from(2));
    assert_eq!(step.coefficient(u64::MAX - 1)?, Int::ZERO);
    assert_eq!(ratio(&[1, 2, 3], &[1]).coefficient(u64::MAX)?, Int::ZERO);
    assert_eq!(
        ratio(&[1, 1], &[1, -2]).coefficient(u64::MAX),
        Err(Error::ResourceLimit)
    );
    assert_eq!(EulerRatio::new(vec![], ints(&[1])), Err(Error::Domain));
    assert_eq!(EulerRatio::new(ints(&[1]), ints(&[2])), Err(Error::Domain));
    assert_eq!(a.coefficients(usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(a.power_sums(usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(
        a.substitute_power(130)?.reduced(),
        Err(Error::ResourceLimit)
    );
    Ok(())
}

#[test]
fn rational_euler_products() -> Result<()> {
    let r = ratio(&[1, 0, -1], &[1, -1]);
    let n = 2000;
    let plan = EulerProductPlan::new(n)?;
    let f = plan.expand_ratios(|_| Ok(r.clone()))?;
    assert_eq!(DirichletSeries::from_euler_ratios(n, |_| r.reduced())?, f);
    for j in 1..=n {
        let squarefree = (2..=j.isqrt()).all(|k| !j.is_multiple_of(k * k));
        assert_eq!(f.coefficient(j), Some(&Int::from(i64::from(squarefree))));
    }
    assert_eq!(
        f.summatory(n)?,
        DirichletSeries::squarefree_count(n as u64)?
    );
    let zeta = DirichletSeries::zeta(n)?;
    let mut seen = vec![];
    let phi = plan.expand_ratios(|p| {
        seen.push(p);
        EulerRatio::new(ints(&[1, -1]), vec![Int::ONE, -Int::from(p)])
    })?;
    assert!(seen.windows(2).all(|v| v[0] < v[1]));
    assert_eq!(seen.len(), 303);
    assert_eq!(
        phi.convolve(&zeta)?,
        DirichletSeries::new((1..=n).map(Int::from).collect())?
    );
    assert_eq!(
        plan.expand_ratios(|_| Err(Error::Domain)),
        Err(Error::Domain)
    );
    assert_eq!(
        EulerProductPlan::new(0)?
            .expand_ratios(|_| unreachable!())?
            .through(),
        0
    );
    Ok(())
}

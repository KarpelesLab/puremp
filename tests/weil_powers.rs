//! Symmetric and exterior powers of local parameters.
#![cfg(feature = "lfunctions")]
use puremp::{
    Error, Int, Result,
    lfunctions::{DirichletCharacter as C, EulerFactor as F, WeilDeligne as W},
};

fn roots(v: &[i32]) -> F {
    F::from_parameters(&v.iter().copied().map(Int::from).collect::<Vec<_>>()).unwrap()
}
fn quartic() -> C {
    C::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

fn equivalent(x: &W, y: &W) -> Result<()> {
    assert_eq!(x.dimension(), y.dimension());
    assert_eq!(x.monodromy_rank(), y.monodromy_rank());
    assert_eq!(x.conductor_exponent(), y.conductor_exponent());
    assert_eq!(x.swan_conductor(), y.swan_conductor());
    assert_eq!(x.euler_factor()?, y.euler_factor()?);
    assert_eq!(x.kernel_factor()?, y.kernel_factor()?);
    assert_eq!(x.frobenius_factor()?, y.frobenius_factor()?);
    Ok(())
}

#[test]
fn single_string_decompositions() -> Result<()> {
    let v = W::special(3, roots(&[2]), 3)?;
    let s = v.symmetric_power(3)?;
    assert_eq!(s.dimension(), 10);
    assert_eq!(s.kernel_factor()?, roots(&[8, 72]));
    assert_eq!(
        s.blocks().iter().map(|b| b.length()).collect::<Vec<_>>(),
        [7, 3]
    );
    let w = W::special(3, roots(&[1]), 6)?;
    let e = w.exterior_power(3)?;
    assert_eq!(e.dimension(), 20);
    assert_eq!(e.kernel_factor()?, roots(&[27, 243, 729]));
    assert_eq!(
        e.blocks().iter().map(|b| b.length()).collect::<Vec<_>>(),
        [10, 6, 4]
    );
    let m = W::multiplicative(5, false)?.base_change(3)?;
    for k in [0, 1, 2, 3, 20, 4095] {
        let r = m.symmetric_power(k)?;
        assert_eq!(r.residue_degree(), 3);
        assert_eq!(r.dimension(), k + 1);
        assert_eq!(r.monodromy_rank(), k);
        assert_eq!(r.euler_factor()?, roots(&[if k % 2 == 0 { 1 } else { -1 }]));
    }
    assert_eq!(m.exterior_power(2)?, m.determinant()?);
    assert_eq!(m.exterior_power(usize::MAX)?.dimension(), 0);
    assert_eq!(m.symmetric_power(4096), Err(Error::ResourceLimit));
    assert_eq!(m.symmetric_power(usize::MAX), Err(Error::ResourceLimit));
    Ok(())
}

#[test]
fn inertia_cancellation_and_cross_terms() -> Result<()> {
    let chi = quartic();
    let x = W::block(5, roots(&[1]), 2, chi.clone())?;
    let y = W::block(5, roots(&[2]), 1, chi.conjugate())?;
    let z = x.direct_sum(&y)?;
    assert_eq!(z.euler_factor()?, roots(&[]));
    assert_eq!(z.symmetric_power(2)?.euler_factor()?, roots(&[2]));
    assert_eq!(z.exterior_power(2)?.euler_factor()?, roots(&[2]));
    assert_eq!(x.symmetric_power(4)?.euler_factor()?, roots(&[1]));
    assert_eq!(x.symmetric_power(4)?.conductor_exponent(), 4);
    let wild = W::block(2, roots(&[1, -1]), 2, C::quadratic(8)?)?;
    assert_eq!(wild.symmetric_power(2)?.swan_conductor(), 0);
    assert_eq!(wild.exterior_power(2)?.swan_conductor(), 0);
    assert_eq!(wild.symmetric_power(3)?.swan_conductor(), 2 * 20);
    assert_eq!(wild.exterior_power(3)?.swan_conductor(), 2 * 4);
    Ok(())
}

#[test]
fn nonsplit_kernels_and_base_change() -> Result<()> {
    let kernel = F::new(vec![Int::ONE, -Int::ONE, Int::from(5)])?;
    let x = W::block(5, kernel, 3, quartic())?;
    let y = W::block(5, roots(&[-1]), 2, quartic().conjugate())?;
    for v in [x.clone(), x.direct_sum(&y)?] {
        let tensor = v.tensor(&v)?;
        let split = v.symmetric_power(2)?.direct_sum(&v.exterior_power(2)?)?;
        equivalent(&tensor, &split)?;
        let full = v.frobenius_factor()?;
        for k in 0..=4 {
            let s = v.symmetric_power(k)?;
            assert_eq!(s.frobenius_factor()?, full.symmetric_power(k)?);
            equivalent(&s.base_change(2)?, &v.base_change(2)?.symmetric_power(k)?)?;
        }
        for k in 0..=v.dimension() + 1 {
            let e = v.exterior_power(k)?;
            assert_eq!(e.frobenius_factor()?, full.exterior_power(k)?);
            equivalent(&e.base_change(2)?, &v.base_change(2)?.exterior_power(k)?)?;
        }
    }
    Ok(())
}

#[test]
fn dimensions_and_limits() -> Result<()> {
    let z = W::unramified(5, roots(&[]))?.base_change(7)?;
    assert_eq!(z.exterior_power(0)?, z.determinant()?);
    assert_eq!(z.symmetric_power(0)?, z.determinant()?);
    assert_eq!(z.symmetric_power(9)?, z);
    assert_eq!(z.exterior_power(1)?, z);
    let line = W::block(5, roots(&[-1]), 1, quartic())?;
    assert_eq!(line.symmetric_power(101)?, line);
    let wide = W::special(2, roots(&[1]), 4096)?;
    assert_eq!(wide.symmetric_power(2), Err(Error::ResourceLimit));
    assert_eq!(wide.exterior_power(2), Err(Error::ResourceLimit));
    assert_eq!(wide.exterior_power(4097)?.dimension(), 0);
    let a = W::special(2, roots(&[1]), 91)?;
    assert_eq!(a.symmetric_power(2), Err(Error::ResourceLimit));
    assert_eq!(a.exterior_power(2)?.dimension(), 4095);
    Ok(())
}

#[test]
fn large_rectangles_and_hermite_reciprocity() -> Result<()> {
    // Sym^k(Sym^m V) and Sym^m(Sym^k V) agree for dim V=2.
    let v = W::multiplicative(2, true)?;
    for (k, m, d) in [(80, 2, 3321), (26, 3, 3654), (8, 6, 3003), (7, 7, 3432)] {
        let a = v.symmetric_power(m)?.symmetric_power(k)?;
        let b = v.symmetric_power(k)?.symmetric_power(m)?;
        assert_eq!(a, b);
        assert_eq!(a.dimension(), d);
        // Subtracting the staircase on the exterior side gives the
        // same lengths, with all eigenvalues shifted by k(k-1)/2.
        let ext = v.symmetric_power(k + m - 1)?.exterior_power(k)?;
        assert_eq!(ext.dimension(), d);
        let shift = Int::ONE.mul_2k((k * (k - 1) / 2) as u64);
        assert_eq!(a.blocks().len(), ext.blocks().len());
        for (x, y) in a.blocks().iter().zip(ext.blocks()) {
            assert_eq!(x.length(), y.length());
            assert_eq!(x.kernel().scale_parameters(&shift)?, *y.kernel());
        }
    }
    Ok(())
}

//! Functorial local operations before taking invariants.
#![cfg(feature = "lfunctions")]
use puremp::{
    Error, Int, Result,
    lfunctions::{DirichletCharacter as Chi, EulerFactor as F, WeilDeligne as W},
};

fn roots(v: &[i32]) -> F {
    F::from_parameters(&v.iter().copied().map(Int::from).collect::<Vec<_>>()).unwrap()
}
fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

#[test]
fn determinant_and_duality() -> Result<()> {
    let a = W::block(5, roots(&[-1, 2]), 2, quartic())?;
    let b = W::block(5, roots(&[1]), 3, quartic())?;
    let v = a.direct_sum(&b)?;
    let d = v.determinant()?;
    assert_eq!(d.dimension(), 1);
    assert_eq!(d.euler_factor()?, roots(&[]));
    assert_eq!(d.kernel_factor()?, roots(&[12500]));
    assert_eq!(d.blocks()[0].inertia(), &quartic().conjugate());
    assert_eq!(d, a.determinant()?.tensor(&b.determinant()?)?);
    assert_eq!(d.base_change(3)?, v.base_change(3)?.determinant()?);
    let scale = Int::from(-50);
    let dual = v.scaled_dual(&scale)?;
    assert_eq!(dual.blocks()[0].inertia(), &quartic().conjugate());
    assert_eq!(dual.blocks()[0].kernel(), &roots(&[10, -5]));
    assert_eq!(dual.blocks()[1].kernel(), &roots(&[-2]));
    assert_eq!(dual.scaled_dual(&scale)?, v);
    assert_eq!(dual.conductor_exponent(), v.conductor_exponent());
    assert_eq!(
        dual.frobenius_factor()?,
        v.frobenius_factor()?.scaled_dual(&scale)?
    );
    assert_eq!(v.scaled_tensor_dual(&v, &scale)?, v.tensor(&dual)?);
    let end = v.scaled_adjoint(&scale)?;
    assert_eq!(end.dimension(), 48);
    assert_eq!(
        end.frobenius_factor()?,
        v.frobenius_factor()?.scaled_adjoint(&scale)?
    );
    assert_eq!(
        end.conductor_exponent(),
        v.tensor_conductor_exponent(&dual)?
    );
    Ok(())
}

#[test]
fn cancellation_before_division() -> Result<()> {
    let scale = Int::from(2);
    let a = roots(&[3, 6]);
    let b = roots(&[3, -6]);
    assert_eq!(b.scaled_dual(&scale), Err(Error::Domain));
    assert_eq!(a.scaled_tensor_dual(&b, &scale)?, roots(&[2, -1, 4, -2]));
    assert_eq!(a.scaled_tensor_dual(&b, &Int::ONE), Err(Error::Domain));
    assert_eq!(a.scaled_tensor_dual(&b, &Int::ZERO)?, roots(&[]));
    let x = W::block(2, roots(&[6]), 2, Chi::quadratic(8)?)?;
    let y = W::block(2, roots(&[-3]), 2, Chi::quadratic(-8)?)?;
    let z = x.scaled_tensor_dual(&y, &Int::ONE)?;
    assert_eq!(z.conductor_exponent(), 8);
    assert_eq!(z.kernel_factor()?, roots(&[-1, -2]));
    assert_eq!(z.euler_factor()?, roots(&[]));
    assert_eq!(z.frobenius_factor()?, roots(&[-1, -2, -2, -4]));
    assert_eq!(x.scaled_dual(&scale), Err(Error::Domain));
    let adjoint = x.scaled_adjoint(&scale)?;
    assert_eq!(adjoint, W::special(2, roots(&[1]), 3)?);
    assert_eq!(adjoint.conductor_exponent(), 2);
    Ok(())
}

#[test]
fn trivial_and_invalid_cases() -> Result<()> {
    let zero = W::unramified(3, roots(&[]))?;
    let line = W::unramified(3, roots(&[1]))?;
    assert_eq!(zero.determinant()?, line);
    assert_eq!(zero.scaled_adjoint(&Int::ONE), Err(Error::Domain));
    assert_eq!(line.scaled_adjoint(&Int::ONE)?, zero);
    assert_eq!(line.scaled_dual(&Int::ZERO), Err(Error::Domain));
    assert_eq!(
        line.scaled_tensor_dual(&line, &Int::ZERO),
        Err(Error::Domain)
    );
    assert_eq!(
        line.scaled_tensor_dual(&line.base_change(2)?, &Int::ONE),
        Err(Error::Domain)
    );
    let large = W::special(3, roots(&[1]), 65)?;
    assert_eq!(large.scaled_adjoint(&Int::ONE), Err(Error::ResourceLimit));
    assert_eq!(large.scaled_dual(&Int::ONE), Err(Error::Domain));
    Ok(())
}

#[test]
fn nonsplit_kernels() -> Result<()> {
    let f = F::new(vec![1.into(), (-3).into(), 7.into()])?;
    let w = W::special(7, f, 2)?;
    assert_eq!(w.scaled_adjoint(&7.into()), Err(Error::Domain));
    let u = w.scaled_adjoint(&49.into())?;
    assert_eq!(
        u.frobenius_factor()?,
        w.frobenius_factor()?.scaled_adjoint(&49.into())?
    );
    assert_eq!(u.conductor_exponent(), 8);
    assert_eq!(w.scaled_dual(&49.into())?, w);
    Ok(())
}

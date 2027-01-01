//! Arithmetic-normalized local parameters including monodromy and inertia.
#![cfg(feature = "lfunctions")]
use puremp::{
    Error, Int,
    lfunctions::{DirichletCharacter as Chi, EulerFactor as Factor, WeilDeligne as W},
};

fn roots(v: &[i32]) -> Factor {
    Factor::from_parameters(&v.iter().copied().map(Int::from).collect::<Vec<_>>()).unwrap()
}
fn quartic() -> Chi {
    Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap()
}

#[test]
fn multiplicative_reduction() -> puremp::Result<()> {
    let v = W::multiplicative(5, true)?;
    let w = W::multiplicative(5, false)?;
    assert_eq!(v.conductor_exponent(), 1);
    assert_eq!(v.monodromy_rank(), 1);
    assert_eq!(v.inertia_invariants_dimension(), 2);
    assert_eq!(v.frobenius_factor()?, roots(&[1, 5]));
    assert_eq!(w.euler_factor()?, roots(&[-1]));
    let u = v.tensor(&w)?;
    assert_eq!(u.dimension(), 4);
    assert_eq!(u.conductor_exponent(), 2);
    assert_eq!(u.kernel_dimension(), 2);
    assert_eq!(u.blocks()[0].length(), 3);
    assert_eq!(u.blocks()[1].length(), 1);
    assert_eq!(u.blocks()[1].kernel(), &roots(&[-5]));
    assert_eq!(u.euler_factor()?, roots(&[-1, -5]));
    assert_eq!(u.frobenius_factor()?, roots(&[-1, -5, -5, -25]));
    assert_eq!(w.base_change(2)?, v.base_change(2)?);
    let x = u.base_change(2)?;
    assert_eq!(x.residue_degree(), 2);
    assert_eq!(x.residue_cardinality()?, 25.into());
    assert_eq!(x, v.base_change(2)?.tensor(&w.base_change(2)?)?);
    assert_eq!(x.euler_factor()?, roots(&[1, 25]));
    Ok(())
}

#[test]
fn tame_cancellation_restores_invariants() -> puremp::Result<()> {
    let c = quartic();
    let v = W::block(5, roots(&[2, 3]), 2, c.clone())?;
    let w = W::block(5, roots(&[-1]), 3, c.conjugate())?;
    assert_eq!(v.local_degree(), 0);
    assert_eq!(v.conductor_exponent(), 4);
    assert_eq!(v.swan_conductor(), 0);
    assert_eq!(v.kernel_factor()?, roots(&[2, 3]));
    assert_eq!(v.euler_factor()?, roots(&[]));
    let t = v.tensor(&w)?;
    assert_eq!(t.dimension(), 12);
    assert_eq!(t.euler_factor()?, roots(&[-2, -3, -10, -15]));
    assert_eq!(t.conductor_exponent(), 8);
    assert_eq!(t.blocks()[0].inertia_exponent(), 0);
    let square = v.tensor(&v)?;
    assert_eq!(square.conductor_exponent(), 16);
    assert_eq!(square.euler_factor()?, roots(&[]));
    assert_eq!(square.blocks()[0].inertia(), &Chi::quadratic(5)?);
    Ok(())
}

#[test]
fn wild_conductors_can_drop_partially() -> puremp::Result<()> {
    let a = W::block(2, roots(&[1]), 1, Chi::quadratic(8)?.induce(24)?)?;
    let b = W::block(2, roots(&[-1]), 1, Chi::quadratic(-8)?)?;
    assert_eq!(a.conductor_exponent(), 3);
    assert_eq!(a.swan_conductor(), 2);
    assert_eq!(a.tensor(&a)?.conductor_exponent(), 0);
    let c = a.tensor(&b)?;
    assert_eq!(c.conductor_exponent(), 2);
    assert_eq!(c.swan_conductor(), 1);
    assert_eq!(c.blocks()[0].inertia(), &Chi::quadratic(-4)?);
    let d = W::special(2, roots(&[1]), 3)?.direct_sum(&c)?;
    assert_eq!(d.inertia_invariants_dimension(), 3);
    assert_eq!(d.kernel_factor()?, roots(&[1, -1]));
    assert_eq!(d.euler_factor()?, roots(&[1]));
    assert_eq!(d.conductor_exponent(), 4);
    assert_eq!(d.tensor(&c)?.conductor_exponent(), 6);
    Ok(())
}

#[test]
fn frobenius_forgets_the_strings() -> puremp::Result<()> {
    let f = Factor::new(vec![Int::ONE, (-1).into(), 7.into()])?;
    for m in 1..=6 {
        let a = W::special(7, f.clone(), m)?;
        for n in 1..=6 {
            let b = W::special(7, roots(&[-2]), n)?;
            let u = a.tensor(&b)?;
            assert_eq!(
                u.frobenius_factor()?,
                a.frobenius_factor()?.tensor(&b.frobenius_factor()?)?
            );
            assert_eq!(u.conductor_exponent(), 2 * (m * n - m.min(n)));
            assert_eq!(u.euler_factor()?.degree(), 2 * m.min(n));
            assert_eq!(
                u.base_change(3)?.frobenius_factor()?,
                u.frobenius_factor()?.base_change(3)?
            );
        }
    }
    Ok(())
}

#[test]
fn bad_data_and_limits() -> puremp::Result<()> {
    assert_eq!(W::multiplicative(1, true), Err(Error::Domain));
    assert_eq!(W::multiplicative(6, true), Err(Error::Domain));
    assert_eq!(W::block(7, roots(&[1]), 1, quartic()), Err(Error::Domain));
    assert_eq!(W::special(5, roots(&[1]), 0), Err(Error::Domain));
    assert_eq!(
        W::special(5, roots(&[1]), usize::MAX),
        Err(Error::ResourceLimit)
    );
    let a = W::special(5, roots(&[1]), 4096)?;
    let b = W::multiplicative(5, true)?;
    let c = W::multiplicative(7, false)?;
    assert_eq!(a.direct_sum(&b), Err(Error::ResourceLimit));
    assert_eq!(a.tensor(&b), Err(Error::ResourceLimit));
    assert_eq!(b.tensor(&c), Err(Error::Domain));
    assert_eq!(b.direct_sum(&b.base_change(3)?), Err(Error::Domain));
    assert_eq!(b.base_change(0), Err(Error::Domain));
    assert_eq!(b.base_change(usize::MAX), Err(Error::ResourceLimit));
    let z = W::unramified(5, roots(&[]))?;
    assert_eq!(a.tensor(&z)?, z);
    assert_eq!(z.direct_sum(&b)?, b);
    Ok(())
}

#[test]
fn character_components_and_bad_twists() -> puremp::Result<()> {
    let chi = Chi::quadratic(12)?;
    let v = chi.weil_deligne(2)?;
    assert_eq!(v.blocks()[0].inertia(), &Chi::quadratic(-4)?);
    assert_eq!(v.kernel_factor()?, roots(&[-1]));
    assert_eq!(chi.local_component(3)?, Chi::quadratic(-3)?);
    assert_eq!(chi.local_component(5)?, Chi::principal(1)?);
    assert_eq!(chi.induce(60)?.local_component(3)?, Chi::quadratic(-3)?);
    assert_eq!(chi.induce(60)?.local_component(5)?, Chi::principal(1)?);
    assert_eq!(chi.induce(60)?.weil_deligne(5), Err(Error::Domain));
    assert_eq!(chi.local_component(9), Err(Error::Domain));
    assert_eq!(v.twist(&chi)?.euler_factor()?, roots(&[1]));
    assert_eq!(
        v.base_change(2)?.twist(&chi)?,
        v.twist(&chi)?.base_change(2)?
    );
    let q = quartic();
    assert_eq!(q.weil_deligne(5)?.blocks()[0].inertia(), &q);
    assert_eq!(q.weil_deligne(2), Err(Error::Domain));
    assert_eq!(q.weil_deligne(19)?.euler_factor()?, roots(&[-1]));
    for disc in [-3, -4, -8, -15, -20, -24, 5, 8, 12, 13, 60, 65] {
        let field = puremp::lfunctions::QuadraticZeta::new(disc)?;
        for p in [2, 3, 5, 7, 11, 13, 17] {
            let x = field.weil_deligne(p)?;
            assert_eq!(x.euler_factor()?, field.euler_factor(p)?);
            assert_eq!(x.dimension(), 2);
            let mut d = disc.unsigned_abs() as usize;
            let mut e = 0;
            while d.is_multiple_of(p) {
                d /= p;
                e += 1;
            }
            assert_eq!(x.conductor_exponent(), e);
            assert_eq!(
                x.twist(field.character())?.euler_factor()?,
                field.euler_factor(p)?
            );
        }
    }
    Ok(())
}

#[test]
fn tensor_projections() -> puremp::Result<()> {
    let one = Chi::principal(1)?;
    for (p, characters) in [
        (
            2,
            vec![
                one.clone(),
                Chi::quadratic(8)?,
                Chi::quadratic(-8)?,
                Chi::quadratic(-4)?,
            ],
        ),
        (
            5,
            vec![one, quartic(), quartic().conjugate(), Chi::quadratic(5)?],
        ),
    ] {
        let mut blocks = Vec::new();
        for (i, chi) in characters.into_iter().enumerate() {
            blocks.push(W::block(p, roots(&[1, -2]), i + 1, chi)?);
        }
        blocks.push(blocks[0].direct_sum(&blocks[2])?);
        for a in &blocks {
            for b in &blocks {
                let u = a.tensor(b)?;
                assert_eq!(a.tensor_conductor_exponent(b)?, u.conductor_exponent());
                assert_eq!(a.tensor_euler_factor(b)?, u.euler_factor()?);
            }
        }
    }
    let v = W::special(5, roots(&[1]), 256)?;
    let w = W::special(5, roots(&[1]), 32)?;
    assert_eq!(v.tensor(&w), Err(Error::ResourceLimit));
    assert_eq!(v.tensor_conductor_exponent(&w)?, 256 * 32 - 32);
    assert_eq!(v.tensor_euler_factor(&w)?.degree(), 32);
    let q = quartic().weil_deligne(5)?;
    assert_eq!(v.tensor_euler_factor(&w.tensor(&q)?)?.degree(), 0);
    assert_eq!(v.tensor_conductor_exponent(&w.tensor(&q)?)?, 256 * 32);
    Ok(())
}

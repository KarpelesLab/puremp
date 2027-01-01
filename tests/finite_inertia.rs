//! Group relations and lower filtrations for finite inertia quotients.
#![cfg(feature = "lfunctions")]
use puremp::{Error, Matrix, Result, lfunctions::InertiaGroup as G};

// r^i s^j, r^3=s^2=1 and s r s = r^-1.
fn s3() -> Matrix<usize> {
    Matrix::from_fn(6, 6, |x, y| {
        let j = x / 3;
        let k = if j == 0 { y % 3 } else { 3 - y % 3 };
        (x + k) % 3 + 3 * ((j + y / 3) % 2)
    })
}

#[test]
fn cyclic_and_nonabelian() -> Result<()> {
    assert!(G::trivial(2)?.generators().is_empty());
    for p in [2, 3, 5, 7, 11, 13, 17, 19, 23] {
        for n in 2..=24 {
            if n % p == 0 {
                assert_eq!(G::tame(p, n), Err(Error::Domain));
                continue;
            }
            let g = G::tame(p, n)?;
            assert_eq!(g.generators(), [1]);
            assert_eq!(g.lower_order(0), n);
            assert_eq!(g.lower_order(1), 1);
            for (i, j) in g.frobenius().iter().enumerate() {
                assert_eq!(p * j % n, i);
            }
        }
    }
    let g = G::cyclic(2, 4, 1, &[(2, 4), (6, 2)])?;
    assert_eq!(g.wild_groups(), [(2, vec![0, 1, 2, 3]), (6, vec![0, 2])]);
    assert_eq!(g.lower_order(3), 2);
    assert_eq!(g.lower_order(7), 1);

    let g = G::new(3, s3(), (0..6).collect(), vec![(1, vec![2, 0, 1])])?;
    assert_eq!(g.generators(), [1, 3]);
    assert_eq!(g.prime(), 3);
    assert_eq!(g.multiplication().get(3, 1), &5);
    assert_eq!(g.wild_groups(), [(1, vec![0, 1, 2])]);
    assert_eq!(g.lower_order(2), 1);
    Ok(())
}

#[test]
fn reject_bad_actions_and_filtrations() {
    assert_eq!(G::trivial(9), Err(Error::Domain));
    assert_eq!(G::cyclic(2, 3, 1, &[]), Err(Error::Domain));
    assert_eq!(G::cyclic(2, 4, 1, &[(2, 4)]), Err(Error::Domain));
    assert_eq!(G::cyclic(2, 4, 1, &[(1, 4), (1, 2)]), Err(Error::Domain));
    assert_eq!(G::cyclic(2, 4, 1, &[(1, 2), (2, 4)]), Err(Error::Domain));
    assert_eq!(G::cyclic(2, 4, 1, &[(1, 4), (2, 1)]), Err(Error::Domain));
    assert_eq!(
        G::cyclic(2, 4, 1, &[(1, 4), (1 << 21, 2)]),
        Err(Error::ResourceLimit)
    );
    assert_eq!(G::tame(3, usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(G::tame(2, 0), Err(Error::Domain));
    let test =
        |product, phi, groups| assert_eq!(G::new(3, product, phi, groups), Err(Error::Domain));
    let wild = vec![(1, vec![0, 1, 2])];
    for phi in [vec![0; 6], vec![0, 2, 1, 3, 4, 5], vec![0, 1, 2, 3, 4, 6]] {
        test(s3(), phi, wild.clone());
    }
    for subgroup in [vec![0, 1, 1], vec![0, 1, 4], vec![1, 2, 3], vec![0, 1, 6]] {
        test(s3(), (0..6).collect(), vec![(1, subgroup)]);
    }
    for (i, j, x) in [(2, 2, 2), (1, 2, 3), (2, 3, 6), (0, 1, 5)] {
        let mut m = s3();
        m.set(i, j, x);
        test(m, (0..6).collect(), wild.clone());
    }
    // A noncyclic tame quotient is inadmissible even with trivial action.
    test(
        Matrix::from_fn(4, 4, |i, j| i ^ j),
        (0..4).collect(),
        vec![],
    );
}

use puremp::{
    Int, Rational as Q,
    lfunctions::{MatrixWeilDeligne as W, WeilDeligne},
};
type M = Matrix<Q>;
fn m(xs: [i64; 4]) -> M {
    M::new(2, 2, xs.map(Q::from).to_vec())
}
fn r() -> M {
    m([0, -1, 1, -1])
}
fn s() -> M {
    m([1, -1, 0, -1])
}

fn tame() -> Result<W> {
    W::from_generators(G::tame(2, 3)?, s(), M::zeros(2, 2), &[r()])
}

fn wild() -> Result<W> {
    let g = G::new(3, s3(), (0..6).collect(), vec![(1, vec![0, 1, 2])])?;
    W::from_generators(g, m([2, 0, 0, 2]), M::zeros(2, 2), &[r(), s()])
}

fn verify(v: &W) {
    let b = v.local_basis();
    let d = v.dimension();
    assert_eq!(b.cols(), v.local_degree());
    assert_eq!(v.euler_denominator().len(), b.cols() + 1);
    assert_eq!(v.monodromy().mul(&b), M::zeros(d, b.cols()));
    assert_eq!(v.frobenius().mul(&b), b.mul(&v.local_frobenius()));
    assert_eq!(v.inertia_basis().cols(), v.fixed_dimension(0));
    for i in 0..v.group().order() {
        let g = v.inertia(i).unwrap();
        assert_eq!(g.mul(&b), b);
        let mut j = i;
        for _ in 0..v.residue_degree() {
            j = v.group().frobenius()[j];
        }
        assert_eq!(
            v.frobenius().mul(g),
            v.inertia(j).unwrap().mul(v.frobenius())
        );
        assert_eq!(g.mul(v.monodromy()), v.monodromy().mul(g));
        for j in 0..v.group().order() {
            assert_eq!(
                &g.mul(v.inertia(j).unwrap()),
                v.inertia(*v.group().multiplication().get(i, j)).unwrap()
            );
        }
    }
    assert!(v.inertia(v.group().order()).is_none());
}

#[test]
fn frobenius_permuted_and_wild_types() -> Result<()> {
    let t = tame()?;
    verify(&t);
    assert_eq!(t.frobenius_denominator(), [Q::ONE, Q::ZERO, Q::MINUS_ONE]);
    assert_eq!(t.euler_denominator(), [Q::ONE]);
    assert_eq!(t.fixed_dimension(1), 2);
    assert_eq!(t.swan_conductor(), Q::ZERO);
    assert_eq!(t.conductor_exponent(), Q::from(2));

    let w = wild()?;
    verify(&w);
    assert_eq!(w.frobenius_denominator(), [Q::ONE, Q::from(-4), Q::from(4)]);
    assert_eq!(w.euler_factor()?.degree(), 0);
    assert_eq!(w.fixed_dimension(1), 0);
    assert_eq!(w.fixed_dimension(2), 2);
    assert_eq!(w.swan_conductor(), Q::ONE);
    assert_eq!(w.conductor_exponent(), Q::from(3));
    Ok(())
}

#[test]
fn scalar_agreement_and_nonintegral_roots() -> Result<()> {
    for p in [2, 3, 5, 7] {
        let v = W::unramified(p, m([1, 0, 0, p as i64]), m([0, 1, 0, 0]))?;
        verify(&v);
        let z = WeilDeligne::multiplicative(p, true)?;
        assert_eq!(v.local_degree(), z.local_degree());
        assert_eq!(v.monodromy_rank(), z.monodromy_rank());
        assert_eq!(v.euler_factor()?, z.euler_factor()?);
        assert_eq!(
            v.conductor_exponent(),
            Q::from_integer(Int::from(z.conductor_exponent()))
        );
    }
    let half = Q::new(Int::ONE, Int::from(2));
    let v = W::unramified(5, M::filled(half.clone(), 1, 1), M::zeros(1, 1))?;
    verify(&v);
    assert_eq!(v.euler_denominator(), [Q::ONE, half.neg()]);
    assert_eq!(v.euler_factor(), Err(Error::Domain));
    let empty = W::unramified(2, M::identity(0), M::zeros(0, 0))?;
    verify(&empty);
    assert_eq!(empty.euler_denominator(), [Q::ONE]);
    Ok(())
}

#[test]
fn invalid_representations() -> Result<()> {
    let z = M::zeros(2, 2);
    let g = G::tame(2, 3)?;
    for (f, n, gens) in [
        (s(), z.clone(), vec![s()]),
        (M::identity(2), z.clone(), vec![r()]),
        (z.clone(), z.clone(), vec![r()]),
        (s(), z.clone(), vec![]),
        (s(), z.clone(), vec![r(), r()]),
        (s(), z.clone(), vec![M::identity(1)]),
        (s(), M::identity(2), vec![r()]),
        (s(), M::zeros(3, 2), vec![r()]),
    ] {
        assert_eq!(
            W::from_generators(g.clone(), f, n, &gens),
            Err(Error::Domain)
        );
    }
    let h = G::tame(3, 2)?;
    assert_eq!(
        W::from_generators(h, m([1, 0, 0, 3]), m([0, 1, 0, 0]), &[m([1, 0, 0, -1])]),
        Err(Error::Domain)
    );
    assert_eq!(
        W::unramified(2, M::identity(49), M::zeros(49, 49)),
        Err(Error::ResourceLimit)
    );
    Ok(())
}

#[test]
fn tensor_restores_dropped_factors() -> Result<()> {
    let t = tame()?;
    let tt = t.tensor(&t)?;
    verify(&tt);
    assert_eq!(tt.local_degree(), 2);
    assert_eq!(tt.euler_denominator(), [Q::ONE, Q::ZERO, Q::MINUS_ONE]);
    assert_eq!(tt.conductor_exponent(), Q::from(2));
    let w = wild()?;
    let ww = w.tensor(&w)?;
    verify(&ww);
    assert_eq!(ww.fixed_dimension(1), 2);
    assert_eq!(ww.local_degree(), 1);
    assert_eq!(ww.euler_denominator(), [Q::ONE, Q::from(-4)]);
    assert_eq!(ww.conductor_exponent(), Q::from(4));
    let end = w.tensor(&w.dual()?)?;
    assert_eq!(end.euler_denominator(), [Q::ONE, Q::MINUS_ONE]);
    assert_eq!(w.dual()?.dual()?, w);
    assert_eq!(w.tensor(&t), Err(Error::Domain));
    Ok(())
}

#[test]
fn compatible_maps_and_residue_degrees() -> Result<()> {
    let t = tame()?;
    let e = t.base_change(2)?;
    verify(&e);
    assert_eq!(e.residue_degree(), 2);
    assert_eq!(e.frobenius(), &M::identity(2));
    assert_eq!(e.base_change(3)?, t.base_change(6)?);
    assert_eq!(e.tensor(&t), Err(Error::Domain));
    assert_eq!(e.base_change(0), Err(Error::Domain));
    assert_eq!(e.base_change(1 << 20), Err(Error::ResourceLimit));
    let w = wild()?;
    let sign = W::from_generators(
        G::tame(3, 2)?,
        M::identity(1),
        M::zeros(1, 1),
        &[M::filled(Q::MINUS_ONE, 1, 1)],
    )?;
    assert_eq!(w.tensor(&sign), Err(Error::Domain));
    let g = w.group().clone();
    assert_eq!(
        sign.pullback(g.clone(), &[0, 1, 0, 0, 1, 1]),
        Err(Error::Domain)
    );
    let eps = sign.pullback(g, &[0, 0, 0, 1, 1, 1])?;
    assert_eq!(eps.fixed_dimension(1), 1);
    assert_eq!(eps.conductor_exponent(), Q::ONE);
    verify(&w.tensor(&eps)?);
    assert_eq!(eps.tensor(&eps)?.local_degree(), 1);
    let x = w.direct_sum(&eps)?.unramified_twist(&Q::from(3))?;
    verify(&x);
    assert_eq!(x.conductor_exponent(), Q::from(4));
    assert_eq!(x.unramified_twist(&Q::ZERO), Err(Error::Domain));
    Ok(())
}

#[test]
fn tensor_monodromy_and_inertia_commute() -> Result<()> {
    let st = W::unramified(3, m([1, 0, 0, 3]), m([0, 1, 0, 0]))?;
    let x = st.tensor(&wild()?)?;
    verify(&x);
    assert_eq!(x.monodromy_rank(), 2);
    assert_eq!(x.conductor_exponent(), Q::from(6));
    let end = x.tensor(&x.dual()?)?;
    verify(&end);
    assert_eq!(end.local_degree(), 2);
    assert_eq!(end.fixed_dimension(0), 4);
    assert_eq!(end.fixed_dimension(1), 8);
    assert_eq!(end.conductor_exponent(), Q::from(18));
    let third = Q::new(Int::ONE, Int::from(3));
    assert_eq!(
        end.euler_denominator(),
        [Q::ONE, Q::ONE.add(&third).neg(), third]
    );
    let ss = st.tensor(&st)?;
    assert_eq!(
        ss.euler_factor()?,
        WeilDeligne::multiplicative(3, true)?
            .tensor(&WeilDeligne::multiplicative(3, true)?)?
            .euler_factor()?
    );
    Ok(())
}

#[test]
fn symmetric_and_alternating_squares_recover_tensor() -> Result<()> {
    let st = W::unramified(3, m([1, 0, 0, 3]), m([0, 1, 0, 0]))?;
    let s3 = wild()?;
    let x = st.tensor(&s3)?;
    for v in [tame()?, s3, st.clone(), x] {
        let square = v.tensor(&v)?;
        let sum = v.symmetric_power(2)?.direct_sum(&v.exterior_power(2)?)?;
        verify(&sum);
        assert_eq!(sum.frobenius_denominator(), square.frobenius_denominator());
        assert_eq!(sum.euler_denominator(), square.euler_denominator());
        assert_eq!(sum.conductor_exponent(), square.conductor_exponent());
        assert_eq!(v.symmetric_power(0)?, v.exterior_power(0)?);
        assert_eq!(v.exterior_power(v.dimension() + 1)?.dimension(), 0);
        assert_eq!(v.symmetric_power(50), Err(Error::ResourceLimit));
        let det = v.determinant()?;
        verify(&det);
        assert_eq!(det.frobenius().get(0, 0), &v.frobenius().determinant());
        assert_eq!(det.monodromy_rank(), 0);
    }
    assert_eq!(tame()?.determinant()?.euler_denominator(), [Q::ONE, Q::ONE]);
    assert_eq!(wild()?.determinant()?.local_degree(), 0);
    let scalar = WeilDeligne::multiplicative(3, true)?;
    for k in 0..=9 {
        let a = st.symmetric_power(k)?;
        let b = scalar.symmetric_power(k)?;
        assert_eq!(a.dimension(), b.dimension());
        assert_eq!(a.euler_factor()?, b.euler_factor()?);
        assert_eq!(a.monodromy_rank(), b.monodromy_rank());
        verify(&a);
    }
    Ok(())
}

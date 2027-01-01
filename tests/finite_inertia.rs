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
        W::unramified(2, M::identity(257), M::zeros(257, 257)),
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
        assert_eq!(v.symmetric_power(257), Err(Error::ResourceLimit));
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

#[test]
fn inverse_herbrand_and_orders() -> Result<()> {
    let g = G::cyclic(2, 8, 1, &[(2, 8), (5, 4), (9, 2)])?;
    for (x, y, order) in [
        ("0", "0", 8),
        ("2", "2", 8),
        ("7/3", "13/6", 4),
        ("5", "7/2", 4),
        ("6", "15/4", 2),
        ("9", "9/2", 2),
        ("91/10", "361/80", 1),
        ("17", "11/2", 1),
    ] {
        let x: Q = x.parse()?;
        let y: Q = y.parse()?;
        assert_eq!(g.upper_index(&x)?, y);
        assert_eq!(g.lower_index(&y)?, x);
        assert_eq!(g.upper_order(&y)?, order);
    }
    let g = wild()?.group().clone();
    assert_eq!(g.upper_order(&Q::ZERO)?, 6);
    assert_eq!(g.upper_order(&"1/2".parse()?)?, 3);
    assert_eq!(g.upper_order(&"501/1000".parse()?)?, 1);
    for g in [
        g,
        G::trivial(3)?,
        G::tame(5, 7)?,
        G::cyclic(2, 2, 1, &[(1 << 20, 2)])?,
    ] {
        assert_eq!(g.lower_index(&Q::MINUS_ONE), Err(Error::Domain));
        assert_eq!(g.upper_index(&Q::MINUS_ONE), Err(Error::Domain));
        assert_eq!(g.upper_order(&Q::MINUS_ONE), Err(Error::Domain));
        for i in [0, 1, 2, 1 << 20, usize::MAX] {
            let t = Q::from(Int::from(i));
            let u = g.upper_index(&t)?;
            assert_eq!(g.lower_index(&u)?, t);
            assert_eq!(g.upper_order(&u)?, g.lower_order(i));
        }
    }
    Ok(())
}

fn split(v: &W) -> Result<()> {
    let n = v.dimension();
    let parts = v.break_decomposition()?;
    let profile = v.break_profile();
    let mut sum = M::zeros(n, n);
    let mut swan = Q::ZERO;
    let mut conductor = Q::ZERO;
    let mut local = vec![Q::ONE];
    assert_eq!(parts.len(), profile.len());
    for (piece, (upper, d)) in parts.iter().zip(profile) {
        let b = &piece.basis;
        let c = &piece.coordinates;
        let w = &piece.parameter;
        assert_eq!(piece.upper, upper);
        assert_eq!(w.dimension(), d);
        assert_eq!(w.residue_degree(), v.residue_degree());
        assert_eq!(w.group(), v.group());
        assert_eq!(w.break_profile(), [(upper.clone(), d)]);
        if upper > Q::ZERO {
            swan = swan.add(&upper.mul(&Q::from(d as i64)));
        }
        conductor = conductor.add(&w.conductor_exponent());
        if upper.is_negative() {
            local = w.euler_denominator();
        } else {
            assert_eq!(w.local_degree(), 0);
        }
        let p = piece.projector();
        assert_eq!(p.mul(&p), p);
        assert_eq!(c.mul(b), M::identity(d));
        assert_eq!(sum.mul(&p), M::zeros(n, n));
        assert_eq!(p.mul(&sum), M::zeros(n, n));
        sum = sum.add(&p);
        for (a, x) in [
            (v.frobenius(), w.frobenius()),
            (v.monodromy(), w.monodromy()),
        ]
        .into_iter()
        .chain((0..v.group().order()).map(|i| (v.inertia(i).unwrap(), w.inertia(i).unwrap())))
        {
            assert_eq!(a.mul(b), b.mul(x));
            assert_eq!(c.mul(a), x.mul(c));
        }
    }
    assert_eq!(sum, M::identity(n));
    assert_eq!(conductor, v.conductor_exponent());
    assert_eq!(swan, v.swan_conductor());
    assert_eq!(local, v.euler_denominator());
    Ok(())
}

#[test]
fn break_projectors_and_restrictions() -> Result<()> {
    let zero = W::unramified(3, M::identity(0), M::zeros(0, 0))?;
    let st = W::unramified(3, m([1, 0, 0, 3]), m([0, 1, 0, 0]))?;
    let r = wild()?;
    let v = r.tensor(&r)?.tensor(&st)?.base_change(2)?;
    assert_eq!(
        v.break_profile(),
        [(Q::MINUS_ONE, 2), (Q::ZERO, 2), ("1/2".parse()?, 4)]
    );
    let t = tame()?;
    let g = G::cyclic(2, 8, 1, &[(2, 8), (5, 4), (9, 2)])?;
    let a = M::from_fn(8, 8, |i, j| if i == (j + 1) % 8 { Q::ONE } else { Q::ZERO });
    let regular = W::from_generators(g, M::identity(8), M::zeros(8, 8), &[a])?;
    assert_eq!(
        regular.break_profile(),
        [
            (Q::MINUS_ONE, 1),
            (Q::from(2), 1),
            ("7/2".parse()?, 2),
            ("9/2".parse()?, 4)
        ]
    );
    for w in [zero, st, r, v, t.tensor(&t)?, t, regular] {
        split(&w)?;
        split(&w.dual()?)?;
    }
    Ok(())
}

fn product(a: &[Q], b: &[Q]) -> Vec<Q> {
    let mut c = vec![Q::ZERO; a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            c[i + j] = c[i + j].add(&x.mul(y));
        }
    }
    c
}

fn primitive_factors(v: &W) -> Result<()> {
    let mut full = vec![Q::ONE];
    let mut local = vec![Q::ONE];
    let mut swan = Q::ZERO;
    let mut lengths = Vec::new();
    let q = Q::from(Int::from(v.prime()).pow(v.residue_degree() as u64));
    for (k, w) in v.monodromy_primitives()? {
        verify(&w);
        assert_eq!(w.group(), v.group());
        assert_eq!(w.residue_degree(), v.residue_degree());
        assert_eq!(w.monodromy_rank(), 0);
        lengths.extend(core::iter::repeat_n(k, w.dimension()));
        local = product(&local, &w.euler_denominator());
        swan = swan.add(&w.swan_conductor().mul(&Q::from(k as i64)));
        for j in 0..k {
            let shifted = w.unramified_twist(&q.pow(j as i32))?;
            full = product(&full, &shifted.frobenius_denominator());
        }
    }
    assert_eq!(
        v.monodromy().jordan_block_lengths(&Q::ZERO).unwrap(),
        lengths
    );
    assert_eq!(v.euler_denominator(), local);
    assert_eq!(v.frobenius_denominator(), full);
    assert_eq!(v.swan_conductor(), swan);
    Ok(())
}

#[test]
fn monodromy_grading_with_nonsplit_frobenius() -> Result<()> {
    let f = M::new(3, 3, [1, 0, 0, 1, 1, 0, 0, 0, 3].map(Q::from).to_vec());
    let n = M::new(3, 3, [0, 0, 0, 0, 0, 1, 0, 0, 0].map(Q::from).to_vec());
    let v = W::unramified(3, f, n)?;
    // On ker N the only F-eigenline is im N, so there is no
    // F-stable complement to that line.
    assert_eq!(
        v.local_frobenius().jordan_block_lengths(&Q::ONE),
        Some(vec![2])
    );
    let one = W::unramified(3, M::identity(1), M::zeros(1, 1))?;
    assert_eq!(v.monodromy_primitives()?, [(1, one.clone()), (2, one)]);
    primitive_factors(&v)?;
    primitive_factors(&v.tensor(&v)?.base_change(2)?)?;
    primitive_factors(&W::unramified(3, M::identity(0), M::zeros(0, 0))?)?;
    let st = W::unramified(3, m([1, 0, 0, 3]), m([0, 1, 0, 0]))?;
    let w = wild()?;
    let x = st.symmetric_power(2)?.tensor(&st)?.tensor(&w)?;
    let parts = x.monodromy_primitives()?;
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].0, 2);
    assert_eq!(
        parts[0].1.frobenius_denominator(),
        w.unramified_twist(&Q::from(3))?.frobenius_denominator()
    );
    assert_eq!(parts[1].0, 4);
    assert_eq!(
        parts[1].1.frobenius_denominator(),
        w.frobenius_denominator()
    );
    for z in [
        w.clone(),
        x.dual()?,
        x.base_change(2)?,
        x.direct_sum(&v)?,
        tame()?.tensor(&W::unramified(2, m([1, 0, 0, 2]), m([0, 1, 0, 0]))?)?,
    ] {
        primitive_factors(&z)?;
    }
    Ok(())
}

#[test]
fn large_quotients_and_generator_verification() -> Result<()> {
    let t = G::tame(3, G::MAX_ORDER)?;
    assert_eq!(t.generators(), [1]);
    assert_eq!(t.frobenius()[1], 683);
    assert_eq!(G::tame(3, G::MAX_ORDER + 1), Err(Error::ResourceLimit));
    // Elementary abelian wild inertia uses log₂(n) independent generators.
    let n = 256;
    let table = Matrix::from_fn(n, n, |x, y| x ^ y);
    let g = G::new(
        2,
        table.clone(),
        (0..n).collect(),
        vec![(1, (0..n).collect())],
    )?;
    assert_eq!(g.generators(), [1, 2, 4, 8, 16, 32, 64, 128]);
    // A single altered nongenerator product preserves inverses, the
    // generator list and the identity Frobenius, but breaks associativity.
    let mut bad = table;
    bad.set(253, 254, 5);
    assert_eq!(
        G::new(2, bad, (0..n).collect(), vec![(1, (0..n).collect())]),
        Err(Error::Domain)
    );
    Ok(())
}

#[test]
fn larger_parameters_and_dimension_budgets() -> Result<()> {
    let n = W::MAX_DIMENSION;
    let shift = M::from_fn(n, n, |i, j| if i == (j + 1) % n { Q::ONE } else { Q::ZERO });
    let v = W::unramified(5, shift.clone(), M::zeros(n, n))?;
    assert_eq!(v.local_degree(), n);
    assert_eq!(v.conductor_exponent(), Q::ZERO);
    assert_eq!(v.local_frobenius(), shift);
    let mut den = vec![Q::ZERO; n + 1];
    den[0] = Q::ONE;
    den[n] = Q::MINUS_ONE;
    assert_eq!(v.euler_denominator(), den);
    assert_eq!(v.determinant()?.frobenius().get(0, 0), &Q::MINUS_ONE);
    assert_eq!(v.exterior_power(n - 1)?.dimension(), n);
    assert_eq!(v.exterior_power(2), Err(Error::ResourceLimit));
    assert_eq!(v.direct_sum(&v), Err(Error::ResourceLimit));
    assert_eq!(
        v.pullback(G::tame(5, 17)?, &[0; 17]),
        Err(Error::ResourceLimit)
    );

    let st = W::unramified(3, m([1, 0, 0, 3]), m([0, 1, 0, 0]))?;
    let power = st.symmetric_power(n - 1)?;
    assert_eq!(power.dimension(), n);
    assert_eq!(power.monodromy_rank(), n - 1);
    assert_eq!(power.local_degree(), 1);
    assert_eq!(
        power.monodromy().get(n - 2, n - 1),
        &Q::from((n - 1) as i64)
    );
    assert_eq!(power.euler_denominator(), [Q::ONE, Q::MINUS_ONE]);
    assert_eq!(st.symmetric_power(n), Err(Error::ResourceLimit));
    let x = Q::from_integer(Int::from(2).pow(5000));
    let big = W::unramified(3, M::new(1, 1, vec![x]), M::zeros(1, 1))?;
    assert_eq!(big.symmetric_power(n), Err(Error::ResourceLimit));
    Ok(())
}

#[test]
fn binary_powers_obey_substitution_in_both_row_orders() -> Result<()> {
    for a in [
        m([0, -2, 1, 3]),
        m([1, 1, 2, 3]),
        m([-2, 1, 0, 5]),
        m([0, 2, -1, 0]),
    ] {
        let a = a.scalar_mul(&Q::new(1.into(), 3.into()));
        let v = W::unramified(5, a.clone(), M::zeros(2, 2))?;
        for k in [2, 5, 14, 31] {
            let p = v.symmetric_power(k)?;
            for t in 0..=k {
                let x = Q::from(t as i64 - 3);
                let eval = |b: &M, j| {
                    (0..b.rows())
                        .rev()
                        .fold(Q::ZERO, |y, i| y.mul(&x).add(b.get(i, j)))
                };
                let (l, r) = (eval(&a, 0), eval(&a, 1));
                for j in 0..=k {
                    assert_eq!(
                        eval(p.frobenius(), j),
                        l.pow((k - j) as i32).mul(&r.pow(j as i32))
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn complementary_exterior_power_matches_all_minors_and_the_derivation() -> Result<()> {
    for n in 3..=7 {
        let g = M::from_fn(n, n, |i, j| if i == j { Q::from(2) } else { Q::ONE });
        let gi = g.inverse().unwrap();
        let conjugate = |m: &M| g.mul(m).mul(&gi);
        let f = conjugate(&M::from_fn(n, n, |i, j| {
            if i == j {
                Q::from(3).pow(i as i32)
            } else {
                Q::ZERO
            }
        }));
        let nil = conjugate(&M::from_fn(
            n,
            n,
            |i, j| if i + 1 == j { Q::ONE } else { Q::ZERO },
        ));
        let v = W::unramified(3, f.clone(), nil.clone())?;
        let e = v.exterior_power(n - 1)?;
        verify(&e);
        let omit = |i, j| (0..n).filter(move |&x| x != n - 1 - i).nth(j).unwrap();
        for i in 0..n {
            for j in 0..n {
                let minor = |a: &M| {
                    M::from_fn(n - 1, n - 1, |r, c| a.get(omit(i, r), omit(j, c)).clone())
                        .determinant()
                };
                assert_eq!(e.frobenius().get(i, j), &minor(&f));
                let mut d = Q::ZERO;
                for k in 0..n {
                    let mut b = M::identity(n);
                    for r in 0..n {
                        b.set(r, k, nil.get(r, k).clone());
                    }
                    if k != n - 1 - j {
                        d = d.add(&minor(&b));
                    }
                }
                assert_eq!(e.monodromy().get(i, j), &d);
            }
        }
    }
    Ok(())
}

#[test]
fn cyclotomic_filtrations_and_discriminants() -> Result<()> {
    assert_eq!(G::cyclotomic(9, 1), Err(Error::Domain));
    assert_eq!(G::cyclotomic(2, usize::MAX), Err(Error::ResourceLimit));
    assert_eq!(G::cyclotomic(1031, 1), Err(Error::ResourceLimit));
    assert_eq!(G::cyclotomic(3, 0)?, G::trivial(3)?);
    assert_eq!(G::cyclotomic(2, 1)?, G::trivial(2)?);
    for p in [2_usize, 3, 5, 7, 11] {
        for k in 1..=7 {
            let modulus = p.pow(k as u32);
            if modulus > 256 {
                break;
            }
            let g = G::cyclotomic(p, k)?;
            let units = (1..modulus).filter(|x| x % p != 0).collect::<Vec<_>>();
            assert_eq!(g.order(), units.len());
            for i in 0..units.len() {
                assert_eq!(g.frobenius()[i], i);
                for j in 0..units.len() {
                    assert_eq!(
                        units[*g.multiplication().get(i, j)],
                        units[i] * units[j] % modulus
                    );
                }
            }
            for t in 1..k {
                let end = p.pow(t as u32) - 1;
                assert_eq!(g.lower_order(end), modulus / (end + 1));
                assert_eq!(g.lower_order(end + 1), modulus / (p * (end + 1)));
                assert_eq!(g.upper_index(&Q::from(end as i64))?, Q::from(t as i64));
            }
            if g.order() <= 64 {
                let reg = g.regular()?;
                let aug = g.augmentation(&[0])?;
                let disc = modulus / p * (k * p - k - 1);
                assert_eq!(reg.conductor_exponent(), Q::from(disc as i64));
                assert_eq!(reg.euler_denominator(), [Q::ONE, Q::MINUS_ONE]);
                assert_eq!(aug.conductor_exponent(), reg.conductor_exponent());
                assert_eq!(aug.euler_denominator(), [Q::ONE]);
            }
        }
    }
    Ok(())
}

#[test]
fn coset_actions_include_non_normal_stabilizers() -> Result<()> {
    let g = wild()?.group().clone();
    let v = g.permutation(&[3, 0])?;
    let a = g.augmentation(&[0, 3])?;
    assert_eq!(a.dimension(), 2);
    assert_eq!(v.dimension(), 3);
    verify(&v);
    verify(&a);
    assert_eq!(v.swan_conductor(), Q::ONE);
    assert_eq!(v.conductor_exponent(), Q::from(3));
    assert_eq!(a.conductor_exponent(), v.conductor_exponent());
    let b = Matrix::new(3, 2, [-1, -1, 1, 0, 0, 1].map(Q::from).to_vec());
    for i in 0..g.order() {
        assert_eq!(v.inertia(i).unwrap().mul(&b), b.mul(a.inertia(i).unwrap()));
    }
    let t = G::tame(2, 7)?;
    verify(&t.regular()?);
    verify(&t.augmentation(&[0])?);
    assert_eq!(g.augmentation(&(0..6).collect::<Vec<_>>())?.dimension(), 0);
    for bad in [&[][..], &[0, 0], &[0, 7], &[3], &[0, 1], &[0, 1, 3]] {
        assert_eq!(g.permutation(bad), Err(Error::Domain));
    }
    let x = G::new(
        2,
        Matrix::from_fn(4, 4, |i, j| i ^ j),
        vec![0, 2, 1, 3],
        vec![(1, vec![0, 1, 2, 3])],
    )?;
    assert_eq!(x.permutation(&[0, 1]), Err(Error::Domain));
    assert!(x.permutation(&[0, 3]).is_ok());
    assert_eq!(G::tame(3, 128)?.regular(), Err(Error::ResourceLimit));
    Ok(())
}

#[test]
fn special_strings_agree_with_symmetric_powers_after_basis_change() -> Result<()> {
    assert_eq!(W::special(5, 0), Err(Error::Domain));
    assert_eq!(W::special(5, 257), Err(Error::ResourceLimit));
    assert_eq!(W::special(9, 2), Err(Error::Domain));
    let v = W::special(3, 2)?;
    for d in 1..=12 {
        let a = v.symmetric_power(d - 1)?;
        let b = W::special(3, d)?;
        assert_eq!(a.frobenius(), b.frobenius());
        assert_eq!(b.monodromy_rank(), d - 1);
        assert_eq!(a.euler_denominator(), b.euler_denominator());
        assert_eq!(b.conductor_exponent(), Q::from((d - 1) as i64));
        let blocks = b.monodromy_primitives()?;
        assert_eq!(blocks, [(d, W::special(3, 1)?)]);
    }
    Ok(())
}

use puremp::lfunctions::{DirichletCharacter as Chi, QuadraticZeta};

#[test]
fn quadratic_square_classes_agree_with_global_primitive_data() -> Result<()> {
    for d in (-120_i64..=120).filter(|&x| x != 0) {
        let chi = Chi::quadratic(if d.rem_euclid(4) <= 1 { d } else { 4 * d })?.primitive();
        for p in [2, 3, 5, 7, 11, 13, 17, 19, 41] {
            let v = W::quadratic(p, d)?;
            assert_eq!(v, W::quadratic(p, d * (p as i64).pow(2))?);
            assert_eq!(v, chi.matrix_weil_deligne(p)?, "d={d} p={p}");
            assert_eq!(v.euler_factor()?, chi.euler_factor(p)?);
        }
    }
    for p in [2, 3, 7, 19] {
        assert_eq!(W::quadratic(p, i64::MIN)?, W::quadratic(p, -2)?);
        for a in [-3_i64, -1, 2, 3, 5, 6, 7, 14] {
            for b in [1, 2, 3, 5, 6, 11] {
                let product = W::quadratic(p, a)?.tensor(&W::quadratic(p, b)?)?;
                let v = W::quadratic(p, a * b)?;
                assert_eq!(product.conductor_exponent(), v.conductor_exponent());
                assert_eq!(product.frobenius(), v.frobenius());
                assert_eq!(product.euler_denominator(), v.euler_denominator());
            }
        }
    }
    for d in [-3, -4, -8, -15, -20, 5, 8, 12, 13, 60, 65] {
        let z = QuadraticZeta::new(d)?;
        for p in [2, 3, 5, 7, 13] {
            let v = z.matrix_weil_deligne(p)?;
            assert_eq!(v.euler_factor()?, z.euler_factor(p)?);
            assert_eq!(v.dimension(), 2);
            assert_eq!(
                v.conductor_exponent(),
                W::quadratic(p, d)?.conductor_exponent()
            );
        }
    }
    assert_eq!(W::quadratic(3, 0), Err(Error::Domain));
    assert_eq!(W::quadratic(1, 2), Err(Error::Domain));
    Ok(())
}

fn cyclic_character(q: usize, order: usize, g: usize) -> Chi {
    let mut table = vec![None; q];
    let mut x = 1;
    for i in 0..order {
        assert!(table[x].replace(i).is_none());
        x = x * g % q;
    }
    assert_eq!(x, 1);
    Chi::from_exponents(q, order, &table).unwrap()
}

#[test]
fn nonreal_frobenius_uses_the_entire_galois_orbit() -> Result<()> {
    let chi = cyclic_character(5, 4, 2);
    assert_eq!(chi.weil_deligne(2), Err(Error::Domain));
    let u = chi.matrix_weil_deligne(2)?;
    assert_eq!(u.frobenius(), &m([0, -1, 1, 0]));
    assert_eq!(u.euler_denominator(), [Q::ONE, Q::ZERO, Q::ONE]);
    assert_eq!(
        chi.matrix_weil_deligne(19)?.euler_denominator(),
        [Q::ONE, Q::from(2), Q::ONE]
    );
    let v = chi.matrix_weil_deligne(5)?;
    assert_eq!(v.inertia(1), Some(u.frobenius()));
    assert_eq!(v.conductor_exponent(), Q::from(2));
    assert_eq!(v.euler_denominator(), [Q::ONE]);
    assert_eq!(
        v.tensor(&chi.conjugate().matrix_weil_deligne(5)?)?
            .local_degree(),
        2
    );
    verify(&v);
    let psi = chi.checked_mul(&cyclic_character(9, 6, 2))?;
    for p in [3, 5, 7, 11] {
        let a = psi.matrix_weil_deligne(p)?;
        assert_eq!(a.dimension(), 4);
        assert_eq!(
            a.conductor_exponent(),
            Q::from(match p {
                3 => 8,
                5 => 4,
                _ => 0,
            })
        );
        verify(&a);
    }
    assert_eq!(chi.induce(25)?.matrix_weil_deligne(2), Err(Error::Domain));
    assert_eq!(chi.matrix_weil_deligne(9), Err(Error::Domain));
    Ok(())
}

#[test]
fn wild_character_quotients_retain_upper_breaks() -> Result<()> {
    for (q, p, g) in [
        (3, 3, 2),
        (9, 3, 2),
        (27, 3, 2),
        (81, 3, 2),
        (25, 5, 2),
        (49, 7, 3),
    ] {
        let order = q - q / p;
        let chi = cyclic_character(q, order, g);
        for j in 1..=order {
            let c = chi.pow(j as u64);
            if !c.is_primitive() {
                continue;
            }
            let v = c.matrix_weil_deligne(p)?;
            let n = Int::from(c.order()).euler_phi().to_u64().unwrap() as usize;
            assert_eq!(v.dimension(), n);
            assert_eq!(v.local_degree(), 0);
            let k = q.ilog(p);
            assert_eq!(v.break_profile(), [(Q::from(i64::from(k - 1)), n)]);
            assert_eq!(v.conductor_exponent(), Q::from(n as i64 * i64::from(k)));
            assert_eq!(v.frobenius(), &M::identity(n));
            let f = c.matrix_weil_deligne(g)?;
            let mut product = M::identity(n);
            for _ in 0..c.order() {
                product = product.mul(f.frobenius())
            }
            assert_eq!(product, M::identity(n));
        }
    }
    // Units modulo 32 are generated by −1 and 5. Give 5 order eight.
    let mut table = vec![None; 32];
    let mut x = 1;
    for i in 0..8 {
        table[x] = Some(i);
        table[32 - x] = Some((i + 4) % 8);
        x = x * 5 % 32;
    }
    let v = Chi::from_exponents(32, 8, &table)?.matrix_weil_deligne(2)?;
    assert_eq!(v.break_profile(), [(Q::from(4), 4)]);
    assert_eq!(v.conductor_exponent(), Q::from(20));
    verify(&v);
    Ok(())
}

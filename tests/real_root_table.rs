//! Real-rooted certificates, interval reuse and split budgets.
#![cfg(all(feature = "poly", feature = "float"))]

use puremp::{
    Error, Float, Int, Poly, Rational as Q, RealRootTable, RoundingMode::*, SturmSequence,
};

fn linear(x: &Q) -> Poly<Q> {
    Poly::new(vec![x.neg(), Q::ONE])
}

#[test]
fn integer_and_rational_real_rooted_tables() {
    let mut state = 825534u64;
    let mut rand = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 32) as i64
    };
    for k in 0..80 {
        let mut roots = vec![Q::ZERO];
        for _ in 0..k % 14 {
            roots.push(Q::new(
                Int::from(rand() % 51 - 25),
                Int::from(rand() % 9 + 1),
            ));
        }
        roots.sort();
        roots.dedup();
        let mut p = Poly::constant(Q::new((-5).into(), 7.into()));
        for x in &roots {
            p = p.mul(&linear(x));
        }
        let table = RealRootTable::from_real_rooted(&p, 4096).unwrap();
        let sequence = SturmSequence::new(&p);
        assert_eq!(table.intervals(), sequence.real_root_table().intervals());
        assert_eq!(table.intervals().len(), roots.len());
        for ((lo, hi), x) in table.intervals().iter().zip(&roots) {
            assert!(lo < x && x <= hi);
        }
        for mode in [
            Nearest,
            TowardZero,
            TowardPositive,
            TowardNegative,
            AwayFromZero,
        ] {
            let v = table.real_roots(35, mode);
            for (i, x) in roots.iter().enumerate() {
                assert_eq!(v[i], Float::from_rational(x, 35, mode));
                assert_eq!(table.real_root(i, 35, mode).unwrap(), v[i]);
            }
            assert_eq!(table.real_root(roots.len(), 35, mode), None);
        }
    }
}

#[test]
fn real_rooted_certificate_rejects_incomplete_partitions() {
    let a = Poly::new(vec![Q::ONE, Q::ZERO, Q::ONE]);
    let b = linear(&Q::new(1.into(), 3.into()));
    for p in [
        Poly::zero(),
        a.clone(),
        b.mul(&a),
        b.mul(&b),
        b.mul(&b).mul(&a),
        linear(&Q::ZERO).mul(&linear(&Q::ZERO)),
    ] {
        assert!(RealRootTable::from_real_rooted(&p, 32).is_err());
    }
    let mixed = a.mul(&b).mul(&b);
    assert_eq!(
        SturmSequence::new(&mixed)
            .real_root_table()
            .intervals()
            .len(),
        1
    );
    let r = Poly::new([-2, 0, 1].map(Int::from).to_vec());
    assert!(matches!(
        RealRootTable::from_real_rooted_integer(&r, 0),
        Err(Error::ResourceLimit)
    ));
    let table = RealRootTable::from_real_rooted_integer(&r, 1).unwrap();
    assert_eq!(
        table.real_roots(4096, Nearest),
        SturmSequence::from_integer(&r).real_roots(4096, Nearest)
    );
    let c = RealRootTable::from_real_rooted_integer(&Poly::constant(Int::ONE), 0).unwrap();
    assert!(c.intervals().is_empty());
}

#[test]
fn dyadic_cluster_on_either_side_of_zero() {
    let tiny = Q::power_of_two(-320);
    let mut p = Poly::constant(Q::ONE);
    let roots = [Q::MINUS_ONE, tiny.neg(), Q::ZERO, tiny, Q::ONE];
    for x in &roots {
        p = p.mul(&linear(x));
    }
    assert!(RealRootTable::from_real_rooted(&p, 300).is_err());
    let table = RealRootTable::from_real_rooted(&p, 800).unwrap();
    assert_eq!(
        table.real_roots(1, Nearest),
        roots.map(|x| Float::from_rational(&x, 1, Nearest))
    );
}

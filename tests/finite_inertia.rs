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

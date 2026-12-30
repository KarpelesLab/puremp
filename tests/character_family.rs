//! Orthogonality checked against explicit characters and conductor sums.
#![cfg(feature = "lfunctions")]

use puremp::{
    Error,
    lfunctions::{CharacterFamily as Family, DirichletCharacter as Chi},
};

// Complete families for divisors of 8·9·5·7. All orders divide 12.
fn characters(q: usize) -> Vec<Chi> {
    let mut list = vec![Chi::principal(q).unwrap()];
    for seed in [
        Chi::quadratic(-4).unwrap(),
        Chi::quadratic(8).unwrap(),
        Chi::quadratic(-3).unwrap(),
        Chi::from_exponents(
            9,
            3,
            &[
                None,
                Some(0),
                Some(1),
                None,
                Some(2),
                Some(2),
                None,
                Some(1),
                Some(0),
            ],
        )
        .unwrap(),
        Chi::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)]).unwrap(),
        Chi::from_exponents(
            7,
            6,
            &[None, Some(0), Some(2), Some(1), Some(4), Some(5), Some(3)],
        )
        .unwrap(),
    ] {
        if q.is_multiple_of(seed.modulus()) {
            let n = list.len();
            for i in 1..seed.order() {
                let factor = seed.pow(i as u64);
                for j in 0..n {
                    list.push(list[j].checked_mul(&factor).unwrap());
                }
            }
        }
    }
    assert_eq!(
        list.iter().collect::<std::collections::HashSet<_>>().len(),
        list.len()
    );
    assert_eq!(
        list.len(),
        (1..=q).filter(|&a| list[0].exponent(a).is_some()).count()
    );
    list
}

fn families(q: usize) -> impl Iterator<Item = Family> {
    std::iter::once(Family::all(q).unwrap()).chain(
        (1..=q)
            .filter(move |&d| q.is_multiple_of(d))
            .map(move |d| Family::of_conductor(q, d).unwrap()),
    )
}

fn kernel(list: &[&Chi], a: usize, b: usize) -> [i32; 2] {
    let mut sums = [[0; 12]; 2];
    for chi in list {
        if let (Some(x), Some(y)) = (chi.exponent(a), chi.exponent(b)) {
            let r = chi.order();
            sums[chi.parity()][(x + r - y) % r * (12 / r)] += 1;
        }
    }
    // Reduce exact sums of twelfth roots modulo X⁴−X²+1.
    sums.map(|mut row| {
        for j in (4..12).rev() {
            row[j - 2] += row[j];
            row[j - 4] -= row[j];
        }
        assert_eq!(&row[1..4], &[0; 3]);
        row[0]
    })
}

#[test]
fn explicit_orthogonality() {
    for q in [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 18, 20, 21, 24, 35, 40, 45, 56, 72,
    ] {
        let list = characters(q);
        for family in families(q) {
            let f = family.conductor();
            let subset: Vec<_> = list
                .iter()
                .filter(|chi| f.is_none_or(|v| chi.conductor() == v))
                .collect();
            assert_eq!(family.modulus(), q);
            assert_eq!(family.count(), subset.len());
            assert_eq!(
                family.counts_by_parity(),
                [0, 1].map(|p| subset.iter().filter(|chi| chi.parity() == p).count())
            );
            for a in (0..=q).chain([usize::MAX]) {
                for b in (0..=q).chain([usize::MAX - 1, usize::MAX]) {
                    let expected = kernel(&subset, a, b);
                    assert_eq!(
                        family.orthogonality_by_parity(a, b),
                        expected,
                        "q={q}, f={f:?}, a={a}, b={b}"
                    );
                    assert_eq!(family.orthogonality(a, b), expected.iter().sum());
                }
            }
        }
    }
}

#[test]
fn count_by_subtracting_lower_conductors() {
    // Independently sieve φ and remove previously counted conductors.
    const MAX: usize = 65536;
    let mut phi: Vec<usize> = (0..=MAX).collect();
    for p in 2..=MAX {
        if phi[p] == p {
            for j in (p..=MAX).step_by(p) {
                phi[j] -= phi[j] / p;
            }
        }
    }
    let mut counts = vec![[0; 2]; MAX + 1];
    for q in 1..=MAX {
        counts[q] = if q <= 2 { [1, 0] } else { [phi[q] / 2; 2] };
    }
    for q in 1..=MAX {
        if q <= 2048 || [30030, 32768, 65521, 65535, 65536].contains(&q) {
            let all = Family::all(q).unwrap();
            assert_eq!(all.conductor(), None);
            assert_eq!(all.count(), phi[q]);
            let primitive = Family::primitive(q).unwrap();
            assert_eq!(primitive.conductor(), Some(q));
            assert_eq!(primitive, Family::of_conductor(q, q).unwrap());
            assert_eq!(primitive.counts_by_parity(), counts[q], "q={q}");
            assert_eq!(primitive.count(), counts[q].iter().sum());
        }
        for j in (q * 2..=MAX).step_by(q) {
            counts[j][0] -= counts[q][0];
            counts[j][1] -= counts[q][1];
        }
    }
}

#[test]
fn induced_units_and_limits() {
    let family = Family::of_conductor(15, 5).unwrap();
    assert_eq!(family.orthogonality(1, 11), 3);
    assert_eq!(family.orthogonality(1, 6), 0);
    assert_eq!(family.orthogonality(3, 3), 0);
    assert_eq!(family.orthogonality(1, 2), -1);
    assert_eq!(Family::primitive(2).unwrap().count(), 0);
    assert_eq!(
        Family::primitive(65536).unwrap().orthogonality(1, 32769),
        -16384
    );
    for q in [0, 65537, usize::MAX] {
        let error = if q == 0 {
            Error::Domain
        } else {
            Error::ResourceLimit
        };
        assert_eq!(Family::all(q), Err(error));
        assert_eq!(Family::primitive(q), Err(error));
        assert_eq!(Family::of_conductor(q, 1), Err(error));
    }
    for f in [0, 5, 13, usize::MAX] {
        assert_eq!(Family::of_conductor(12, f), Err(Error::Domain));
    }
}

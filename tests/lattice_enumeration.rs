//! Sphere boundary, exact projection and interrupted traversal regressions.
#![cfg(feature = "lattice")]

use puremp::Int;
use puremp::lattice::{
    CvpPlan, EnumerationLimits, EnumerationStatus, vectors_within, vectors_within_with,
};
use std::cell::Cell;

fn row(a: i32, b: i32, c: i32) -> Vec<Int> {
    vec![a.into(), b.into(), c.into()]
}

#[test]
fn tilted_plane_matches_exhaustive_search() {
    let basis = [row(2, 1, -1), row(0, 2, 1), row(2, 3, 0), row(0, 0, 0)];
    let plan = CvpPlan::new(&basis);
    for target in [[0, 0, 0], [1, -3, 1], [5, 2, -4], [-1, 1, 4]] {
        for r in 0..=30 {
            let mut expected = Vec::new();
            for i in -10..=10 {
                for j in -10..=10 {
                    let [x, y, z] = [2 * i, i + 2 * j, j - i];
                    let [a, b, c] = target;
                    if (x - a) * (x - a) + (y - b) * (y - b) + (z - c) * (z - c) <= r {
                        expected.push(row(x, y, z));
                    }
                }
            }
            let [a, b, c] = target;
            let mut actual = plan.vectors_within(&row(a, b, c), &r.into());
            actual.sort();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn boundaries_and_large_coordinates() {
    let x = Int::ONE.mul_2k(256);
    let mut points = vectors_within(&[vec![Int::from(2)]], &[x.add_u64(1)], &Int::ONE);
    points.sort();
    assert_eq!(points, vec![vec![x.clone()], vec![x.add_u64(2)]]);
    for b in [&[][..], &[row(0, 0, 0)][..]] {
        assert_eq!(vectors_within(b, &row(3, 4, 0), &25.into()), [row(0, 0, 0)]);
        assert!(vectors_within(b, &row(3, 4, 0), &24.into()).is_empty());
    }
    assert_eq!(vectors_within(&[], &[], &Int::ZERO), [Vec::<Int>::new()]);
}

#[test]
fn bounded_work_returns_a_prefix() {
    let b = [row(1, 0, 0), row(0, 1, 0), row(0, 0, 1)];
    let t = row(0, 0, 0);
    let run = |limits: &EnumerationLimits| vectors_within_with(&b, &t, &9.into(), limits);
    let limits = EnumerationLimits::new();
    let all = run(&limits);
    assert_eq!(all.status, EnumerationStatus::Complete);
    assert_eq!(all.vectors.len(), 123);
    for cap in [0, 1, 10, all.visited_nodes - 1] {
        let r = run(&limits.with_max_nodes(cap));
        assert_eq!(r.status, EnumerationStatus::NodeLimit);
        assert_eq!(r.visited_nodes, cap);
        assert!(all.vectors.starts_with(&r.vectors));
    }
    assert_eq!(run(&limits.with_max_nodes(all.visited_nodes)), all);
    let r = run(&limits.with_max_vectors(10));
    assert_eq!(r.status, EnumerationStatus::VectorLimit);
    assert_eq!(r.vectors, all.vectors[..10]);
    let polls = Cell::new(0);
    let r = run(&limits.with_cancellation(&|| {
        polls.set(polls.get() + 1);
        polls.get() > 10
    }));
    assert_eq!(r.visited_nodes, 10);
    assert_eq!(r.status, EnumerationStatus::Cancelled);
    assert_eq!(r.vectors, run(&limits.with_max_nodes(10)).vectors);
}

#[test]
#[should_panic(expected = "negative squared radius")]
fn negative_squared_radius() {
    vectors_within(&[], &[], &Int::ONE.neg());
}

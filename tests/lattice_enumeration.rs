//! Sphere boundary, exact projection and interrupted traversal regressions.
#![cfg(feature = "lattice")]

use core::ops::ControlFlow;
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
fn sibling_distances_on_both_sides_of_half_steps() {
    let step = Int::ONE.mul_2k(127);
    let half = step.div_2k_trunc(1);
    let plan = CvpPlan::new(&[vec![step.clone()]]);
    let radius = step.mul_u64(5).square();
    for center in [half.neg(), Int::ZERO, half] {
        for target in [center.sub_u64(1), center.clone(), center.add_u64(1)] {
            let mut expected: Vec<_> = (-6..=6)
                .map(|i| step.mul(&Int::from(i)))
                .filter(|x| x.sub(&target).square() <= radius)
                .collect();
            let mut points = Vec::new();
            let summary = plan.visit_vectors_within(
                core::slice::from_ref(&target),
                &radius,
                &EnumerationLimits::new(),
                |v, distance| {
                    assert_eq!(*distance, v[0].sub(&target).square());
                    points.push(v[0].clone());
                    ControlFlow::Continue(())
                },
            );
            assert_eq!(summary.status, EnumerationStatus::Complete);
            points.sort();
            expected.sort();
            assert_eq!(points, expected);
        }
    }
}

#[test]
fn translating_a_wide_target_preserves_every_bounded_answer() {
    let scale = |v: Vec<Int>| v.iter().map(|x| x.mul_2k(117)).collect::<Vec<_>>();
    let plan = CvpPlan::new(&[scale(row(4, 0, 0)), scale(row(2, 4, 0))]);
    let t = scale(row(0, 2, 3));
    let translate = |v: &[Int]| {
        vec![
            v[0].add(&Int::ONE.mul_2k(800)),
            v[1].sub(&Int::ONE.mul_2k(702)),
            v[2].clone(),
        ]
    };
    let limits = EnumerationLimits::new();
    let result = plan.closest_vector_with_limits(&t, &limits);
    assert_eq!(result.vector, row(0, 0, 0));
    assert_ne!(result.vector, plan.babai_nearest_plane(&t));
    for cap in 0..=result.visited_nodes {
        let limits = limits.with_max_nodes(cap);
        let a = plan.closest_vector_with_limits(&t, &limits);
        let b = plan.closest_vector_with_limits(&translate(&t), &limits);
        assert_eq!(b.status, a.status);
        assert_eq!(b.visited_nodes, a.visited_nodes);
        assert_eq!(b.vector, translate(&a.vector));
    }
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
fn streamed_points_have_exact_distances_and_match_bounded_prefixes() {
    let basis = [row(2, 1, -1), row(0, 2, 1), row(2, 3, 0)];
    let plan = CvpPlan::new(&basis);
    let target = row(5, 2, -4);
    let radius = Int::from(100);
    let limits = EnumerationLimits::new();
    let all = plan.vectors_within_with(&target, &radius, &limits);
    assert!(all.vectors.len() > 10);
    for limit in [
        limits,
        limits.with_max_nodes(17),
        limits.with_max_vectors(10),
        limits.with_cancellation(&|| true),
    ] {
        let expected = plan.vectors_within_with(&target, &radius, &limit);
        let mut count = 0;
        let summary = plan.visit_vectors_within(&target, &radius, &limit, |p, distance| {
            assert_eq!(p, all.vectors[count]);
            let squared = p
                .iter()
                .zip(&target)
                .fold(Int::ZERO, |s, (a, b)| s.add(&a.sub(b).square()));
            assert_eq!(distance, &squared);
            count += 1;
            ControlFlow::Continue(())
        });
        assert_eq!(summary.found_vectors, count);
        assert_eq!(summary.found_vectors, expected.vectors.len());
        assert_eq!(summary.visited_nodes, expected.visited_nodes);
        assert_eq!(summary.status, expected.status);
    }
}

#[test]
fn visitor_stop_includes_last_call_even_at_a_limit() {
    let plan = CvpPlan::new(&[vec![Int::from(3)]]);
    let target = Int::ONE.mul_2k(300);
    let radius = Int::ONE.mul_2k(500);
    let mut calls = 0;
    let summary = plan.visit_vectors_within(
        core::slice::from_ref(&target),
        &radius,
        &EnumerationLimits::new().with_max_vectors(10),
        |point, distance| {
            assert_eq!(*distance, target.sub(&point[0]).square());
            calls += 1;
            if calls == 10 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        },
    );
    assert_eq!(summary.status, EnumerationStatus::VisitorStopped);
    assert_eq!(summary.visited_nodes, 10);
    assert_eq!(summary.found_vectors, 10);
    assert_eq!(calls, 10);
}

#[test]
fn zero_lattice_visitor_can_stop_or_skip_the_only_point() {
    let plan = CvpPlan::new(&[]);
    let t = row(3, 4, 0);
    let run = |r, limits: &EnumerationLimits| {
        plan.visit_vectors_within(&t, &Int::from(r), limits, |v, d| {
            assert_eq!(v, row(0, 0, 0));
            assert_eq!(d, &Int::from(25));
            ControlFlow::Break(())
        })
    };
    let limits = EnumerationLimits::new();
    let none = run(24_i32, &limits);
    assert_eq!(none.status, EnumerationStatus::Complete);
    assert_eq!(none.found_vectors, 0);
    let stop = run(25, &limits);
    assert_eq!(stop.status, EnumerationStatus::VisitorStopped);
    assert_eq!(stop.found_vectors, 1);
    assert_eq!(
        run(25, &limits.with_max_nodes(0)).status,
        EnumerationStatus::NodeLimit
    );
}

#[test]
#[should_panic(expected = "negative squared radius")]
fn negative_squared_radius() {
    vectors_within(&[], &[], &Int::ONE.neg());
}

#[test]
fn limited_minimization_preserves_a_valid_incumbent() {
    use puremp::lattice::{
        closest_vector_with_limits, shortest_vector, shortest_vector_with_limits,
    };
    let limits = EnumerationLimits::new();
    assert!(shortest_vector_with_limits(&[], &limits).is_none());
    assert_eq!(
        closest_vector_with_limits(&[], &row(2, 7, 5), &limits).vector,
        row(0, 0, 0)
    );
    let sq = |a: &[Int], b: &[Int]| {
        a.iter()
            .zip(b)
            .fold(Int::ZERO, |s, (x, y)| s.add(&x.sub(y).square()))
    };
    let zero = row(0, 0, 0);
    let mut better_than_babai = false;
    for mut b in [
        vec![row(2, 0, 0), row(1, 3, 1)],
        vec![row(7, -3, 1), row(2, 6, -4), row(1, 1, 9)],
        vec![row(9, 0, 0), row(0, 6, 0), row(0, 0, 0)],
    ] {
        b.push(b[0].clone());
        let plan = CvpPlan::new(&b);
        let sv = shortest_vector_with_limits(&b, &limits).unwrap();
        assert_eq!(sv.status, EnumerationStatus::Complete);
        assert!(plan.contains(&sv.vector));
        assert_eq!(
            sq(&sv.vector, &zero),
            sq(&shortest_vector(&b).unwrap(), &zero)
        );
        for x in -3..=3 {
            for y in -4..=4 {
                let t = row(x, y, 1);
                let r = plan.closest_vector_with_limits(&t, &limits);
                assert_eq!(r.status, EnumerationStatus::Complete);
                assert!(plan.contains(&r.vector));
                assert_eq!(sq(&r.vector, &t), sq(&plan.closest_vector(&t), &t));
                let early = plan.closest_vector_with_limits(&t, &limits.with_max_nodes(0));
                assert_eq!(early.visited_nodes, 0);
                assert_eq!(early.vector, plan.babai_nearest_plane(&t));
                if sq(&r.vector, &t) < sq(&early.vector, &t) {
                    better_than_babai = true;
                    assert_eq!(early.status, EnumerationStatus::NodeLimit);
                    let stopped =
                        closest_vector_with_limits(&b, &t, &limits.with_cancellation(&|| true));
                    assert_eq!(stopped.status, EnumerationStatus::Cancelled);
                    assert_eq!(stopped.vector, early.vector);
                }
            }
        }
    }
    assert!(better_than_babai);
}

#[test]
fn limited_shortest_agrees_with_full_search_on_dense_bases() {
    let limits = EnumerationLimits::new();
    let mut rng = puremp::SeedRng::new(3107);
    let norm = |v: &[Int]| v.iter().fold(Int::ZERO, |s, x| s.add(&x.square()));
    for n in 3..=9 {
        for _ in 0..4 {
            let b: Vec<Vec<_>> = (0..n)
                .map(|_| (0..n).map(|_| Int::random_bits(10, &mut rng)).collect())
                .collect();
            let plan = CvpPlan::new(&b);
            let full = plan.shortest_vector_with_limits(&limits).unwrap();
            assert_eq!(full.status, EnumerationStatus::Complete);
            assert_eq!(
                norm(&full.vector),
                norm(&puremp::lattice::shortest_vector(&b).unwrap())
            );
            let partial = plan
                .shortest_vector_with_limits(&limits.with_max_nodes(1))
                .unwrap();
            assert!(partial.visited_nodes <= 1);
            assert!(plan.contains(&partial.vector));
            assert!(norm(&partial.vector) >= norm(&full.vector));
        }
    }
}

//! Check projection, approximation and integer coordinates independently of
//! the matrix feature.
#![cfg(feature = "lattice")]

use puremp::Int;
use puremp::lattice::{
    CvpPlan, babai_nearest_plane, closest_vector, lattice_contains, lattice_coordinates,
};

fn row(v: &[i64]) -> Vec<Int> {
    v.iter().copied().map(Int::from).collect()
}

fn combine(x: &[Int], rows: &[Vec<Int>]) -> Vec<Int> {
    assert_eq!(x.len(), rows.len());
    let mut v = vec![Int::ZERO; rows[0].len()];
    for (a, b) in x.iter().zip(rows) {
        for (t, c) in v.iter_mut().zip(b) {
            t.addmul(a, c);
        }
    }
    v
}

#[test]
fn dependent_rows_and_off_span_targets() {
    let basis = [
        row(&[6, 0, 0]),
        row(&[0, 0, 0]),
        row(&[9, 0, 0]),
        row(&[1, 7, 0]),
    ];
    let plan = CvpPlan::new(&basis);
    assert_eq!(plan.reduced_basis().len(), 2);
    for target in [row(&[3, 0, 0]), row(&[-7, 14, 0]), row(&[0, 0, 0])] {
        assert!(lattice_contains(&basis, &target));
        assert!(plan.contains(&target));
        let x = lattice_coordinates(&basis, &target).unwrap();
        assert_eq!(combine(&x, &basis), target);
        let y = plan.reduced_coordinates(&target).unwrap();
        assert_eq!(combine(&y, plan.reduced_basis()), target);
    }
    // The second nonmember projects exactly to a lattice vector.
    for target in [row(&[2, 0, 0]), row(&[3, 0, 1])] {
        assert!(!lattice_contains(&basis, &target));
        assert!(!plan.contains(&target));
        assert_eq!(lattice_coordinates(&basis, &target), None);
        assert_eq!(plan.reduced_coordinates(&target), None);
    }
}

#[test]
fn nearest_plane_rounds_ties_and_can_miss_the_closest() {
    let basis = [row(&[4, 0]), row(&[2, 4])];
    let plan = CvpPlan::new(&basis);
    let target = row(&[0, 2]);
    assert_eq!(babai_nearest_plane(&basis, &target), row(&[2, 4]));
    assert_eq!(plan.babai_nearest_plane(&target), row(&[2, 4]));
    assert_eq!(plan.closest_vector(&target), row(&[0, 0]));
    assert_eq!(plan.babai_nearest_plane(&row(&[-2, 0])), row(&[0, 0]));
}

#[test]
fn cached_projection_agrees_with_one_shot_for_wide_coordinates() {
    let n = 14;
    let mut basis = vec![vec![Int::ZERO; n + 1]; n];
    for (i, b) in basis.iter_mut().enumerate() {
        b[i] = Int::ONE.mul_2k(97).add(&Int::from(i as u64));
        b[n] = Int::from((i * i + 1) as u64);
    }
    let x: Vec<_> = (0..n)
        .map(|i| Int::from((i as i64) - 6).mul_2k(300))
        .collect();
    let t = combine(&x, &basis);
    assert_eq!(lattice_coordinates(&basis, &t), Some(x));
    let targets = [t.clone(), {
        let mut off = t.clone();
        off[n] = off[n].add(&Int::ONE);
        off
    }];
    let check = |plan: CvpPlan| {
        let got = plan.closest_vectors(&targets);
        for (i, target) in targets.iter().enumerate() {
            assert_eq!(plan.contains(target), i == 0);
            assert_eq!(
                plan.babai_nearest_plane(target),
                babai_nearest_plane(&basis, target)
            );
            assert_eq!(got[i], closest_vector(&basis, target));
            assert_eq!(got[i], t);
        }
    };
    check(CvpPlan::new(&basis));
    #[cfg(feature = "parallel")]
    check(CvpPlan::new_parallel(&basis));
}

#[test]
fn zero_lattice() {
    for basis in [vec![], vec![row(&[0, 0]), row(&[0, 0])]] {
        let plan = CvpPlan::new(&basis);
        assert!(plan.reduced_basis().is_empty());
        let zero = row(&[0, 0]);
        assert_eq!(
            lattice_coordinates(&basis, &zero),
            Some(vec![Int::ZERO; basis.len()])
        );
        assert_eq!(plan.reduced_coordinates(&zero), Some(vec![]));
        assert!(lattice_contains(&basis, &zero));
        let target = row(&[0, 2]);
        assert_eq!(lattice_coordinates(&basis, &target), None);
        assert_eq!(plan.reduced_coordinates(&target), None);
        assert_eq!(babai_nearest_plane(&basis, &target), zero);
        assert_eq!(plan.babai_nearest_plane(&target), zero);
    }
    assert!(lattice_contains(&[vec![]], &[]));
    assert_eq!(lattice_coordinates(&[vec![]], &[]), Some(vec![Int::ZERO]));
}

#[test]
#[should_panic(expected = "same dimension")]
fn check_input_shape_even_for_zero_target() {
    lattice_coordinates(&[vec![], row(&[0])], &[]);
}

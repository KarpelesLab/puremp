//! Rank assignment and exact pair classifications.
#![cfg(feature = "stats")]

use puremp::{Error, Float, Int, RoundingMode::Nearest, stats::*};

fn f(x: i64) -> Float {
    Float::from_int(&Int::from(x), 80, Nearest)
}

#[test]
fn ranks_are_one_based_and_stable_in_ties() {
    let xs = [f(4), f(0), f(4), Float::neg_zero(128), f(-2), f(7)];
    for (method, doubled) in [
        (TieMethod::Average, [9, 5, 9, 5, 2, 12]),
        (TieMethod::Minimum, [8, 4, 8, 4, 2, 12]),
        (TieMethod::Maximum, [10, 6, 10, 6, 2, 12]),
        (TieMethod::Dense, [6, 4, 6, 4, 2, 8]),
        (TieMethod::Ordinal, [8, 4, 10, 6, 2, 12]),
    ] {
        assert_eq!(
            rank_data(&xs, method, 60).unwrap(),
            doubled.map(|v| f(v).ldexp(-1))
        );
    }
    let x = Float::from_int(&Int::ONE, 313, Nearest);
    let ys = [x.next_up(), x.next_down(), x];
    assert_eq!(
        rank_data(&ys, TieMethod::Average, 3).unwrap(),
        [3, 1, 2].map(f)
    );
}

#[test]
fn compare_to_quadratic_pair_counts() {
    for n in 2usize..=113 {
        let xs: Vec<_> = (0..n).map(|i| f(((i * i + 5 * n) % 11) as i64)).collect();
        let ys: Vec<_> = (0..n)
            .map(|i| f(((i * 17 + n * i + 3) % 13) as i64))
            .collect();
        let mut want = [0u128; 5];
        for i in 0..n {
            for j in 0..i {
                let a = xs[i].partial_cmp(&xs[j]).unwrap();
                let b = ys[i].partial_cmp(&ys[j]).unwrap();
                let category = if a.is_eq() && b.is_eq() {
                    4
                } else if a.is_eq() {
                    2
                } else if b.is_eq() {
                    3
                } else if a == b {
                    0
                } else {
                    1
                };
                want[category] += 1;
            }
        }
        let r = kendall_counts(&xs, &ys).unwrap();
        assert_eq!(
            [
                r.concordant(),
                r.discordant(),
                r.tied_x(),
                r.tied_y(),
                r.tied_both()
            ],
            want
        );
        assert_eq!(r.tau_b(53), kendall_tau_b(&ys, &xs, 53));
        let rx = rank_data(&xs, TieMethod::Average, 40).unwrap();
        let ry = rank_data(&ys, TieMethod::Average, 40).unwrap();
        assert_eq!(
            spearman_correlation(&xs, &ys, 101),
            correlation(&rx, &ry, 101)
        );
    }
}

#[test]
fn rank_correlations_and_boundary_cases() {
    let x = [1, 2, 3, 4].map(f);
    let y = [4, 3, 1, 2].map(f);
    let counts = kendall_counts(&x, &y).unwrap();
    let expected = f(-2).div(&f(3), 123, Nearest);
    assert_eq!(counts.tau_b(123).unwrap(), expected);
    assert_eq!(counts.tau_a(123).unwrap(), expected);
    assert_eq!(counts.gamma(123).unwrap(), expected);
    assert_eq!(
        spearman_correlation(&x, &y, 123).unwrap(),
        f(-4).div(&f(5), 123, Nearest)
    );
    for z in [&x, &y] {
        let decreasing = z.each_ref().map(Float::neg);
        assert_eq!(kendall_tau_b(z, &decreasing, 1).unwrap(), f(-1));
        assert_eq!(spearman_correlation(z, z, 1).unwrap(), f(1));
    }
    let constant = [4, 4, 4, 4].map(f);
    let none = kendall_counts(&x, &constant).unwrap();
    assert_eq!(none.gamma(10), Err(Error::Domain));
    assert_eq!(none.tau_b(10), Err(Error::Domain));
    assert_eq!(none.tau_a(10).unwrap(), f(0));
    assert_eq!(spearman_correlation(&x, &constant, 20), Err(Error::Domain));
    assert_eq!(rank_data(&[], TieMethod::Dense, 1), Err(Error::Domain));
    assert_eq!(kendall_counts(&x, &y[1..]), Err(Error::Domain));
    assert_eq!(kendall_tau_b(&x, &y, 0), Err(Error::Domain));
    assert_eq!(
        spearman_correlation(&x, &[f(1), f(2), f(3), Float::nan(6)], 2),
        Err(Error::Domain)
    );
}

//! Scoped worker budgets, deterministic order and panic recovery.
#![cfg(feature = "parallel")]
use puremp::{Int, parallel::*};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[test]
fn budgets_nest_and_restore_even_after_panic() {
    let original = threads();
    with_threads(2, || {
        let budget = original.min(2);
        assert_eq!(threads(), budget);
        assert_eq!(with_threads(0, threads), budget);
        assert_eq!(with_threads(usize::MAX, threads), budget);
        assert_eq!(with_threads(1, threads), 1);
        assert!(std::panic::catch_unwind(|| with_threads(1, || panic!("oops"))).is_err());
        assert_eq!(threads(), budget);
        assert!(std::panic::catch_unwind(|| map_indices(20, 1, |i| assert_ne!(i, 17))).is_err());
        assert_eq!(threads(), budget);
    });
    assert_eq!(threads(), original);
}

#[test]
fn ordered_disjoint_and_nested() {
    let visits = [const { AtomicUsize::new(0) }; 79];
    let products = with_threads(4, || {
        map_indices(visits.len(), 5, |i| {
            assert_eq!(threads(), 1);
            visits[i].fetch_add(1, Relaxed);
            let x = Int::from(i as u64);
            (x.mul_parallel(&x), std::thread::current().id())
        })
    });
    assert_eq!(products.len(), visits.len());
    for (i, (v, _)) in products.iter().enumerate() {
        assert_eq!(visits[i].load(Relaxed), 1);
        assert_eq!(*v, Int::from((i * i) as u64));
    }
    let ids: std::collections::HashSet<_> = products.into_iter().map(|(_, id)| id).collect();
    assert!(ids.len() <= threads().min(4));
    assert!(map_indices::<()>(0, 0, |_| unreachable!()).is_empty());
    let caller = std::thread::current().id();
    assert!(
        map_indices(9, 5, |_| std::thread::current().id())
            .iter()
            .all(|&id| id == caller)
    );
}

#[test]
fn errors_follow_input_order() {
    let inputs: Vec<_> = (0..77).collect();
    let result = with_threads(3, || {
        try_map(&inputs, |&i| if i % 7 == 6 { Err(i) } else { Ok(i) })
    });
    assert_eq!(result, Err(6));
    let text = ["alpha", "beta", "gamma"];
    assert_eq!(map(&text, |x| &x[..1]), ["a", "b", "g"]);
}

#[test]
fn disjoint_chunks_including_tail() {
    let mut data = vec![0usize; 103];
    with_threads(4, || {
        for_each_chunk_mut(&mut data, 10, |i, s| {
            assert_eq!(threads(), 1);
            for (j, v) in s.iter_mut().enumerate() {
                *v += i * 10 + j + 1;
            }
        })
    });
    assert_eq!(data, (1..=103).collect::<Vec<_>>());
}

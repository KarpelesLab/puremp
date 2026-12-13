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

#[test]
fn initialized_maps_keep_private_non_send_state() {
    use std::rc::Rc;
    let visits = AtomicUsize::new(0);
    let x: Vec<_> = (0..97).collect();
    let squares = with_threads(3, || {
        map_init(
            &x,
            7,
            || {
                visits.fetch_add(1, Relaxed);
                Rc::new(std::cell::Cell::new(0))
            },
            |state, value| {
                assert_eq!(threads(), 1);
                state.set(state.get() + 1);
                value * value
            },
        )
    });
    assert_eq!(visits.load(Relaxed), 3.min(threads()));
    assert_eq!(squares, x.iter().map(|i| i * i).collect::<Vec<_>>());
    assert!(map_init::<u8, (), ()>(&[], 0, || panic!(), |_, _| panic!()).is_empty());
}

#[cfg(feature = "parallel-pool")]
#[test]
fn pool_reuses_workers_and_joins_on_panic() {
    let default = threads();
    let pool = ThreadPool::new(2).unwrap();
    let serial = ThreadPool::new(1).unwrap();
    assert_eq!(pool.threads(), 2.min(default));
    let caller = std::thread::current().id();
    let ids = || {
        map_indices(2, 1, |_| {
            assert_eq!(threads(), 1);
            std::thread::current().id()
        })
    };
    assert!(!pooled());
    assert_eq!(pool.install(pooled), default > 1);
    assert!(!serial.install(pooled));
    let expected = pool.install(ids);
    assert_eq!(expected[0], caller);
    if default >= 2 {
        assert_ne!(expected[1], caller);
    }
    let done = AtomicUsize::new(0);
    pool.install(|| {
        assert_eq!(ids(), expected);
        assert_eq!(serial.install(ids), [caller, caller]);
        assert_eq!(with_threads(1, ids), [caller, caller]);
        assert_eq!(ids(), expected);
        for fail in [1, 0] {
            done.store(0, Relaxed);
            let outcome = std::panic::catch_unwind(|| {
                map_indices(2, 1, |i| {
                    done.fetch_add(1, Relaxed);
                    assert_ne!(i, fail);
                })
            });
            assert!(outcome.is_err());
            if default >= 2 {
                assert_eq!(done.load(Relaxed), 2);
            }
            assert_eq!(ids(), expected);
        }
        let text = ["alpha", "beta", "gamma", "delta"];
        assert_eq!(map(&text, |v| &v[..1]), ["a", "b", "g", "d"]);
        let mut out = [0; 25];
        for_each_chunk_mut(&mut out, 3, |i, x| x.fill(i));
        assert!(out.into_iter().enumerate().all(|(i, x)| x == i / 3));
    });
    assert_eq!(threads(), default);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || serial.install(|| panic!("test"))
        ))
        .is_err()
    );
    assert_eq!(threads(), default);
}

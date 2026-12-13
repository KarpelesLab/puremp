//! Scoped CPU parallelism for explicit `*_parallel` operations.
//!
//! Enable the `parallel` Cargo feature. The calling thread participates.
//! Nested work uses a single thread so composing two parallel calls does
//! not multiply their worker counts. Each independent top-level call has
//! its own budget. Keep callbacks independent of evaluation order.
//!
//! ```
//! use puremp::{Int, parallel};
//! let inputs = [Int::from(3), Int::from(5)];
//! let squares = parallel::with_threads(2, || parallel::map(&inputs, Int::square));
//! assert_eq!(squares, [Int::from(9), Int::from(25)]);
//! ```
use alloc::vec::Vec;
use core::cell::Cell;
use core::ops::Range;
use std::thread;

std::thread_local! {
    static LIMIT: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Current per-call thread budget, including the caller. Defaults to
/// available hardware parallelism, falling back to one when unknown.
pub fn threads() -> usize {
    LIMIT
        .get()
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from))
}

/// Run `f` with at most `n` threads per parallel operation on the current
/// thread. Zero inherits the enclosing budget. One forces serial execution.
/// The limit cannot increase an enclosing budget or exceed the available
/// hardware. It is restored on return and during panic unwinding.
pub fn with_threads<T>(n: usize, f: impl FnOnce() -> T) -> T {
    let budget = if n == 0 { threads() } else { n.min(threads()) };
    scoped(budget, f)
}

fn scoped<T>(budget: usize, f: impl FnOnce() -> T) -> T {
    struct Reset(Option<usize>);
    impl Drop for Reset {
        fn drop(&mut self) {
            LIMIT.set(self.0);
        }
    }
    let _reset = Reset(LIMIT.replace(Some(budget)));
    f()
}

pub(crate) fn workers(len: usize, min_per_worker: usize) -> usize {
    let max_workers = len / min_per_worker.max(1);
    if max_workers < 2 {
        1
    } else {
        threads().min(max_workers)
    }
}

// Split into balanced contiguous ranges. If a thread fails to start,
// its range still runs exactly once on the caller.
pub(crate) fn chunks<T: Send>(
    len: usize,
    min_per_worker: usize,
    f: impl Fn(Range<usize>) -> T + Sync,
) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let count = workers(len, min_per_worker);
    if count == 1 {
        return alloc::vec![scoped(1, || f(0..len))];
    }
    let start = |i: usize| (len / count) * i + i.min(len % count);
    let run = |i| scoped(1, || f(start(i)..start(i + 1)));
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(count - 1);
        for i in 1..count {
            let run = &run;
            handles.push(thread::Builder::new().spawn_scoped(scope, move || run(i)));
        }
        let mut output = Vec::with_capacity(count);
        output.push(run(0));
        for (i, handle) in handles.into_iter().enumerate() {
            output.push(match handle {
                Ok(handle) => handle
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e)),
                Err(_) => run(i + 1),
            });
        }
        output
    })
}

/// Evaluate `f(i)` for indices `0..len`, preserving index order. Each
/// worker receives at least `min_per_worker` elements, unless the entire
/// input is smaller. A zero minimum is treated as one. Use larger values
/// for cheaper operations to amortize thread creation.
pub fn map_indices<T: Send>(
    len: usize,
    min_per_worker: usize,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    if len == 0 {
        return Vec::new();
    }
    let mut blocks = chunks(len, min_per_worker, |r| r.map(&f).collect::<Vec<_>>());
    if blocks.len() == 1 {
        return blocks.pop().unwrap();
    }
    let mut out = Vec::with_capacity(len);
    for block in blocks {
        out.extend(block);
    }
    out
}

/// Apply a computationally expensive function to each element. The
/// returned vector is in input order. A panic propagates after joining
/// the scoped threads. For cheap work prefer [`map_indices`] with a
/// larger minimum chunk size.
pub fn map<T: Sync, U: Send>(values: &[T], f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    map_indices(values.len(), 1, |i| f(&values[i]))
}

/// Apply a fallible operation in parallel. The first error in input order
/// is returned. Other callbacks may run even when one has already failed.
pub fn try_map<T: Sync, U: Send, E: Send>(
    values: &[T],
    f: impl Fn(&T) -> Result<U, E> + Sync,
) -> Result<Vec<U>, E> {
    map(values, f).into_iter().collect()
}

#[cfg(all(
    feature = "matrix",
    feature = "float",
    any(feature = "sparse", feature = "linalg")
))]
pub(crate) mod solve;

/// Apply a function to disjoint mutable chunks, passing the chunk index
/// and a slice of at most `size` elements. The last chunk may be shorter.
/// Each chunk is visited exactly once on success, in unspecified order.
/// A zero chunk size panics, as for [`slice::chunks_mut`].
pub fn for_each_chunk_mut<T: Send>(
    values: &mut [T],
    size: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let pieces = values.chunks_mut(size).enumerate();
    let count = pieces.len();
    if workers(count, 1) == 1 {
        scoped(1, || {
            for (i, chunk) in pieces {
                f(i, chunk);
            }
        });
        return;
    }
    // Only assignment requires the lock. The callback always runs
    // outside it and the slice iterator guarantees disjoint borrows.
    let pending = std::sync::Mutex::new(pieces);
    chunks(count, 1, |r| {
        for _ in r {
            let (i, chunk) = pending.lock().unwrap().next().unwrap();
            f(i, chunk);
        }
    });
}

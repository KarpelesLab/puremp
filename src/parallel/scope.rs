//! Common ordered worker launch for parallel operations and the std sieve.
use alloc::vec::Vec;
use std::thread;

/// Run one job per worker. The caller handles job zero and any jobs
/// whose threads could not be started. Results remain in index order.
pub(crate) fn run<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    #[cfg(feature = "parallel")]
    let run = |i| super::scoped(1, || f(i));
    #[cfg(not(feature = "parallel"))]
    let run = f;
    if count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return alloc::vec![run(0)];
    }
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

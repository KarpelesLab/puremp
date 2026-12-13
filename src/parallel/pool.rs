//! Opt-in reusable workers. Never initialize the global Rayon pool.
use alloc::sync::Arc;
use core::cell::RefCell;
use rayon_core::{ThreadPool as Workers, ThreadPoolBuilder};

std::thread_local! {
    static ACTIVE: RefCell<Option<Arc<Workers>>> = const { RefCell::new(None) };
}

pub(super) fn current() -> Option<Arc<Workers>> {
    ACTIVE.try_with(|v| v.borrow().clone()).ok().flatten()
}

pub(super) fn active() -> bool {
    ACTIVE.try_with(|v| v.borrow().is_some()).unwrap_or(false)
}

/// A reusable pool for repeated parallel operations (feature `parallel-pool`).
/// One thread in the budget is always the caller. Construction starts at
/// most `threads() - 1` background workers. Clones share those workers.
/// Dropping the last handle releases the workers after outstanding work.
///
/// ```
/// use puremp::parallel::{ThreadPool, map};
/// let pool = ThreadPool::new(4)?;
/// let x = [2, 3, 4, 5];
/// let (squares, cubes) = pool.install(|| {
///     (map(&x, |n| n * n), map(&x, |n| n * n * n))
/// });
/// assert_eq!(squares, [4, 9, 16, 25]);
/// assert_eq!(cubes, [8, 27, 64, 125]);
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone)]
pub struct ThreadPool {
    workers: Option<Arc<Workers>>,
    limit: usize,
}

impl ThreadPool {
    /// Create a pool capped by the current thread budget. Zero selects
    /// the current budget. One starts no workers. Returns
    /// [`crate::Error::ResourceLimit`] if a worker cannot start.
    pub fn new(limit: usize) -> crate::Result<Self> {
        let limit = super::with_threads(limit, super::threads);
        let workers = if limit > 1 {
            let pool = ThreadPoolBuilder::new()
                .num_threads(limit - 1)
                .build()
                .map_err(|_| crate::Error::ResourceLimit)?;
            Some(Arc::new(pool))
        } else {
            None
        };
        Ok(Self { workers, limit })
    }

    /// Maximum number of threads per invocation, including the caller.
    pub fn threads(&self) -> usize {
        self.limit
    }

    /// Run `f` on the caller, reusing this pool for scoped maps and
    /// reductions. Nested limits still apply. The previous pool and budget
    /// are restored even if `f` panics. Jobs must not wait for sibling
    /// jobs, since a single worker can run several of them in sequence.
    pub fn install<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Reset(Option<Arc<Workers>>);
        impl Drop for Reset {
            fn drop(&mut self) {
                ACTIVE.replace(self.0.take());
            }
        }
        let _reset = Reset(ACTIVE.replace(self.workers.clone()));
        super::with_threads(self.limit, f)
    }
}

//! Allocation requests in one warmed invocation of a single-threaded benchmark.
//! This module is excluded from timing builds.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub struct Counts {
    pub allocations: usize,
    pub reallocations: usize,
    pub bytes: usize,
}

thread_local! {
    // Constant initialization, no destructor and no heap access in the hooks.
    static COUNTS: Cell<Option<Counts>> = const { Cell::new(None) };
}

struct Counter;

#[global_allocator]
static ALLOCATOR: Counter = Counter;

fn record(size: usize, realloc: bool) {
    let _ = COUNTS.try_with(|cell| {
        if let Some(mut counts) = cell.get() {
            counts.allocations = counts.allocations.saturating_add(usize::from(!realloc));
            counts.reallocations = counts.reallocations.saturating_add(usize::from(realloc));
            counts.bytes = counts.bytes.saturating_add(size);
            cell.set(Some(counts));
        }
    });
}

// SAFETY: the original pointer, layout and size are always forwarded to
// System unchanged. No allocation, locking or formatting in the callbacks.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), false);
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size(), false);
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size, true);
        unsafe { System.realloc(p, layout, size) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
}

pub fn count(f: impl FnOnce()) -> Counts {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            COUNTS.set(None);
        }
    }
    assert!(COUNTS.get().is_none());
    let _reset = Reset;
    COUNTS.set(Some(Counts::default()));
    f();
    COUNTS.get().unwrap()
}

#[test]
fn counts_only_inside_measurement() {
    use std::hint::black_box;
    let alloc = count(|| {
        let mut bytes = vec![0u8; black_box(64)];
        black_box(&mut bytes);
        bytes.reserve_exact(64);
        black_box(bytes);
    });
    assert_eq!(
        alloc,
        Counts {
            allocations: 1,
            reallocations: 1,
            bytes: 192
        }
    );
    assert_eq!(count(|| {}), Counts::default());
}

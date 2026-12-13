//! Allocation requests in one warmed invocation of a single-threaded benchmark.
//! This module is excluded from timing builds.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub struct Counts {
    pub allocations: usize,
    pub reallocations: usize,
    pub bytes: usize,
    pub peak: usize,
    live: isize,
}

thread_local! {
    // Constant initialization, no destructor and no heap access in the hooks.
    static COUNTS: Cell<Option<Counts>> = const { Cell::new(None) };
}

struct Counter;

#[global_allocator]
static ALLOCATOR: Counter = Counter;

fn record(old: usize, size: usize) {
    let _ = COUNTS.try_with(|cell| {
        if let Some(mut counts) = cell.get() {
            // Deltas are relative to the start of the warmed operation.
            // A successful resize replaces the old layout in one step.
            counts.live = counts.live.saturating_add(size as isize - old as isize);
            counts.peak = counts.peak.max(counts.live.max(0) as usize);
            counts.allocations = counts.allocations.saturating_add(usize::from(old == 0));
            counts.reallocations = counts
                .reallocations
                .saturating_add(usize::from(old != 0 && size != 0));
            counts.bytes = counts.bytes.saturating_add(size);
            cell.set(Some(counts));
        }
    });
}

// SAFETY: the original pointer, layout and size are always forwarded to
// System unchanged. No allocation, locking or formatting in the callbacks.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record(0, layout.size());
        }
        ptr
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record(0, layout.size());
        }
        ptr
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let ptr = unsafe { System.realloc(p, layout, size) };
        if !ptr.is_null() {
            record(layout.size(), size);
        }
        ptr
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        record(layout.size(), 0);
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
            bytes: 192,
            peak: 128,
            live: 0,
        }
    );
    assert_eq!(count(|| {}), Counts::default());
}

#[test]
fn peak_distinguishes_overlapping_lifetimes() {
    use std::hint::black_box;
    let alloc = count(|| {
        let a = vec![0u8; black_box(200)];
        let b = vec![1u8; black_box(64)];
        drop(black_box(a));
        let c = vec![2u8; black_box(128)];
        drop(black_box((b, c)));
    });
    assert_eq!((alloc.peak, alloc.live, alloc.bytes), (264, 0, 392));
}

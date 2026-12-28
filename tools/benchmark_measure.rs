//! Timing loop shared by the arithmetic and numerical benchmark drivers.

use std::hint::black_box;
use std::time::{Duration, Instant};

pub(super) fn measure<T>(name: &str, f: impl Fn() -> T) {
    black_box(f());
    let mut runs = 1u64;
    loop {
        let start = Instant::now();
        for _ in 0..runs {
            black_box(f());
        }
        let elapsed = start.elapsed();
        if elapsed >= Duration::from_millis(10) {
            let ns = elapsed.as_secs_f64() * 1e9 / runs as f64;
            println!("{name}\t{ns:.4}");
            return;
        }
        runs *= 2;
    }
}

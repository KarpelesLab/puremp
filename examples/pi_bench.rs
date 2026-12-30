//! Compare certified binary π computation with producing a complete
//! truncated decimal expansion. Run with
//! `cargo run --release --example pi_bench --features parallel -- 1000000 3 4`.
//! Arguments are maximum decimal places, repetitions and optional thread cap.
use puremp::{Float, RoundingMode::TowardNegative};
use std::{hint::black_box, time::Instant};

fn measure<T: PartialEq>(runs: usize, compute: impl Fn() -> T) -> (T, f64) {
    let mut times = Vec::with_capacity(runs);
    let mut result = None;
    for _ in 0..runs {
        let start = Instant::now();
        let value = black_box(compute());
        times.push(start.elapsed());
        if let Some(previous) = &result {
            assert!(*previous == value, "result changed between repetitions");
        } else {
            result = Some(value);
        }
    }
    times.sort_unstable();
    (result.unwrap(), times[runs / 2].as_secs_f64() * 1e3)
}

fn benchmark(max: u32, runs: usize) {
    println!("Median of {runs} runs in milliseconds. Binary columns exclude formatting.");
    #[cfg(feature = "parallel")]
    println!(
        "Parallel columns use up to {} threads.",
        puremp::parallel::threads()
    );
    print!("    places       bits     Machin       Chud    decimal");
    #[cfg(feature = "parallel")]
    print!("   Machin-P     Chud-P  decimal-P");
    println!();
    for n in [1_000, 10_000, 100_000, 1_000_000]
        .into_iter()
        .filter(|&n| n < max)
        .chain([max])
    {
        // Match pi_digits' initial precision and direction. A difficult
        // decimal boundary can require more than one attempt there.
        let bits = 2 + (332_193 * u64::from(n)).div_ceil(100_000) + 24;
        let (machin, m) = measure(runs, || {
            Float::checked_pi_machin(bits, TowardNegative).unwrap()
        });
        let (chud, c) = measure(runs, || {
            Float::checked_pi_chudnovsky(bits, TowardNegative).unwrap()
        });
        let (digits, d) = measure(runs, || Float::pi_digits(n).unwrap());
        assert!(machin == chud, "algorithms differ at {bits} bits");
        assert!(digits.starts_with("3.") && digits.len() == n as usize + 2);
        print!("{n:10} {bits:10} {m:10.3} {c:10.3} {d:10.3}");
        #[cfg(feature = "parallel")]
        {
            let (pm, mt) = measure(runs, || {
                Float::checked_pi_machin_parallel(bits, TowardNegative).unwrap()
            });
            let (pc, ct) = measure(runs, || {
                Float::checked_pi_chudnovsky_parallel(bits, TowardNegative).unwrap()
            });
            let (pd, dt) = measure(runs, || Float::pi_digits_parallel(n).unwrap());
            assert!(
                pm == machin && pc == chud && pd == digits,
                "parallel mismatch at {n} places"
            );
            print!(" {mt:10.3} {ct:10.3} {dt:10.3}");
        }
        println!();
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let max = args
        .next()
        .map_or(1_000_000, |x| x.parse().expect("invalid places"));
    let runs = args
        .next()
        .map_or(3, |x| x.parse().expect("invalid repetitions"));
    assert!(
        (1..=1 << 24).contains(&max),
        "places must be in 1..=16777216"
    );
    assert!(
        runs > 0 && runs % 2 == 1,
        "use a positive odd repetition count"
    );
    #[cfg(feature = "parallel")]
    let threads = args
        .next()
        .map_or(0, |x| x.parse().expect("invalid thread limit"));
    assert!(
        args.next().is_none(),
        "unexpected argument (thread limit requires parallel)"
    );
    #[cfg(feature = "parallel")]
    puremp::parallel::with_threads(threads, || benchmark(max, runs));
    #[cfg(not(feature = "parallel"))]
    benchmark(max, runs);
}

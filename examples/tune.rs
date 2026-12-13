//! Compare crossover candidates on the current machine.
//! Run with `cargo run --release --example tune`. Add `--features parallel`
//! to also compare serial and threaded calls. Use `-- --calibrate DIR`
//! to write paired timings and a candidate profile for the local CPU.

use puremp::{ArithmeticScratch, ModContext, Nat, Thresholds};
use std::fmt::Write;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

fn operand(n: usize, mut s: u64) -> Nat {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push(s);
    }
    v[n - 1] |= 1 << 63;
    Nat::from_limb_vec(v)
}

fn sample_ns<T>(mut f: impl FnMut() -> T) -> u128 {
    let start = Instant::now();
    let mut runs = 0;
    while runs == 0 || start.elapsed() < Duration::from_millis(3) {
        black_box(f());
        runs += 1;
    }
    start.elapsed().as_nanos() / runs
}

fn time<T>(mut f: impl FnMut() -> T) -> u128 {
    let mut times = [0; 5];
    for time in &mut times {
        *time = sample_ns(&mut f);
    }
    times.sort_unstable();
    times[2]
}

const PAIRS: usize = 9;

struct Report {
    samples: String,
    summary: String,
}

impl Report {
    fn new() -> Self {
        let arch = std::env::consts::ARCH;
        Self {
            samples: String::from("operation,limbs,pair,first,baseline_ns,candidate_ns\n"),
            summary: format!(
                "# Arithmetic calibration on {arch}\n\n\
                 Each timing is the median nanoseconds per operation. Speedup is the median paired ratio.\n\n\
                 | Algorithms | Limbs | Baseline | Candidate | Speedup | Candidate wins |\n\
                 |---|---:|---:|---:|---:|---:|\n"
            ),
        }
    }

    fn write(&self, directory: &Path, thresholds: Thresholds) -> std::io::Result<()> {
        std::fs::create_dir_all(directory)?;
        std::fs::write(directory.join("samples.csv"), &self.samples)?;
        std::fs::write(directory.join("summary.md"), &self.summary)?;
        // A Rust expression consumable by include! with no parser or dependencies.
        std::fs::write(
            directory.join("thresholds.rs"),
            format!("puremp::{thresholds:#?}\n"),
        )
    }

    fn sweep<T: Eq>(
        &mut self,
        label: &str,
        sizes: &[usize],
        dividend: bool,
        run: impl Fn(Thresholds, &Nat, &Nat) -> T,
    ) -> Option<usize> {
        let mut previous = None;
        let mut candidate = None;
        for &n in sizes {
            let mut baseline = [0; PAIRS];
            let mut alternative = [0; PAIRS];
            let mut ratios = [0.0; PAIRS];
            let mut wins = 0;
            for i in 0..PAIRS {
                let seed = (i as u64 + 1) * 0x10001 + n as u64;
                let a = operand(if dividend { 2 * n } else { n }, 0x9123 ^ seed);
                let b = operand(n, 0x37483 ^ seed);
                let profile = |size| Thresholds {
                    toom3: size,
                    burnikel_ziegler: size,
                    half_gcd: size,
                };
                let base = || run(profile(usize::MAX), black_box(&a), black_box(&b));
                let next = || run(profile(n), black_box(&a), black_box(&b));
                assert!(base() == next(), "different answers at {n} limbs, pair {i}");
                // Alternate order to limit thermal and scheduling bias.
                let first = if i % 2 == 0 {
                    baseline[i] = sample_ns(base);
                    alternative[i] = sample_ns(next);
                    "baseline"
                } else {
                    alternative[i] = sample_ns(next);
                    baseline[i] = sample_ns(base);
                    "candidate"
                };
                wins += usize::from(alternative[i] < baseline[i]);
                ratios[i] = baseline[i] as f64 / alternative[i] as f64;
                writeln!(
                    self.samples,
                    "{label},{n},{i},{first},{},{}",
                    baseline[i], alternative[i]
                )
                .unwrap();
            }
            baseline.sort_unstable();
            alternative.sort_unstable();
            ratios.sort_by(f64::total_cmp);
            let (x, y, ratio) = (
                baseline[PAIRS / 2],
                alternative[PAIRS / 2],
                ratios[PAIRS / 2],
            );
            writeln!(
                self.summary,
                "| {label} | {n} | {x} | {y} | {ratio:.3}× | {wins}/{PAIRS} |"
            )
            .unwrap();
            if wins >= 2 * PAIRS / 3 && ratio >= 1.03 {
                candidate = candidate.or(previous);
                previous = Some(n);
            } else {
                previous = None;
            }
        }
        candidate
    }
}

fn main() -> std::io::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let directory = match args.as_slice() {
        [] => None,
        [flag, dir] if flag == "--calibrate" && !cfg!(debug_assertions) => Some(Path::new(dir)),
        _ => panic!("use cargo run --release --example tune -- --calibrate DIR"),
    };
    if cfg!(debug_assertions) {
        eprintln!("Use --release for meaningful timings");
    }
    let mut report = Report::new();
    let mul = report.sweep(
        "Karatsuba vs Toom-3",
        &[
            64, 72, 80, 88, 96, 104, 112, 120, 128, 144, 160, 192, 224, 256,
        ],
        false,
        Thresholds::mul,
    );
    let div = report.sweep(
        "Knuth vs Burnikel–Ziegler",
        &[
            96, 104, 112, 120, 128, 144, 160, 192, 224, 256, 288, 320, 384, 448, 512,
        ],
        true,
        Thresholds::div_rem,
    );
    let gcd = report.sweep(
        "Lehmer vs Half-GCD",
        &[
            512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3584, 4096,
        ],
        false,
        Thresholds::gcd,
    );
    let current = Thresholds::DEFAULT;
    let recommended = Thresholds {
        toom3: mul.unwrap_or(current.toom3),
        burnikel_ziegler: div.unwrap_or(current.burnikel_ziegler),
        half_gcd: gcd.unwrap_or(current.half_gcd),
    };
    writeln!(report.summary, "\n## Candidate profile\n").unwrap();
    writeln!(report.summary, "The first of two consecutive sizes with at least 6/9 wins and a median speedup of at least 1.03× sets the crossover. Unresolved crossovers retain the compiled value.\n").unwrap();
    for (name, candidate) in [
        ("Toom-3", mul),
        ("Burnikel–Ziegler", div),
        ("Half-GCD", gcd),
    ] {
        if candidate.is_none() {
            writeln!(report.summary, "- {name} had no sustained crossover.").unwrap();
        }
    }
    writeln!(
        report.summary,
        "\nCompiled `{current:?}`\n\nCandidate `{recommended:?}`"
    )
    .unwrap();
    println!("{}", report.summary);
    if let Some(dir) = directory {
        return report.write(dir, recommended);
    }

    let (a, b) = (operand(32, 75), operand(32, 81));
    let mut scratch = ArithmeticScratch::new();
    let mut out = Nat::zero();
    scratch.mul_into(&mut out, &a, &b);
    assert_eq!(out, a.mul(&b));
    let fresh = time(|| a.mul(&b));
    let reuse = time(|| {
        scratch.mul_into(&mut out, &a, &b);
        black_box(&out);
    });
    println!("\n32-limb product, fresh vs reused workspace (ns)  {fresh}  {reuse}");

    let m = operand(4, 87).shl(1).add(&Nat::one());
    let x = operand(4, 102);
    let e = Nat::from_u64(65537);
    let mut context = ModContext::new(&m);
    assert_eq!(x.modpow(&e, &m), context.pow(&x, &e));
    let fresh = time(|| x.modpow(&e, &m));
    let reuse = time(|| context.pow(&x, &e));
    println!("Repeated modpow, fresh vs cached modulus (ns)  {fresh}  {reuse}");

    #[cfg(feature = "parallel")]
    {
        for n in [4096, 8192, 16384, 32768] {
            let (a, b) = (operand(n, 432), operand(n, 826));
            assert_eq!(a.mul(&b), a.mul_parallel(&b));
            let serial = time(|| a.mul(&b));
            let threaded = time(|| a.mul_parallel(&b));
            println!("{n}-limb product, serial vs parallel (ns)  {serial}  {threaded}");
        }
        for (p, q) in [(1_000_003, 1_000_033), (1_000_000_007, 1_000_000_009)] {
            let n = Nat::from_u64(p * q);
            assert_eq!(n.factorize(), n.factorize_parallel());
            let serial = time(|| n.factorize());
            let threaded = time(|| n.factorize_parallel());
            println!("Factor {n}, serial vs parallel (ns)  {serial}  {threaded}");
        }
    }
    Ok(())
}

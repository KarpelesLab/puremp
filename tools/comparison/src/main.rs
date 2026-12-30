//! Cross-check and compare identical operations with native and Rust backends.
//! See docs/comparison.md for the workload, prerequisites and CSV columns.

use gmp_mpfr_sys::{gmp, mpfr};
use num_bigint::BigInt;
use num_integer::Integer as _;
use puremp::{
    Float, FloatScratch, Int, Nat, RoundingMode::Nearest, Sign, performance::ArithmeticScratch,
};
use rug::{Assign, Float as RFloat, Integer, integer::Order};
use std::hint::black_box;

#[cfg(feature = "allocations")]
mod allocations;
mod rational;
mod reductions;
#[cfg(test)]
mod transcendentals;

#[derive(Clone, Copy)]
struct Run {
    check_only: bool,
}

impl Run {
    fn measure<T>(self, op: &str, bits: u32, backend: &str, mut f: impl FnMut() -> T) {
        if self.check_only {
            return;
        }
        let mut once = || drop(black_box(f()));
        once(); // warm caches and reusable output storage
        #[cfg(feature = "allocations")]
        {
            // The Rust allocator cannot see GMP's or MPFR's allocations.
            if matches!(backend, "GMP" | "MPFR" | "Rug") {
                return;
            }
            let c = allocations::count(once);
            println!(
                "{op},{bits},{backend},{},{},{},{}",
                c.allocations, c.reallocations, c.bytes, c.peak
            );
        }
        #[cfg(not(feature = "allocations"))]
        {
            let (iterations, samples) = sample(once);
            let mut sorted = samples;
            sorted.sort_by(f64::total_cmp);
            let median = sorted[sorted.len() / 2];
            let mut deviations = sorted.map(|x| (x - median).abs());
            deviations.sort_by(f64::total_cmp);
            let mad = deviations[deviations.len() / 2];
            for (index, ns) in samples.iter().enumerate() {
                println!("{op},{bits},{backend},{iterations},{index},{ns:.3},{median:.3},{mad:.3}");
            }
        }
    }
}

// Linux CI can share a core with other jobs. Use time charged to
// this thread to avoid counting the time it was descheduled.
#[cfg(all(
    feature = "cpu-time",
    target_os = "linux",
    not(feature = "allocations")
))]
struct CpuTimer(std::time::Duration);

#[cfg(all(
    feature = "cpu-time",
    target_os = "linux",
    not(feature = "allocations")
))]
impl CpuTimer {
    fn now() -> Self {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: t is a writable timespec for the duration of the call.
        let status = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) };
        assert_eq!(status, 0, "{}", std::io::Error::last_os_error());
        Self(std::time::Duration::new(t.tv_sec as u64, t.tv_nsec as u32))
    }
    fn elapsed(&self) -> std::time::Duration {
        Self::now().0 - self.0
    }
}

#[cfg(not(feature = "allocations"))]
fn sample(mut f: impl FnMut()) -> (u32, [f64; 7]) {
    #[cfg(all(feature = "cpu-time", target_os = "linux"))]
    use CpuTimer as Instant;
    use std::time::Duration;
    #[cfg(not(all(feature = "cpu-time", target_os = "linux")))]
    use std::time::Instant;
    let mut batch = |n: u32| {
        let start = Instant::now();
        for _ in 0..n {
            f();
        }
        start.elapsed()
    };
    let mut n = 1;
    while n < (1 << 26) && batch(n) < Duration::from_millis(3) {
        n *= 2;
    }
    (
        n,
        core::array::from_fn(|_| batch(n).as_secs_f64() * 1e9 / f64::from(n)),
    )
}

/// Deterministic, dense, odd positive operands with the specified bit length.
fn operand(bits: u32, seed: u64) -> (Int, Integer, BigInt) {
    let mut x = 0x9e37_79b9_7f4a_7c15 ^ seed ^ u64::from(bits);
    let mut words: Vec<u64> = (0..bits.div_ceil(64))
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        })
        .collect();
    let high = 1u64 << ((bits - 1) % 64);
    let top = words.last_mut().unwrap();
    *top = (*top & (high - 1)) | high;
    words[0] |= 1;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    (
        Int::from_limb_vec(Sign::Positive, words),
        Integer::from_digits(&bytes, Order::Lsf),
        BigInt::from_bytes_le(num_bigint::Sign::Plus, &bytes),
    )
}

fn integers(run: Run, bits: u32) {
    let (a, x, p) = operand(bits, 1);
    let (b, y, q) = operand(bits, 2);
    let (wide, z, w) = operand(2 * bits, 3);
    let (e, exp, power) = (Int::from(65537), Integer::from(65537), BigInt::from(65537));

    // All four paths materialize a new result per call. Rug owns the native
    // output storage even for direct GMP calls, which bypass Rug arithmetic.
    macro_rules! case {
        ($label:literal, $pure:expr, $num:expr, $rug:expr, $op:ident, $($arg:ident),+) => {{
            let pure = || $pure;
            let num = || $num;
            let rug = || Integer::from($rug);
            let native = || {
                let mut result = Integer::new();
                // SAFETY: GMP gets a separate initialized destination and
                // shared live operands. Divisors and moduli are positive.
                unsafe { gmp::$op(result.as_raw_mut(), $(black_box(&$arg).as_raw()),+) };
                result
            };
            let reference = native();
            assert_eq!(rug(), reference, "{} Rug {bits}", $label);
            let decimal = reference.to_string();
            assert_eq!(pure().to_string(), decimal, "{} puremp {bits}", $label);
            assert_eq!(num().to_string(), decimal, "{} num-bigint {bits}", $label);
            run.measure($label, bits, "puremp", pure);
            run.measure($label, bits, "num-bigint", num);
            run.measure($label, bits, "Rug", rug);
            run.measure($label, bits, "GMP", native);
        }};
    }
    case!(
        "int.add",
        black_box(&a).add(&b),
        black_box(&p) + &q,
        black_box(&x) + &y,
        mpz_add,
        x,
        y
    );
    case!(
        "int.mul",
        black_box(&a).mul(&b),
        black_box(&p) * &q,
        black_box(&x) * &y,
        mpz_mul,
        x,
        y
    );
    case!(
        "int.div",
        black_box(&wide).div_trunc(&b),
        black_box(&w) / &q,
        black_box(&z) / &y,
        mpz_tdiv_q,
        z,
        y
    );
    case!(
        "int.rem",
        black_box(&wide).rem_trunc(&b),
        black_box(&w) % &q,
        black_box(&z) % &y,
        mpz_tdiv_r,
        z,
        y
    );
    case!(
        "int.isqrt",
        black_box(&wide).isqrt(),
        black_box(&w).sqrt(),
        black_box(&z).sqrt_ref(),
        mpz_sqrt,
        z
    );
    case!(
        "int.gcd",
        black_box(&a).gcd(&b),
        black_box(&p).gcd(&q),
        black_box(&x).gcd_ref(&y),
        mpz_gcd,
        x,
        y
    );
    case!(
        "int.modpow",
        black_box(&a).modpow(&e, &b),
        black_box(&p).modpow(&power, &q),
        black_box(&x).pow_mod_ref(&exp, &y).unwrap(),
        mpz_powm,
        x,
        exp,
        y
    );

    // Separate workload: retain both the workspace and output buffer.
    let (a, b) = (a.into_magnitude(), b.into_magnitude());
    let (mut scratch, mut out) = (ArithmeticScratch::new(), Nat::zero());
    scratch.mul_into(&mut out, &a, &b);
    assert_eq!(out, a.mul(&b));
    run.measure("nat.mul", bits, "puremp", || black_box(&a).mul(&b));
    run.measure("nat.mul_reused", bits, "puremp", || {
        scratch.mul_into(&mut out, black_box(&a), &b);
        black_box(&out);
    });
}

// Transfer the full MPFR significand and exponent outside the timed region.
fn exact(reference: &RFloat) -> Float {
    let (sig, exponent) = reference.to_integer_exp().unwrap();
    let sig: Int = sig.to_string().parse().unwrap();
    Float::from_int_exp(&sig, i64::from(exponent), reference.prec().into(), Nearest)
}

fn sin_cos(run: Run, bits: u32, a: &Float, x: &RFloat) {
    let pure = || black_box(a).sin_cos(bits.into(), Nearest);
    let rug = || {
        let mut out = (RFloat::new(bits), RFloat::new(bits));
        out.assign(black_box(x).sin_cos_ref());
        out
    };
    let native = || {
        let mut sin = RFloat::new(bits);
        let mut cos = RFloat::new(bits);
        // SAFETY: both initialized destinations are distinct and disjoint
        // from the shared input. All three values live through the call.
        unsafe {
            mpfr::sin_cos(
                sin.as_raw_mut(),
                cos.as_raw_mut(),
                black_box(x).as_raw(),
                mpfr::rnd_t::RNDN,
            );
        }
        (sin, cos)
    };
    let reference = native();
    assert_eq!(rug(), reference, "float.sin_cos Rug {bits}");
    let (sin, cos) = pure();
    assert_eq!(sin.precision(), u64::from(bits));
    assert_eq!(cos.precision(), u64::from(bits));
    assert_eq!(sin, exact(&reference.0), "float.sin_cos sine {bits}");
    assert_eq!(cos, exact(&reference.1), "float.sin_cos cosine {bits}");
    run.measure("float.sin_cos", bits, "puremp", pure);
    run.measure("float.sin_cos", bits, "Rug", rug);
    run.measure("float.sin_cos", bits, "MPFR", native);
}

fn dyadic(bits: u32, seed: u64) -> (Float, RFloat) {
    let (n, z, _) = operand(bits, seed);
    let a = Float::from_int_exp(&n, 1 - i64::from(bits), bits.into(), Nearest);
    let x = RFloat::with_val(bits, &z) >> (bits - 1);
    (a, x)
}

fn float_case(
    run: Run,
    bits: u32,
    label: &str,
    pure: impl Fn() -> Float,
    rug: impl Fn() -> RFloat,
    native: impl Fn() -> RFloat,
) {
    let reference = native();
    assert_eq!(rug(), reference, "{label} Rug {bits}");
    let value = pure();
    assert_eq!(value.precision(), u64::from(bits));
    assert_eq!(value, exact(&reference), "{label} puremp {bits}");
    run.measure(label, bits, "puremp", pure);
    run.measure(label, bits, "Rug", rug);
    run.measure(label, bits, "MPFR", native);
}

// The regular workloads and high-precision pairs share the same operand
// conversion, checks and measurement code.
macro_rules! scalar {
    ($run:ident, $bits:ident, $label:literal, $pure:expr, $rug:expr, $op:ident, $($arg:ident),+) => {
        float_case($run, $bits, $label, || $pure, || RFloat::with_val($bits, $rug), || {
            let mut out = RFloat::new($bits);
            // SAFETY: all operands are initialized, finite and positive,
            // and the output is disjoint from the borrowed inputs.
            unsafe { mpfr::$op(out.as_raw_mut(), $(black_box(&$arg).as_raw(),)+ mpfr::rnd_t::RNDN) };
            out
        })
    };
}

fn arctangent(run: Run, bits: u32, a: &Float, x: &RFloat) {
    scalar!(
        run,
        bits,
        "float.atan",
        black_box(a).atan(bits.into(), Nearest),
        black_box(x).atan_ref(),
        atan,
        x
    );
}

fn exp_ln(run: Run, bits: u32, a: &Float, x: &RFloat) {
    scalar!(
        run,
        bits,
        "float.ln",
        black_box(a).ln(bits.into(), Nearest),
        black_box(x).ln_ref(),
        log,
        x
    );
    scalar!(
        run,
        bits,
        "float.exp",
        black_box(a).exp(bits.into(), Nearest),
        black_box(x).exp_ref(),
        exp,
        x
    );
}

// Compare both sides of the old and new table cutoffs with identical inputs.
// The logarithm uses 24 initial guard bits, so its last table-backed output
// precision is 24 bits below the corresponding table size.
// Also include a larger precision well into both fallback algorithms.
fn exp_ln_precisions() -> impl Iterator<Item = (u32, u32)> {
    [8192, 9216 - 24, 16384, 16448 - 24, 32768, 32832 - 24]
        .into_iter()
        .flat_map(|p| [(p, p), (p, p + 1)])
        .chain([(49152, 49152)])
}

fn floats(run: Run, bits: u32) {
    let prec = u64::from(bits);
    let (a, x) = dyadic(bits, 1);
    let (b, y) = dyadic(bits, 2);
    let (c, z) = dyadic(bits, 3);
    scalar!(
        run,
        bits,
        "float.add",
        black_box(&a).add(&b, prec, Nearest),
        black_box(&x) + &y,
        add,
        x,
        y
    );
    scalar!(
        run,
        bits,
        "float.mul",
        black_box(&a).mul(&b, prec, Nearest),
        black_box(&x) * &y,
        mul,
        x,
        y
    );
    scalar!(
        run,
        bits,
        "float.square",
        black_box(&a).mul(&a, prec, Nearest),
        black_box(&x).square_ref(),
        sqr,
        x
    );
    scalar!(
        run,
        bits,
        "float.hypot",
        black_box(&a).hypot(&b, prec, Nearest),
        black_box(&x).hypot_ref(&y),
        hypot,
        x,
        y
    );
    scalar!(
        run,
        bits,
        "float.fma",
        black_box(&a).fma(&b, &c, prec, Nearest),
        black_box(&x).mul_add_ref(&y, &z),
        fma,
        x,
        y,
        z
    );
    scalar!(
        run,
        bits,
        "float.div",
        black_box(&a).div(&b, prec, Nearest),
        black_box(&x) / &y,
        div,
        x,
        y
    );
    scalar!(
        run,
        bits,
        "float.sqrt",
        black_box(&a).sqrt(prec, Nearest),
        black_box(&x).sqrt_ref(),
        sqrt,
        x
    );
    exp_ln(run, bits, &a, &x);
    scalar!(
        run,
        bits,
        "float.sin",
        black_box(&a).sin(prec, Nearest),
        black_box(&x).sin_ref(),
        sin,
        x
    );
    scalar!(
        run,
        bits,
        "float.cos",
        black_box(&a).cos(prec, Nearest),
        black_box(&x).cos_ref(),
        cos,
        x
    );
    sin_cos(run, bits, &a, &x);
    arctangent(run, bits, &a, &x);
    macro_rules! reused {
        ($name:literal,$method:ident,$expected:expr,$($value:ident),+) => {{
            let mut ws=FloatScratch::new();
            let mut out=Float::zero(prec);
            // Both the scratch buffer and destination must have held
            // a result before measuring steady-state storage.
            for _ in 0..2 {
                ws.$method(&mut out,$(&$value,)+Nearest).unwrap();
                assert_eq!(out,$expected);
            }
            run.measure($name,bits,"puremp",||{
                let dir=ws.$method(&mut out,$(black_box(&$value),)+Nearest).unwrap();
                black_box(&out);
                dir
            });
        }};
    }
    reused!("float.add_reused", add_into, a.add(&b, prec, Nearest), a, b);
    reused!("float.mul_reused", mul_into, a.mul(&b, prec, Nearest), a, b);
    reused!(
        "float.fma_reused",
        fma_into,
        a.fma(&b, &c, prec, Nearest),
        a,
        b,
        c
    );
    reused!("float.div_reused", div_into, a.div(&b, prec, Nearest), a, b);
    reused!(
        "float.square_reused",
        square_into,
        a.mul(&a, prec, Nearest),
        a
    );
    reused!(
        "float.hypot_reused",
        hypot_into,
        a.hypot(&b, prec, Nearest),
        a,
        b
    );
    reused!("float.sqrt_reused", sqrt_into, a.sqrt(prec, Nearest), a);
}

fn main() {
    let check_only = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [arg] if arg == "--check" => true,
        _ => {
            eprintln!("usage: puremp-comparison [--check]");
            std::process::exit(2);
        }
    };
    eprintln!(
        "{}-{} GMP {}.{}.{} MPFR {}.{}.{}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        gmp::VERSION,
        gmp::VERSION_MINOR,
        gmp::VERSION_PATCHLEVEL,
        mpfr::VERSION_MAJOR,
        mpfr::VERSION_MINOR,
        mpfr::VERSION_PATCHLEVEL
    );
    if !check_only {
        #[cfg(not(feature = "allocations"))]
        eprintln!(
            "Timing: {}",
            if cfg!(all(feature = "cpu-time", target_os = "linux")) {
                "thread CPU"
            } else {
                "wall clock"
            }
        );
        #[cfg(feature = "allocations")]
        println!(
            "operation,bits,backend,allocations,reallocations,requested_bytes,peak_live_bytes"
        );
        #[cfg(not(feature = "allocations"))]
        println!("operation,bits,backend,iterations,sample,ns_per_op,median_ns,mad_ns");
    }
    let run = Run { check_only };
    for bits in [256, 1024, 4096, 16384] {
        integers(run, bits);
    }
    for bits in [256, 1024] {
        rational::compare(run, bits);
    }
    for bits in [53, 256, 1024, 4096] {
        floats(run, bits);
        reductions::compare(run, bits);
    }
    for (input_bits, bits) in exp_ln_precisions() {
        let (a, x) = dyadic(input_bits, 1);
        exp_ln(run, bits, &a, &x);
        if matches!(bits, 8192 | 16384 | 32768 | 49152) {
            arctangent(run, bits, &a, &x);
        }
    }
    eprintln!("all results verified");
}

#[test]
fn compare_partial_limbs() {
    let run = Run { check_only: true };
    for bits in [17, 63, 65, 127, 193, 521] {
        integers(run, bits);
        floats(run, bits);
        reductions::compare(run, bits);
    }
}

#[test]
fn compare_exp_ln_transitions() {
    use puremp::RoundingMode::*;
    use rug::float::Round;

    for (input_bits, bits) in exp_ln_precisions() {
        for seed in [1, 9, 24, 45, 87] {
            let (a, x) = dyadic(input_bits, seed);
            for (mode, rnd) in [
                (Nearest, Round::Nearest),
                (TowardNegative, Round::Down),
                (TowardPositive, Round::Up),
                (TowardZero, Round::Zero),
                (AwayFromZero, Round::AwayZero),
            ] {
                let exp = RFloat::with_val_round(bits, x.exp_ref(), rnd).0;
                let ln = RFloat::with_val_round(bits, x.ln_ref(), rnd).0;
                assert_eq!(
                    a.checked_exp(bits.into(), mode),
                    Ok(exact(&exp)),
                    "exp at {bits} bits, {mode:?}, seed {seed}"
                );
                assert_eq!(
                    a.checked_ln(bits.into(), mode),
                    Ok(exact(&ln)),
                    "ln at {bits} bits, {mode:?}, seed {seed}"
                );
            }
        }
    }
}

#[test]
fn compare_sin_cos_across_quadrants() {
    let run = Run { check_only: true };
    for bits in [53, 129, 1024] {
        for n in [-11, -5, 5, 11] {
            let a = Float::from_int_exp(&Int::from(n), -2, bits.into(), Nearest);
            let x = RFloat::with_val(bits, n) >> 2;
            sin_cos(run, bits, &a, &x);
        }
    }
}

#[test]
fn compare_fma_cancellation_and_rounding_direction() {
    use mpfr::rnd_t::*;
    use puremp::RoundingMode::*;
    let x = RFloat::with_val(5, 1.25);
    let a = exact(&x);
    let mut ws = FloatScratch::new();
    let mut out = Float::zero(3);
    // The product is 1.5625 before rounding. Exercise inexact results
    // of either sign, cancellation to one low bit, and signed zero.
    for addend in [-0.5, -1.5, -1.5625, -3.0] {
        let z = RFloat::with_val(5, addend);
        let c = exact(&z);
        for (mode, rnd) in [
            (Nearest, RNDN),
            (TowardNegative, RNDD),
            (TowardPositive, RNDU),
            (TowardZero, RNDZ),
            (AwayFromZero, RNDA),
        ] {
            let mut reference = RFloat::new(3);
            // SAFETY: all inputs are initialized, and the destination is distinct.
            let direction = unsafe {
                mpfr::fma(
                    reference.as_raw_mut(),
                    x.as_raw(),
                    x.as_raw(),
                    z.as_raw(),
                    rnd,
                )
            }
            .cmp(&0);
            let expected = exact(&reference);
            let (value, flag) = a.fma_ternary(&a, &c, 3, mode);
            assert_eq!((&value, flag), (&expected, direction));
            assert_eq!(value.is_sign_negative(), reference.is_sign_negative());
            assert_eq!(ws.fma_into(&mut out, &a, &a, &c, mode), Ok(direction));
            assert_eq!(out, expected);
            assert_eq!(out.is_sign_negative(), reference.is_sign_negative());
        }
    }
}

#[test]
fn compare_reused_products_and_hypotenuse() {
    use mpfr::rnd_t::*;
    use puremp::RoundingMode::*;
    let mut ws = FloatScratch::new();
    for bits in [1, 53, 64, 128, 256, 257, 1024, 4096] {
        let mut out = Float::zero(bits.into());
        let x = -RFloat::with_val(bits, operand(bits, 11).1);
        let y = RFloat::with_val(bits, operand(bits, 19).1) >> 37;
        let (a, b) = (exact(&x), exact(&y));
        for (mode, rnd) in [
            (Nearest, RNDN),
            (TowardNegative, RNDD),
            (TowardPositive, RNDU),
            (TowardZero, RNDZ),
            (AwayFromZero, RNDA),
        ] {
            let mut reference = RFloat::new(bits);
            // SAFETY: all inputs are initialized and the destination is distinct.
            let dir = unsafe { mpfr::sqr(reference.as_raw_mut(), x.as_raw(), rnd) };
            assert_eq!(ws.square_into(&mut out, &a, mode), Ok(dir.cmp(&0)));
            assert_eq!(out, exact(&reference));
            // SAFETY: both inputs are initialized and distinct from the output.
            let dir = unsafe { mpfr::mul(reference.as_raw_mut(), x.as_raw(), y.as_raw(), rnd) };
            assert_eq!(ws.mul_into(&mut out, &a, &b, mode), Ok(dir.cmp(&0)));
            assert_eq!(out, exact(&reference));
            // SAFETY: the same initialized inputs and separate destination are reused.
            let dir = unsafe { mpfr::hypot(reference.as_raw_mut(), x.as_raw(), y.as_raw(), rnd) };
            assert_eq!(ws.hypot_into(&mut out, &a, &b, mode), Ok(dir.cmp(&0)));
            assert_eq!(out, exact(&reference));
        }
    }
}

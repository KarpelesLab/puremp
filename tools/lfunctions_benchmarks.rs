//! Paired workloads for tools/benchmarks.py --lfunctions.
use puremp::{
    Float, Int, Interval,
    RoundingMode::Nearest,
    lfunctions::{
        DirichletCharacter, DirichletHardyPlan, DirichletZeroTable, EulerFactor, WeilDeligne,
        WeilKernel, ZetaZeroTable, zeta_zero_count,
    },
};
use std::hint::black_box;
mod benchmark_measure;
use benchmark_measure::measure;

const BITS: u64 = 128;

fn f(x: f64) -> Float {
    Float::from_f64(x, BITS, Nearest)
}

fn main() -> puremp::Result<()> {
    let line = EulerFactor::from_parameters(&[Int::ONE])?;
    let block = WeilDeligne::special(2, line, 4)?;
    let sym = || black_box(&block).symmetric_power(26).unwrap();
    // The dimension is binomial(26 + 3, 3).
    assert_eq!(sym().dimension(), 3654);
    measure("Weil–Deligne Sym^26 of one length-four string", sym);

    let chi =
        DirichletCharacter::from_exponents(5, 4, &[None, Some(0), Some(1), Some(3), Some(2)])?;
    let plan = DirichletHardyPlan::new(&chi, BITS)?;
    let t = f(11.25);
    let pair = || {
        plan.checked_value_and_derivative(black_box(&t), Nearest)
            .unwrap()
    };
    assert_eq!(
        pair(),
        (
            plan.checked_value(&t, Nearest)?,
            plan.checked_derivative(&t, Nearest)?
        )
    );
    measure("quartic Hardy Z and derivative, 128 bits", pair);

    let high = Float::from_f64(1023.875, 24, Nearest);
    let short = DirichletHardyPlan::new(&chi, 53)?;
    let high_pair = || {
        short
            .checked_value_and_derivative(black_box(&high), Nearest)
            .unwrap()
    };
    let (v, d) = plan.checked_value_and_derivative(&high, Nearest)?;
    assert_eq!(high_pair(), (v.round(53, Nearest), d.round(53, Nearest)));
    measure(
        "quartic Hardy Z and derivative near 1024, 53 bits",
        high_pair,
    );

    let tol = f(1.).ldexp(-112);
    let span = Interval::new(f(0.), f(30.), BITS);
    let isolate = || ZetaZeroTable::isolate(black_box(&span), &tol, 1024).unwrap();
    let mut z = isolate();
    assert_eq!(z.ordinates().len(), 3);
    assert!(z.certify_through(&f(30.), 512)?);
    measure(
        "isolate zeta zeros to height 30, 112 fractional bits",
        isolate,
    );

    let first = &z.ordinates()[0];
    let count = || {
        (
            zeta_zero_count(black_box(first.lower()), 512).unwrap(),
            zeta_zero_count(black_box(first.upper()), 512).unwrap(),
        )
    };
    assert_eq!(count(), (0, 1));
    measure("zeta strip counts at both ends of the first bracket", count);

    let mut d =
        DirichletZeroTable::isolate(&chi, &Interval::new(f(-10.), f(10.), BITS), &tol, 1024)?;
    assert_eq!(d.ordinates().len(), 4);
    assert!(d.certify_through(&f(10.), 512)?);
    let reload = || DirichletZeroTable::from_brackets(&chi, black_box(d.ordinates())).unwrap();
    assert_eq!(reload().ordinates().len(), 4);
    measure("verify four saved quartic brackets", reload);

    let kernel = WeilKernel::new(3, 1)?;
    let real = || kernel.compare_powers(black_box(&z), 4096, 16).unwrap();
    let complex = || {
        kernel
            .compare_character_powers(black_box(&d), 4096, 16)
            .unwrap()
    };
    for terms in real() {
        terms.intersection()?;
    }
    for terms in complex() {
        terms.intersection()?;
    }
    measure("zeta explicit formula, 16 powers, N=4096", real);
    measure("quartic explicit formula, 16 powers, N=4096", complex);
    Ok(())
}

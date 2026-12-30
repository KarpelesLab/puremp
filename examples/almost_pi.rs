//! Eight enclosures of π, each certifying all 3141 places after the point.
//! Run with `cargo run --release --example almost_pi`. The digits go
//! to stdout and the per-method timings go to stderr.
//! See docs/almost_pi.md for the identities, proofs and shared code.
use puremp::{
    Float, Int, Interval, Result, RoundingMode,
    RoundingMode::{Nearest, TowardNegative as Down, TowardPositive as Up},
    pi::verify_machin,
};
use std::time::Instant;

const PLACES: u64 = 3141;
const BITS: u64 = 10_500;

fn integer(n: u64) -> Interval {
    Interval::point(Float::from_int(&Int::from(n), BITS, Nearest))
}

// Start at n=2 and double the number of sides each step. Write
// c_n = cos(π/n), P_n = c_4 c_8 … c_n. Inscribed and circumscribed
// semiperimeters bracket π between 2/P_n and 2/(P_n c_n).
fn polygon() -> Interval {
    let steps = BITS.div_ceil(2);
    let unit = Int::ONE.mul_2k(BITS);
    let mut c = Int::ZERO;
    let mut p = unit.clone();
    for _ in 0..steps {
        // Fixed-point lower bounds with one integer square root per
        // step. The cosine error stays below 2 units by contraction,
        // so the product error increases by at most 3 units per step.
        c = unit.add(&c).mul_2k(BITS - 1).isqrt();
        p = p.mul(&c).div_2k_trunc(BITS);
    }
    let fixed = |x: &Int, mode| Float::from_int_exp(x, -(BITS as i64), BITS, mode);
    let product = Interval::new(fixed(&p, Down), fixed(&p.add_u64(3 * steps), Up), BITS);
    let inner = integer(2).div(&product);
    let outer = inner.upper().div(&fixed(&c, Down), BITS, Up);
    Interval::new(inner.lower().clone(), outer, BITS)
}

// Gauss–Legendre. The AGM limit M is in [b_n, a_n]. The correction
// c_n = (a_n−b_n)/2 satisfies c_{n+1} ≤ c_n/2, so the whole omitted
// tail of Σ 2^j c_j² is bounded by 2^(n+1) c_n².
fn agm() -> Interval {
    let half = integer(1).div(&integer(2));
    let mut a = integer(1);
    let mut b = half.sqrt();
    let mut t = half.square();
    let n = BITS.ilog2() + 2;
    for j in 0..n {
        let c = a.sub(&b).mul(&half);
        t = t.sub(&integer(1 << j).mul(&c.square()));
        (a, b) = (a.add(&b).mul(&half), a.mul(&b).sqrt());
    }
    let c = a.sub(&b).mul(&half);
    let tail = integer(1 << (n + 1)).mul(&c.square());
    let limit = Interval::new(b.lower().clone(), a.upper().clone(), BITS);
    let denominator = Interval::new(t.sub(&tail).lower().clone(), t.upper().clone(), BITS);
    limit.square().div(&denominator)
}

// Binary splitting for positive series. On [lo,hi), P/Q gives
// t_hi/t_lo and T/Q gives (t_lo + … + t_{hi−1})/t_lo.
type Ratio = fn(u128) -> (u128, u128);

fn split(lo: u64, hi: u64, ratio: Ratio) -> (Int, Int, Int) {
    if hi - lo == 1 {
        let (p, q) = ratio(lo.into());
        let q = Int::from_u128(q);
        return (Int::from_u128(p), q.clone(), q);
    }
    let mid = (lo + hi) / 2;
    let (a, b, s) = split(lo, mid, ratio);
    let (c, d, t) = split(mid, hi, ratio);
    (a.mul(&c), b.mul(&d), s.mul(&d).add(&a.mul(&t)))
}

// Each caller supplies t_0 = 1 and ratios t_{k+1}/t_k ≤ 1/2 for
// every k ≥ n. Hence the remaining terms sum to at most 2 t_n.
fn series(n: u64, ratio: Ratio) -> Interval {
    let (p, q, t) = split(0, n, ratio);
    let numerator = Interval::new(
        Float::from_int(&t, BITS, Down),
        Float::from_int(&t.add(&p.mul_2k(1)), BITS, Up),
        BITS,
    );
    let denominator = Interval::new(
        Float::from_int(&q, BITS, Down),
        Float::from_int(&q, BITS, Up),
        BITS,
    );
    numerator.div(&denominator)
}

// Ramanujan's reciprocal series. The ratio is bounded by
// 4^4 · 25 / 396^4 < 2^−21. The first term is 1103.
fn ramanujan() -> Interval {
    let sum = series(BITS.div_ceil(21), |k| {
        let a = 1103 + 26390 * k;
        let p = (4 * k + 1) * (4 * k + 2) * (4 * k + 3) * (4 * k + 4) * (a + 26390);
        let q = (k + 1).pow(4) * 396u128.pow(4) * a;
        (p, q)
    });
    integer(9801).div(&integer(2 * 1103).mul(&integer(2).sqrt()).mul(&sum))
}

// Euler transform of L(1,χ₋₄) = ∫₀¹ dx/(1+x²). Expand in powers
// of (1−x²)/2 and integrate each term. The first term is 1/2.
fn character() -> Interval {
    integer(2).mul(&series(BITS, |k| (k + 1, 2 * k + 3)))
}

// Euler's evaluation ζ(2) = π²/6. Positive arguments of checked_zeta
// use a Chebyshev approximation to the alternating zeta series.
fn zeta() -> Result<Interval> {
    Ok(integer(6).mul(&integer(2).checked_zeta()?).sqrt())
}

// Γ(1/2)². Integrate t^(−1/2) e^(−t) up to A using the positive
// series for e^(A−t). The integral from A to infinity is bounded
// by e^(−A)/√A. For k ≥ 3A the series ratio is below 1/3.
fn gamma() -> Result<Interval> {
    let sum = series(3 * BITS, |k| (2 * u128::from(BITS), 2 * k + 3));
    let a = integer(BITS);
    let root = a.sqrt();
    let exp = a.neg().checked_exp()?;
    let integral = integer(2).mul(&root).mul(&exp).mul(&sum);
    let tail = exp.div(&root);
    let upper = integral.upper().add(tail.upper(), BITS, Up);
    Ok(Interval::new(integral.lower().clone(), upper, BITS).square())
}

// The two dedicated algorithms bypass the π table. Request the two
// directed roundings separately, with a winding check for Machin.
fn directed(f: fn(u64, RoundingMode) -> Result<Float>) -> Result<Interval> {
    Ok(Interval::new(f(BITS, Down)?, f(BITS, Up)?, BITS))
}

fn machin() -> Result<Interval> {
    assert!(verify_machin(&[5, 239], &[1, -4, 1].map(Int::from))?);
    directed(Float::checked_pi_machin)
}

fn scaled_floor(x: &Float, scale: &Int) -> Int {
    let r = x.to_rational().expect("finite bound");
    r.numerator().mul(scale).div_floor(r.denominator())
}

type Method = (&'static str, fn() -> Result<Interval>);

fn certified_digits() -> Result<String> {
    let methods: [Method; 8] = [
        ("Polygon doubling", || Ok(polygon())),
        ("Gauss–Legendre", || Ok(agm())),
        ("Ramanujan", || Ok(ramanujan())),
        ("L(1, χ₋₄)", || Ok(character())),
        ("Γ(1/2)²", gamma),
        ("ζ(2)", zeta),
        ("Machin", machin),
        ("Chudnovsky", || directed(Float::checked_pi_chudnovsky)),
    ];
    let scale = Int::pow10(PLACES);
    let mut common: Option<Interval> = None;
    eprintln!("Certifying {PLACES} places with {BITS} working bits");
    eprintln!("{:<20} {:<14} Time", "Method", "Width bound");
    for (name, method) in methods {
        let start = Instant::now();
        let enclosure = method()?;
        let elapsed = start.elapsed();
        let lo = scaled_floor(enclosure.lower(), &scale);
        let hi = scaled_floor(enclosure.upper(), &scale);
        assert!(lo == hi, "{name} did not certify the last digit");
        let width = enclosure.width();
        common = Some(match common {
            None => enclosure,
            Some(previous) => previous
                .intersect(&enclosure)
                .expect("inconsistent enclosures"),
        });
        let bound = width.exponent().unwrap() + width.precision() as i64;
        eprintln!("{name:<20} {:<14} {elapsed:.3?}", format!("< 2^{bound}"));
    }
    let mut digits = scaled_floor(common.unwrap().lower(), &scale).to_string();
    assert_eq!(digits.len(), PLACES as usize + 1);
    digits.insert(1, '.');
    Ok(digits)
}

fn main() -> Result<()> {
    println!("{}", certified_digits()?);
    Ok(())
}

#[test]
fn all_eight_certificates_match_the_decimal_api() {
    assert_eq!(
        certified_digits().unwrap(),
        Float::pi_digits(PLACES as u32).unwrap()
    );
}

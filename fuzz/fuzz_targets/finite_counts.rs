#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Float, Int, Rational, RoundingMode::*, stats::Hypergeometric};

fn choose(n: u64, k: u64) -> u64 {
    if k > n {
        return 0;
    }
    (1..=k).fold(1, |v, i| v * (n + 1 - i) / i)
}

fuzz_target!(|bytes: &[u8]| {
    let &[p, marked, draws, index, bits, ref tail @ ..] = bytes else {
        return;
    };
    let n = u64::from(p % 41);
    let marked = u64::from(marked) % (n + 1);
    let draws = u64::from(draws) % (n + 1);
    let k = u64::from(index) % (draws + 2);
    let law = Hypergeometric::new(n, marked, draws).unwrap();
    let precision = 1 + u64::from(bits % 80);
    let mode = [
        Nearest,
        TowardNegative,
        TowardPositive,
        TowardZero,
        AwayFromZero,
    ][usize::from(tail.first().copied().unwrap_or(0) % 5)];
    // Sum counts directly without support reflection or recurrence.
    // With at most 40 items every intermediate fits in a u64.
    let count = |i| {
        if i > draws {
            0
        } else {
            choose(marked, i) * choose(n - marked, draws - i)
        }
    };
    let total = choose(n, draws);
    let cumulative = (0..=k).map(count).sum::<u64>();
    let expected = |v| {
        Float::from_rational(
            &Rational::new(Int::from(v), Int::from(total)),
            precision,
            mode,
        )
    };
    assert_eq!(
        law.checked_pmf(k, precision, mode).unwrap(),
        expected(count(k))
    );
    assert_eq!(
        law.checked_cdf(k, precision, mode).unwrap(),
        expected(cumulative)
    );
    assert_eq!(
        law.checked_sf(k, precision, mode).unwrap(),
        expected(total - cumulative)
    );
});

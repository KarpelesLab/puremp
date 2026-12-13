#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Float, Int, RoundingMode::*};
use std::cmp::Ordering;

// Place the exact sum just below, on, or just above a midpoint. The two
// adjacent output significands are q and q+1, even across a binade boundary.
fuzz_target!(|bytes: &[u8]| {
    let &[bits, flags, gap, ref tail @ ..] = bytes else {
        return;
    };
    let p = 1 + u64::from(bits);
    let sign = flags & 1 != 0;
    let delta = i64::from((flags >> 1) % 3) - 1;
    let shift = i64::from(tail.first().copied().unwrap_or(0) as i8);
    let mut q = Int::ONE;
    for i in 0..p - 1 {
        let b = tail.get(i as usize / 8).copied().unwrap_or(0);
        let bit = if flags & 8 != 0 {
            1
        } else {
            (b >> (i % 8)) & 1
        };
        q = q.mul_u64(2).add_u64(u64::from(bit));
    }
    let signed = |x: Int| if sign { x.neg() } else { x };
    let center = Float::from_int_exp(&signed(q.mul_u64(2).add_u64(1)), shift - 1, p + 1, Nearest);
    let eps = Float::from_int_exp(
        &signed(Int::from(delta)),
        shift - 2 - i64::from(gap),
        1,
        Nearest,
    );
    let exact = center.add(&eps, p + 2 + u64::from(gap), Nearest);
    for mode in [
        Nearest,
        TowardZero,
        TowardPositive,
        TowardNegative,
        AwayFromZero,
    ] {
        let up = match mode {
            Nearest => delta > 0 || delta == 0 && q.is_odd(),
            TowardZero => false,
            TowardPositive => !sign,
            TowardNegative => sign,
            AwayFromZero => true,
        };
        let expected = Float::from_int_exp(&signed(q.add_u64(u64::from(up))), shift, p, Nearest);
        let direction = if up != sign {
            Ordering::Greater
        } else {
            Ordering::Less
        };
        let got = center.add_ternary(&eps, p, mode);
        assert_eq!(got, (expected, direction));
        assert_eq!(got, center.sub_ternary(&eps.neg(), p, mode));
        assert_eq!(got, exact.round_ternary(p, mode));
    }
});

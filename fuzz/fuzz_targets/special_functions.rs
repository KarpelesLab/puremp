#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{Float, Int, Rational, RoundingMode::*};

fuzz_target!(|bytes: &[u8]| {
    let &[kind, bits, arg, ref data @ ..] = bytes else {
        return;
    };
    let p = u64::from(bits % 64) + 1;
    let shape = |i| {
        let n = 1 + data.get(i).copied().unwrap_or(0) % 6;
        Float::from_int(&Int::from(u64::from(n)), 8, Nearest)
    };
    let (a, b) = (shape(0), shape(1));
    let dyadic = |e| Float::from_int_exp(&Int::from(u64::from(arg)), e, 8, Nearest);

    // Complementary values are rounded separately. Test their enclosures
    // in exact rational arithmetic so no rounding in the sum can hide a gap.
    let tails = |m| match kind % 3 {
        0 => {
            let x = dyadic(-6);
            (x.checked_erf(p, m), x.checked_erfc(p, m))
        }
        1 => {
            let x = dyadic(-4);
            (a.checked_gamma_p(&x, p, m), a.checked_gamma_q(&x, p, m))
        }
        _ => {
            let x = dyadic(-8);
            (
                a.checked_regularized_beta(&b, &x, p, m),
                a.checked_regularized_beta_complement(&b, &x, p, m),
            )
        }
    };
    let (l, r) = tails(TowardNegative);
    let (u, v) = tails(TowardPositive);
    let (l, r, u, v) = (l.unwrap(), r.unwrap(), u.unwrap(), v.unwrap());
    for (lo, hi) in [(&l, &u), (&r, &v)] {
        assert_eq!(lo.precision(), p);
        assert_eq!(hi.precision(), p);
        assert!(lo >= &Float::zero(p) && hi <= &Float::from_int(&Int::ONE, p, Nearest));
        assert!(lo == hi || lo.next_up() == *hi);
    }
    let q = |x: Float| x.to_rational().unwrap();
    assert!(q(l).add(&q(r)) <= Rational::ONE);
    assert!(q(u).add(&q(v)) >= Rational::ONE);
});

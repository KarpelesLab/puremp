//! Compare continued fractions against exhaustive nearest-fraction searches.
#![cfg(feature = "rational")]

use puremp::{Int, Rational};

#[test]
fn exhaustive_including_midpoints_and_negative_inputs() {
    for q in 1i64..=43 {
        for p in -2 * q..=2 * q {
            let r = Rational::new(p.into(), q.into());
            let (mut n, mut d) = (0, 1);
            for k in 1..=q {
                let floor = (p * k).div_euclid(q);
                for h in [floor, floor + 1] {
                    if (k == 1 && h == floor)
                        || (p * k - q * h).abs() * d < (p * d - q * n).abs() * k
                    {
                        n = h;
                        d = k;
                    }
                }
                let a = r.approximate(&Int::from(k));
                assert_eq!(
                    (a.numerator().to_i64(), a.denominator().to_i64()),
                    (Some(n), Some(d)),
                    "{p}/{q} at {k}"
                );
            }
        }
    }
}

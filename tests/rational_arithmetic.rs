//! Arithmetic on reduced fractions, checked against unreduced integer formulas.
#![cfg(feature = "rational")]

use puremp::{Error, Int, Rational};

#[test]
fn powers_and_reciprocals_remain_canonical() {
    let wide = Int::ONE.mul_2k(257).add(&Int::from(3));
    for x in [
        Rational::ZERO,
        Rational::MINUS_ONE,
        Rational::from(-12),
        Rational::new(Int::from(-7), Int::from(11)),
        Rational::new(wide.neg(), Int::from(3)),
        Rational::new(wide.clone(), wide.add(&Int::ONE)),
    ] {
        let (n, d) = (x.numerator(), x.denominator());
        assert_eq!(x.square(), Rational::new(n.square(), d.square()));
        assert_eq!(x.mul(&x), x.square());
        assert_eq!(-x.clone(), x.neg());
        for e in [0, 1, 2, 3, 10] {
            let a = n.pow(e);
            let b = d.pow(e);
            assert_eq!(x.pow(e as i32), Rational::new(a.clone(), b.clone()));
            if e > 0 {
                assert_eq!(
                    x.checked_pow(-(e as i32)),
                    Rational::checked_new(b, a).ok_or(Error::DivisionByZero)
                );
            }
        }
        assert_eq!(x.checked_recip(), x.checked_pow(-1));
    }
    assert_eq!(Rational::MINUS_ONE.pow(i32::MIN), Rational::ONE);
}

#[test]
fn shared_and_coprime_denominators() {
    let g = Int::ONE.mul_2k(384).sub(&Int::ONE);
    let a = Rational::new(Int::from(-8), g.clone());
    let b = Rational::new(Int::from(2), g.clone());
    let c = Rational::new(g.add(&Int::ONE), g.mul(&Int::from(11)));
    let d = Rational::new(g.clone(), g.add(&Int::from(2)));
    let values = [
        a.clone(),
        a.neg(),
        b,
        c,
        d,
        Rational::from(-3),
        Rational::ZERO,
    ];
    check_pairs(&values);
}

#[test]
fn single_word_denominators_retain_high_bits_and_cancel_exactly() {
    let m = Int::from_u64(u64::MAX);
    let x = Rational::new(m.clone(), m.sub_u64(1));
    let y = x.recip();
    // Both cross-products fit in u128 but their sum needs one more bit.
    assert_eq!(x.add(&y).numerator().bit_len(), 129);
    assert_eq!(x.mul(&y), Rational::ONE);
    let z = Rational::new(m.sub_u64(2), m.clone());
    // The numerator before reduction is 2m − 3, with gcd(2m − 3, m) = 3.
    assert_eq!(y.add(&z).denominator(), &m.div_exact(&Int::from(3)));
    check_pairs(&[
        x.clone(),
        x.neg(),
        y,
        z,
        Rational::new(m.clone(), Int::ONE.mul_2k(63)),
        Rational::new(m.sub_u64(1), Int::from(15)),
        Rational::new(m.sub_u64(2), Int::from(21)),
        Rational::new(Int::from(-65520), Int::from(691)),
        // Two-limb coefficients can either fit or overflow after scaling.
        Rational::new(Int::MINUS_ONE.mul_2k(100), Int::from(691)),
        Rational::new(Int::from_u128(u128::MAX), Int::from(2)),
        Rational::from(m),
        Rational::MINUS_ONE,
        Rational::ZERO,
    ]);
}

#[test]
fn wide_numerators_cancel_against_word_denominators() {
    for k in [63, 95, 125, 129, 257] {
        // Both cross factors cancel and the denominators share a factor.
        let hi = Int::ONE.mul_2k(k);
        let x = Rational::new(hi.mul_u64(7), Int::from(15));
        let y = Rational::new(Int::MINUS_ONE.mul_2k(37).mul_u64(5), Int::from(21));
        assert_eq!(x.mul(&y), Rational::new(-hi.mul_2k(37), Int::from(9)));
        check_pairs(&[x.clone(), x.neg(), y, Rational::new(hi, Int::from(15))]);
    }

    // The product of the denominators and the complete common divisor
    // both reach u64::MAX. A slightly larger denominator needs Int again.
    let b = (1u64 << 32) - 1;
    let d = (1u64 << 32) + 1;
    let x = Rational::new(Int::from_u64(d).mul_2k(65), Int::from_u64(b));
    let y = Rational::new(Int::from_u64(b).mul_2k(70), Int::from_u64(d));
    assert_eq!(x.mul(&y), Rational::power_of_two(135));
    check_pairs(&[
        x,
        y,
        Rational::new(Int::ONE.mul_2k(90), Int::from_u64(d + 2)),
        Rational::new(Int::MINUS_ONE.mul_2k(95), Int::from(5)),
        Rational::new(Int::ONE.mul_2k(90), Int::from(3)),
    ]);
}

#[test]
fn short_magnitudes_and_small_divisors_near_the_folding_limits() {
    for limbs in 2..=6 {
        // All high words set. The numerator is coprime with 3.
        let n = Int::ONE.mul_2k(64 * limbs).sub_u64(2);
        let x = Rational::new(n.clone(), Int::from(3));
        for d in [(1u64 << 31) - 1, 1 << 31, (1 << 31) + 1, 691 * 3617] {
            let y = Rational::new(Int::ONE, Int::from(d));
            let z = Rational::new(n.neg(), Int::from(d));
            check_pairs(&[x.clone(), y, z]);
        }
    }
}

#[test]
fn powers_of_two_across_limb_boundaries() {
    for scale in [63, 64, 65, 127, 128, 257] {
        let d = Int::ONE.mul_2k(scale);
        let x = Rational::new(d.add_u64(1), d.clone());
        let y = Rational::new(d.sub_u64(1), d.clone());
        assert_eq!(x.add(&y), Rational::from(2));
        check_pairs(&[
            x.clone(),
            x.neg(),
            y,
            Rational::new(Int::from(-3), Int::from(8)),
            Rational::new(Int::from(9), d.mul_2k(1)),
            // A high power-of-two limb is insufficient if low limbs are set.
            Rational::new(Int::ONE, d.add_u64(2)),
            Rational::MINUS_ONE,
            Rational::from(-6),
            Rational::from(d),
        ]);
    }
}

fn check_pairs(values: &[Rational]) {
    for x in values {
        for y in values {
            let (a, b, c, d) = (
                x.numerator(),
                x.denominator(),
                y.numerator(),
                y.denominator(),
            );
            let (ad, bc) = (a.mul(d), b.mul(c));
            assert_eq!(x.cmp(y), ad.cmp(&bc));
            assert_eq!(x.add(y), Rational::new(ad.add(&bc), b.mul(d)));
            assert_eq!(x.sub(y), Rational::new(ad.sub(&bc), b.mul(d)));
            assert_eq!(x.mul(y), Rational::new(a.mul(c), b.mul(d)));
            assert_eq!(
                x.checked_div(y),
                Rational::checked_new(ad, bc).ok_or(Error::DivisionByZero)
            );
        }
    }
}

#[test]
fn workspace_handles_cancellation_and_zero_division() {
    let mut scratch = puremp::RationalScratch::new();
    let mut out = Rational::ZERO;
    for bits in [2049, 1, 127, 64, 1024, 63, 4096, 65] {
        let g = Int::ONE.mul_2k(bits);
        let x = Rational::new(g.add(&Int::ONE), g.clone());
        let y = Rational::new(g.sub(&Int::ONE), g.clone());
        scratch.add_into(&mut out, &x, &y);
        assert_eq!(out, Rational::from(2));
        scratch.sub_into(&mut out, &x, &x);
        assert_eq!(out, Rational::ZERO);
        scratch.add_into(&mut out, &x, &x.neg());
        assert_eq!(out, Rational::ZERO);
        scratch.mul_into(&mut out, &x, &x.recip().neg());
        assert_eq!(out, Rational::MINUS_ONE);
        scratch.mul_into(&mut out, &x, &x);
        assert_eq!(out, x.square());
        assert_eq!(
            scratch.div_into(&mut out, &y, &Rational::ZERO),
            Err(Error::DivisionByZero)
        );
        assert_eq!(out, x.square());
        scratch.div_into(&mut out, &x, &x.neg()).unwrap();
        assert_eq!(out, Rational::MINUS_ONE);
        scratch.release();
        assert_eq!(out, Rational::MINUS_ONE);
    }
}

#[test]
fn workspace_sums_and_dots_overwrite_outputs_and_handle_cancellation() {
    let mut scratch = puremp::RationalScratch::new();
    let mut out = Rational::MINUS_ONE;
    let n = Int::ONE.mul_2k(1025);
    let a = Rational::new(n.add(&Int::ONE), n.clone());
    let b = Rational::new(n.sub(&Int::ONE), n);
    let xs = [Rational::ZERO, a.clone(), a.neg(), b.clone(), Rational::ONE];
    let ys = [a, b.clone(), b, Rational::ZERO, Rational::MINUS_ONE];

    for len in [5, 0, 4, 2, 1, 3, 5] {
        let (x, y) = (&xs[..len], &ys[..len]);
        scratch.sum_into(&mut out, x);
        assert_eq!(out, x.iter().sum::<Rational>());
        for z in [x, y] {
            let expected = x.iter().zip(z).map(|(u, v)| u * v).sum::<Rational>();
            scratch.dot_into(&mut out, x, z).unwrap();
            assert_eq!(out, expected);
        }
    }
    assert_eq!(out, Rational::MINUS_ONE);
    for (x, y) in [(&xs[..], &ys[..4]), (&xs[..0], &ys[..])] {
        assert_eq!(scratch.dot_into(&mut out, x, y), Err(Error::Domain));
        assert_eq!(out, Rational::MINUS_ONE);
    }
}

#[test]
fn rounding_uses_exact_remainders_even_for_wide_quotients() {
    for k in [
        Int::ZERO,
        Int::ONE,
        Int::ONE.mul_2k(200),
        Int::ONE.mul_2k(257).add(&Int::ONE),
    ] {
        let next = k.add(&Int::ONE);
        let d = Int::ONE.mul_2k(193);
        let half = d.div_2k_trunc(1);
        for r in [
            Int::ZERO,
            Int::ONE,
            half.sub(&Int::ONE),
            half.clone(),
            half.add(&Int::ONE),
        ] {
            let x = Rational::new(k.mul(&d).add(&r), d.clone());
            let ceil = if r.is_zero() { &k } else { &next };
            let nearest = if r < half || (r == half && k.is_even()) {
                &k
            } else {
                &next
            };
            assert_eq!(x.floor(), k);
            assert_eq!(x.ceil(), *ceil);
            assert_eq!(x.trunc(), k);
            assert_eq!(x.round(), *nearest);
            assert_eq!(x.neg().floor(), ceil.neg());
            assert_eq!(x.neg().ceil(), k.neg());
            assert_eq!(x.neg().trunc(), k.neg());
            assert_eq!(x.neg().round(), nearest.neg());
        }
    }
}

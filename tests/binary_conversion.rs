//! Rounding and range boundaries when crossing the native floating-point formats.
#![cfg(feature = "int")]

use puremp::{Int, Nat};

#[test]
fn integer_conversion_is_unbounded_and_truncates_toward_zero() {
    for x in [0.0, -0.0, -0.75, -1.99, 1.99, f64::from_bits(1)] {
        assert_eq!(Int::from_f64(x), Some(Int::from(x as i64)));
    }
    assert_eq!(Nat::from_f32(-0.75), Some(Nat::zero()));
    assert!(Nat::from_f64(-1.0).is_none());
    assert!(Int::from_f64(f64::INFINITY).is_none());
    assert!(Nat::from_f32(f32::NAN).is_none());
    let max = Int::ONE.mul_2k(1024).sub(&Int::ONE.mul_2k(971));
    assert_eq!(Int::from_f64(-f64::MAX), Some(max.neg()));
    assert_eq!(Nat::from_f64(f64::MAX), Some(max.into_magnitude()));

    // One unit above the midpoint. Rounding through f64 would lose that unit.
    let n = (1u128 << 120) + (1u128 << 96) + 1;
    assert_eq!(Int::from_u128(n).to_f32(), n as f32);
    assert_eq!(Nat::from_u128(n).to_f32(), n as f32);
    assert_ne!(n as f64 as f32, n as f32);
    assert_eq!(Nat::one().shr(1 << 38), Nat::zero());
}

#[cfg(feature = "rational")]
#[test]
fn ratio_rounds_once_even_when_neither_operand_fits() {
    use puremp::Rational;
    let d = Int::ONE.mul_2k(4096).add(&Int::ONE);
    let ratio = Rational::new(d.sub(&Int::ONE), d.clone());
    assert_eq!(ratio.to_f64(), 1.0);
    assert_eq!(ratio.to_f32(), 1.0);
    for p in [24, 53] {
        let den = d.mul_2k(p);
        let midpoint = den.add(&d);
        for delta in [-1, 0, 1] {
            let r = Rational::new(midpoint.add(&Int::from(delta)), den.clone());
            if p == 53 {
                let expected = if delta > 0 { 1.0f64.next_up() } else { 1.0 };
                assert_eq!(r.to_f64(), expected);
                assert_eq!(r.neg().to_f64(), -expected);
            } else {
                let expected = if delta > 0 { 1.0f32.next_up() } else { 1.0 };
                assert_eq!(r.to_f32(), expected);
                assert_eq!(r.neg().to_f32(), -expected);
            }
        }
    }
    // Halfway to the smallest subnormal, and one denominator unit either side.
    for delta in [-1, 0, 1] {
        let den = Int::ONE.mul_2k(1075).add(&Int::from(delta));
        let r = Rational::new(Int::MINUS_ONE, den);
        assert_eq!(r.to_f64().to_bits(), (1u64 << 63) | u64::from(delta < 0));
    }
    let overflow = Int::ONE.mul_2k(1024).sub(&Int::ONE.mul_2k(970));
    let below = Rational::new(overflow.mul_u64(3).sub(&Int::ONE), Int::from(3));
    assert_eq!(below.to_f64(), f64::MAX);
    assert_eq!(Rational::from_integer(overflow).to_f64(), f64::INFINITY);
}

#[cfg(feature = "rational")]
#[test]
fn exact_native_rationals_round_trip_all_exponent_fields() {
    use puremp::Rational;
    assert!(Rational::from_f64(f64::NAN).is_none());
    assert!(Rational::from_f32(f32::NEG_INFINITY).is_none());
    assert_eq!(Rational::from_f64(-0.0), Some(Rational::ZERO));
    for field in 0..2047 {
        let x = f64::from_bits((field << 52) | 0x000a_1234_5678_9abc);
        let r = Rational::from_f64(-x).unwrap();
        assert_eq!(r.to_f64().to_bits(), (-x).to_bits());
        assert_eq!(r.to_f32().to_bits(), (-x as f32).to_bits());
    }
}

#[cfg(feature = "num-traits")]
#[test]
fn primitive_traits_preserve_range_and_precision() {
    use num_traits::{FromPrimitive, Num, ToPrimitive};
    use puremp::Rational;
    for n in [0, u64::MAX as u128, 1 << 80, u128::MAX] {
        let i: Int = FromPrimitive::from_u128(n).unwrap();
        let a: Nat = FromPrimitive::from_u128(n).unwrap();
        let r: Rational = FromPrimitive::from_u128(n).unwrap();
        assert_eq!(ToPrimitive::to_u128(&i), Some(n));
        assert_eq!(ToPrimitive::to_u128(&a), Some(n));
        assert_eq!(ToPrimitive::to_u128(&r), Some(n));
    }
    assert_eq!(
        ToPrimitive::to_i128(&Int::from_i128(i128::MIN)),
        Some(i128::MIN)
    );
    let n: Int = FromPrimitive::from_f64(-f64::MAX).unwrap();
    assert_eq!(n.to_f64(), -f64::MAX);
    let r: Rational = FromPrimitive::from_f32(-3.5).unwrap();
    assert_eq!(<Rational as Num>::from_str_radix("-11.1", 2), Ok(r.clone()));
    assert_eq!(ToPrimitive::to_i64(&r), Some(-3));
    assert_eq!(r.to_i64(), None);
    assert_eq!(ToPrimitive::to_f32(&r), Some(-3.5));
    assert!(<Nat as FromPrimitive>::from_i128(-1).is_none());
}

//! Fixed binary vectors, bounded decoding and malformed inputs.
#![cfg(feature = "wire")]
use puremp::{Error, Int, Limits, ModInt, Nat, Wire};

fn roundtrip<T: Wire>(value: &T) {
    let bytes = value.to_wire_bytes();
    assert_eq!(T::from_wire_bytes(&bytes).unwrap().to_wire_bytes(), bytes);
    for n in 0..bytes.len().min(96) {
        assert!(T::from_wire_bytes(&bytes[..n]).is_err());
    }
    let mut framed = vec![3, 2, 1];
    value.write_wire(&mut framed);
    assert_eq!(&framed[3..], bytes);
    framed.push(0);
    assert!(T::from_wire_bytes(&framed[3..]).is_err());
}

#[test]
fn typed_messages() {
    assert_eq!(Int::from(-257).to_wire_bytes(), [80, 77, 1, 2, 5, 1, 1]);
    assert_eq!(Int::ZERO.to_wire_bytes(), [80, 77, 1, 2, 0]);
    assert_eq!(Nat::from_u64(256).to_wire_bytes(), [80, 77, 1, 1, 2, 0, 1]);
    for n in [0, 1, 7, 8, 63, 64, 65, 126, 127, 128, 512, 8192] {
        let x = Int::ONE.mul_2k(n);
        for i in [&x, &x.neg(), &x.sub_u64(1)] {
            roundtrip(i);
            roundtrip(i.magnitude_ref().as_ref());
        }
    }
    let residue = ModInt::new(Int::from(-9), Int::from(14));
    roundtrip(&residue);
    assert_eq!(
        ModInt::from_wire_bytes(&residue.to_wire_bytes())
            .unwrap()
            .to_int(),
        Int::from(5)
    );
    assert!(Int::from_wire_bytes(&Nat::one().to_wire_bytes()).is_err());
    assert!(ModInt::from_wire_bytes(&[80, 77, 1, 6, 1, 7, 1, 7]).is_err());
}

#[test]
fn malformed_and_bounded() {
    for payload in [
        vec![1],
        vec![2, 0],
        vec![4, 2, 0],
        vec![128, 0],
        vec![255; 11],
        vec![130, 0, 1],
    ] {
        let mut data = vec![80, 77, 1, 2];
        data.extend(payload);
        assert!(Int::from_wire_bytes(&data).is_err());
    }
    assert!(Int::from_wire_bytes(&[80, 77, 2, 2, 0]).is_err());
    let bytes = Int::from(-257).to_wire_bytes();
    assert_eq!(
        Int::from_wire_bytes_with_limits(&bytes, &Limits::new(6, 9, 100)),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Int::from_wire_bytes_with_limits(&bytes, &Limits::new(7, 8, 100)),
        Err(Error::ResourceLimit)
    );
    assert_eq!(
        Int::from_wire_bytes_with_limits(&bytes, &Limits::new(7, 9, 100)),
        Ok(Int::from(-257))
    );
}

#[test]
#[cfg(feature = "rational")]
fn fractions() {
    use puremp::Rational;
    roundtrip(&Rational::ZERO);
    let x = Rational::new(Int::from(-2), Int::from(3));
    assert_eq!(x.to_wire_bytes(), [80, 77, 1, 3, 3, 2, 1, 3]);
    assert_eq!(Rational::from_wire_bytes(&x.to_wire_bytes()), Ok(x));
    for d in [0, 2, 4] {
        assert!(Rational::from_wire_bytes(&[80, 77, 1, 3, 2, 2, 1, d]).is_err());
    }
}

#[test]
#[cfg(feature = "decimal")]
fn scaled_decimal() {
    use puremp::Decimal;
    for exp in [i64::MIN, -1024, -2, 0, 2, i64::MAX] {
        for n in [0, 150, -150] {
            let d = Decimal::new(n.into(), exp);
            roundtrip(&d);
            assert_eq!(
                Decimal::from_wire_bytes(&d.to_wire_bytes())
                    .unwrap()
                    .exponent(),
                exp
            );
        }
    }
    assert_eq!(
        Decimal::new(150.into(), -2).to_wire_bytes(),
        [80, 77, 1, 4, 2, 150, 3]
    );
    assert!(
        Decimal::from_wire_bytes_with_limits(
            &Decimal::new(Int::ONE, -4).to_wire_bytes(),
            &Limits::new(30, 50, 3)
        )
        .is_err()
    );
}

#[test]
#[cfg(feature = "float")]
fn binary_precision_sign_and_class() {
    use puremp::{Float, RoundingMode::Nearest};
    for x in [
        Float::neg_zero(53),
        Float::zero(2),
        Float::infinity(1234),
        Float::neg_infinity(7),
        Float::nan(24),
        Float::pi(800, Nearest),
        Float::from_int_exp(&Int::MINUS_ONE, i64::MIN, 1, Nearest),
        Float::from_int_exp(&Int::ONE, i64::MAX, 1, Nearest),
    ] {
        roundtrip(&x);
        let b = x.to_wire_bytes();
        assert_eq!(
            Float::from_wire_bytes(&b).unwrap().to_exact_string(),
            x.to_exact_string()
        );
        assert!(
            Float::from_wire_bytes_with_limits(
                &b,
                &Limits::new(b.len(), u64::MAX, x.precision() - 1)
            )
            .is_err()
        );
    }
    assert_eq!(Float::neg_zero(53).to_wire_bytes(), [80, 77, 1, 5, 3, 53]);
    assert_eq!(
        Float::from_f64(1.25, 3, Nearest).to_wire_bytes(),
        [80, 77, 1, 5, 0, 3, 1, 5]
    );
    assert!(Float::from_wire_bytes(&[80, 77, 1, 5, 0, 0, 0]).is_err());
    assert!(Float::from_wire_bytes(&[80, 77, 1, 5, 6, 0]).is_err());
}

#[test]
#[cfg(feature = "dyadic")]
fn odd_dyadic() {
    use puremp::Dyadic;
    roundtrip(&Dyadic::new((-37).into(), -21));
    roundtrip(&Dyadic::zero());
    assert!(Dyadic::from_wire_bytes(&[80, 77, 1, 7, 2, 2, 0]).is_err());
}

#[test]
#[cfg(feature = "interval")]
fn ordered_intervals() {
    use puremp::{Float, Interval};
    let unbounded = Interval::new(Float::neg_infinity(8), Float::infinity(13), 64);
    roundtrip(&unbounded);
    assert!(Interval::from_wire_bytes(&[80, 77, 1, 8, 8, 4, 8, 2, 8]).is_err());
}

#[test]
#[cfg(all(feature = "matrix", feature = "complex"))]
fn typed_matrix() {
    use puremp::{Complex, Matrix};
    let m = Matrix::new(
        1,
        2,
        vec![
            Complex::new(Int::ONE, Int::ZERO),
            Complex::new(Int::ZERO, Int::MINUS_ONE),
        ],
    );
    roundtrip(&m);
    assert_eq!(
        Matrix::<Complex<Int>>::from_wire_bytes(&m.to_wire_bytes()).unwrap(),
        m
    );
    assert!(Matrix::<Int>::from_wire_bytes(&m.to_wire_bytes()).is_err());
    roundtrip(&Matrix::<Nat>::new(0, 7, vec![]));
    let mut corrupt = vec![80, 77, 1, 17, 2];
    corrupt.extend([255; 9]);
    corrupt.extend([1, 2]);
    assert!(Matrix::<Int>::from_wire_bytes(&corrupt).is_err());
    assert!(Matrix::<Int>::from_wire_bytes(&[80, 77, 1, 17, 2, 127, 127]).is_err());
}

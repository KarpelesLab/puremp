//! serde round-trip tests for the extended numeric types.
#![cfg(feature = "serde")]

use puremp::Int;

fn roundtrip<T>(v: &T) -> T
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let json = serde_json::to_string(v).expect("serialize");
    serde_json::from_str(&json).expect("deserialize")
}

#[cfg(feature = "dyadic")]
#[test]
fn dyadic() {
    use puremp::Dyadic;
    let d: Dyadic = "0.375".parse().unwrap();
    assert_eq!(roundtrip(&d), d);
}

#[cfg(feature = "decimal")]
#[test]
fn decimal() {
    use puremp::Decimal;
    let d: Decimal = "1.50".parse().unwrap();
    let back: Decimal = roundtrip(&d);
    assert_eq!(back, d);
    assert_eq!(back.to_string(), "1.50"); // scale preserved
    assert_eq!(
        roundtrip(&"-2E-8".parse::<Decimal>().unwrap()).to_string(),
        "-0.00000002"
    );
}

#[cfg(feature = "rational")]
#[test]
fn inf_rational() {
    use puremp::InfRational;
    for s in ["inf", "-inf", "3/4", "-5"] {
        let v: InfRational = s.parse().unwrap();
        assert_eq!(roundtrip(&v), v);
    }
    // NaN survives structurally (NaN != NaN, so check display)
    let nan: InfRational = "nan".parse().unwrap();
    assert_eq!(roundtrip(&nan).to_string(), "NaN");
}

#[test]
fn mod_int() {
    use puremp::ModInt;
    let m = ModInt::new(Int::from(123), Int::from(1000));
    assert_eq!(roundtrip(&m), m);
}

#[cfg(feature = "complex")]
#[test]
fn complex() {
    use puremp::Complex;
    let c = Complex::new(Int::from(3), Int::from(-4));
    assert_eq!(roundtrip(&c), c);
    #[cfg(feature = "rational")]
    {
        use puremp::Rational;
        let cr = Complex::new(Rational::new(1.into(), 2.into()), Rational::from(3));
        assert_eq!(roundtrip(&cr), cr);
    }
}

#[cfg(feature = "poly")]
#[test]
fn poly() {
    use puremp::Poly;
    #[cfg(feature = "rational")]
    {
        use puremp::Rational;
        let p: Poly<Rational> = Poly::new(vec![
            Rational::from(1),
            Rational::from(-2),
            Rational::from(1),
        ]);
        assert_eq!(roundtrip(&p), p);
    }
    let pi: Poly<Int> = Poly::new(vec![Int::from(5), Int::from(0), Int::from(7)]);
    assert_eq!(roundtrip(&pi), pi);
}

#[cfg(feature = "matrix")]
#[test]
fn matrix() {
    use puremp::Matrix;
    let m = Matrix::new(
        2,
        2,
        vec![Int::from(1), Int::from(2), Int::from(3), Int::from(4)],
    );
    assert_eq!(roundtrip(&m), m);
}

#[cfg(feature = "algebraic")]
#[test]
fn algebraic_types() {
    use puremp::{Algebraic, Poly, Quadratic, Rational};
    let q = Quadratic::sqrt(Int::from(2)).add(&Quadratic::from(Int::ONE)); // 1 + √2
    assert_eq!(roundtrip(&q), q);

    // √2 as an Algebraic
    let a = Algebraic::new(
        Poly::new(vec![
            Rational::from(-2),
            Rational::from(0),
            Rational::from(1),
        ]),
        Rational::from(0),
        Rational::from(2),
    );
    assert_eq!(roundtrip(&a), a);
}

#[cfg(feature = "float")]
#[test]
fn fixed_float_and_interval() {
    use puremp::{FixedFloat, RoundingMode};
    let f = FixedFloat::from_f64(1.5, 64, RoundingMode::TowardPositive);
    let back: FixedFloat = roundtrip(&f);
    assert_eq!(back, f);
    assert_eq!(back.rounding_mode(), RoundingMode::TowardPositive);

    #[cfg(feature = "interval")]
    {
        use puremp::{Float, Interval};
        let n = RoundingMode::Nearest;
        let iv = Interval::new(Float::from_f64(1.0, 53, n), Float::from_f64(2.0, 53, n), 53);
        let bk: Interval = roundtrip(&iv);
        assert_eq!(bk.lower().to_f64(), 1.0);
        assert_eq!(bk.upper().to_f64(), 2.0);
        assert_eq!(bk.precision(), 53);
    }
}

#[cfg(feature = "padic")]
#[test]
fn padic_parts_and_precision() {
    use puremp::{Padic, Rational};
    let p = Int::from(5);
    let x = Padic::from_rational(p.clone(), 2, &Rational::new(Int::from(2), Int::from(125)));
    assert_eq!(serde_json::to_string(&x).unwrap(), r#"["5",-3,"2",-1]"#);
    let zero = x.sub(&x);
    assert_eq!(
        serde_json::to_string(&zero).unwrap(),
        r#"["5",null,"0",-1]"#
    );
    for value in [
        x,
        zero,
        Padic::new(p.clone(), 9),
        Padic::from_int(p, 10, Int::from(-75)),
    ] {
        let back = roundtrip(&value);
        // Equality alone only compares at the lower common precision.
        assert_eq!(back.prime(), value.prime());
        assert_eq!(back.valuation(), value.valuation());
        assert_eq!(back.absolute_precision(), value.absolute_precision());
        assert_eq!(back.digits(), value.digits());
    }
    // Reading compact metadata must not build a giant power of the prime.
    let text = r#"["2",0,"1",9223372036854775807]"#;
    let huge: Padic = serde_json::from_str(text).unwrap();
    assert_eq!(huge.precision(), i64::MAX);
    assert_eq!(serde_json::to_string(&huge).unwrap(), text);
}

#[cfg(feature = "padic")]
#[test]
fn padic_rejects_invalid_parts() {
    for text in [
        r#"["-5",0,"1",2]"#,
        r#"["0",null,"0",1]"#,
        r#"["1",0,"1",3]"#,
        r#"["15",0,"1",3]"#,
        r#"["3",null,"1",2]"#,
        r#"["3",0,"0",2]"#,
        r#"["3",0,"-1",2]"#,
        r#"["3",0,"6",2]"#,
        r#"["3",0,"10",2]"#,
        r#"["3",1,"1",1]"#,
        r#"["3",2,"1",-2]"#,
        r#"["2",-9223372036854775808,"1",9223372036854775807]"#,
    ] {
        assert!(
            serde_json::from_str::<puremp::Padic>(text).is_err(),
            "{text}"
        );
    }
}

#[cfg(feature = "ball")]
#[test]
fn ball_midpoint_radius() {
    use puremp::{Ball, Float, Rational};
    for value in [
        Ball::point(Float::neg_zero(37)),
        Ball::from_rational(&Rational::new(Int::ONE, Int::from(3)), 91),
        Ball::new(Float::nan(53), Float::infinity(30)),
    ] {
        let back = roundtrip(&value);
        assert_eq!(
            back.midpoint().to_exact_string(),
            value.midpoint().to_exact_string()
        );
        assert_eq!(
            back.radius().to_exact_string(),
            value.radius().to_exact_string()
        );
    }
    assert_eq!(
        serde_json::to_string(&Ball::point(Float::zero(53))).unwrap(),
        r#"["0@53","0@30"]"#
    );
    for text in [
        r#"["0@53","-536870912p-29@30"]"#,
        r#"["0@53","-inf@30"]"#,
        r#"["0@53","nan@30"]"#,
        r#"["nan@53","0@30"]"#,
        r#"["0@53","1p-9223372036854775808@1"]"#,
    ] {
        assert!(serde_json::from_str::<Ball>(text).is_err(), "{text}");
    }
}

#[cfg(feature = "float")]
#[test]
fn float_rejects_unbounded_padding() {
    use puremp::{Float, RoundingMode::Nearest};
    for text in [
        r#""1p0@0""#,
        r#""1p0@9223372036854775807""#,
        r#""1p9223372036854775807@18446744073709551615""#,
    ] {
        assert!(serde_json::from_str::<Float>(text).is_err());
    }
    let wide = Float::from_int(&Int::ONE, 70000, Nearest);
    assert_eq!(roundtrip(&wide).to_exact_string(), wide.to_exact_string());
}

#[cfg(feature = "interval")]
#[test]
fn interval_rejects_invalid_bounds() {
    use puremp::Interval;
    for text in [
        r#"["1p0@1","0@1",1]"#,
        r#"["nan@1","inf@1",1]"#,
        r#"["0@53","0@53",0]"#,
    ] {
        assert!(serde_json::from_str::<Interval>(text).is_err());
    }
    let unbounded: Interval = serde_json::from_str(r#"["-inf@1","inf@1",53]"#).unwrap();
    assert_eq!(unbounded.precision(), 53);
}

#[cfg(feature = "algebraic")]
#[test]
fn algebraic_requires_isolated_root() {
    use puremp::Algebraic;
    for text in [
        r#"[[],"0","0"]"#,
        r#"[["1"],"0","1"]"#,
        r#"[["-1","0","1"],"-2","2"]"#,
        r#"[["-1","0","1"],"1","2"]"#,
        r#"[["-1","0","1"],"2","1"]"#,
        r#"[["-1","0","1"],"0","0"]"#,
    ] {
        assert!(serde_json::from_str::<Algebraic>(text).is_err(), "{text}");
    }
    let rational = Algebraic::from_int(Int::ONE);
    assert_eq!(roundtrip(&rational), rational);
    let root: Algebraic = serde_json::from_str(r#"[["-1","0","1"],"-1","1"]"#).unwrap();
    assert_eq!(root, rational);
}

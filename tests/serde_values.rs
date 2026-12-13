//! Structural round trips and malformed input checks for optional arithmetic layers.
#![cfg(feature = "serde")]

use puremp::{Dual, Error, Int, Limits, ModInt, Thresholds};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{from_str, to_string};

fn check<T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug>(value: T) {
    let json = to_string(&value).unwrap();
    let restored = from_str::<T>(&json).unwrap();
    assert_eq!(restored, value);
    assert_eq!(to_string(&restored).unwrap(), json);
}

#[test]
fn settings_and_residues() {
    check(Limits::new(64, 512, 113));
    check(Thresholds::PORTABLE);
    check(Dual::new(Int::ONE, Int::MINUS_ONE));
    check(Error::NoConvergence);
    assert!(from_str::<Error>(r#""typo""#).is_err());
    for modulus in ["-3", "0", "1"] {
        assert!(from_str::<ModInt>(&format!(r#"["2","{modulus}"]"#)).is_err());
    }
}

#[cfg(feature = "matrix")]
#[test]
fn matrix_dimensions() {
    use puremp::Matrix;
    check(Matrix::<Int>::new(0, usize::MAX, vec![]));
    for s in [format!("[{},2,[]]", usize::MAX), "[1,2,[]]".into()] {
        assert!(from_str::<Matrix<Int>>(&s).is_err());
    }
}

#[cfg(feature = "decimal")]
#[test]
fn decimal_sticky_flags() {
    use puremp::{DecimalContext, DecimalStatus, Rounding};
    let status = DecimalStatus {
        inexact: true,
        division_by_zero: true,
        ..Default::default()
    };
    check(DecimalContext::from_parts(19, Rounding::HalfDown, status));
    assert!(from_str::<DecimalContext>(r#"[0,"Up",[false,false,false,false]]"#).is_err());
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_coordinates() {
    use puremp::{SparseMatrix, SparsePoly};
    let m = SparseMatrix::new(usize::MAX, 7, [(usize::MAX - 1, 6, Int::ONE)]);
    assert!(to_string(&m).unwrap().len() < 100);
    check(m);
    check(SparsePoly::new([(0, Int::ONE), (100000, Int::MINUS_ONE)]));
    assert!(from_str::<SparseMatrix<Int>>(r#"[1,2,[[1,0,"1"]]]"#).is_err());
    assert!(from_str::<SparseMatrix<Int>>(r#"[1,2,[[0,0,"1"],[0,0,"2"]]]"#).is_err());
    assert!(from_str::<SparsePoly<Int>>(r#"[[9,"1"],[0,"2"]]"#).is_err());
}

#[cfg(feature = "multivariate")]
#[test]
fn multivariate_exponents() {
    use puremp::{MonomialOrder, MultiPoly};
    check(MonomialOrder::GrevLex);
    check(MultiPoly::new(
        2,
        [(vec![1, 0], Int::ONE), (vec![0, 2], Int::MINUS_ONE)],
    ));
    assert!(from_str::<MultiPoly<Int>>(r#"[2,[[[1],"2"]]]"#).is_err());
}

#[cfg(feature = "symbolic")]
#[test]
fn expression_names() {
    use puremp::Expr;
    check((Expr::variable("x") + Expr::variable("y")).pow(3));
    assert!(from_str::<Expr>(r#"[["x","x"],[2,[[[1,0],"1"]]]]"#).is_err());
}

#[cfg(feature = "series")]
#[test]
fn series_order_is_preserved() {
    use puremp::{Rational, Taylor};
    check(Taylor::variable(Rational::ONE, 15));
    assert!(from_str::<Taylor<Rational>>("[]").is_err());
}

#[cfg(feature = "units")]
#[test]
fn units_and_quantities() {
    use puremp::{Quantity, Unit};
    let unit: Unit = "km/h".parse().unwrap();
    check(Quantity::new(45, &unit));
    check(unit);
    assert!(from_str::<Unit>(r#"[[0,0,0,0,0,0,0],"0"]"#).is_err());
}

#[cfg(feature = "simplex")]
#[test]
fn linear_programs() {
    use puremp::{LinearProgram, LpResult, Rational, Relation};
    let mut lp = LinearProgram::new(vec![Rational::ONE]);
    check(lp.maximize());
    lp.add_constraint(vec![Rational::from(-1)], Relation::Ge, Rational::from(-2));
    check(lp.maximize());
    check(lp);
    check(LpResult::Infeasible);
    assert!(from_str::<LinearProgram>(r#"[["1"],[[[],"Le","1"]]]"#).is_err());
    assert!(from_str::<LpResult>(r#"[2,["1"],[]]"#).is_err());
    assert!(from_str::<LpResult>("[0,[],[]]").is_err());
}

#[cfg(feature = "numerics")]
#[test]
fn estimates() {
    use puremp::{Estimate, Float, NumericalError, RoundingMode};
    check(NumericalError::EvaluationLimit);
    check(RoundingMode::TowardNegative);
    check(Estimate {
        value: vec![Float::pi(80, RoundingMode::Nearest)],
        error: Float::zero(80),
        evaluations: 29,
    });
    let bad = to_string(&(1, Float::infinity(53), 2)).unwrap();
    assert!(from_str::<Estimate<u8>>(&bad).is_err());
}

#[cfg(feature = "linalg")]
#[test]
fn decompositions() {
    use puremp::{Float, Matrix, Qr, RoundingMode, Svd, SymmetricEigen, qr, svd, symmetric_eigen};
    let a = Matrix::new(
        2,
        2,
        [2, 1, 1, 2]
            .map(|x| Float::from_int(&Int::from(x), 100, RoundingMode::Nearest))
            .to_vec(),
    );
    check(qr(&a, 80).unwrap());
    check(svd(&a, 80, 16).unwrap());
    check(symmetric_eigen(&a, 80, 16).unwrap());
    let empty = Matrix::<Float>::new(0, 0, vec![]);
    assert!(from_str::<Qr>(&to_string(&(&a, &empty)).unwrap()).is_err());
    assert!(from_str::<Svd>(&to_string(&(&a, Vec::<Float>::new(), &a)).unwrap()).is_err());
    assert!(from_str::<SymmetricEigen>(&to_string(&(Vec::<Float>::new(), &a)).unwrap()).is_err());
}

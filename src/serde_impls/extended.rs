//! Value representations for arithmetic settings, sparse containers,
//! calculated results and named expressions. Scratch buffers and cached
//! reductions are deliberately reconstructed by their owners.
use crate::{Dual, Limits, Thresholds};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

macro_rules! tuple {
    ($ty:ident, $($field:ident: $kind:ty),+) => {
        impl Serialize for $ty {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                ($(&self.$field,)+).serialize(s)
            }
        }
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let ($($field,)+) = <($($kind,)+)>::deserialize(d)?;
                Ok(Self { $($field),+ })
            }
        }
    };
}

macro_rules! named_enum {
    ($ty:ty, $($variant:ident),+) => {
        impl Serialize for $ty {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(match self { $( Self::$variant => stringify!($variant), )+ })
            }
        }
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                match alloc::string::String::deserialize(d)?.as_str() {
                    $( stringify!($variant) => Ok(Self::$variant), )+
                    _ => Err(D::Error::custom(concat!("invalid ", stringify!($ty)))),
                }
            }
        }
    };
}

tuple!(Limits, max_input_bytes:usize, max_bits:u64, max_precision:u64);
tuple!(Thresholds, toom3:usize, burnikel_ziegler:usize, half_gcd:usize);
named_enum!(
    crate::Error,
    Parse,
    DivisionByZero,
    Unimplemented,
    Overflow,
    Domain,
    ResourceLimit,
    NoConvergence
);
#[cfg(feature = "multivariate")]
named_enum!(crate::MonomialOrder, Lex, GrLex, GrevLex);
#[cfg(feature = "float")]
named_enum!(
    crate::RoundingMode,
    Nearest,
    TowardZero,
    TowardPositive,
    TowardNegative,
    AwayFromZero
);

impl<T: Serialize> Serialize for Dual<T> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (&self.value, &self.derivative).serialize(s)
    }
}
impl<'de, T: Deserialize<'de>> Deserialize<'de> for Dual<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (value, derivative) = Deserialize::deserialize(d)?;
        Ok(Self::new(value, derivative))
    }
}

#[cfg(feature = "decimal")]
mod decimal {
    use super::*;
    use crate::{DecimalContext, DecimalStatus, Rounding};
    tuple!(DecimalStatus, inexact:bool, overflow:bool, invalid:bool, division_by_zero:bool);
    named_enum!(
        Rounding, Down, Up, Floor, Ceiling, HalfUp, HalfDown, HalfEven
    );

    impl Serialize for DecimalContext {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (self.precision(), self.rounding(), self.status()).serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for DecimalContext {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (precision, mode, status) = Deserialize::deserialize(d)?;
            if precision == 0 {
                return Err(D::Error::custom("zero decimal precision"));
            }
            Ok(Self::from_parts(precision, mode, status))
        }
    }
}

#[cfg(feature = "series")]
mod series {
    use super::*;
    use crate::Taylor;
    impl<T: Serialize> Serialize for Taylor<T> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            self.coefficients().serialize(s)
        }
    }
    impl<'de, T: Deserialize<'de>> Deserialize<'de> for Taylor<T> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            Self::try_new(Deserialize::deserialize(d)?)
                .ok_or_else(|| D::Error::custom("empty Taylor series"))
        }
    }
}

#[cfg(feature = "sparse")]
mod sparse {
    use super::*;
    use crate::{Ring, SparseMatrix, SparsePoly};
    use alloc::vec::Vec;
    use serde::ser::SerializeSeq;

    // Stream directly from sparse maps. This avoids allocating a dense
    // representation or copying all entries into a temporary vector.
    struct Entries<'a, T>(&'a SparseMatrix<T>);
    impl<T: Ring + Serialize> Serialize for Entries<'_, T> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            let mut seq = s.serialize_seq(Some(self.0.nnz()))?;
            for entry in self.0.entries() {
                seq.serialize_element(&entry)?;
            }
            seq.end()
        }
    }
    impl<T: Ring + Serialize> Serialize for SparseMatrix<T> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (self.rows(), self.cols(), Entries(self)).serialize(s)
        }
    }
    impl<'de, T: Ring + Deserialize<'de>> Deserialize<'de> for SparseMatrix<T> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (r, c, entries) = <(usize, usize, Vec<(usize, usize, T)>)>::deserialize(d)?;
            if !entries
                .windows(2)
                .all(|w| (w[0].0, w[0].1) < (w[1].0, w[1].1))
            {
                return Err(D::Error::custom(
                    "matrix coordinates must be strictly increasing",
                ));
            }
            Self::try_new(r, c, entries)
                .ok_or_else(|| D::Error::custom("invalid sparse matrix coordinate"))
        }
    }
    impl<T: Ring + Serialize> Serialize for SparsePoly<T> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            let mut seq = s.serialize_seq(Some(self.nnz()))?;
            for entry in self.terms() {
                seq.serialize_element(&entry)?;
            }
            seq.end()
        }
    }
    impl<'de, T: Ring + Deserialize<'de>> Deserialize<'de> for SparsePoly<T> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let terms = Vec::<(usize, T)>::deserialize(d)?;
            if !terms.windows(2).all(|w| w[0].0 < w[1].0) {
                return Err(D::Error::custom("exponents must be strictly increasing"));
            }
            Ok(Self::new(terms))
        }
    }
    #[cfg(feature = "multivariate")]
    mod multi {
        use super::*;
        use crate::MultiPoly;
        struct Terms<'a, T>(&'a MultiPoly<T>);
        impl<T: Ring + Serialize> Serialize for Terms<'_, T> {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                let mut seq = s.serialize_seq(Some(self.0.nnz()))?;
                for term in self.0.terms() {
                    seq.serialize_element(&term)?;
                }
                seq.end()
            }
        }
        impl<T: Ring + Serialize> Serialize for MultiPoly<T> {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                (self.nvars(), Terms(self)).serialize(s)
            }
        }
        impl<'de, T: Ring + Deserialize<'de>> Deserialize<'de> for MultiPoly<T> {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let (n, terms) = <(usize, Vec<(Vec<usize>, T)>)>::deserialize(d)?;
                if n == 0
                    || terms.iter().any(|(e, _)| e.len() != n)
                    || !terms.windows(2).all(|w| w[0].0 < w[1].0)
                {
                    return Err(D::Error::custom("invalid or unsorted monomials"));
                }
                Ok(Self::new(n, terms))
            }
        }
    }
}

#[cfg(feature = "symbolic")]
impl Serialize for crate::Expr {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (self.variables(), self.polynomial()).serialize(s)
    }
}
#[cfg(feature = "symbolic")]
impl<'de> Deserialize<'de> for crate::Expr {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (names, poly) = Deserialize::deserialize(d)?;
        Self::from_polynomial(names, poly).map_err(D::Error::custom)
    }
}

#[cfg(feature = "units")]
mod units {
    use super::*;
    use crate::{Dimension, Quantity, Rational, Unit};

    impl Serialize for Dimension {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            self.0.serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for Dimension {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            Ok(Self(Deserialize::deserialize(d)?))
        }
    }
    impl Serialize for Unit {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (self.dimension(), self.scale()).serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for Unit {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (dimension, scale) = Deserialize::deserialize(d)?;
            Self::new(dimension, scale).map_err(D::Error::custom)
        }
    }
    impl Serialize for Quantity {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (self.dimension(), self.si_value()).serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for Quantity {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (dimension, value) = <(Dimension, Rational)>::deserialize(d)?;
            Ok(Self::new(value, &Unit::si(dimension)))
        }
    }
}

#[cfg(feature = "simplex")]
mod simplex {
    use super::*;
    use crate::{LinearProgram, LpResult, Rational, Relation};
    use alloc::vec::Vec;
    named_enum!(Relation, Le, Eq, Ge);
    impl Serialize for LinearProgram {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (self.objective(), self.constraints()).serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for LinearProgram {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            type Constraints = Vec<(Vec<Rational>, Relation, Rational)>;
            let (objective, constraints) = <(Vec<Rational>, Constraints)>::deserialize(d)?;
            let mut lp = Self::new(objective);
            for (coefficients, relation, rhs) in constraints {
                if coefficients.len() != lp.objective().len() {
                    return Err(D::Error::custom("constraint width differs from objective"));
                }
                lp.add_constraint(coefficients, relation, rhs);
            }
            Ok(lp)
        }
    }

    impl Serialize for LpResult {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            let parts: (u8, &[Rational], &[Rational]) = match self {
                Self::Optimal { solution, value } => (0, solution, core::slice::from_ref(value)),
                Self::Infeasible => (1, &[], &[]),
                Self::Unbounded { point, ray } => (2, point, ray),
            };
            parts.serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for LpResult {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (tag, x, y) = <(u8, Vec<Rational>, Vec<Rational>)>::deserialize(d)?;
            match tag {
                0 => {
                    let [value]: [Rational; 1] = y
                        .try_into()
                        .map_err(|_| D::Error::custom("expected one objective value"))?;
                    Ok(Self::Optimal { solution: x, value })
                }
                1 if x.is_empty() && y.is_empty() => Ok(Self::Infeasible),
                2 if x.len() == y.len() => Ok(Self::Unbounded { point: x, ray: y }),
                _ => Err(D::Error::custom("invalid simplex result")),
            }
        }
    }
}

#[cfg(feature = "numerics")]
mod numerics {
    use super::*;
    use crate::{Estimate, Float, NumericalError};
    named_enum!(
        NumericalError,
        InvalidPrecision,
        InvalidTolerance,
        NonFinite,
        DimensionMismatch,
        EvaluationLimit,
        InsufficientPrecision
    );
    impl<T: Serialize> Serialize for Estimate<T> {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (&self.value, &self.error, self.evaluations).serialize(s)
        }
    }
    impl<'de, T: Deserialize<'de>> Deserialize<'de> for Estimate<T> {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (value, error, evaluations) = <(T, Float, usize)>::deserialize(d)?;
            if !error.is_finite() || (error.is_sign_negative() && !error.is_zero()) {
                return Err(D::Error::custom(
                    "expected a finite nonnegative error estimate",
                ));
            }
            Ok(Self {
                value,
                error,
                evaluations,
            })
        }
    }
}

#[cfg(feature = "linalg")]
mod linalg {
    use super::*;
    use crate::{Float, Matrix, Qr, Svd, SymmetricEigen};
    use alloc::vec::Vec;

    impl Serialize for Qr {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (&self.q, &self.r).serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for Qr {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (q, r) = <(Matrix<Float>, Matrix<Float>)>::deserialize(d)?;
            let k = q.rows().min(r.cols());
            if q.cols() != k || r.rows() != k {
                return Err(D::Error::custom("inconsistent thin QR dimensions"));
            }
            Ok(Self { q, r })
        }
    }
    impl Serialize for Svd {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (&self.u, &self.singular_values, &self.vt).serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for Svd {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (u, singular_values, vt) =
                <(Matrix<Float>, Vec<Float>, Matrix<Float>)>::deserialize(d)?;
            let k = u.rows().min(vt.cols());
            if u.cols() != k || vt.rows() != k || singular_values.len() != k {
                return Err(D::Error::custom("inconsistent thin SVD dimensions"));
            }
            Ok(Self {
                u,
                singular_values,
                vt,
            })
        }
    }
    impl Serialize for SymmetricEigen {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            (&self.values, &self.vectors).serialize(s)
        }
    }
    impl<'de> Deserialize<'de> for SymmetricEigen {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            let (values, vectors) = <(Vec<Float>, Matrix<Float>)>::deserialize(d)?;
            if vectors.rows() != values.len() || vectors.cols() != values.len() {
                return Err(D::Error::custom("inconsistent eigensystem dimensions"));
            }
            Ok(Self { values, vectors })
        }
    }
}

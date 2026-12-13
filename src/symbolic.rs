//! Symbolic polynomial expressions over the rationals.
//!
//! Expressions expand products and collect like terms automatically. The
//! representation is canonical, so equality checks polynomial identities.
//! Expansion can create many terms. This module handles nonnegative integer
//! powers and exact polynomial division, without transcendental functions or
//! rational functions with poles.
//!
//! ```
//! use puremp::{Expr, Rational};
//! let x = Expr::variable("x");
//! let y = Expr::variable("y");
//! let f = (&x + &y) * (&x - &y);
//! assert_eq!(f, x.pow(2) - y.pow(2));
//! assert_eq!(f.derivative("x"), Expr::from(2) * x.clone());
//! assert_eq!(f.substitute("y", &x), Expr::from(0));
//! assert_eq!(f.eval(&[("x", 5.into()), ("y", 3.into())])?, Rational::from(16));
//! # Ok::<(), puremp::Error>(())
//! ```
use crate::{Error, MonomialOrder, MultiPoly, Rational, Result};
use alloc::{string::String, vec, vec::Vec};
use core::{fmt, ops};

/// An expanded polynomial in named, commuting variables. Variables have a
/// stable lexicographic order. Numeric constants have no free variables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expr {
    names: Vec<String>,
    polynomial: MultiPoly<Rational>,
}

fn valid(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
}

impl Expr {
    /// Constructs a variable. Panics unless the name starts with a letter
    /// or underscore and contains only letters, digits and underscores.
    pub fn variable(name: &str) -> Self {
        Self::try_variable(name).expect("invalid variable name")
    }

    /// Fallible counterpart to [`Self::variable`].
    pub fn try_variable(name: &str) -> Result<Self> {
        if !valid(name) {
            return Err(Error::Parse);
        }
        Ok(Self {
            names: vec![name.into()],
            polynomial: MultiPoly::variable(1, 0, &Rational::ONE),
        })
    }

    /// Makes a constant expression.
    pub fn constant(value: impl Into<Rational>) -> Self {
        Self {
            names: Vec::new(),
            polynomial: MultiPoly::constant(1, value.into()),
        }
    }

    /// Names of the variables that actually occur, in exponent-vector order.
    pub fn variables(&self) -> &[String] {
        &self.names
    }

    /// Underlying polynomial. A constant uses a single unused coordinate.
    pub fn polynomial(&self) -> &MultiPoly<Rational> {
        &self.polynomial
    }

    /// Assigns names to polynomial coordinates. Names must be unique and
    /// valid. Empty names are permitted only for a constant in one coordinate.
    pub fn from_polynomial(names: Vec<String>, polynomial: MultiPoly<Rational>) -> Result<Self> {
        if names.len().max(1) != polynomial.nvars()
            || (names.is_empty() && polynomial.terms().any(|(e, _)| e[0] != 0))
        {
            return Err(Error::Domain);
        }
        if names.iter().any(|s| !valid(s)) {
            return Err(Error::Parse);
        }
        let mut sorted = names.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(Error::Domain);
        }
        let value = Self { names, polynomial };
        if sorted == value.names {
            return Ok(value.pruned());
        }
        let polynomial = value.remap(&sorted);
        Ok(Self {
            names: sorted,
            polynomial,
        }
        .pruned())
    }

    fn pruned(self) -> Self {
        if self.names.is_empty() {
            return self;
        }
        let mut used = vec![false; self.names.len()];
        for (e, _) in self.polynomial.terms() {
            for (flag, k) in used.iter_mut().zip(e) {
                *flag |= *k != 0;
            }
        }
        if used.iter().all(|x| *x) {
            return self;
        }
        let keep: Vec<_> = (0..used.len()).filter(|&i| used[i]).collect();
        let polynomial = MultiPoly::new(
            keep.len().max(1),
            self.polynomial.terms().map(|(e, c)| {
                let exponents = if keep.is_empty() {
                    vec![0]
                } else {
                    keep.iter().map(|&i| e[i]).collect()
                };
                (exponents, c.clone())
            }),
        );
        let names = keep.iter().map(|&i| self.names[i].clone()).collect();
        Self { names, polynomial }
    }

    fn remap(&self, names: &[String]) -> MultiPoly<Rational> {
        let map: Vec<_> = self
            .names
            .iter()
            .map(|s| names.binary_search(s).unwrap())
            .collect();
        MultiPoly::new(
            names.len().max(1),
            self.polynomial.terms().map(|(e, c)| {
                let mut powers = vec![0; names.len().max(1)];
                for (&index, &power) in map.iter().zip(e) {
                    powers[index] = power;
                }
                (powers, c.clone())
            }),
        )
    }

    fn combine(
        &self,
        rhs: &Self,
        op: impl FnOnce(&[String], &MultiPoly<Rational>, &MultiPoly<Rational>) -> MultiPoly<Rational>,
    ) -> Self {
        if self.names == rhs.names {
            return Self {
                names: self.names.clone(),
                polynomial: op(&self.names, &self.polynomial, &rhs.polynomial),
            }
            .pruned();
        }
        let mut names = self.names.clone();
        names.extend_from_slice(&rhs.names);
        names.sort_unstable();
        names.dedup();
        let polynomial = op(&names, &self.remap(&names), &rhs.remap(&names));
        Self { names, polynomial }.pruned()
    }

    /// Raises to a nonnegative integer power, with `0^0 = 1`.
    /// As in [`MultiPoly::pow`], exponents must fit in a `usize`.
    pub fn pow(&self, n: usize) -> Self {
        if n == 0 {
            return Self::from(1);
        }
        Self {
            names: self.names.clone(),
            polynomial: self.polynomial.pow(n),
        }
    }

    /// Partial derivative. Differentiating by an absent variable gives zero.
    pub fn derivative(&self, name: &str) -> Self {
        let Ok(i) = self.names.binary_search_by(|n| n.as_str().cmp(name)) else {
            return Self::from(0);
        };
        Self {
            names: self.names.clone(),
            polynomial: self.polynomial.derivative(i),
        }
        .pruned()
    }

    /// Substitutes one expression for every occurrence of a variable, once.
    pub fn substitute(&self, name: &str, replacement: &Self) -> Self {
        if self
            .names
            .binary_search_by(|n| n.as_str().cmp(name))
            .is_err()
        {
            return self.clone();
        }
        self.combine(replacement, |names, source, value| {
            let index = names.binary_search_by(|n| n.as_str().cmp(name)).unwrap();
            let mut out = MultiPoly::zero(source.nvars());
            for (e, c) in source.terms() {
                let mut rem = e.to_vec();
                let n = core::mem::take(&mut rem[index]);
                let term = MultiPoly::new(source.nvars(), [(rem, c.clone())]);
                out = out.add(&term.mul(&value.pow(n)));
            }
            out
        })
    }

    /// Divides in the polynomial ring. A nonzero remainder gives
    /// [`Error::Domain`]. The zero polynomial gives [`Error::DivisionByZero`].
    pub fn div_exact(&self, rhs: &Self) -> Result<Self> {
        if rhs.polynomial.is_zero() {
            return Err(Error::DivisionByZero);
        }
        let mut exact = false;
        let quotient = self.combine(rhs, |_, a, b| {
            let (mut q, r) = a.div_rem(core::slice::from_ref(b), MonomialOrder::Lex);
            exact = r.is_zero();
            q.pop().unwrap()
        });
        if exact {
            Ok(quotient)
        } else {
            Err(Error::Domain)
        }
    }

    /// Evaluates with exact rational bindings. Each free variable must be
    /// bound once. Bindings for unrelated names are ignored.
    pub fn eval(&self, bindings: &[(&str, Rational)]) -> Result<Rational> {
        if self.names.is_empty() {
            return Ok(self.polynomial.eval(&[Rational::ZERO]));
        }
        let mut point = Vec::with_capacity(self.names.len());
        for name in &self.names {
            let mut values = bindings.iter().filter(|(key, _)| *key == name);
            let (_, x) = values.next().ok_or(Error::Domain)?;
            if values.next().is_some() {
                return Err(Error::Domain);
            }
            point.push(x.clone());
        }
        Ok(self.polynomial.eval(&point))
    }
}

impl From<i64> for Expr {
    fn from(n: i64) -> Self {
        Self::constant(n)
    }
}

impl From<Rational> for Expr {
    fn from(value: Rational) -> Self {
        Self::constant(value)
    }
}

impl ops::Neg for Expr {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            names: self.names,
            polynomial: self.polynomial.scalar_mul(&Rational::from(-1)),
        }
    }
}

macro_rules! binary {
    ($trait:ident, $op:ident) => {
        impl ops::$trait for Expr {
            type Output = Self;
            fn $op(self, rhs: Self) -> Self {
                self.combine(&rhs, |_, a, b| a.$op(b))
            }
        }
        impl ops::$trait for &Expr {
            type Output = Expr;
            fn $op(self, rhs: Self) -> Expr {
                self.combine(rhs, |_, a, b| a.$op(b))
            }
        }
    };
}
binary!(Add, add);
binary!(Sub, sub);
binary!(Mul, mul);

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.polynomial.is_zero() {
            return f.write_str("0");
        }
        for (index, (powers, c)) in self.polynomial.terms().rev().enumerate() {
            if index > 0 {
                f.write_str(if c.is_negative() { " - " } else { " + " })?;
            } else if c.is_negative() {
                f.write_str("-")?;
            }
            let mut printed = !c.abs().is_one() || powers.iter().all(|&k| k == 0);
            if printed {
                write!(f, "{}", c.abs())?;
            }
            for (name, &k) in self.names.iter().zip(powers) {
                if k == 0 {
                    continue;
                }
                if printed {
                    f.write_str("*")?;
                }
                f.write_str(name)?;
                printed = true;
                if k > 1 {
                    write!(f, "^{k}")?;
                }
            }
        }
        Ok(())
    }
}

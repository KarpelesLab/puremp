//! Exact polynomial calculus and shortest recurrences over the rationals.
use super::{
    Matrix,
    echelon::{self, RANK_PRIME as P},
    word,
};
use crate::{Poly, Rational as Q};
use alloc::{vec, vec::Vec};

type M = Matrix<Q>;

// A full set of independent iterates over one residue field implies
// independence over Q. A bad denominator or a rank drop is inconclusive.
// Use a deterministic test vector in the full space or a column of B.
fn cyclic(a: &M, b: Option<&M>) -> bool {
    let reduce = |x: &Q| {
        let v = word::residue(x.numerator(), P);
        if x.is_integer() {
            return Some(v);
        }
        let d = word::residue(x.denominator(), P);
        (d != 0).then(|| v * word::power(d, P - 2, P) % P)
    };
    let n = a.rows;
    let Some(entries) = a.data.iter().map(reduce).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let mut k = Vec::with_capacity(n * n);
    for i in 0..n {
        let v = if let Some(b) = b {
            let Some(v) = reduce(b.get(i, 0)) else {
                return false;
            };
            v
        } else {
            (i as u64 + 1) % P
        };
        k.push(v);
    }
    for j in 1..n {
        let offset = (j - 1) * n;
        for row in entries.chunks_exact(n) {
            // A square allocation has n < 2^32 and P < 2^16.
            let s = row
                .iter()
                .zip(&k[offset..offset + n])
                .map(|(x, y)| x * y)
                .sum::<u64>();
            k.push(s % P);
        }
    }
    echelon::rank_mod_prime::<true>(&mut k, n, n) == n
}

fn diagonal(a: &M, b: Option<&M>) -> Option<Poly<Q>> {
    let n = a.rows;
    let mut roots = Vec::new();
    for i in 0..n {
        if (0..n).any(|j| i != j && !a.get(i, j).is_zero()) {
            return None;
        }
        if b.is_none_or(|v| (0..v.cols).any(|j| !v.get(i, j).is_zero())) {
            roots.push(a.get(i, i));
        }
    }
    roots.sort_unstable();
    roots.dedup();
    let mut out = Poly::constant(Q::ONE);
    for root in roots {
        out = out.mul(&Poly::new(vec![root.neg(), Q::ONE]));
    }
    Some(out)
}

// The columns v, Av, ... stay independent up to the first recurrence.
// Double the trial degree so short dependencies need little work.
// All columns after the first dependent one are in the same span.
fn local(a: &M, v: M, bound: usize) -> Poly<Q> {
    let mut iterates = vec![v];
    let mut d = 1;
    loop {
        while iterates.len() <= d {
            let next = a.mul(iterates.last().unwrap());
            iterates.push(next);
        }
        let k = M::from_fn(a.rows, d + 1, |i, j| iterates[j].get(i, 0).clone());
        if (d == bound || !echelon::full_rank_minor(&k))
            && let Some(relation) = k.first_column_relation()
        {
            return Poly::new(relation);
        }
        assert!(d < bound, "Cayley–Hamilton degree bound");
        d = bound.min(2 * d);
    }
}

fn minimum(a: &M, b: Option<&M>) -> Poly<Q> {
    let n = a.rows;
    let mut f = Poly::constant(Q::ONE);
    if n == 0 || b.is_some_and(|x| x.cols == 0) {
        return f;
    }
    if let Some(v) = diagonal(a, b) {
        return v;
    }
    if n >= 8 && cyclic(a, b) {
        return a.characteristic_polynomial();
    }
    for j in 0..b.map_or(n, |v| v.cols) {
        let degree = f.degree().unwrap();
        if degree == n {
            break;
        }
        let v = M::from_fn(n, 1, |i, _| match b {
            Some(b) => b.get(i, j).clone(),
            None if i == j => Q::ONE,
            None => Q::ZERO,
        });
        // f is the least common annihilator of the earlier columns.
        // Any extension must be f g, where g kills f(A)v. Therefore
        // g divides the quotient of the characteristic polynomial by f.
        let y = horner(a, &f, &v);
        if y.data.iter().any(|x| !x.is_zero()) {
            f = f.mul(&local(a, y, n - degree));
        }
    }
    f
}

pub(super) fn add_scaled(dst: &mut M, b: &M, c: &Q) {
    if c.is_zero() {
        return;
    }
    for (x, y) in dst.data.iter_mut().zip(&b.data) {
        if !y.is_zero() {
            *x = x.add(&y.mul(c));
        }
    }
}

fn horner(a: &M, f: &Poly<Q>, b: &M) -> M {
    if b.data.is_empty() {
        return b.clone();
    }
    let Some((top, rest)) = f.coeffs().split_last() else {
        return M::zeros(b.rows, b.cols);
    };
    let mut y = if top.is_one() {
        b.clone()
    } else {
        b.scalar_mul(top)
    };
    for c in rest.iter().rev() {
        y = a.mul(&y);
        add_scaled(&mut y, b, c);
    }
    y
}

// A matrix and, optionally, its directional derivative. Keeping the
// product rule here lets both evaluations use the same blocking scheme.
struct Term {
    value: M,
    tangent: Option<M>,
}

impl Term {
    fn mul(&self, other: &Self) -> Self {
        Self {
            value: self.value.mul(&other.value),
            tangent: self
                .tangent
                .as_ref()
                .zip(other.tangent.as_ref())
                .map(|(dx, dy)| dx.mul(&other.value).add(&self.value.mul(dy))),
        }
    }

    fn scaled(&self, c: &Q) -> Self {
        Self {
            value: self.value.scalar_mul(c),
            tangent: self.tangent.as_ref().map(|d| d.scalar_mul(c)),
        }
    }

    fn add_multiple(&mut self, other: &Self, c: &Q) {
        add_scaled(&mut self.value, &other.value, c);
        if let (Some(dx), Some(dy)) = (&mut self.tangent, &other.tangent) {
            add_scaled(dx, dy, c);
        }
    }
}

// Paterson–Stockmeyer evaluation. Store A, ..., A^s and use a single
// multiplication by A^s per further block. Bound extra matrix storage.
fn evaluate(a: &M, f: &Poly<Q>, direction: Option<&M>) -> Term {
    let n = a.rows;
    let zero = || Term {
        value: M::zeros(n, n),
        tangent: direction.map(|_| M::zeros(n, n)),
    };
    let Some(d) = f.degree() else {
        return zero();
    };
    if n == 0 {
        return zero();
    }
    if n == 1 {
        let x = a.get(0, 0);
        return Term {
            value: M::new(1, 1, vec![f.eval(x)]),
            tangent: direction.map(|e| e.scalar_mul(&f.derivative().eval(x))),
        };
    }
    if d == 0 {
        let mut out = zero();
        for i in 0..n {
            out.value.set(i, i, f.coeffs()[0].clone());
        }
        return out;
    }
    let budget = if direction.is_some() {
        1 << 19
    } else {
        1 << 20
    };
    let s = if d < 8 {
        1
    } else {
        d.isqrt().min(budget / a.data.len()).max(1)
    };
    let mut powers = vec![Term {
        value: a.clone(),
        tangent: direction.cloned(),
    }];
    while powers.len() < s {
        powers.push(powers[0].mul(powers.last().unwrap()));
    }
    // When the leading block would be a scalar, fold it directly
    // into the preceding block as a multiple of A^s.
    let mut coefficients = f.coeffs();
    let mut out = if d.is_multiple_of(s) {
        let lead = powers[s - 1].scaled(&coefficients[d]);
        coefficients = &coefficients[..d];
        lead
    } else {
        zero()
    };
    for (j, block) in coefficients.chunks(s).rev().enumerate() {
        if j != 0 {
            out = powers[s - 1].mul(&out);
        }
        for i in 0..n {
            out.value.set(i, i, out.value.get(i, i).add(&block[0]));
        }
        for (x, c) in powers.iter().zip(&block[1..]) {
            out.add_multiple(x, c);
        }
    }
    out
}

impl M {
    /// Monic polynomial of least degree annihilating this square matrix.
    /// The empty matrix has minimal polynomial one. Returns `None` if
    /// the matrix is rectangular.
    ///
    /// ```
    /// use puremp::{Matrix, Rational as Q};
    /// let a = Matrix::new(2, 2, vec![Q::ZERO, Q::ONE, Q::MINUS_ONE, Q::ZERO]);
    /// let f = a.minimal_polynomial().unwrap();
    /// assert_eq!(f.coeffs(), &[Q::ONE, Q::ZERO, Q::ONE]);
    /// assert_eq!(a.evaluate_polynomial(&f), Some(Matrix::zeros(2, 2)));
    /// ```
    pub fn minimal_polynomial(&self) -> Option<Poly<Q>> {
        self.is_square().then(|| minimum(self, None))
    }

    /// Monic polynomial f of least degree for which f(A)B = 0. It gives
    /// the shortest common linear recurrence of B, AB, A²B, ... over Q.
    /// An empty or zero B gives one. Requires square A and matching heights.
    pub fn minimal_polynomial_on(&self, b: &Self) -> Option<Poly<Q>> {
        (self.is_square() && self.rows == b.rows).then(|| minimum(self, Some(b)))
    }

    /// Evaluate f(A) exactly for square A. A constant acts as a scalar
    /// times the identity. Higher degrees use blocks of matrix powers.
    pub fn evaluate_polynomial(&self, f: &Poly<Q>) -> Option<Self> {
        self.is_square().then(|| evaluate(self, f, None).value)
    }

    /// Apply f(A) to the columns of B without forming f(A). Requires
    /// square A and matching row counts.
    pub fn apply_polynomial(&self, f: &Poly<Q>, b: &Self) -> Option<Self> {
        (self.is_square() && self.rows == b.rows).then(|| horner(self, f, b))
    }

    /// Evaluate p(A) / q(A) by solving q(A) X = p(A). Returns `None` for
    /// a nonsquare input, a zero denominator polynomial or a singular
    /// q(A), including removable singularities in the supplied expression.
    pub fn evaluate_rational_function(&self, p: &Poly<Q>, q: &Poly<Q>) -> Option<Self> {
        if !self.is_square() || q.is_zero() {
            return None;
        }
        evaluate(self, q, None)
            .value
            .solve_columns(&evaluate(self, p, None).value)
    }

    /// Evaluate f(A) and its Fréchet derivative `Df(A)[E]` together. A and
    /// E must be square and of the same size. E need not commute with A.
    pub fn evaluate_polynomial_with_jvp(&self, f: &Poly<Q>, e: &Self) -> Option<(Self, Self)> {
        if !self.is_square() || self.rows != e.rows || self.cols != e.cols {
            return None;
        }
        let out = evaluate(self, f, Some(e));
        Some((out.value, out.tangent?))
    }

    /// Directional derivative of f(A) with respect to A.
    pub fn polynomial_jvp(&self, f: &Poly<Q>, e: &Self) -> Option<Self> {
        self.evaluate_polynomial_with_jvp(f, e).map(|(_, d)| d)
    }

    /// Adjoint derivative under the Frobenius inner product. For real
    /// coefficients the adjoint takes G to `Df(Aᵀ)[G]`.
    pub fn polynomial_vjp(&self, f: &Poly<Q>, g: &Self) -> Option<Self> {
        self.transpose().polynomial_jvp(f, g)
    }

    /// Evaluate X = p(A) / q(A) and its derivative in direction E.
    /// Differentiating q(A) X = p(A) preserves the order of factors.
    /// Returns `None` for invalid dimensions or a pole.
    pub fn evaluate_rational_function_with_jvp(
        &self,
        p: &Poly<Q>,
        q: &Poly<Q>,
        e: &Self,
    ) -> Option<(Self, Self)> {
        if q.is_zero() {
            return None;
        }
        let (den, dq) = self.evaluate_polynomial_with_jvp(q, e)?;
        let inverse = den.inverse()?;
        let (num, dp) = self.evaluate_polynomial_with_jvp(p, e)?;
        let value = inverse.mul(&num);
        let tangent = inverse.mul(&dp.sub(&dq.mul(&value)));
        Some((value, tangent))
    }

    /// Directional derivative of the matrix function p(A) / q(A).
    pub fn rational_function_jvp(&self, p: &Poly<Q>, q: &Poly<Q>, e: &Self) -> Option<Self> {
        self.evaluate_rational_function_with_jvp(p, q, e)
            .map(|(_, d)| d)
    }

    /// Adjoint derivative of the matrix function p(A) / q(A) under
    /// the Frobenius inner product.
    pub fn rational_function_vjp(&self, p: &Poly<Q>, q: &Poly<Q>, g: &Self) -> Option<Self> {
        self.transpose().rational_function_jvp(p, q, g)
    }
}

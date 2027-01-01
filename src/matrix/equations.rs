//! Exact two-sided matrix equations without forming a Kronecker system.
use super::{Matrix, RingMatrix, polynomial::add_scaled};
use crate::{Poly, Rational as Q};

type M = Matrix<Q>;

// Some(true) for a lower triangle, Some(false) for an upper triangle.
fn lower(a: &M) -> Option<bool> {
    let (mut lower, mut upper) = (true, true);
    for i in 1..a.rows {
        for j in 0..i {
            lower &= a.get(j, i).is_zero();
            upper &= a.get(i, j).is_zero();
            if !lower && !upper {
                return None;
            }
        }
    }
    Some(lower)
}

// With triangular factors, each scalar entry depends only on earlier
// rows and earlier entries in the current row. The Stein equation also
// needs (X B) on the earlier rows.
fn triangular<const STEIN: bool>(a: &M, b: &M, c: &M, lower_a: bool, lower_b: bool) -> Option<M> {
    let (m, n) = (a.rows, b.rows);
    let mut x = M::zeros(m, n);
    let mut xb = STEIN.then(|| M::zeros(m, n));
    let row = |i| if lower_a { i } else { m - 1 - i };
    let col = |j| if lower_b { n - 1 - j } else { j };
    for r in 0..m {
        let i = row(r);
        let alpha = a.get(i, i);
        for s in 0..n {
            let j = col(s);
            let beta = b.get(j, j);
            let denom = if STEIN {
                Q::ONE.sub(&alpha.mul(beta))
            } else {
                alpha.add(beta)
            };
            if denom.is_zero() {
                return None;
            }
            let mut left = Q::ZERO;
            let prev = xb.as_ref().unwrap_or(&x);
            for k in (0..r).map(row) {
                let t = a.get(i, k);
                if !t.is_zero() {
                    left = left.add(&t.mul(prev.get(k, j)));
                }
            }
            let mut right = Q::ZERO;
            for k in (0..s).map(col) {
                let t = b.get(k, j);
                if !t.is_zero() {
                    right = right.add(&x.get(i, k).mul(t));
                }
            }
            let rhs = if STEIN {
                c.get(i, j).add(&left).add(&alpha.mul(&right))
            } else {
                c.get(i, j).sub(&left).sub(&right)
            };
            let entry = rhs.div(&denom);
            if let Some(y) = &mut xb {
                y.set(i, j, right.add(&entry.mul(beta)));
            }
            x.set(i, j, entry);
        }
    }
    Some(x)
}

// For AX - XT = C put f = charpoly(T). The off-diagonal block in
// f([[A,C],[0,T]]) is f(A)X - Xf(T) = f(A)X. Evaluate that block by
// two nested recurrences using only rectangular intermediate products.
fn sylvester(a: &M, b: &M, c: &M) -> Option<M> {
    let t = b.neg();
    let f = t.characteristic_polynomial();
    let mut h = c.clone();
    let mut rhs = c.clone();
    for coefficient in f.coeffs()[1..b.rows].iter().rev() {
        h = h.mul(&t);
        add_scaled(&mut h, c, coefficient);
        rhs = a.mul(&rhs).add(&h);
    }
    a.evaluate_polynomial(&f)?.solve_columns(&rhs)
}

// Put f = charpoly(B), d = deg f, g(t) = t^d f(1/t). For each k,
// X - A^k X B^k = S_k = sum_{j<k} A^j C B^j. Multiply by f_k A^(d-k)
// on the left, then sum. Cayley–Hamilton cancels A^d X f(B), giving
// g(A)X = sum_{k=1}^d f_k A^(d-k) S_k.
fn stein(a: &M, b: &M, c: &M) -> Option<M> {
    let mut f = b.charpoly();
    let mut sum = c.clone();
    let mut rhs = c.scalar_mul(&f[1]);
    for coefficient in &f[2..] {
        sum = a.mul(&sum).mul(b).add(c);
        rhs = a.mul(&rhs);
        add_scaled(&mut rhs, &sum, coefficient);
    }
    f.reverse();
    a.evaluate_polynomial(&Poly::new(f))?.solve_columns(&rhs)
}

fn solve<const STEIN: bool>(a: &M, b: &M, c: &M) -> Option<M> {
    if !a.is_square() || !b.is_square() || c.rows != a.rows || c.cols != b.rows {
        return None;
    }
    if c.data.is_empty() {
        return Some(c.clone());
    }
    if let (Some(l), Some(r)) = (lower(a), lower(b)) {
        return triangular::<STEIN>(a, b, c, l, r);
    }
    // Eliminate the smaller side to shorten the recurrences.
    let kernel = if STEIN { stein } else { sylvester };
    if a.rows < b.rows {
        kernel(&b.transpose(), &a.transpose(), &c.transpose()).map(M::into_transpose)
    } else {
        kernel(a, b, c)
    }
}

impl M {
    /// Solve A X + X B = C exactly, where A is `self`. A and B must be
    /// square, with C shaped rows(A) × rows(B). Returns `None` for a shape
    /// mismatch or when A and −B share an eigenvalue, even if consistent.
    pub fn solve_sylvester(&self, b: &Self, c: &Self) -> Option<Self> {
        solve::<false>(self, b, c)
    }

    /// Solve X − A X B = C exactly, where A is `self`. Dimensions are as
    /// for [`Self::solve_sylvester`]. A unique solution exists precisely
    /// when no eigenvalue of A times one of B is one.
    pub fn solve_stein(&self, b: &Self, c: &Self) -> Option<Self> {
        solve::<true>(self, b, c)
    }

    /// Solve A X + X Aᵀ + Q = 0 exactly. Returns `None` for incompatible
    /// dimensions or failure of uniqueness. Stability is not required.
    pub fn solve_continuous_lyapunov(&self, q: &Self) -> Option<Self> {
        self.solve_sylvester(&self.transpose(), &q.neg())
    }

    /// Solve X = A X Aᵀ + Q exactly. Returns `None` for incompatible
    /// dimensions or failure of uniqueness. Stability is not required.
    ///
    /// ```
    /// use puremp::{Matrix, Rational as Q};
    /// let half = Q::new(1.into(), 2.into());
    /// let a = Matrix::new(1, 1, vec![half]);
    /// let x = a.solve_discrete_lyapunov(&Matrix::<Q>::identity(1)).unwrap();
    /// assert_eq!(x.get(0, 0), &Q::new(4.into(), 3.into()));
    /// ```
    pub fn solve_discrete_lyapunov(&self, q: &Self) -> Option<Self> {
        self.solve_stein(&self.transpose(), q)
    }
}

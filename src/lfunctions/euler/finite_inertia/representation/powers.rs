//! Symmetric and exterior powers in the ordered monomial basis.
use super::{Error, M, MatrixWeilDeligne as W, Q, Result, size};
use alloc::{collections::BTreeMap, vec::Vec};

struct Power {
    terms: Vec<Vec<usize>>,
    exterior: bool,
}

// Exterior basis vector j omits e_(n−1−j). Pairing with that vector
// on the right contributes sign (−1)^j. Thus ∧^(n−1) A in this basis
// is det(A) A^(-T), with rows and columns reversed and signed.
fn complementary(a: &M, scalar: &Q) -> M {
    let n = a.rows();
    M::from_fn(n, n, |i, j| {
        let x = scalar.mul(a.get(n - 1 - j, n - 1 - i));
        if (i + j) % 2 == 1 { x.neg() } else { x }
    })
}

// For A with columns L=a+bY and R=c+dY, column j represents
// P_j = L^(k-j) R^j. After P_0, solve L P_{j+1} = R P_j in
// ascending degrees. Reverse the rows first if a vanishes.
fn binary_power(a: &M, k: usize) -> M {
    let lo = usize::from(a.get(0, 0).is_zero());
    let (a0, a1) = (a.get(lo, 0), a.get(1 - lo, 0));
    let (b0, b1) = (a.get(lo, 1), a.get(1 - lo, 1));
    let row = |i| if lo == 0 { i } else { k - i };
    let mut out = M::zeros(k + 1, k + 1);
    out.set(row(0), 0, a0.pow(k as i32));
    for i in 1..=k {
        // Consecutive binomial coefficients of L^k.
        let value = out
            .get(row(i - 1), 0)
            .mul(a1)
            .mul(&Q::from((k + 1 - i) as i64))
            .div(&a0.mul(&Q::from(i as i64)));
        out.set(row(i), 0, value);
    }
    for j in 1..=k {
        for i in 0..=k {
            let mut v = b0.mul(out.get(row(i), j - 1));
            if i > 0 {
                v = v
                    .add(&b1.mul(out.get(row(i - 1), j - 1)))
                    .sub(&a1.mul(out.get(row(i - 1), j)));
            }
            out.set(row(i), j, v.div(a0));
        }
    }
    out
}

impl Power {
    fn new(n: usize, k: usize, exterior: bool) -> Result<Self> {
        let mut terms = Vec::new();
        if (n == 0 && k != 0) || (exterior && k > n) {
            return Ok(Self { terms, exterior });
        }
        if k > W::MAX_DIMENSION {
            return Err(Error::ResourceLimit);
        }
        let step = usize::from(exterior);
        let mut index = (0..k).map(|j| j * step).collect::<Vec<_>>();
        loop {
            if terms.len() == W::MAX_DIMENSION {
                return Err(Error::ResourceLimit);
            }
            terms.push(index.clone());
            let Some(pos) = (0..k)
                .rev()
                .find(|&i| index[i] + 1 + (k - i - 1) * step < n)
            else {
                break;
            };
            index[pos] += 1;
            for j in pos + 1..k {
                index[j] = index[j - 1] + step;
            }
        }
        Ok(Self { terms, exterior })
    }

    fn action(&self, a: &M) -> Result<M> {
        let n = self.terms.len();
        let Some(first) = self.terms.first() else {
            return Ok(M::zeros(0, 0));
        };
        let k = first.len();
        if k == 0 {
            return Ok(M::identity(1));
        }
        if self.exterior {
            if k == a.rows() {
                return Ok(M::new(1, 1, alloc::vec![a.determinant()]));
            }
            if k + 1 == a.rows() {
                let inverse = a.inverse().ok_or(Error::Domain)?;
                return Ok(complementary(&inverse, &a.determinant()));
            }
        } else {
            // Every entry x contributes a pure power x^k. Reduced
            // fractions cannot cancel in such an entry.
            let budget = 1usize << 16;
            if a.as_slice().iter().any(|x| {
                let bits = x.numerator().bit_len().max(x.denominator().bit_len());
                (bits - 1) as usize > (budget - 1) / k
            }) {
                return Err(Error::ResourceLimit);
            }
        }
        // The action is invertible, hence a coordinate matrix has
        // exactly one nonzero in every row and column.
        if let Some(rows) = a.coordinate_rows() {
            let mut out = M::zeros(n, n);
            for (j, term) in self.terms.iter().enumerate() {
                let mut value = Q::ONE;
                let mut key = Vec::with_capacity(k);
                for &col in term {
                    let row = rows[col];
                    value = value.mul(a.get(row, col));
                    if self.exterior && key.iter().filter(|&&x| x > row).count() % 2 != 0 {
                        value = value.neg()
                    }
                    key.push(row);
                }
                key.sort_unstable();
                let i = self.terms.binary_search(&key).expect("basis element");
                out.set(i, j, value);
            }
            return Ok(out);
        }
        if self.exterior {
            return Ok(M::from_fn(n, n, |i, j| {
                let (rows, cols) = (&self.terms[i], &self.terms[j]);
                M::from_fn(rows.len(), cols.len(), |r, c| {
                    a.get(rows[r], cols[c]).clone()
                })
                .determinant()
            }));
        }
        if a.rows() == 2 {
            return Ok(binary_power(a, k));
        }
        let mut result = M::zeros(n, n);
        for (j, term) in self.terms.iter().enumerate() {
            // Expand the product of transformed basis vectors one
            // factor at a time. Merge monomials after each step.
            let mut current = BTreeMap::from([(Vec::new(), Q::ONE)]);
            for &col in term {
                let mut next = BTreeMap::new();
                for (monomial, c) in current {
                    if c.is_zero() {
                        continue;
                    }
                    for row in 0..a.rows() {
                        let t = a.get(row, col);
                        if t.is_zero() {
                            continue;
                        }
                        let mut key = monomial.clone();
                        key.insert(key.partition_point(|&v| v < row), row);
                        let v = next.entry(key).or_insert(Q::ZERO);
                        *v = v.add(&t.mul(&c));
                    }
                }
                current = next;
            }
            for (monomial, c) in current {
                result.set(
                    self.terms.binary_search(&monomial).expect("basis element"),
                    j,
                    c,
                );
            }
        }
        Ok(result)
    }

    fn derivation(&self, a: &M) -> M {
        let n = self.terms.len();
        if n == 0 || a.as_slice().iter().all(Q::is_zero) {
            return M::zeros(n, n);
        }
        if self.exterior {
            // N has trace zero. The derivative on the penultimate
            // exterior power is the signed reversal of −Nᵀ.
            let k = self.terms[0].len();
            if k == a.rows() {
                return M::zeros(1, 1);
            }
            if k + 1 == a.rows() {
                return complementary(a, &Q::MINUS_ONE);
            }
        }
        let mut result = M::zeros(n, n);
        for (j, term) in self.terms.iter().enumerate() {
            for (pos, &col) in term.iter().enumerate() {
                if pos != 0 && term[pos - 1] == col {
                    continue;
                }
                let count = term[pos..].partition_point(|&x| x == col);
                for row in 0..a.rows() {
                    let t = a.get(row, col);
                    if t.is_zero() {
                        continue;
                    }
                    let mut key = term.clone();
                    key.remove(pos);
                    let dest = key.partition_point(|&v| v < row);
                    if self.exterior && key.get(dest) == Some(&row) {
                        continue;
                    }
                    key.insert(dest, row);
                    let i = self.terms.binary_search(&key).expect("basis element");
                    let value = if count > 1 {
                        result.get(i, j).add(&t.mul(&Q::from(count as i64)))
                    } else if self.exterior && pos.abs_diff(dest) % 2 == 1 {
                        result.get(i, j).sub(t)
                    } else {
                        result.get(i, j).add(t)
                    };
                    result.set(i, j, value);
                }
            }
        }
        result
    }
}

impl W {
    fn induced_power(&self, k: usize, exterior: bool) -> Result<Self> {
        if k == 1 {
            return Ok(self.clone());
        }
        let p = Power::new(self.dimension(), k, exterior)?;
        size(&self.group, p.terms.len())?;
        Self::induced(
            &self.group,
            self.degree,
            p.action(&self.frobenius)?,
            p.derivation(&self.monodromy),
            |i| p.action(&self.action[i]),
        )
    }

    /// Symmetric power in lexicographic order of nondecreasing tuples
    /// of basis indices. Supports k ≤ 256 and output dimension ≤ 256.
    pub fn symmetric_power(&self, k: usize) -> Result<Self> {
        self.induced_power(k, false)
    }

    /// Exterior power in lexicographic order of strictly increasing
    /// tuples of basis indices. Powers above the dimension vanish.
    pub fn exterior_power(&self, k: usize) -> Result<Self> {
        self.induced_power(k, true)
    }

    /// Top exterior power, including the inertia determinant.
    pub fn determinant(&self) -> Result<Self> {
        self.exterior_power(self.dimension())
    }
}

//! Symmetric and exterior powers in the ordered monomial basis.
use super::{Error, M, MatrixWeilDeligne as W, Q, Result, size};
use alloc::{collections::BTreeMap, vec::Vec};

struct Power {
    terms: Vec<Vec<usize>>,
    exterior: bool,
}

impl Power {
    fn new(n: usize, k: usize, exterior: bool) -> Result<Self> {
        let mut terms = Vec::new();
        if (n == 0 && k != 0) || (exterior && k > n) {
            return Ok(Self { terms, exterior });
        }
        if k > 48 {
            return Err(Error::ResourceLimit);
        }
        let step = usize::from(exterior);
        let mut index = (0..k).map(|j| j * step).collect::<Vec<_>>();
        loop {
            if terms.len() == 48 {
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

    fn action(&self, a: &M) -> M {
        let n = self.terms.len();
        if self.exterior {
            return M::from_fn(n, n, |i, j| {
                let (rows, cols) = (&self.terms[i], &self.terms[j]);
                M::from_fn(rows.len(), cols.len(), |r, c| {
                    a.get(rows[r], cols[c]).clone()
                })
                .determinant()
            });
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
        result
    }

    fn derivation(&self, a: &M) -> M {
        let n = self.terms.len();
        let mut result = M::zeros(n, n);
        for (j, term) in self.terms.iter().enumerate() {
            for (pos, &col) in term.iter().enumerate() {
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
                    let value = if self.exterior && pos.abs_diff(dest) % 2 == 1 {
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
            p.action(&self.frobenius),
            p.derivation(&self.monodromy),
            |i| Ok(p.action(&self.action[i])),
        )
    }

    /// Symmetric power in lexicographic order of nondecreasing tuples
    /// of basis indices. Supports k ≤ 48 and output dimension ≤ 48.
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

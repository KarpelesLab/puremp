//! Constructions that preserve the verified Weil–Deligne relations.
use super::{Error, InertiaGroup, M, MatrixWeilDeligne as W, Q, Result, check, size};
use alloc::vec::Vec;

fn direct(a: &M, b: &M) -> M {
    let n = a.rows() + b.rows();
    M::from_fn(n, n, |i, j| match (i < a.rows(), j < a.rows()) {
        (true, true) => a.get(i, j).clone(),
        (false, false) => b.get(i - a.rows(), j - a.rows()).clone(),
        _ => Q::ZERO,
    })
}

fn tensor(a: &M, b: &M) -> M {
    let m = b.rows();
    let n = a.rows() * m;
    M::from_fn(n, n, |i, j| a.get(i / m, j / m).mul(b.get(i % m, j % m)))
}

fn power(mut a: M, mut k: usize) -> Result<M> {
    let n = a.rows();
    let mut result = None;
    while k > 0 {
        if k % 2 == 1 {
            let r = match result {
                Some(ref prev) => a.mul(prev),
                None => a.clone(),
            };
            check(&r, n)?;
            result = Some(r);
        }
        k >>= 1;
        if k != 0 {
            a = a.mul(&a);
            check(&a, n)?;
        }
    }
    result.ok_or(Error::Domain)
}

impl W {
    // Algebraic constructions preserve all relations. Check each size
    // before storing an induced matrix, without repeating the Cayley walk.
    pub(super) fn induced(
        group: &InertiaGroup,
        degree: usize,
        frobenius: M,
        monodromy: M,
        mut at: impl FnMut(usize) -> Result<M>,
    ) -> Result<Self> {
        let n = frobenius.rows();
        size(group, n)?;
        check(&frobenius, n)?;
        check(&monodromy, n)?;
        let mut action = Vec::with_capacity(group.order());
        action.push(M::identity(n));
        for i in 1..group.order() {
            let a = at(i)?;
            check(&a, n)?;
            action.push(a);
        }
        Ok(Self {
            group: group.clone(),
            degree,
            frobenius,
            monodromy,
            action,
        })
    }

    fn common<'a>(&'a self, b: &'a Self) -> Result<&'a InertiaGroup> {
        if self.prime() != b.prime() || self.degree != b.degree {
            return Err(Error::Domain);
        }
        if self.group.order() == 1 {
            return Ok(&b.group);
        }
        if b.group.order() == 1 || self.group == b.group {
            return Ok(&self.group);
        }
        Err(Error::Domain)
    }

    fn at(&self, i: usize) -> &M {
        &self.action[if self.group.order() == 1 { 0 } else { i }]
    }

    /// Direct sum with the same labelled group and residue degree.
    /// An input with trivial quotient extends automatically to the other group.
    pub fn direct_sum(&self, b: &Self) -> Result<Self> {
        let group = self.common(b)?;
        size(group, self.dimension() + b.dimension())?;
        Self::induced(
            group,
            self.degree,
            direct(&self.frobenius, &b.frobenius),
            direct(&self.monodromy, &b.monodromy),
            |i| Ok(direct(self.at(i), b.at(i))),
        )
    }

    /// Tensor with diagonal inertia and monodromy N₁ ⊗ 1 + 1 ⊗ N₂.
    /// Requires the same group identification as [`Self::direct_sum`].
    pub fn tensor(&self, b: &Self) -> Result<Self> {
        let group = self.common(b)?;
        let (n, m) = (self.dimension(), b.dimension());
        size(group, n * m)?;
        let monodromy =
            tensor(&self.monodromy, &M::identity(m)).add(&tensor(&M::identity(n), &b.monodromy));
        Self::induced(
            group,
            self.degree,
            tensor(&self.frobenius, &b.frobenius),
            monodromy,
            |i| Ok(tensor(self.at(i), b.at(i))),
        )
    }

    /// Unramified base change of positive degree k. Keeps the original
    /// group labels and lower filtration. Fᵏ acts through φ^(f k).
    pub fn base_change(&self, k: usize) -> Result<Self> {
        if k == 0 {
            return Err(Error::Domain);
        }
        if k > (1 << 20) / self.degree {
            return Err(Error::ResourceLimit);
        }
        Ok(Self {
            degree: self.degree * k,
            frobenius: power(self.frobenius.clone(), k)?,
            ..self.clone()
        })
    }

    /// Contragredient. Frobenius and inertia act by inverse transposes,
    /// and the monodromy is −Nᵀ. Rational entries allow arbitrary duals.
    pub fn dual(&self) -> Result<Self> {
        let f = self.frobenius.inverse().ok_or(Error::Domain)?.transpose();
        Self::induced(
            &self.group,
            self.degree,
            f,
            self.monodromy.transpose().neg(),
            |i| {
                let j = (0..self.group.order())
                    .find(|&j| *self.group.product.get(i, j) == 0)
                    .ok_or(Error::Domain)?;
                Ok(self.action[j].transpose())
            },
        )
    }

    /// Multiply geometric Frobenius by a nonzero rational scalar.
    pub fn unramified_twist(&self, scalar: &Q) -> Result<Self> {
        if scalar.is_zero() {
            return Err(Error::Domain);
        }
        if scalar.numerator().bit_len() > 1 << 16 || scalar.denominator().bit_len() > 1 << 16 {
            return Err(Error::ResourceLimit);
        }
        let f = self.frobenius.scalar_mul(scalar);
        check(&f, self.dimension())?;
        Ok(Self {
            frobenius: f,
            ..self.clone()
        })
    }

    /// Pull back the action along a supplied map from a new group to
    /// this one. Checks multiplication and Frobenius compatibility over
    /// the prime field. Conductors use the new group's filtration.
    pub fn pullback(&self, group: InertiaGroup, labels: &[usize]) -> Result<Self> {
        let n = group.order();
        if group.prime() != self.prime()
            || labels.len() != n
            || labels.iter().any(|&i| i >= self.group.order())
        {
            return Err(Error::Domain);
        }
        for i in 0..n {
            if labels[group.frobenius[i]] != self.group.frobenius[labels[i]]
                || (0..n).any(|j| {
                    labels[*group.product.get(i, j)]
                        != *self.group.product.get(labels[i], labels[j])
                })
            {
                return Err(Error::Domain);
            }
        }
        Self::induced(
            &group,
            self.degree,
            self.frobenius.clone(),
            self.monodromy.clone(),
            |i| Ok(self.action[labels[i]].clone()),
        )
    }
}

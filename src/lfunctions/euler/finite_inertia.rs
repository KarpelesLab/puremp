//! Explicit finite quotients of inertia with geometric Frobenius action.
use crate::{Error, Int, Matrix, Result};
use alloc::{vec, vec::Vec};

mod numbering;
mod representation;
pub use representation::{MatrixWeilDeligne, RamificationPiece};

const MAX_BREAK: usize = 1 << 20;

/// A labelled finite inertia group with a geometric Frobenius automorphism
/// and lower ramification groups. Zero labels the identity. Equality uses
/// the actual labels, including the chosen Frobenius action.
///
/// The checks enforce group, filtration and tame quotient relations.
/// They do not establish realization by an extension of a local field.
///
/// ```
/// use puremp::lfunctions::InertiaGroup;
/// let tame = InertiaGroup::tame(2, 3)?;
/// assert_eq!(tame.frobenius(), [0, 2, 1]);
/// let wild = InertiaGroup::cyclic(2, 4, 1, &[(2, 4), (6, 2)])?;
/// assert_eq!(wild.lower_order(2), 4);
/// assert_eq!(wild.lower_order(3), 2);
/// assert_eq!(wild.lower_order(7), 1);
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InertiaGroup {
    prime: usize,
    product: Matrix<usize>,
    frobenius: Vec<usize>,
    wild: Vec<(usize, Vec<usize>)>,
    generators: Vec<usize>,
}

impl InertiaGroup {
    /// Largest order supported by the explicit multiplication table.
    pub const MAX_ORDER: usize = 1024;

    /// Specify all products, the permutation induced by geometric Frobenius
    /// and the successive nontrivial wild groups. Use one pair `(end, G)`
    /// for each constant run of Gᵢ, starting with i = 1 and including end.
    /// List each member once, including zero. The trivial tail is implicit.
    ///
    /// The order is at most 1024 and the last lower break at most 2²⁰.
    /// Invalid data give [`Error::Domain`]. Exceeding a size bound gives
    /// [`Error::ResourceLimit`].
    pub fn new(
        prime: usize,
        product: Matrix<usize>,
        frobenius: Vec<usize>,
        mut wild: Vec<(usize, Vec<usize>)>,
    ) -> Result<Self> {
        let n = product.rows();
        if n > Self::MAX_ORDER || wild.len() > Self::MAX_ORDER {
            return Err(Error::ResourceLimit);
        }
        if n == 0
            || product.cols() != n
            || frobenius.len() != n
            || !Int::from(prime).is_prime_bpsw()
            || product.as_slice().iter().any(|&v| v >= n)
        {
            return Err(Error::Domain);
        }
        let op = |i, j| *product.get(i, j);
        let mut inverse = vec![0; n];
        let mut seen = vec![false; n];
        for i in 0..n {
            let f = frobenius[i];
            if f >= n || seen[f] || op(i, 0) != i || op(0, i) != i {
                return Err(Error::Domain);
            }
            seen[f] = true;
            inverse[i] = (0..n)
                .find(|&j| op(i, j) == 0 && op(j, i) == 0)
                .ok_or(Error::Domain)?;
        }
        // Every label is a left-associated word in the generators.
        // If (xy)z = x(yz) holds for all x,y, the generator checks
        // give (xy)(zg) = ((xy)z)g = (x(yz))g = x((yz)g) = x(y(zg)).
        // Start with z=1. This proves associativity even though the
        // words were constructed before the table was verified.
        let generators = generators(&product)?;
        for i in 0..n {
            for j in 0..n {
                let ij = op(i, j);
                if frobenius[ij] != op(frobenius[i], frobenius[j])
                    || generators.iter().any(|&k| op(ij, k) != op(i, op(j, k)))
                {
                    return Err(Error::Domain);
                }
            }
        }
        let mut depths = vec![0; n];
        let (mut start, mut previous) = (0, n + 1);
        for (end, group) in &mut wild {
            if *end > MAX_BREAK {
                return Err(Error::ResourceLimit);
            }
            if *end <= start || group.len() <= 1 || group.len() >= previous {
                return Err(Error::Domain);
            }
            group.sort_unstable();
            if group[0] != 0 {
                return Err(Error::Domain);
            }
            for &i in group.iter() {
                // This also rejects duplicate elements within one level.
                if i >= n || depths[i] != start {
                    return Err(Error::Domain);
                }
                depths[i] = *end;
            }
            previous = group.len();
            start = *end;
        }
        depths[0] = usize::MAX;
        let result = Self {
            prime,
            product,
            frobenius,
            wild,
            generators,
        };
        result.check_filtration(&depths, &inverse)?;
        Ok(result)
    }

    fn check_filtration(&self, d: &[usize], inv: &[usize]) -> Result<()> {
        let n = self.order();
        let p = self.prime;
        let op = |i, j| *self.product.get(i, j);
        let size = self.wild.first().map_or(1, |(_, g)| g.len());
        let mut k = size;
        while k.is_multiple_of(p) {
            k /= p;
        }
        if k != 1 || !n.is_multiple_of(size) || (n / size).is_multiple_of(p) {
            return Err(Error::Domain);
        }
        let mut cyclic = false;
        for i in 0..n {
            if d[self.frobenius[i]] != d[i] {
                return Err(Error::Domain);
            }
            // The action on tame inertia is inverse to raising to p.
            if d[op(self.power(self.frobenius[i], p), inv[i])] == 0 {
                return Err(Error::Domain);
            }
            if i != 0 && d[i] > 0 && d[self.power(i, p)] <= d[i] {
                return Err(Error::Domain);
            }
            if !cyclic {
                let mut x = i;
                let mut order = 1;
                while d[x] == 0 && order < n / size {
                    x = op(x, i);
                    order += 1;
                }
                cyclic = order == n / size && d[x] != 0;
            }
            for j in 0..n {
                // Closure, normality and [G_i,G_j] contained in G_{i+j}.
                let ij = op(i, j);
                let comm = op(op(ij, inv[i]), inv[j]);
                if d[ij] < d[i].min(d[j]) || d[comm] < d[i].saturating_add(d[j]) {
                    return Err(Error::Domain);
                }
            }
        }
        if !cyclic {
            return Err(Error::Domain);
        }
        Ok(())
    }

    fn power(&self, mut x: usize, mut e: usize) -> usize {
        let mut y = 0;
        while e > 0 {
            if e % 2 == 1 {
                y = *self.product.get(y, x);
            }
            x = *self.product.get(x, x);
            e >>= 1;
        }
        y
    }

    /// Trivial inertia over the prime p.
    pub fn trivial(prime: usize) -> Result<Self> {
        Self::tame(prime, 1)
    }

    /// Cyclic tame inertia of the given order prime to p. Label i
    /// denotes the i-th power of a generator. Frobenius sends that
    /// generator to its inverse-p power.
    pub fn tame(prime: usize, order: usize) -> Result<Self> {
        if order > Self::MAX_ORDER {
            return Err(Error::ResourceLimit);
        }
        if order == 0 {
            return Err(Error::Domain);
        }
        let exponent = (0..order)
            .find(|&i| i * (prime % order) % order == 1 % order)
            .ok_or(Error::Domain)?;
        Self::cyclic(prime, order, exponent, &[])
    }

    /// Cyclic group labelled by exponents. Give the Frobenius image
    /// of label 1 and pairs of (last lower index, subgroup order).
    /// For example, the quadratic character of conductor 8 has
    /// `InertiaGroup::cyclic(2, 2, 1, &[(2, 2)])`.
    pub fn cyclic(
        prime: usize,
        order: usize,
        image: usize,
        wild: &[(usize, usize)],
    ) -> Result<Self> {
        if order > Self::MAX_ORDER || wild.len() > Self::MAX_ORDER {
            return Err(Error::ResourceLimit);
        }
        if image >= order {
            return Err(Error::Domain);
        }
        let mut groups = Vec::new();
        for &(end, size) in wild {
            if size == 0 || !order.is_multiple_of(size) {
                return Err(Error::Domain);
            }
            groups.push((end, (0..order).step_by(order / size).collect()));
        }
        Self::new(
            prime,
            Matrix::from_fn(order, order, |i, j| (i + j) % order),
            (0..order).map(|i| i * image % order).collect(),
            groups,
        )
    }

    /// Residue characteristic.
    pub fn prime(&self) -> usize {
        self.prime
    }

    /// Order of the whole finite inertia group G₀.
    pub fn order(&self) -> usize {
        self.product.rows()
    }

    /// Multiplication table in the supplied labelling.
    pub fn multiplication(&self) -> &Matrix<usize> {
        &self.product
    }

    /// Permutation induced by geometric Frobenius over the prime field.
    pub fn frobenius(&self) -> &[usize] {
        &self.frobenius
    }

    /// A deterministic list of generators, in increasing label order.
    pub fn generators(&self) -> &[usize] {
        &self.generators
    }

    /// Nontrivial lower ramification groups starting at G₁.
    pub fn wild_groups(&self) -> &[(usize, Vec<usize>)] {
        &self.wild
    }

    /// Order of the group at a lower index, including the trivial tail.
    pub fn lower_order(&self, index: usize) -> usize {
        if index == 0 {
            return self.order();
        }
        self.wild
            .iter()
            .find(|(end, _)| *end >= index)
            .map_or(1, |(_, g)| g.len())
    }
}

// Adjoin the smallest missing element and close under right
// multiplication by the generators chosen so far.
fn generators(product: &Matrix<usize>) -> Result<Vec<usize>> {
    let n = product.rows();
    let mut seen = vec![false; n];
    seen[0] = true;
    let mut gen_set = Vec::new();
    let mut queue = vec![0];
    for i in 1..n {
        if seen[i] {
            continue;
        }
        let previous = queue.len();
        gen_set.push(i);
        let mut j = 0;
        while j < queue.len() {
            for &g in &gen_set {
                let t = *product.get(queue[j], g);
                if !seen[t] {
                    seen[t] = true;
                    queue.push(t);
                }
            }
            j += 1;
        }
        // A strictly larger subgroup has at least twice as many
        // elements. Reject impossible growth even on malformed input
        // to keep the generator count bounded by floor(log2 n).
        if queue.len() < 2 * previous || !n.is_multiple_of(queue.len()) {
            return Err(Error::Domain);
        }
    }
    Ok(gen_set)
}

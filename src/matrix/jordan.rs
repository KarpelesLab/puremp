//! Jordan chains at a specified rational eigenvalue.
use super::Matrix;
use crate::{Rational as Q, Result};
use alloc::vec::Vec;
type M = Matrix<Q>;

// Columns of D_k = ker N ∩ im N^(k-1), paired with preimages under
// N^(k-1). Retain only the final k in each run of equal subspaces.
struct Layer {
    k: usize,
    bottoms: M,
    tops: M,
}

impl M {
    fn shifted(&self, eigenvalue: &Q) -> Self {
        let mut a = self.clone();
        for i in 0..self.rows {
            a.set(i, i, self.get(i, i).sub(eigenvalue));
        }
        a
    }

    /// Jordan block sizes at the specified rational eigenvalue, sorted
    /// in ascending order and repeated according to multiplicity.
    /// Returns an empty vector for an absent eigenvalue, `None` for a
    /// nonsquare matrix. Other eigenvalues need not be rational.
    pub fn jordan_block_lengths(&self, eigenvalue: &Q) -> Option<Vec<usize>> {
        if !self.is_square() {
            return None;
        }
        let n = self.rows;
        let a = self.shifted(eigenvalue);
        let mut image = a.image_basis();
        let mut count = n - image.cols();
        let mut result = Vec::new();
        // rank N^(k-1) − rank N^k counts chains of length at least k.
        let mut k = 1;
        while count != 0 {
            let next = if image.cols() == 0 {
                M::zeros(n, 0)
            } else {
                a.mul(&image).image_basis()
            };
            let longer = image.cols() - next.cols();
            result.extend(core::iter::repeat_n(k, count - longer));
            count = longer;
            image = next;
            k += 1;
        }
        Some(result)
    }

    /// Basis columns and block lengths for one rational eigenvalue.
    /// Columns are grouped into chains of ascending length, eigenvector
    /// first. For consecutive columns in a chain (A − λI)vⱼ = vⱼ₋₁.
    /// The basis has zero columns if λ is absent. Returns `None` for
    /// a nonsquare matrix. Does not require the other eigenvalues.
    pub fn jordan_chains(&self, eigenvalue: &Q) -> Option<(Self, Vec<usize>)> {
        if !self.is_square() {
            return None;
        }
        let a = self.shifted(eigenvalue);
        let chains = a.chain_ends(|_| Ok(())).ok()?;
        let width = chains.iter().map(|(k, b, _)| k * b.cols()).sum();
        let mut basis = M::zeros(self.rows, width);
        let mut lengths = Vec::new();
        let mut start = 0;
        for (k, bottom, mut x) in chains {
            let count = x.cols();
            lengths.extend(core::iter::repeat_n(k, count));
            for step in (0..k).rev() {
                let block = if step == 0 { &bottom } else { &x };
                for j in 0..count {
                    for i in 0..self.rows {
                        basis.set(i, start + k * j + step, block.get(i, j).clone());
                    }
                }
                if step > 1 {
                    x = a.mul(&x);
                }
            }
            start += k * count;
        }
        Some((basis, lengths))
    }

    // Return (k, eigenvectors, chain tops) for all chains at zero.
    // Monodromy uses only the eigenvectors and applies its own bit budget.
    pub(crate) fn chain_ends(
        &self,
        check: impl Fn(&Self) -> Result<()>,
    ) -> Result<Vec<(usize, M, M)>> {
        let n = self.rows;
        let mut labels: Vec<_> = (0..n).collect();
        let mut image = Self::identity(n);
        let mut layers: Vec<Layer> = Vec::new();
        let mut k = 1;
        while !labels.is_empty() {
            // image consists of the independent columns of N^(k-1)
            // specified by labels. The kernel of its composite with N
            // gives all length-k chains, possibly extendible.
            let t = if k == 1 {
                self.clone()
            } else {
                self.mul(&image)
            };
            check(&t)?;
            let (pivots, kernel) = t.image_kernel_indices();
            if kernel.cols() == 0 {
                break;
            }
            check(&kernel)?;
            let bottoms = if k == 1 {
                kernel.clone()
            } else {
                image.mul(&kernel)
            };
            check(&bottoms)?;
            let mut tops = M::zeros(n, kernel.cols());
            for (i, &row) in labels.iter().enumerate() {
                for j in 0..kernel.cols() {
                    tops.set(row, j, kernel.get(i, j).clone());
                }
            }
            if layers
                .last()
                .is_some_and(|x| x.bottoms.cols() == bottoms.cols())
            {
                layers.pop();
            }
            layers.push(Layer { k, bottoms, tops });
            labels = pivots.iter().map(|&j| labels[j]).collect();
            image = t.select_columns(&pivots);
            k += 1;
        }

        // Extend a basis of D_(k+1) to one of D_k. The chosen columns
        // lift to chains of length exactly k. Total stored columns across
        // all the D_k are bounded by n.
        let mut result = Vec::with_capacity(layers.len());
        for pair in layers.windows(2) {
            let (layer, longer) = (&pair[0], &pair[1].bottoms);
            let r = longer.cols();
            let joined = M::from_fn(n, r + layer.bottoms.cols(), |i, j| {
                if j < r {
                    longer.get(i, j)
                } else {
                    layer.bottoms.get(i, j - r)
                }
                .clone()
            });
            let (_, pivots) = joined.skeleton_indices();
            let selected: Vec<_> = pivots[r..].iter().map(|j| j - r).collect();
            result.push((
                layer.k,
                layer.bottoms.select_columns(&selected),
                layer.tops.select_columns(&selected),
            ));
        }
        if let Some(layer) = layers.pop() {
            result.push((layer.k, layer.bottoms, layer.tops));
        }
        Ok(result)
    }
}

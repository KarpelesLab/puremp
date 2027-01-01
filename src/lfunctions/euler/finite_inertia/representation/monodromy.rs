//! Frobenius and inertia on the primitive quotients of monodromy.
use super::{Error, M, MatrixWeilDeligne as W, Q, Result, check_bits};
use alloc::{vec, vec::Vec};

impl W {
    /// For each Jordan length k in increasing order, give the parameter
    /// on Dₖ / Dₖ₊₁ where Dₖ = ker N ∩ im Nᵏ⁻¹. Its dimension counts
    /// blocks of that length. Frobenius acts at the kernel end of each
    /// chain, and the induced monodromy is zero.
    ///
    /// These are graded pieces. A Frobenius-stable splitting of the
    /// filtration is not assumed. Omit zero-dimensional pieces. The
    /// intermediate bases and returned matrices use the same bit budget
    /// as [`Self::from_generators`].
    pub fn monodromy_primitives(&self) -> Result<Vec<(usize, Self)>> {
        let n = self.dimension();
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.monodromy.as_slice().iter().all(Q::is_zero) {
            return Ok(vec![(1, self.clone())]);
        }
        let ends = self.monodromy.chain_ends(check_bits)?;
        let rank = ends.iter().map(|(_, b, _)| b.cols()).sum();
        // Concatenating the bottom vectors in ascending length gives
        // a basis of ker N whose suffixes span the D_k.
        let mut basis = M::zeros(n, rank);
        let mut offset = 0;
        for (_, b, _) in &ends {
            for i in 0..n {
                for j in 0..b.cols() {
                    basis.set(i, offset + j, b.get(i, j).clone());
                }
            }
            offset += b.cols();
        }
        check_bits(&basis)?;
        let (rows, _) = basis.skeleton_indices();
        let minor = M::from_fn(rank, rank, |i, j| basis.get(rows[i], j).clone());
        let inv = minor.inverse().ok_or(Error::Domain)?;
        check_bits(&inv)?;

        // A preserves each D_k, so the diagonal blocks give precisely
        // the induced quotient actions. Form only the selected rows.
        let mut result = Vec::with_capacity(ends.len());
        let mut offset = 0;
        for (k, b, _) in ends {
            let d = b.cols();
            let coords = M::from_fn(d, rank, |i, j| inv.get(offset + i, j).clone());
            let restrict = |a: &M| {
                let selected = M::from_fn(rank, n, |i, j| a.get(rows[i], j).clone());
                coords.mul(&selected.mul(&b))
            };
            let w = Self::induced(
                &self.group,
                self.degree,
                restrict(&self.frobenius),
                M::zeros(d, d),
                |i| Ok(restrict(&self.action[i])),
            )?;
            result.push((k, w));
            offset += d;
        }
        Ok(result)
    }
}

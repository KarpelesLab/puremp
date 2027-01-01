//! Symmetric and exterior powers with the monodromy grading intact.
use super::{
    Builder, DirichletCharacter, Error, EulerFactor, Int, MAX_DEGREE, MAX_LIMBS, Result,
    WeilDeligne, WeilDeligneBlock, charge,
};
use alloc::{vec, vec::Vec};

fn line() -> Result<EulerFactor> {
    EulerFactor::from_parameters(&[Int::ONE])
}

// Called for n,k >= 2 and k <= n/2 for exterior powers. Reject a large
// result before any recursion, polynomial products or q powers.
fn check_dimension(n: usize, k: usize, exterior: bool) -> Result<()> {
    if k > MAX_DEGREE {
        return Err(Error::ResourceLimit);
    }
    let top = if exterior { n } else { n + k - 1 };
    let mut d = 1;
    for i in 1..=k.min(top - k) {
        d = d * (top + 1 - i) / i;
        if d > MAX_DEGREE {
            return Err(Error::ResourceLimit);
        }
    }
    Ok(())
}

fn power(f: &EulerFactor, k: usize, exterior: bool) -> Result<EulerFactor> {
    if exterior {
        f.exterior_power(k)
    } else {
        f.symmetric_power(k)
    }
}

// In a single string every choice at weight r has the same eigenvalue.
// The lower half of the Gaussian binomial counts partitions in an a by b
// rectangle. Each partial polynomial counts a smaller rectangle, so its
// coefficients are bounded by the final dimension (at most 4096).
fn multiplicities(a: usize, b: usize) -> Vec<usize> {
    let mut counts = vec![0usize; a * b / 2 + 1];
    counts[0] = 1;
    for i in 1..=a.min(b) {
        // Multiply by (1 - t^(max(a,b)+i))/(1 - t^i). Divide first
        // so no signed intermediate coefficients are needed.
        for j in i..counts.len() {
            counts[j] += counts[j - i];
        }
        let shift = a.max(b) + i;
        for j in (shift..counts.len()).rev() {
            counts[j] -= counts[j - shift];
        }
    }
    // Remove the contributions from strings which began earlier.
    for j in (1..counts.len()).rev() {
        counts[j] -= counts[j - 1];
    }
    counts
}

// For a length-m family U of strings, choose c_j factors at level j.
// This contributes the tensor product of Sym^c_j(U) or wedge^c_j(U)
// to weight sum(j*c_j), after removing that power of q. Only the lower
// half is needed. Keep the polynomial arithmetic over the integers.
struct Weights {
    levels: usize,
    powers: Vec<EulerFactor>,
    sums: Vec<Option<EulerFactor>>,
    remaining: usize,
}

impl Weights {
    fn collect(
        &mut self,
        j: usize,
        left: usize,
        weight: usize,
        product: &EulerFactor,
    ) -> Result<()> {
        if weight + j * left >= self.sums.len() {
            return Ok(());
        }
        if left == 0 {
            let slot = &mut self.sums[weight];
            let sum = match slot.take() {
                Some(f) => f.direct_sum(product)?,
                None => product.clone(),
            };
            // Bound cumulative coefficient work, including partial sums.
            for c in sum.polynomial().coeffs() {
                charge(&mut self.remaining, c)?;
            }
            *slot = Some(sum);
            return Ok(());
        }
        let cap = self.powers.len() - 1;
        let first = left.saturating_sub((self.levels - j - 1) * cap);
        for c in first..=left.min(cap) {
            if c == 0 {
                self.collect(j + 1, left, weight, product)?;
            } else {
                let next = product.tensor(&self.powers[c])?;
                self.collect(j + 1, left - c, weight + j * c, &next)?;
            }
        }
        Ok(())
    }
}

impl WeilDeligne {
    /// Symmetric power of the entire local parameter, retaining monodromy
    /// and the action of inertia. The zeroth power is the trivial line
    /// over the current residue field. The dimension limit applies to
    /// the full result, including strings invisible to the Euler factor.
    pub fn symmetric_power(&self, k: usize) -> Result<Self> {
        self.power(k, false)
    }

    /// Exterior power before taking inertia invariants. For dimension n,
    /// the nth power is the determinant and higher powers have dimension
    /// zero. The zeroth power is the trivial line.
    pub fn exterior_power(&self, k: usize) -> Result<Self> {
        self.power(k, true)
    }

    fn power(&self, k: usize, exterior: bool) -> Result<Self> {
        let n = self.dimension();
        let mut out = Builder::default();
        if k == 0 {
            out.push(WeilDeligneBlock {
                kernel: line()?,
                length: 1,
                inertia: DirichletCharacter::principal(1)?,
                exponent: 0,
            })?;
        } else if n == 0 || (exterior && k > n) {
            return Ok(out.finish(self.prime, self.degree));
        } else if k == 1 {
            return Ok(self.clone());
        } else if exterior && k == n {
            return self.determinant();
        } else if exterior && k > n / 2 {
            // wedge^k V = (wedge^(n-k) V)^dual tensor det V. Apply the
            // determinant scalar before division and its inertia once.
            let smaller = self.power(n - k, true)?;
            let mut det = self.determinant()?;
            let scale = det.blocks[0].kernel.determinant();
            let dual = smaller.scaled_dual(&scale)?;
            if det.blocks[0].exponent == 0 {
                return Ok(dual);
            }
            det.blocks[0].kernel = line()?;
            return dual.tensor(&det);
        } else {
            if n > 1 {
                check_dimension(n, k, exterior)?;
            }
            if let [b] = self.blocks.as_slice() {
                self.block_power(b, k, exterior, &mut out)?;
            } else {
                // Powers distribute over a direct sum. Split the list in
                // half so recursion never follows a long chain of lines.
                let (a, b) = self.blocks.split_at(self.blocks.len() / 2);
                let part = |s: &[WeilDeligneBlock]| Self {
                    prime: self.prime,
                    degree: self.degree,
                    blocks: s.to_vec(),
                };
                let (a, b) = (part(a), part(b));
                let (lo, hi) = if exterior {
                    (k.saturating_sub(b.dimension()), k.min(a.dimension()))
                } else {
                    (0, k)
                };
                for i in lo..=hi {
                    let term = if i == 0 {
                        b.power(k, exterior)?
                    } else if i == k {
                        a.power(k, exterior)?
                    } else {
                        a.power(i, exterior)?.tensor(&b.power(k - i, exterior)?)?
                    };
                    for block in term.blocks {
                        out.push(block)?;
                    }
                }
            }
        }
        Ok(out.finish(self.prime, self.degree))
    }

    fn block_power(
        &self,
        b: &WeilDeligneBlock,
        k: usize,
        exterior: bool,
        out: &mut Builder,
    ) -> Result<()> {
        let inertia = b.inertia.pow(k as u64).primitive();
        let exponent = inertia.modulus().ilog(self.prime) as usize;
        let m = b.length;
        let d = b.kernel.degree();
        let top = k * (m - 1);
        let mut emit = |r: usize, kernel: EulerFactor| -> Result<()> {
            if kernel.degree() == 0 {
                return Ok(());
            }
            let kernel = if r == 0 {
                kernel
            } else {
                kernel.scale_parameters(&self.q_power(r)?)?
            };
            out.push(WeilDeligneBlock {
                length: top - 2 * r + 1,
                kernel,
                inertia: inertia.clone(),
                exponent,
            })
        };
        if m == 1 || (d == 1 && m == 2 && !exterior) {
            return emit(0, power(&b.kernel, k, exterior)?);
        }
        if k == 2 {
            // In the tensor square of two length-m strings the swap
            // acts on the jth summand by (-1)^j.
            let even = power(&b.kernel, 2, exterior)?;
            let odd = power(&b.kernel, 2, !exterior)?;
            for j in 0..m {
                emit(
                    j,
                    if j.is_multiple_of(2) {
                        even.clone()
                    } else {
                        odd.clone()
                    },
                )?;
            }
            return Ok(());
        }
        if d == 1 {
            // For an exterior power, subtract the staircase 0,...,k-1
            // from increasing indices to obtain nondecreasing indices.
            let (width, start) = if exterior {
                (m - k, k * (k - 1) / 2)
            } else {
                (m - 1, 0)
            };
            let base = b.kernel.symmetric_power(k)?;
            for (i, copies) in multiplicities(k, width).into_iter().enumerate() {
                if copies != 0 {
                    emit(start + i, base.direct_sum_power(copies)?)?;
                }
            }
            return Ok(());
        }
        let cap = if exterior { k.min(d) } else { k };
        let mut weights = Weights {
            levels: m,
            powers: Vec::with_capacity(cap + 1),
            sums: vec![None; top / 2 + 1],
            remaining: MAX_LIMBS,
        };
        for c in 0..=cap {
            let f = power(&b.kernel, c, exterior)?;
            for a in f.polynomial().coeffs() {
                charge(&mut weights.remaining, a)?;
            }
            weights.powers.push(f);
        }
        weights.collect(0, k, 0, &line()?)?;
        let mut last = EulerFactor::new(vec![Int::ONE])?;
        for (r, slot) in weights.sums.into_iter().enumerate() {
            let Some(current) = slot else {
                debug_assert_eq!(last.degree(), 0);
                continue;
            };
            // Every string beginning below r contributes one copy to
            // both adjacent weights. Divide those copies out exactly.
            emit(r, current.exact_quotient(&last)?)?;
            last = current;
        }
        Ok(())
    }
}

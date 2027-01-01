//! Rational break spaces via differences of nested averaging operators.
use super::{M, MatrixWeilDeligne as W, Q, Result};
use alloc::vec::Vec;

/// One nonzero summand of a [`MatrixWeilDeligne`](W) representation.
/// Columns of `basis` embed the summand in the original representation.
/// The map `coordinates` is its left inverse and kills the other summands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamificationPiece {
    /// Upper break, with −1 for finite inertia invariants and 0 for
    /// the complementary tame space.
    pub upper: Q,
    /// Inclusion of this break space in the original representation.
    pub basis: M,
    /// Projection to coordinates in this basis.
    pub coordinates: M,
    /// Restricted matrices, retaining the group and residue degree.
    pub parameter: W,
}

impl RamificationPiece {
    /// The canonical idempotent in the original basis. In general it
    /// need not be symmetric.
    pub fn projector(&self) -> M {
        self.basis.mul(&self.coordinates)
    }
}

impl W {
    // At each break, the first lower group strictly after the break
    // acquires the indicated new fixed vectors. Index zero gives Vᴵ.
    fn gains(&self) -> impl Iterator<Item = (Q, usize, usize)> + '_ {
        let mut previous = 0;
        [(Q::MINUS_ONE, 0), (Q::ZERO, 1)]
            .into_iter()
            .chain(
                self.group.runs().map(|(end, area, _)| {
                    (Q::new(area.into(), self.group.order().into()), end + 1)
                }),
            )
            .filter_map(move |(upper, i)| {
                if previous == self.dimension() {
                    return None;
                }
                let rank = self.fixed_dimension(i);
                let gain = rank - previous;
                previous = rank;
                (gain != 0).then_some((upper, i, gain))
            })
    }

    /// Nonzero multiplicities as (upper break, dimension), in ascending
    /// order. The finite inertia invariants have label −1, independent
    /// of N. The tame complement has label 0. The sum of positive
    /// breaks times their multiplicities is [`Self::swan_conductor`].
    /// Uses only traces of inertia matrices.
    pub fn break_profile(&self) -> Vec<(Q, usize)> {
        self.gains().map(|(upper, _, rank)| (upper, rank)).collect()
    }

    fn average(&self, index: usize) -> M {
        let n = self.dimension();
        let labels = self.group.wild.iter().find(|(end, _)| *end >= index);
        let order = self.group.lower_order(index);
        let scale = Q::new(1.into(), order.into());
        M::from_fn(n, n, |i, j| {
            let mut sum = Q::ZERO;
            for k in 0..order {
                let label = if index == 0 {
                    k
                } else {
                    labels.map_or(0, |(_, h)| h[k])
                };
                sum = sum.add(self.action[label].get(i, j));
            }
            sum.mul(&scale)
        })
    }

    /// Split into the summands in [`Self::break_profile`] order. The
    /// projections commute with Frobenius, monodromy and all of inertia.
    /// The same matrix size bounds apply as for [`Self::from_generators`].
    pub fn break_decomposition(&self) -> Result<Vec<RamificationPiece>> {
        let n = self.dimension();
        let mut previous = M::zeros(n, n);
        let mut result = Vec::new();
        let mut rank = 0;
        for (upper, index, gain) in self.gains() {
            rank += gain;
            let next = if rank == n {
                M::identity(n)
            } else {
                self.average(index)
            };
            // For a projector P = B C of rank r, B injective and C
            // surjective imply C B = I. Thus the rank factorization
            // supplies both coordinate maps in a single elimination.
            let (basis, coordinates, parameter) = if gain == n {
                (next.clone(), next.clone(), self.clone())
            } else {
                let (b, c) = next.sub(&previous).rank_factorization();
                debug_assert_eq!(b.cols(), gain);
                let restrict = |a: &M| c.mul(&a.mul(&b));
                let v = Self::induced(
                    &self.group,
                    self.degree,
                    restrict(&self.frobenius),
                    restrict(&self.monodromy),
                    |i| Ok(restrict(&self.action[i])),
                )?;
                (b, c, v)
            };
            previous = next;
            result.push(RamificationPiece {
                upper,
                basis,
                coordinates,
                parameter,
            });
        }
        Ok(result)
    }
}

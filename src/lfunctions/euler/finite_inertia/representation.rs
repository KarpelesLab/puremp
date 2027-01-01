//! Exact Weil–Deligne representations of a specified finite inertia quotient.
use super::InertiaGroup;
use crate::{Error, Int, Matrix, Rational as Q, Result, RingMatrix, lfunctions::EulerFactor};
use alloc::{vec, vec::Vec};

mod breaks;
mod characters;
mod constructions;
pub use breaks::RamificationPiece;
mod monodromy;
mod operations;
mod powers;

type M = Matrix<Q>;

/// Matrices over the rationals for a finite inertia quotient, geometric
/// Frobenius F and monodromy N. The matrices act on column vectors.
/// The group may be nonabelian, and Frobenius may permute inertia types.
/// Equality compares the labelled group and matrices in the supplied basis.
///
/// Up to 256 dimensions and 2²⁰ matrix entries across the representation.
/// Each matrix has a total numerator and denominator bit budget of
/// max(2¹⁶, 128 times its number of entries). An individual numerator
/// or denominator has at most 2¹⁶ bits. The residue degree
/// is at most 2²⁰. Invalid relations give [`Error::Domain`] and excessive
/// dimensions or bit counts give [`Error::ResourceLimit`].
#[doc = include_str!("../../../../docs/finite_inertia.md")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixWeilDeligne {
    group: InertiaGroup,
    degree: usize,
    frobenius: M,
    monodromy: M,
    action: Vec<M>,
}

fn size(g: &InertiaGroup, n: usize) -> Result<()> {
    if n > MatrixWeilDeligne::MAX_DIMENSION || n * n * (g.order() + 2) > 1 << 20 {
        return Err(Error::ResourceLimit);
    }
    Ok(())
}

fn check(a: &M, n: usize) -> Result<()> {
    if a.rows() != n || a.cols() != n {
        return Err(Error::Domain);
    }
    check_bits(a)
}

fn bit_budget(entries: usize) -> usize {
    (1 << 16).max(128 * entries)
}

fn check_bits(a: &M) -> Result<()> {
    let mut budget = bit_budget(a.as_slice().len());
    for x in a.as_slice() {
        for z in [x.numerator(), x.denominator()] {
            if z.bit_len() > 1 << 16 {
                return Err(Error::ResourceLimit);
            }
            budget = budget
                .checked_sub(z.bit_len() as usize)
                .ok_or(Error::ResourceLimit)?;
        }
    }
    Ok(())
}

impl MatrixWeilDeligne {
    /// Maximum dimension of a rational parameter. The total storage
    /// bound can reduce this for large groups.
    pub const MAX_DIMENSION: usize = 256;

    /// Construct over the prime field. Supply one matrix for each label
    /// in [`InertiaGroup::generators`], in that order. For trivial
    /// inertia pass an empty slice. Verifies invertibility of F, all
    /// group relations, commutation with N, Frobenius conjugation and
    /// p F N = N F. The latter forces N to be nilpotent in characteristic zero.
    pub fn from_generators(
        group: InertiaGroup,
        frobenius: M,
        monodromy: M,
        generators: &[M],
    ) -> Result<Self> {
        let n = frobenius.rows();
        size(&group, n)?;
        if group.generators.len() != generators.len() {
            return Err(Error::Domain);
        }
        check(&frobenius, n)?;
        check(&monodromy, n)?;
        for g in generators {
            check(g, n)?;
        }
        let p = Q::from_integer(Int::from(group.prime));
        let has_n = monodromy.as_slice().iter().any(|x| !x.is_zero());
        if frobenius.rank() != n
            || (has_n && frobenius.mul(&monodromy).scalar_mul(&p) != monodromy.mul(&frobenius))
        {
            return Err(Error::Domain);
        }

        // Traverse every edge of the right Cayley graph. If two paths
        // to the same label disagree the matrices do not define an action.
        let mut action = vec![None; group.order()];
        action[0] = Some(M::identity(n));
        let mut queue = vec![0];
        let mut k = 0;
        while k < queue.len() {
            let i = queue[k];
            for (&j, g) in group.generators.iter().zip(generators) {
                let target = *group.product.get(i, j);
                let y = if i == 0 {
                    g.clone()
                } else {
                    action[i].as_ref().expect("enqueued").mul(g)
                };
                if let Some(v) = &action[target] {
                    if y != *v {
                        return Err(Error::Domain);
                    }
                } else {
                    check(&y, n)?;
                    action[target] = Some(y);
                    queue.push(target);
                }
            }
            k += 1;
        }
        let action: Vec<_> = action
            .into_iter()
            .collect::<Option<_>>()
            .ok_or(Error::Domain)?;
        for (&i, g) in group.generators.iter().zip(generators) {
            if (has_n && monodromy.mul(g) != g.mul(&monodromy))
                || frobenius.mul(g) != action[group.frobenius[i]].mul(&frobenius)
            {
                return Err(Error::Domain);
            }
        }
        Ok(Self {
            group,
            degree: 1,
            frobenius,
            monodromy,
            action,
        })
    }

    /// Matrices with trivial inertia over the prime field.
    pub fn unramified(prime: usize, frobenius: M, monodromy: M) -> Result<Self> {
        Self::from_generators(InertiaGroup::trivial(prime)?, frobenius, monodromy, &[])
    }

    /// The common labelled quotient used by the inertia matrices.
    pub fn group(&self) -> &InertiaGroup {
        &self.group
    }

    /// Dimension before taking invariants.
    pub fn dimension(&self) -> usize {
        self.frobenius.rows()
    }

    /// Residue characteristic p.
    pub fn prime(&self) -> usize {
        self.group.prime
    }

    /// Residue degree f, with q = p^f.
    pub fn residue_degree(&self) -> usize {
        self.degree
    }

    /// Geometric Frobenius matrix.
    pub fn frobenius(&self) -> &M {
        &self.frobenius
    }

    /// Nilpotent monodromy operator.
    pub fn monodromy(&self) -> &M {
        &self.monodromy
    }

    /// Action at the given label, or `None` for an invalid label.
    pub fn inertia(&self, label: usize) -> Option<&M> {
        self.action.get(label)
    }

    fn zero_monodromy(&self) -> bool {
        self.monodromy.as_slice().iter().all(Q::is_zero)
    }

    /// Rank of the monodromy operator.
    pub fn monodromy_rank(&self) -> usize {
        self.monodromy.rank()
    }

    // Average the traces over a subgroup. This is the trace of a
    // projector, hence a nonnegative integer no greater than dim V.
    fn fixed(&self, labels: impl Iterator<Item = usize>, order: usize) -> usize {
        let mut sum = Q::ZERO;
        for g in labels {
            for i in 0..self.dimension() {
                sum = sum.add(self.action[g].get(i, i));
            }
        }
        debug_assert!(sum.is_integer());
        let trace = sum.numerator().to_u64().expect("sum of traces") as usize;
        debug_assert!(trace.is_multiple_of(order));
        trace / order
    }

    /// Dimension of the vectors fixed by a lower ramification group.
    /// At zero this gives dim Vᴵ before imposing monodromy.
    pub fn fixed_dimension(&self, index: usize) -> usize {
        if index == 0 {
            return self.fixed(0..self.group.order(), self.group.order());
        }
        self.group
            .wild
            .iter()
            .find(|(end, _)| index <= *end)
            .map_or(self.dimension(), |(_, h)| {
                self.fixed(h.iter().copied(), h.len())
            })
    }

    /// Sum of the codimensions of wild invariants weighted by
    /// |Gᵢ|/|G₀|. Kept rational for abstract filtration data.
    pub fn swan_conductor(&self) -> Q {
        let (mut sum, mut prev) = (Int::ZERO, 0);
        for (end, h) in &self.group.wild {
            let codim = self.dimension() - self.fixed(h.iter().copied(), h.len());
            sum.addmul(&Int::from(end - prev), &Int::from(codim * h.len()));
            prev = *end;
        }
        Q::new(sum, Int::from(self.group.order()))
    }

    /// Artin conductor exponent including the monodromy correction.
    pub fn conductor_exponent(&self) -> Q {
        self.swan_conductor().add(&Q::from_integer(Int::from(
            self.dimension() - self.local_degree(),
        )))
    }

    // Stack N and g-I for the generators. The free rows of the null
    // space basis form an identity matrix, giving a coordinate map.
    fn constraints(&self, monodromy: bool) -> M {
        let n = self.dimension();
        let generators: Vec<_> = self
            .group
            .generators
            .iter()
            .map(|&i| &self.action[i])
            .filter(|&g| g != &self.action[0])
            .collect();
        let rows = generators.len() + usize::from(monodromy && !self.zero_monodromy());
        M::from_fn(n * rows, n, |i, j| {
            let (block, r) = (i / n, i % n);
            if block == generators.len() {
                return self.monodromy.get(r, j).clone();
            }
            let x = generators[block].get(r, j);
            if r == j { x.sub(&Q::ONE) } else { x.clone() }
        })
    }

    /// Columns span the inertia invariants Vᴵ.
    pub fn inertia_basis(&self) -> M {
        self.constraints(false).right_kernel_basis()
    }

    /// Columns span the local space (ker N)ᴵ.
    pub fn local_basis(&self) -> M {
        self.constraints(true).right_kernel_basis()
    }

    /// Degree of the local Euler denominator.
    pub fn local_degree(&self) -> usize {
        if self.zero_monodromy() {
            return self.fixed_dimension(0);
        }
        if self.group.order() == 1 {
            return self.dimension() - self.monodromy_rank();
        }
        self.dimension() - self.constraints(true).rank()
    }

    /// Frobenius on the columns of [`Self::local_basis`].
    pub fn local_frobenius(&self) -> M {
        let constraints = self.constraints(true);
        if constraints.rows() == 0 {
            return self.frobenius.clone();
        }
        let (basis, free) = constraints.kernel_with_free_rows();
        let rows = M::from_fn(free.len(), self.dimension(), |i, j| {
            self.frobenius.get(free[i], j).clone()
        });
        rows.mul(&basis)
    }

    /// Coefficients of det(1 − F T) on (ker N)ᴵ, in ascending powers of T.
    pub fn euler_denominator(&self) -> Vec<Q> {
        if self.group.order() == 1 && self.zero_monodromy() {
            return self.frobenius_denominator();
        }
        denominator(&self.local_frobenius())
    }

    /// Coefficients of det(1 − F T) on the entire representation.
    pub fn frobenius_denominator(&self) -> Vec<Q> {
        denominator(&self.frobenius)
    }

    /// Convert to an integral Euler factor. A nonintegral denominator
    /// gives [`Error::Domain`]. See [`Self::euler_denominator`] for rational values.
    pub fn euler_factor(&self) -> Result<EulerFactor> {
        let terms = self
            .euler_denominator()
            .into_iter()
            .map(|x| {
                if !x.is_integer() {
                    return Err(Error::Domain);
                }
                Ok(x.numerator().clone())
            })
            .collect::<Result<_>>()?;
        EulerFactor::new(terms)
    }
}

fn denominator(f: &M) -> Vec<Q> {
    if f.rows() == 0 {
        return vec![Q::ONE];
    }
    let mut c = f.charpoly();
    c.reverse();
    c
}

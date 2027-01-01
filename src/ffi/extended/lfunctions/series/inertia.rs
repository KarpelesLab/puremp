//! Finite inertia over the rationals.
use super::*;
use crate::lfunctions::{InertiaGroup, MatrixWeilDeligne};

/// Labelled inertia quotient and lower filtration.
pub struct PurempInertiaGroup(InertiaGroup);
/// Rational Weil–Deligne representation, owning all input data.
pub struct PurempMatrixWeilDeligne(pub(super) MatrixWeilDeligne);
aggregate::release!(puremp_inertia_group_free, PurempInertiaGroup);
aggregate::release!(puremp_matrix_weil_deligne_free, PurempMatrixWeilDeligne);

constructor!(
    puremp_inertia_group_tame(p: usize, n: usize) -> PurempInertiaGroup,
    InertiaGroup::tame
);

constructor!(
    puremp_inertia_group_cyclotomic(p: usize, level: usize) -> PurempInertiaGroup,
    InertiaGroup::cyclotomic
);
constructor!(
    puremp_matrix_weil_deligne_special(p: usize, length: usize) -> PurempMatrixWeilDeligne,
    MatrixWeilDeligne::special
);
operation! {
    /// Regular inertia representation with Frobenius permuting the basis.
    fn puremp_inertia_group_regular(g:PurempInertiaGroup)->PurempMatrixWeilDeligne{
        g.regular().ok()
    }
}

constructor!(
    puremp_matrix_weil_deligne_quadratic(p: usize, d: i64) -> PurempMatrixWeilDeligne,
    MatrixWeilDeligne::quadratic
);
operation! {
    /// Rational Galois orbit of a primitive Dirichlet character at p.
    fn puremp_character_matrix_weil_deligne(c:PurempCharacter; p:usize)->PurempMatrixWeilDeligne{
        c.matrix_weil_deligne(p).ok()
    }
}

macro_rules! cosets {
    ($name:ident,$method:ident) => {
        /// Coset action for the specified Frobenius-stable subgroup.
        ///
        /// # Safety
        /// The group must be null or live. A non-null array must contain count labels.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            g: *const PurempInertiaGroup,
            labels: *const usize,
            count: usize,
        ) -> *mut PurempMatrixWeilDeligne {
            catch_pointer(|| {
                let group = &unsafe { g.as_ref() }?.0;
                if count == 0 || count > group.order() {
                    return None;
                }
                let subgroup = unsafe { borrow_nonempty(labels, count) }?;
                let y = group.$method(subgroup).ok()?;
                Some(Box::into_raw(Box::new(PurempMatrixWeilDeligne(y))))
            })
        }
    };
}
cosets!(puremp_inertia_group_permutation, permutation);
cosets!(puremp_inertia_group_augmentation, augmentation);

/// Supply the n² products in row order, the n images under geometric
/// Frobenius and the last lower index of each nonidentity element.
/// Identity label 0 takes depth 0. Null depths denote tame inertia.
///
/// # Safety
/// Non-null arrays must be readable for the specified number of entries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_inertia_group_new(
    p: usize,
    n: usize,
    table: *const usize,
    phi: *const usize,
    depths: *const usize,
) -> *mut PurempInertiaGroup {
    catch_pointer(|| {
        if !(1..=InertiaGroup::MAX_ORDER).contains(&n) {
            return None;
        }
        let products = unsafe { borrow_nonempty(table, n * n) }?;
        let action = unsafe { borrow_nonempty(phi, n) }?;
        let mut groups = Vec::new();
        if !depths.is_null() {
            let d = unsafe { borrow_nonempty(depths, n) }?;
            if d[0] != 0 {
                return None;
            }
            let mut ends = d.to_vec();
            ends.sort_unstable();
            ends.dedup();
            for &end in &ends[1..] {
                groups.push((end, (0..n).filter(|&i| i == 0 || d[i] >= end).collect()));
            }
        }
        let g = InertiaGroup::new(
            p,
            Matrix::new(n, n, products.to_vec()),
            action.to_vec(),
            groups,
        )
        .ok()?;
        Some(Box::into_raw(Box::new(PurempInertiaGroup(g))))
    })
}

macro_rules! group_index {
    ($name:ident,$g:ident $(,$i:ident)* ; $value:expr) => {
        inspect!($name($g:PurempInertiaGroup $(,$i)*) -> usize, usize::MAX, $value,
            "Inertia group data, or SIZE_MAX on error.");
    };
}
group_index!(puremp_inertia_group_prime,g; g.prime());
group_index!(puremp_inertia_group_order,g; g.order());
group_index!(puremp_inertia_group_generator_count,g; g.generators().len());
group_index!(puremp_inertia_group_generator,g,i; *g.generators().get(i)?);
group_index!(puremp_inertia_group_frobenius,g,i; *g.frobenius().get(i)?);
group_index!(puremp_inertia_group_product,g,i,j; *g.multiplication().try_get(i,j)?);
group_index!(puremp_inertia_group_lower_order,g,i; g.lower_order(i));
group_index!(puremp_inertia_group_depth,g,i; {
    if i>=g.order(){return None;}
    if i==0{0}else{
        g.wild_groups().iter().rev().find(|(_,h)|h.contains(&i)).map_or(0,|(end,_)|*end)
    }
});

/// Supply one matrix per generator in the indicated order.
///
/// # Safety
/// Each handle must be null or live. For nonzero count a non-null
/// array contains count readable matrix pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_weil_deligne_new(
    g: *const PurempInertiaGroup,
    f: *const PurempMatrix,
    n: *const PurempMatrix,
    generators: *const *const PurempMatrix,
    count: usize,
) -> *mut PurempMatrixWeilDeligne {
    catch_pointer(|| {
        let group = &unsafe { g.as_ref() }?.0;
        let f = &unsafe { f.as_ref() }?.0;
        let n = &unsafe { n.as_ref() }?.0;
        if count != group.generators().len()
            || f.rows() > MatrixWeilDeligne::MAX_DIMENSION
            || !f.is_square()
            || n.rows() != f.rows()
            || !n.is_square()
        {
            return None;
        }
        let matrices = unsafe { handle_refs(generators, count, |a| &a.0) }?;
        if matrices
            .iter()
            .any(|a| a.rows() != f.rows() || !a.is_square())
        {
            return None;
        }
        let generators = matrices.into_iter().cloned().collect::<Vec<_>>();
        let v =
            MatrixWeilDeligne::from_generators(group.clone(), f.clone(), n.clone(), &generators)
                .ok()?;
        Some(Box::into_raw(Box::new(PurempMatrixWeilDeligne(v))))
    })
}

macro_rules! dimension {
    ($name:ident,$method:ident) => {
        inspect!(
            $name(v: PurempMatrixWeilDeligne) -> usize,
            usize::MAX,
            v.$method(),
            "Local field or representation invariant. SIZE_MAX on error."
        );
    };
}
dimension!(puremp_matrix_weil_deligne_prime, prime);
dimension!(puremp_matrix_weil_deligne_dimension, dimension);
dimension!(puremp_matrix_weil_deligne_residue_degree, residue_degree);
dimension!(puremp_matrix_weil_deligne_local_degree, local_degree);
dimension!(puremp_matrix_weil_deligne_monodromy_rank, monodromy_rank);
inspect!(
    puremp_matrix_weil_deligne_fixed_dimension(v: PurempMatrixWeilDeligne, i) -> usize,
    usize::MAX,
    v.fixed_dimension(i),
    "Dimension of the lower group's fixed space, or SIZE_MAX on error."
);

macro_rules! value {
    ($name:ident,$out:ident,$v:ident,$body:expr) => {
        operation! {
            #[doc=concat!("An independently owned ",stringify!($out)," for the local representation.")]
            fn $name($v:PurempMatrixWeilDeligne)->$out {Some($body)}
        }
    };
}
value!(
    puremp_matrix_weil_deligne_group,
    PurempInertiaGroup,
    v,
    v.group().clone()
);
value!(
    puremp_matrix_weil_deligne_frobenius,
    PurempMatrix,
    v,
    v.frobenius().clone()
);
value!(
    puremp_matrix_weil_deligne_monodromy,
    PurempMatrix,
    v,
    v.monodromy().clone()
);
value!(
    puremp_matrix_weil_deligne_inertia_basis,
    PurempMatrix,
    v,
    v.inertia_basis()
);
value!(
    puremp_matrix_weil_deligne_local_basis,
    PurempMatrix,
    v,
    v.local_basis()
);
value!(
    puremp_matrix_weil_deligne_local_frobenius,
    PurempMatrix,
    v,
    v.local_frobenius()
);
value!(
    puremp_matrix_weil_deligne_swan_conductor,
    PurempRat,
    v,
    v.swan_conductor()
);
value!(
    puremp_matrix_weil_deligne_conductor_exponent,
    PurempRat,
    v,
    v.conductor_exponent()
);
value!(
    puremp_matrix_weil_deligne_euler_factor,
    PurempEulerFactor,
    v,
    v.euler_factor().ok()?
);
value!(
    puremp_matrix_weil_deligne_euler_denominator,
    PurempMatrix,
    v,
    {
        let c = v.euler_denominator();
        Matrix::new(1, c.len(), c)
    }
);
value!(
    puremp_matrix_weil_deligne_frobenius_denominator,
    PurempMatrix,
    v,
    {
        let c = v.frobenius_denominator();
        Matrix::new(1, c.len(), c)
    }
);
value!(
    puremp_matrix_weil_deligne_dual,
    PurempMatrixWeilDeligne,
    v,
    v.dual().ok()?
);
value!(
    puremp_matrix_weil_deligne_determinant,
    PurempMatrixWeilDeligne,
    v,
    v.determinant().ok()?
);

operation! {
    /// Copy the action at an inertia group label.
    fn puremp_matrix_weil_deligne_inertia(v:PurempMatrixWeilDeligne; label:usize)->PurempMatrix{
        v.inertia(label).cloned()
    }
}
operation! {
    /// Change the unramified Frobenius scalar.
    fn puremp_matrix_weil_deligne_unramified_twist(v:PurempMatrixWeilDeligne,x:PurempRat)->PurempMatrixWeilDeligne{
        v.unramified_twist(x).ok()
    }
}

macro_rules! combine {
    ($name:ident,$method:ident) => {
        operation! {
            #[doc=concat!("Construct the ",stringify!($method)," with common inertia labels.")]
            fn $name(v:PurempMatrixWeilDeligne,w:PurempMatrixWeilDeligne)->PurempMatrixWeilDeligne{
                v.$method(w).ok()
            }
        }
    };
}
combine!(puremp_matrix_weil_deligne_tensor, tensor);
combine!(puremp_matrix_weil_deligne_direct_sum, direct_sum);

macro_rules! degree {
    ($name:ident,$method:ident) => {
        operation! {
            #[doc=concat!("Apply ",stringify!($method)," with the specified degree.")]
            fn $name(v:PurempMatrixWeilDeligne;k:usize)->PurempMatrixWeilDeligne{v.$method(k).ok()}
        }
    };
}
degree!(puremp_matrix_weil_deligne_base_change, base_change);
degree!(puremp_matrix_weil_deligne_symmetric_power, symmetric_power);
degree!(puremp_matrix_weil_deligne_exterior_power, exterior_power);

/// Pull back along a map from group g to the original group.
///
/// # Safety
/// Handles must be null or live. A non-null array must hold count labels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_weil_deligne_pullback(
    v: *const PurempMatrixWeilDeligne,
    g: *const PurempInertiaGroup,
    labels: *const usize,
    count: usize,
) -> *mut PurempMatrixWeilDeligne {
    catch_pointer(|| {
        let g = &unsafe { g.as_ref() }?.0;
        if count != g.order() {
            return None;
        }
        let v = &unsafe { v.as_ref() }?.0;
        let y = v
            .pullback(g.clone(), unsafe { borrow_nonempty(labels, count) }?)
            .ok()?;
        Some(Box::into_raw(Box::new(PurempMatrixWeilDeligne(y))))
    })
}

operation! {
    /// Apply Herbrand's function at a nonnegative rational lower index.
    fn puremp_inertia_group_upper_index(g:PurempInertiaGroup,t:PurempRat)->PurempRat{
        g.upper_index(t).ok()
    }
}
operation! {
    /// Apply inverse Herbrand at a nonnegative rational upper index.
    fn puremp_inertia_group_lower_index(g:PurempInertiaGroup,u:PurempRat)->PurempRat{
        g.lower_index(u).ok()
    }
}

/// Upper ramification group order or SIZE_MAX for an invalid index.
///
/// # Safety
/// Both handles must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_inertia_group_upper_order(
    g: *const PurempInertiaGroup,
    u: *const PurempRat,
) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        let g = &unsafe { g.as_ref() }?.0;
        g.upper_order(&unsafe { u.as_ref() }?.0).ok()
    }))
    .ok()
    .flatten()
    .unwrap_or(usize::MAX)
}

operation! {
    /// Two columns, upper break and dimension, in increasing break order.
    fn puremp_matrix_weil_deligne_break_profile(v:PurempMatrixWeilDeligne)->PurempMatrix {
        let p = v.break_profile();
        Some(Matrix::new(p.len(), 2, p.into_iter().flat_map(|(u,d)| [u,(d as i64).into()]).collect()))
    }
}

/// Ordered list of nonzero ramification summands.
pub struct PurempRamificationPieces(Vec<crate::lfunctions::RamificationPiece>);
aggregate::release!(puremp_ramification_pieces_free, PurempRamificationPieces);
operation! {
    /// Compute all ramification summands with coordinate maps.
    fn puremp_matrix_weil_deligne_break_decomposition(v:PurempMatrixWeilDeligne)->PurempRamificationPieces {
        v.break_decomposition().ok()
    }
}
inspect!(
    puremp_ramification_pieces_len(v: PurempRamificationPieces) -> usize,
    usize::MAX,
    v.len(),
    "Number of ramification summands, or SIZE_MAX on error."
);
macro_rules! piece {
    ($name:ident, $field:ident, $out:ident) => {
        operation! {
            #[doc=concat!("Copy the ",stringify!($field)," of the zero-based ramification summand.")]
            fn $name(v:PurempRamificationPieces;i:usize)->$out{Some(v.get(i)?.$field.clone())}
        }
    };
}
piece!(puremp_ramification_pieces_upper, upper, PurempRat);
piece!(puremp_ramification_pieces_basis, basis, PurempMatrix);
piece!(
    puremp_ramification_pieces_coordinates,
    coordinates,
    PurempMatrix
);
piece!(
    puremp_ramification_pieces_parameter,
    parameter,
    PurempMatrixWeilDeligne
);

/// Nonzero monodromy quotients ordered by increasing Jordan length.
pub struct PurempMonodromyPrimitives(Vec<(usize, MatrixWeilDeligne)>);
aggregate::release!(puremp_monodromy_primitives_free, PurempMonodromyPrimitives);
operation! {
    /// Primitive quotients at the kernel ends of monodromy chains.
    fn puremp_matrix_weil_deligne_monodromy_primitives(v:PurempMatrixWeilDeligne)->PurempMonodromyPrimitives {
        v.monodromy_primitives().ok()
    }
}
inspect!(
    puremp_monodromy_primitives_len(v: PurempMonodromyPrimitives) -> usize,
    usize::MAX,
    v.len(),
    "Number of distinct chain lengths, or SIZE_MAX on error."
);
inspect!(
    puremp_monodromy_primitives_length(v: PurempMonodromyPrimitives, i) -> usize,
    usize::MAX,
    v.get(i)?.0,
    "Chain length at the given index, or SIZE_MAX on error."
);
operation! {
    /// Independent copy of the quotient parameter.
    fn puremp_monodromy_primitives_parameter(v:PurempMonodromyPrimitives;i:usize)->PurempMatrixWeilDeligne {
        Some(v.get(i)?.1.clone())
    }
}

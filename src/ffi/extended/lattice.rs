//! Integer row matrices, lattice reduction and enumeration.
use super::aggregate::release;
use super::*;
use crate::lattice as lat;
use alloc::{vec, vec::Vec};

struct Rows {
    data: Vec<Vec<Int>>,
    cols: usize,
}

/// An integer matrix with basis vectors or targets stored as rows.
pub struct PurempIMatrix(Rows);

release!(puremp_imatrix_free, PurempIMatrix);

/// Copies a row-major array of integer handles. Invalid shapes, missing
/// entries and failed reservations return null.
///
/// # Safety
/// For a nonzero count, `data` must be null or point to `count` initialized
/// pointers. Each must be a live integer handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_imatrix_new(
    rows: usize,
    cols: usize,
    data: *const *const PurempInt,
    count: usize,
) -> *mut PurempIMatrix {
    catch_pointer(|| {
        if rows.checked_mul(cols)? != count
            || (count != 0 && data.is_null())
            || count > isize::MAX as usize / core::mem::size_of::<*const PurempInt>()
            || cols > isize::MAX as usize / core::mem::size_of::<Int>()
        {
            return None;
        }
        let mut values = Vec::new();
        values.try_reserve_exact(rows).ok()?;
        for i in 0..rows {
            let mut row = Vec::new();
            row.try_reserve_exact(cols).ok()?;
            for j in 0..cols {
                let item = unsafe { (*data.add(i * cols + j)).as_ref() }?;
                row.push(item.0.clone());
            }
            values.push(row);
        }
        Some(Box::into_raw(Box::new(PurempIMatrix(Rows {
            data: values,
            cols,
        }))))
    })
}

/// Number of rows, or SIZE_MAX for a null handle.
///
/// # Safety
/// Pass a live integer matrix handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_imatrix_rows(a: *const PurempIMatrix) -> usize {
    unsafe { a.as_ref() }.map_or(usize::MAX, |a| a.0.data.len())
}

/// Number of columns, or SIZE_MAX for a null handle.
///
/// # Safety
/// Pass a live integer matrix handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_imatrix_cols(a: *const PurempIMatrix) -> usize {
    unsafe { a.as_ref() }.map_or(usize::MAX, |a| a.0.cols)
}

operation! {
    /// Copies one entry at zero-based coordinates.
    fn puremp_imatrix_get(a: PurempIMatrix; row: usize, col: usize) -> PurempInt {
        a.data.get(row)?.get(col).cloned()
    }
}

// Keep the thread limit local to this call. A serial build supports
// automatic selection (0) and an explicit single thread (1).
macro_rules! run {
    ($threads:ident, $serial:expr, $parallel:expr) => {{
        if $threads == 1 || (!cfg!(feature = "parallel") && $threads == 0) {
            $serial
        } else {
            #[cfg(feature = "parallel")]
            {
                crate::parallel::with_threads($threads, || $parallel)
            }
            #[cfg(not(feature = "parallel"))]
            {
                return None;
            }
        }
    }};
}

operation! {
    /// Certified floating-point LLL with the default reduction parameters.
    fn puremp_imatrix_lll_reduce_fp(basis: PurempIMatrix; threads: usize) -> PurempIMatrix {
        let data = run!(threads, lat::lll_reduce_fp(&basis.data), lat::lll_reduce_fp_parallel(&basis.data));
        Some(Rows {data, cols: basis.cols})
    }
}

operation! {
    /// BKZ with the given block size, running tours until convergence.
    fn puremp_imatrix_bkz_reduce(basis: PurempIMatrix; block_size: usize, threads: usize) -> PurempIMatrix {
        let data = run!(threads, lat::bkz_reduce(&basis.data, block_size),
                       lat::bkz_reduce_parallel(&basis.data, block_size));
        Some(Rows {data, cols: basis.cols})
    }
}

// A 0-by-0 matrix conveys no ambient dimension. This lets an empty
// Python iterable represent the zero lattice for targets of any width.
impl Rows {
    fn dimension(&self) -> Option<usize> {
        (!self.data.is_empty() || self.cols != 0).then_some(self.cols)
    }

    fn vector(&self, dimension: Option<usize>) -> Option<&[Int]> {
        let [target] = self.data.as_slice() else {
            return None;
        };
        dimension.is_none_or(|d| d == self.cols).then_some(target)
    }

    fn single(vector: Vec<Int>) -> Self {
        Self {
            cols: vector.len(),
            data: vec![vector],
        }
    }

    // Outside the lattice gives zero rows. A member of a rank-zero
    // lattice has a genuine solution with one row and zero columns.
    fn coordinates(solution: Option<Vec<Int>>, cols: usize) -> Self {
        Self {
            data: solution.into_iter().collect(),
            cols,
        }
    }
}

fn membership(f: impl FnOnce() -> Option<bool>) -> c_int {
    catch_unwind(AssertUnwindSafe(f))
        .ok()
        .flatten()
        .map_or(-1, c_int::from)
}

/// Returns 1 for membership in the row lattice, 0 for nonmembership,
/// or −1 on invalid input.
///
/// # Safety
/// Pass live integer matrix handles or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_imatrix_lattice_contains(
    basis: *const PurempIMatrix,
    target: *const PurempIMatrix,
) -> c_int {
    membership(|| {
        let basis = &unsafe { basis.as_ref() }?.0;
        let target = unsafe { target.as_ref() }?.0.vector(basis.dimension())?;
        Some(lat::lattice_contains(&basis.data, target))
    })
}

operation! {
    /// Return one nearby lattice row using Babai's nearest-plane algorithm.
    fn puremp_imatrix_babai_nearest_plane(basis: PurempIMatrix, target: PurempIMatrix) -> PurempIMatrix {
        let t = target.vector(basis.dimension())?;
        Some(Rows::single(lat::babai_nearest_plane(&basis.data, t)))
    }
}

operation! {
    /// One coefficient per original basis row, or zero rows for nonmembership.
    fn puremp_imatrix_lattice_coordinates(basis: PurempIMatrix, target: PurempIMatrix) -> PurempIMatrix {
        let t = target.vector(basis.dimension())?;
        Some(Rows::coordinates(lat::lattice_coordinates(&basis.data, t), basis.data.len()))
    }
}

operation! {
    /// A shortest nonzero vector as one row, or zero rows for the zero lattice.
    fn puremp_imatrix_shortest_vector(basis: PurempIMatrix; threads: usize) -> PurempIMatrix {
        let vector = run!(threads, lat::shortest_vector(&basis.data),
                          lat::shortest_vector_parallel(&basis.data));
        Some(Rows {data: vector.into_iter().collect(), cols: basis.cols})
    }
}

operation! {
    /// A closest lattice vector to the single row of the target.
    fn puremp_imatrix_closest_vector(basis: PurempIMatrix, target: PurempIMatrix; threads: usize) -> PurempIMatrix {
        let t = target.vector(basis.dimension())?;
        let vector = run!(threads, lat::closest_vector(&basis.data, t),
                          lat::closest_vector_parallel(&basis.data, t));
        Some(Rows::single(vector))
    }
}

struct Plan {
    dimension: Option<usize>,
    cvp: lat::CvpPlan,
}

/// Reusable preprocessing for closest-vector queries on one lattice.
pub struct PurempCvpPlan(Plan);

release!(puremp_cvp_plan_free, PurempCvpPlan);

operation! {
    /// Preprocess a basis. The resulting plan is independent of the input matrix.
    fn puremp_cvp_plan_new(basis: PurempIMatrix; threads: usize) -> PurempCvpPlan {
        let cvp = run!(threads, lat::CvpPlan::new(&basis.data),
                       lat::CvpPlan::new_parallel(&basis.data));
        Some(Plan {dimension: basis.dimension(), cvp})
    }
}

operation! {
    /// Copy the plan's independent LLL-reduced basis rows.
    fn puremp_cvp_plan_reduced_basis(plan: PurempCvpPlan) -> PurempIMatrix {
        Some(Rows { data: plan.cvp.reduced_basis().to_vec(), cols: plan.dimension.unwrap_or(0) })
    }
}

operation! {
    /// Return one nearby lattice row using the plan's reduced basis.
    fn puremp_cvp_plan_babai_nearest_plane(plan: PurempCvpPlan, target: PurempIMatrix) -> PurempIMatrix {
        let t = target.vector(plan.dimension)?;
        Some(Rows::single(plan.cvp.babai_nearest_plane(t)))
    }
}

/// Returns 1 for membership in the plan's lattice, 0 for nonmembership,
/// or −1 on invalid input.
///
/// # Safety
/// Pass live handles of the indicated types or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_cvp_plan_contains(
    plan: *const PurempCvpPlan,
    target: *const PurempIMatrix,
) -> c_int {
    membership(|| {
        let plan = &unsafe { plan.as_ref() }?.0;
        let target = unsafe { target.as_ref() }?.0.vector(plan.dimension)?;
        Some(plan.cvp.contains(target))
    })
}

operation! {
    /// One coefficient per reduced basis row, or zero rows for nonmembership.
    fn puremp_cvp_plan_reduced_coordinates(plan: PurempCvpPlan, target: PurempIMatrix) -> PurempIMatrix {
        let t = target.vector(plan.dimension)?;
        Some(Rows::coordinates(plan.cvp.reduced_coordinates(t), plan.cvp.reduced_basis().len()))
    }
}

operation! {
    /// Search the plan's lattice for a closest vector to a single target row.
    fn puremp_cvp_plan_closest_vector(plan: PurempCvpPlan, target: PurempIMatrix; threads: usize) -> PurempIMatrix {
        let t = target.vector(plan.dimension)?;
        let vector = run!(threads, plan.cvp.closest_vector(t), plan.cvp.closest_vector_parallel(t));
        Some(Rows::single(vector))
    }
}

operation! {
    /// Find one closest vector for each target row, preserving input order.
    fn puremp_cvp_plan_closest_vectors(plan: PurempCvpPlan, targets: PurempIMatrix; threads: usize) -> PurempIMatrix {
        if let (Some(d), Some(n)) = (plan.dimension, targets.dimension()) && d != n {
            return None;
        }
        let data = run!(threads, plan.cvp.closest_vectors(&targets.data),
                       plan.cvp.closest_vectors_parallel(&targets.data));
        Some(Rows {data, cols: targets.cols})
    }
}

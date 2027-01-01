//! Floating matrices and statistics. Each returned handle is independent.
use super::*;
use crate::{Matrix, linalg, stats};
use alloc::vec::Vec;

type M = Matrix<Float>;

/// Row-major dense matrix of finite binary floats.
pub struct PurempFMatrix(pub(super) M);

/// Copies a rectangular array of finite float handles.
///
/// # Safety
/// For nonzero count, `data` must be null or point to `count` initialized
/// pointers. Each must be a live float handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fmatrix_new(
    rows: usize,
    cols: usize,
    data: *const *const PurempFloat,
    count: usize,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        if rows.checked_mul(cols)? != count
            || (count > 0 && data.is_null())
            || count > isize::MAX as usize / core::mem::size_of::<*const PurempFloat>()
            || rows.max(cols) > isize::MAX as usize / core::mem::size_of::<Float>()
        {
            return None;
        }
        let mut v = Vec::new();
        v.try_reserve_exact(count).ok()?;
        for i in 0..count {
            let x = &unsafe { (*data.add(i)).as_ref() }?.0;
            if !x.is_finite() || x.precision() >= 1 << 30 {
                return None;
            }
            v.push(x.clone());
        }
        Some(Box::into_raw(Box::new(PurempFMatrix(M::try_new(
            rows, cols, v,
        )?))))
    })
}

/// Frees an owned matrix. Null is ignored.
///
/// # Safety
/// A non-null pointer must be a live floating matrix and must not be reused.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fmatrix_free(a: *mut PurempFMatrix) {
    if !a.is_null() {
        drop(unsafe { Box::from_raw(a) });
    }
}

macro_rules! dimension {
    ($name:ident, $op:ident) => {
        #[doc=concat!("Number of ",stringify!($op),", or SIZE_MAX on null.")]
        ///
        /// # Safety
        /// Pass a live matrix handle or null.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(a: *const PurempFMatrix) -> usize {
            unsafe { a.as_ref() }.map_or(usize::MAX, |a| a.0.$op())
        }
    };
}
dimension!(puremp_fmatrix_rows, rows);
dimension!(puremp_fmatrix_cols, cols);

/// Maximum entry precision, or zero for a null or empty matrix.
///
/// # Safety
/// Pass a live matrix handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_fmatrix_precision(a: *const PurempFMatrix) -> u64 {
    unsafe { a.as_ref() }
        .and_then(|m| m.0.as_slice().iter().map(Float::precision).max())
        .unwrap_or(0)
}

operation! {
    /// Copies an entry at zero-based coordinates.
    fn puremp_fmatrix_get(a:PurempFMatrix; row:usize,col:usize) -> PurempFloat { a.try_get(row,col).cloned() }
}
operation! {
    /// Transposes a floating matrix.
    fn puremp_fmatrix_transpose(a:PurempFMatrix) -> PurempFMatrix { Some(a.transpose()) }
}
operation! {
    /// Copies a consecutive range of columns. A zero count is valid at
    /// any position up to and including the number of columns.
    fn puremp_fmatrix_columns(a:PurempFMatrix; first:usize,count:usize) -> PurempFMatrix {
        let end = first.checked_add(count)?;
        if end > a.cols() { return None; }
        let mut data = Vec::new();
        data.try_reserve_exact(a.rows().checked_mul(count)?).ok()?;
        if count != 0 {
            for row in a.as_slice().chunks_exact(a.cols()) {
                data.extend_from_slice(&row[first..end]);
            }
        }
        M::try_new(a.rows(), count, data)
    }
}
macro_rules! binary {
    ($name:ident, $method:ident) => {
        operation! {
            #[doc=concat!("Rounded arithmetic via [`Matrix::", stringify!($method), "`].")]
            fn $name(a:PurempFMatrix,b:PurempFMatrix; precision:u64,rounding:c_int) -> PurempFMatrix {
                if !(0..=4).contains(&rounding) { return None; }
                a.$method(b,precision,rounding_from_c(rounding)).ok()
            }
        }
    }
}
binary!(puremp_fmatrix_add, checked_add);
binary!(puremp_fmatrix_sub, checked_sub);
binary!(puremp_fmatrix_mul, checked_mul);
operation! {
    /// Matrix product with a per-call thread limit including the caller.
    /// Zero selects automatic scheduling and one requests serial execution.
    fn puremp_fmatrix_mul_parallel(a:PurempFMatrix,b:PurempFMatrix; precision:u64,rounding:c_int,threads:usize) -> PurempFMatrix {
        if !(0..=4).contains(&rounding) { return None; }
        let mode = rounding_from_c(rounding);
        if threads == 1 || (!cfg!(feature = "parallel") && threads == 0) {
            a.checked_mul(b,precision,mode).ok()
        } else {
            #[cfg(feature = "parallel")]
            { crate::parallel::with_threads(threads, || a.checked_mul_parallel(b,precision,mode).ok()) }
            #[cfg(not(feature = "parallel"))]
            { None }
        }
    }
}

operation! {
    /// Matrix exponential of a real square matrix.
    fn puremp_fmatrix_exp(a:PurempFMatrix; precision:u64) -> PurempFMatrix {
        linalg::matrix_exp(a,precision).ok()
    }
}
operation! {
    /// Principal real matrix logarithm with bounded Schur and root iterations.
    fn puremp_fmatrix_log(a:PurempFMatrix; precision:u64, max_steps:usize) -> PurempFMatrix {
        linalg::matrix_log(a,precision,max_steps).ok()
    }
}
operation! {
    /// Principal real matrix square root.
    fn puremp_fmatrix_sqrt(a:PurempFMatrix; precision:u64, max_steps:usize) -> PurempFMatrix {
        linalg::matrix_sqrt(a,precision,max_steps).ok()
    }
}
operation! {
    /// Matrix power with an integer exponent. Negative powers require invertibility.
    fn puremp_fmatrix_powi(a:PurempFMatrix; exponent:i64, precision:u64) -> PurempFMatrix {
        linalg::matrix_powi(a,exponent,precision).ok()
    }
}
operation! {
    /// Real matrix power. Nonintegral exponents use the principal branch.
    fn puremp_fmatrix_pow(a:PurempFMatrix,exponent:PurempFloat; precision:u64, max_steps:usize) -> PurempFMatrix {
        linalg::matrix_pow(a,exponent,precision,max_steps).ok()
    }
}
operation! {
    /// Returns the solution X to A X + X B = C.
    fn puremp_fmatrix_solve_sylvester(a:PurempFMatrix,b:PurempFMatrix,c:PurempFMatrix; precision:u64, max_steps:usize) -> PurempFMatrix {
        linalg::solve_sylvester(a,b,c,precision,max_steps).ok()
    }
}
operation! {
    /// Lower triangular Cholesky factor.
    fn puremp_fmatrix_cholesky(a:PurempFMatrix; precision:u64) -> PurempFMatrix {
        Some(linalg::cholesky(a,precision).ok()?.l)
    }
}
operation! {
    /// Solves a square system with a column right-hand side using pivoted LU.
    fn puremp_fmatrix_solve(a:PurempFMatrix,b:PurempFMatrix; precision:u64) -> PurempFMatrix {
        if b.cols()!=1 || b.rows()!=a.rows() {return None;}
        let w = precision.checked_add(16)?;
        let x = linalg::lu(a,w).ok()?.solve(b.as_slice(),precision).ok()?;
        M::try_new(a.cols(),1,x)
    }
}
operation! {
    /// Minimum-norm least-squares solutions for all columns of b.
    fn puremp_fmatrix_least_squares(a:PurempFMatrix,b:PurempFMatrix; precision:u64, sweeps:usize) -> PurempFMatrix {
        linalg::least_squares_matrix(a,b,precision,sweeps).ok()
    }
}
operation! {
    /// Minimize ‖Ax − bⱼ‖² + λ² ‖x‖² per column using one SVD.
    fn puremp_fmatrix_ridge_least_squares(a:PurempFMatrix,b:PurempFMatrix,lambda:PurempFloat; precision:u64,sweeps:usize) -> PurempFMatrix {
        linalg::ridge_least_squares_matrix(a,b,precision,sweeps,lambda).ok()
    }
}
operation! {
    /// Singular values as a descending column, without computing singular vectors.
    fn puremp_fmatrix_singular_values(a:PurempFMatrix; precision:u64,sweeps:usize) -> PurempFMatrix {
        let values = linalg::singular_values(a,precision,sweeps).ok()?;
        M::try_new(values.len(), 1, values)
    }
}
operation! {
    /// Moore–Penrose pseudoinverse via singular value decomposition.
    fn puremp_fmatrix_pseudoinverse(a:PurempFMatrix; precision:u64,sweeps:usize) -> PurempFMatrix {
        linalg::pseudoinverse(a,precision,sweeps).ok()
    }
}
operation! {
    /// Spectral condition number.
    fn puremp_fmatrix_condition_number(a:PurempFMatrix; precision:u64,sweeps:usize) -> PurempFloat {
        linalg::condition_number(a,precision,sweeps).ok()
    }
}

macro_rules! statistic {
    ($name:ident,$op:ident) => {
        operation! {
            #[doc=concat!("Applies [`stats::",stringify!($op),"`] to all entries.")]
            fn $name(a:PurempFMatrix; precision:u64) -> PurempFloat {
                stats::$op(a.as_slice(),precision).ok()
            }
        }
    };
}
statistic!(puremp_fmatrix_mean, mean);
statistic!(puremp_fmatrix_mean_square, mean_square);
statistic!(puremp_fmatrix_root_mean_square, root_mean_square);
statistic!(puremp_fmatrix_median, median);
statistic!(puremp_fmatrix_variance, variance);
statistic!(puremp_fmatrix_sample_variance, sample_variance);
statistic!(puremp_fmatrix_std_dev, std_dev);
statistic!(puremp_fmatrix_sample_std_dev, sample_std_dev);
operation! {
    /// Linearly interpolated quantile of all entries.
    fn puremp_fmatrix_quantile(a:PurempFMatrix,q:PurempFloat; precision:u64) -> PurempFloat {
        stats::quantile(a.as_slice(),q,precision).ok()
    }
}

// Keep each decomposition together for the duration of a caller's reads.
// All accessors return copies, just like the ordinary matrix accessors.
macro_rules! result_handle {
    ($name:ident, $result:ident, $free:ident) => {
        #[doc=concat!("Owned result of type [`linalg::", stringify!($result), "`].")]
        pub struct $name(linalg::$result);

        /// Frees the result. Extracted parts stay valid.
        ///
        /// # Safety
        /// A non-null pointer must be a live result of the indicated type
        /// and must not be used again after this call.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $free(handle: *mut $name) {
            if !handle.is_null() {
                drop(unsafe { Box::from_raw(handle) });
            }
        }
    };
}
result_handle!(PurempQr, Qr, puremp_qr_free);
result_handle!(PurempSvd, Svd, puremp_svd_free);
result_handle!(PurempEigen, Eigen, puremp_eigen_free);
result_handle!(PurempRefined, RefinedSolution, puremp_refined_free);

operation! {
    /// Thin QR decomposition using Householder reflectors.
    fn puremp_fmatrix_qr(a:PurempFMatrix; precision:u64) -> PurempQr {
        linalg::qr(a, precision).ok()
    }
}
operation! {
    /// Thin SVD using one-sided Jacobi rotations.
    fn puremp_fmatrix_svd(a:PurempFMatrix; precision:u64, sweeps:usize) -> PurempSvd {
        linalg::svd(a, precision, sweeps).ok()
    }
}
operation! {
    /// Complex eigenvalues and right eigenvectors of a square real matrix.
    fn puremp_fmatrix_eigen(a:PurempFMatrix; precision:u64, max_steps:usize) -> PurempEigen {
        linalg::eigen(a, precision, max_steps).ok()
    }
}
operation! {
    /// Solve A x = b for a column b with verified error bounds.
    fn puremp_fmatrix_solve_refined(a:PurempFMatrix,b:PurempFMatrix; precision:u64, max_iterations:usize) -> PurempRefined {
        if b.cols()!=1 {return None;}
        linalg::solve_refined(a, b.as_slice(), precision, max_iterations).ok()
    }
}

macro_rules! part {
    ($name:ident, $input:ident, $field:ident, $output:ident) => {
        operation! {
            #[doc=concat!("Copies the `", stringify!($field), "` field.")]
            fn $name(a:$input) -> $output { Some(a.$field.clone()) }
        }
    };
}
part!(puremp_qr_q, PurempQr, q, PurempFMatrix);
part!(puremp_qr_r, PurempQr, r, PurempFMatrix);
part!(puremp_svd_u, PurempSvd, u, PurempFMatrix);
part!(puremp_svd_vt, PurempSvd, vt, PurempFMatrix);
part!(
    puremp_refined_residual_bound,
    PurempRefined,
    residual_bound,
    PurempFloat
);
part!(
    puremp_refined_error_bound,
    PurempRefined,
    error_bound,
    PurempFloat
);
operation! {
    /// Nonnegative singular values in descending order as a column.
    fn puremp_svd_singular_values(a:PurempSvd) -> PurempFMatrix {
        M::try_new(a.singular_values.len(), 1, a.singular_values.clone())
    }
}
operation! {
    /// Eigenvalue at zero-based index j.
    fn puremp_eigen_value(a:PurempEigen; j:usize) -> PurempComplex {
        aggregate::complex(a.values.get(j)?.clone())
    }
}
operation! {
    /// Row i of the right eigenvector for eigenvalue j, both zero-based.
    fn puremp_eigen_vector(a:PurempEigen; i:usize,j:usize) -> PurempComplex {
        aggregate::complex(a.vectors.try_get(i, j)?.clone())
    }
}
operation! {
    /// The solution column at the requested precision.
    fn puremp_refined_solution(a:PurempRefined) -> PurempFMatrix {
        M::try_new(a.solution.len(), 1, a.solution.clone())
    }
}

/// Number of corrections attempted after the initial solve, or SIZE_MAX on null.
///
/// # Safety
/// Pass a live refinement handle or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_refined_iterations(a: *const PurempRefined) -> usize {
    unsafe { a.as_ref() }.map_or(usize::MAX, |a| a.0.iterations)
}

mod formats;
pub use formats::*;
mod learning;
pub use learning::*;
mod systems;
pub use systems::*;

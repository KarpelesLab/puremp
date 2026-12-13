//! Floating matrices and statistics. Each returned handle is independent.
use super::*;
use crate::{Matrix, linalg, stats};
use alloc::vec::Vec;

type M = Matrix<Float>;

/// Row-major dense matrix of finite binary floats.
pub struct PurempFMatrix(M);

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
    /// Minimum norm least-squares solution for a column right-hand side.
    fn puremp_fmatrix_least_squares(a:PurempFMatrix,b:PurempFMatrix; precision:u64, sweeps:usize) -> PurempFMatrix {
        if b.cols()!=1 || b.rows()!=a.rows() {return None;}
        let x = linalg::least_squares(a,b.as_slice(),precision,sweeps).ok()?;
        M::try_new(a.cols(),1,x)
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

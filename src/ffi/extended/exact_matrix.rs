//! Rational matrix decompositions and least-squares fits.
use super::*;
use crate::Matrix;
type M = Matrix<Rational>;

// Empty input dimensions can be very large without needing storage.
// Check new output shapes before invoking dense operations.
fn fits(rows: usize, cols: usize) -> Option<()> {
    (rows.checked_mul(cols)? <= isize::MAX as usize / size_of::<Rational>()).then_some(())
}

fn fit_shape(a: &M, b: &M) -> Option<()> {
    (a.rows() == b.rows()).then_some(())?;
    fits(a.cols(), b.cols())
}

/// Reduced echelon form with optional pivot columns and rank. On error
/// returns null and leaves the outputs untouched.
///
/// # Safety
/// The input must be a live handle or null. Non-null output pointers
/// must be writable for `capacity` indices and one rank respectively
/// and must not overlap each other or the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_rref(
    a: *const PurempMatrix,
    pivots: *mut usize,
    capacity: usize,
    rank: *mut usize,
) -> *mut PurempMatrix {
    catch_pointer(|| {
        let (reduced, indices) = unsafe { a.as_ref() }?.0.rref();
        if !pivots.is_null() && indices.len() > capacity {
            return None;
        }
        let result = Box::new(PurempMatrix(reduced));
        if !pivots.is_null() && !indices.is_empty() {
            unsafe { ptr::copy_nonoverlapping(indices.as_ptr(), pivots, indices.len()) };
        }
        if !rank.is_null() {
            unsafe { rank.write(indices.len()) };
        }
        Some(Box::into_raw(result))
    })
}

/// Return the rank and copy the row and column indices of a nonsingular
/// maximal minor into the two buffers. Null buffers are skipped.
/// Returns `SIZE_MAX` on error without writing any indices.
///
/// # Safety
/// The input must be null or a live handle. Non-null output buffers
/// must be writable for `capacity` indices and must not overlap each
/// other or the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_skeleton_indices(
    a: *const PurempMatrix,
    rows: *mut usize,
    cols: *mut usize,
    capacity: usize,
) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        let (r, c) = unsafe { a.as_ref() }?.0.skeleton_indices();
        if r.len() > capacity && (!rows.is_null() || !cols.is_null()) {
            return None;
        }
        for (dst, values) in [(rows, &r), (cols, &c)] {
            if !dst.is_null() && !values.is_empty() {
                unsafe { ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len()) };
            }
        }
        Some(r.len())
    }))
    .ok()
    .flatten()
    .unwrap_or(usize::MAX)
}

// SAFETY: second is a writable output slot. Allocate both handles
// before transferring ownership to the caller.
unsafe fn pair((a, b): (M, M), second: *mut *mut PurempMatrix) -> *mut PurempMatrix {
    let a = Box::new(PurempMatrix(a));
    let b = Box::new(PurempMatrix(b));
    unsafe { second.write(Box::into_raw(b)) };
    Box::into_raw(a)
}

/// Return the independent columns C and write the row coordinates R
/// such that A = C R. On failure leaves the second output untouched.
///
/// # Safety
/// The input must be null or a live handle. The output must be null
/// or a writable pointer slot disjoint from the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_rank_factorization(
    a: *const PurempMatrix,
    coordinates: *mut *mut PurempMatrix,
) -> *mut PurempMatrix {
    catch_pointer(|| {
        if coordinates.is_null() {
            return None;
        }
        let factors = unsafe { a.as_ref() }?.0.rank_factorization();
        Some(unsafe { pair(factors, coordinates) })
    })
}

/// Return a particular solution P and write a kernel basis K. The
/// solutions are P + K Z. Returns null and leaves the kernel output
/// untouched for invalid or inconsistent equations.
///
/// # Safety
/// Inputs must be null or live handles. The output must be null or
/// a writable pointer slot disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_solve_affine(
    a: *const PurempMatrix,
    b: *const PurempMatrix,
    kernel: *mut *mut PurempMatrix,
) -> *mut PurempMatrix {
    catch_pointer(|| {
        if kernel.is_null() {
            return None;
        }
        let a = &unsafe { a.as_ref() }?.0;
        let b = &unsafe { b.as_ref() }?.0;
        fit_shape(a, b)?;
        fits(a.cols(), a.cols())?;
        let solution = a.solve_affine(b)?;
        Some(unsafe { pair(solution, kernel) })
    })
}

operation! {
    /// Return a basis of the right kernel as columns.
    fn puremp_matrix_right_kernel_basis(a: PurempMatrix) -> PurempMatrix {
        fits(a.cols(), a.cols())?;
        Some(a.right_kernel_basis())
    }
}
operation! {
    /// Return the first independent columns.
    fn puremp_matrix_image_basis(a: PurempMatrix) -> PurempMatrix { Some(a.image_basis()) }
}
operation! {
    /// Return the unique solution of A X = B, or null otherwise.
    fn puremp_matrix_solve_columns(a: PurempMatrix,b: PurempMatrix) -> PurempMatrix {
        fit_shape(a,b)?;
        a.solve_columns(b)
    }
}
operation! {
    /// Exact Moore–Penrose inverse.
    fn puremp_matrix_pseudoinverse(a: PurempMatrix) -> PurempMatrix { Some(a.pseudoinverse()) }
}
operation! {
    /// Orthogonal projector onto the column space.
    fn puremp_matrix_column_projector(a: PurempMatrix) -> PurempMatrix {
        fits(a.rows(), a.rows())?;
        Some(a.column_projector())
    }
}
operation! {
    /// Orthogonal projector onto the row space.
    fn puremp_matrix_row_projector(a: PurempMatrix) -> PurempMatrix {
        fits(a.cols(), a.cols())?;
        Some(a.row_projector())
    }
}
operation! {
    /// Column vector of diagonal entries of the column projector.
    fn puremp_matrix_leverage_scores(a: PurempMatrix) -> PurempMatrix {
        fits(a.rows(),1)?;
        M::try_new(a.rows(), 1, a.leverage_scores())
    }
}
operation! {
    /// Minimum-norm least-squares solution for each column of B.
    fn puremp_matrix_least_squares(a: PurempMatrix,b: PurempMatrix) -> PurempMatrix {
        fit_shape(a,b)?;
        a.least_squares(b)
    }
}
operation! {
    /// Least squares with nonnegative penalty parameter λ.
    fn puremp_matrix_ridge_least_squares(a: PurempMatrix,b: PurempMatrix,lambda: PurempRat) -> PurempMatrix {
        fit_shape(a,b)?;
        a.ridge_least_squares(b,lambda)
    }
}
operation! {
    /// Minimum-norm weighted fit. Weights form a nonnegative column.
    fn puremp_matrix_weighted_least_squares(a: PurempMatrix,b: PurempMatrix,w: PurempMatrix) -> PurempMatrix {
        fit_shape(a,b)?;
        (w.cols()==1).then_some(())?;
        a.weighted_least_squares(b,w.as_slice())
    }
}
operation! {
    /// Weighted fit with nonnegative penalty parameter λ.
    fn puremp_matrix_weighted_ridge_least_squares(a: PurempMatrix,b: PurempMatrix,w: PurempMatrix,lambda: PurempRat) -> PurempMatrix {
        fit_shape(a,b)?;
        (w.cols()==1).then_some(())?;
        a.weighted_ridge_least_squares(b,w.as_slice(),lambda)
    }
}

/// Return the image basis and write the right kernel basis from a
/// shared elimination. Failure leaves the kernel slot untouched.
///
/// # Safety
/// The input is null or live. The output is null or a writable pointer
/// slot disjoint from the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_image_and_kernel(
    a: *const PurempMatrix,
    kernel: *mut *mut PurempMatrix,
) -> *mut PurempMatrix {
    catch_pointer(|| {
        let a = &unsafe { a.as_ref() }?.0;
        if kernel.is_null() {
            return None;
        }
        fits(a.cols(), a.cols())?;
        Some(unsafe { pair(a.image_and_kernel(), kernel) })
    })
}

operation! {
    /// Project onto the full generalized eigenspace.
    fn puremp_matrix_spectral_projector(a:PurempMatrix, eigenvalue:PurempRat)->PurempMatrix {
        a.spectral_projector(eigenvalue)
    }
}
operation! {
    /// Group inverse of a square matrix of index at most one.
    fn puremp_matrix_group_inverse(a:PurempMatrix)->PurempMatrix {a.group_inverse()}
}

operation! {
    /// Unique solution of AX + XB = C.
    fn puremp_matrix_solve_sylvester(a: PurempMatrix, b: PurempMatrix, c: PurempMatrix) -> PurempMatrix {
        a.solve_sylvester(b, c)
    }
}
operation! {
    /// Unique solution of X − AXB = C.
    fn puremp_matrix_solve_stein(a: PurempMatrix, b: PurempMatrix, c: PurempMatrix) -> PurempMatrix {
        a.solve_stein(b, c)
    }
}
operation! {
    /// Unique solution of AX + XAᵀ + Q = 0.
    fn puremp_matrix_solve_continuous_lyapunov(a: PurempMatrix, q: PurempMatrix) -> PurempMatrix {
        a.solve_continuous_lyapunov(q)
    }
}
operation! {
    /// Unique solution of X = AXAᵀ + Q.
    fn puremp_matrix_solve_discrete_lyapunov(a: PurempMatrix, q: PurempMatrix) -> PurempMatrix {
        a.solve_discrete_lyapunov(q)
    }
}

fn polynomial(column: &M) -> Option<crate::Poly<Rational>> {
    (column.cols() == 1).then(|| crate::Poly::new(column.as_slice().to_vec()))
}

fn coefficients(p: crate::Poly<Rational>) -> Option<M> {
    M::try_new(p.coeffs().len(), 1, p.into_coeffs())
}

operation! {
    /// Coefficients of det(x I − A) for a nonempty square matrix.
    fn puremp_matrix_characteristic_polynomial(a: PurempMatrix) -> PurempMatrix {
        (a.is_square() && a.rows() > 0).then_some(())?;
        coefficients(a.characteristic_polynomial())
    }
}
operation! {
    /// Monic polynomial of least degree annihilating A.
    fn puremp_matrix_minimal_polynomial(a: PurempMatrix) -> PurempMatrix {
        coefficients(a.minimal_polynomial()?)
    }
}
operation! {
    /// Shortest common recurrence of B, AB, A²B, … .
    fn puremp_matrix_minimal_polynomial_on(a: PurempMatrix, b: PurempMatrix) -> PurempMatrix {
        coefficients(a.minimal_polynomial_on(b)?)
    }
}
operation! {
    /// Evaluate p(A), with constants acting as scalar matrices.
    fn puremp_matrix_evaluate_polynomial(a: PurempMatrix, p: PurempMatrix) -> PurempMatrix {
        a.evaluate_polynomial(&polynomial(p)?)
    }
}
operation! {
    /// Apply p(A) to B without forming p(A).
    fn puremp_matrix_apply_polynomial(a: PurempMatrix, p: PurempMatrix, b: PurempMatrix) -> PurempMatrix {
        a.apply_polynomial(&polynomial(p)?, b)
    }
}
operation! {
    /// Solve q(A) X = p(A). A singular q(A) is an error.
    fn puremp_matrix_evaluate_rational_function(a: PurempMatrix, p: PurempMatrix, q: PurempMatrix) -> PurempMatrix {
        a.evaluate_rational_function(&polynomial(p)?, &polynomial(q)?)
    }
}
operation! {
    /// Directional derivative of p(A) in direction E.
    fn puremp_matrix_polynomial_jvp(a: PurempMatrix, p: PurempMatrix, e: PurempMatrix) -> PurempMatrix {
        a.polynomial_jvp(&polynomial(p)?, e)
    }
}
operation! {
    /// Frobenius adjoint of the derivative of p(A) applied to G.
    fn puremp_matrix_polynomial_vjp(a: PurempMatrix, p: PurempMatrix, g: PurempMatrix) -> PurempMatrix {
        a.polynomial_vjp(&polynomial(p)?, g)
    }
}
operation! {
    /// Directional derivative of p(A) / q(A) in direction E.
    fn puremp_matrix_rational_function_jvp(a: PurempMatrix, p: PurempMatrix, q: PurempMatrix, e: PurempMatrix) -> PurempMatrix {
        a.rational_function_jvp(&polynomial(p)?, &polynomial(q)?, e)
    }
}
operation! {
    /// Frobenius adjoint of the derivative of p(A) / q(A) applied to G.
    fn puremp_matrix_rational_function_vjp(a: PurempMatrix, p: PurempMatrix, q: PurempMatrix, g: PurempMatrix) -> PurempMatrix {
        a.rational_function_vjp(&polynomial(p)?, &polynomial(q)?, g)
    }
}

/// Drazin inverse, optionally writing the index on success.
///
/// # Safety
/// Input is null or live. Index is null or a writable slot disjoint
/// from the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_drazin_inverse(
    a: *const PurempMatrix,
    index: *mut usize,
) -> *mut PurempMatrix {
    catch_pointer(|| {
        let (d, k) = unsafe { a.as_ref() }?.0.drazin_inverse()?;
        let result = Box::new(PurempMatrix(d));
        if !index.is_null() {
            unsafe { index.write(k) };
        }
        Some(Box::into_raw(result))
    })
}

/// Jordan chain basis at one eigenvalue. Optionally write the ascending
/// lengths and their count. Returns null on error with outputs unchanged.
///
/// # Safety
/// Inputs are null or live. Non-null outputs must be writable for
/// capacity lengths or a single count, disjoint from inputs and each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_jordan_chains(
    a: *const PurempMatrix,
    eigenvalue: *const PurempRat,
    lengths: *mut usize,
    capacity: usize,
    count: *mut usize,
) -> *mut PurempMatrix {
    catch_pointer(|| {
        let x = &unsafe { eigenvalue.as_ref() }?.0;
        let (b, sizes) = unsafe { a.as_ref() }?.0.jordan_chains(x)?;
        if !lengths.is_null() && sizes.len() > capacity {
            return None;
        }
        let result = Box::new(PurempMatrix(b));
        if !lengths.is_null() && !sizes.is_empty() {
            unsafe { ptr::copy_nonoverlapping(sizes.as_ptr(), lengths, sizes.len()) };
        }
        if !count.is_null() {
            unsafe { count.write(sizes.len()) };
        }
        Some(Box::into_raw(result))
    })
}

/// Return the block count at one eigenvalue and optionally copy the
/// ascending lengths. SIZE_MAX on error, leaving outputs untouched.
///
/// # Safety
/// Inputs must be null or live. A non-null output must be writable for
/// capacity lengths and disjoint from the inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_matrix_jordan_block_lengths(
    a: *const PurempMatrix,
    eigenvalue: *const PurempRat,
    lengths: *mut usize,
    capacity: usize,
) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        let x = &unsafe { eigenvalue.as_ref() }?.0;
        let sizes = unsafe { a.as_ref() }?.0.jordan_block_lengths(x)?;
        if !lengths.is_null() && !sizes.is_empty() {
            if sizes.len() > capacity {
                return None;
            }
            unsafe { ptr::copy_nonoverlapping(sizes.as_ptr(), lengths, sizes.len()) };
        }
        Some(sizes.len())
    }))
    .ok()
    .flatten()
    .unwrap_or(usize::MAX)
}

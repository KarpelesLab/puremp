//! Exact real-root queries on a shared integer Sturm sequence.
use super::*;
use crate::SturmSequence;

/// A polynomial's squarefree Sturm chain.
pub struct PurempSturmSequence(SturmSequence);
aggregate::release!(puremp_sturm_sequence_free, PurempSturmSequence);

operation! {
    /// Copy a single coefficient row, constant first, after checking its size.
    fn puremp_sturm_sequence_new(row: PurempMatrix) -> PurempSturmSequence {
        if row.rows() != 1 { return None; }
        SturmSequence::checked_from_coefficients(row.as_slice()).ok()
    }
}
inspect!(
    puremp_sturm_sequence_real_root_count(s: PurempSturmSequence) -> usize,
    usize::MAX,
    s.real_root_count(),
    "Distinct real root count, or SIZE_MAX on error."
);
inspect!(
    puremp_sturm_sequence_distinct_degree(s: PurempSturmSequence) -> usize,
    usize::MAX,
    s.distinct_degree(),
    "Degree of the squarefree part, or SIZE_MAX on error."
);

macro_rules! query {
    ($name:ident($($arg:ident: $handle:ident),+ $(,)?) -> $out:ty, $error:expr, $body:expr, $doc:literal) => {
        #[doc=$doc]
        ///
        /// # Safety
        /// Each handle must be null or live and of the indicated type.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($($arg: *const $handle),+) -> $out {
            catch_unwind(AssertUnwindSafe(|| {
                $(let $arg = &unsafe { $arg.as_ref() }?.0;)+
                Some($body)
            }))
            .ok()
            .flatten()
            .unwrap_or($error)
        }
    };
}
query!(
    puremp_sturm_sequence_count_real_roots_in(
        s: PurempSturmSequence,
        lo: PurempRat,
        hi: PurempRat,
    ) -> usize,
    usize::MAX,
    s.count_real_roots_in(lo, hi),
    "Distinct roots in (lo, hi], or SIZE_MAX on error."
);
query!(
    puremp_sturm_sequence_count_real_roots_at_most(s: PurempSturmSequence, x: PurempRat) -> usize,
    usize::MAX,
    s.count_real_roots_at_most(x),
    "Distinct real roots at most x, or SIZE_MAX on error."
);
query!(
    puremp_sturm_sequence_count_real_roots_greater_than(
        s: PurempSturmSequence,
        x: PurempRat,
    ) -> usize,
    usize::MAX,
    s.count_real_roots_greater_than(x),
    "Distinct real roots strictly greater than x, or SIZE_MAX on error."
);
query!(
    puremp_sturm_sequence_tarski_query(
        s: PurempSturmSequence,
        q: PurempMatrix,
        lo: PurempRat,
        hi: PurempRat,
    ) -> i32,
    i32::MIN,
    {
        if q.rows() != 1 {
            return None;
        }
        i32::try_from(s.checked_tarski_query(q.as_slice(), lo, hi).ok()?).ok()?
    },
    "Sum of signs of Q at distinct roots in (lo, hi], or INT32_MIN on error."
);
query!(
    puremp_sturm_sequence_has_all_roots_in(
        s: PurempSturmSequence,
        lo: PurempRat,
        hi: PurempRat,
    ) -> c_int,
    -1,
    c_int::from(s.has_all_roots_in(lo, hi)),
    "One if all roots are real and in [lo, hi], zero otherwise, or −1 on error."
);

operation! {
    /// Monic squarefree part in ascending coefficient order.
    fn puremp_sturm_sequence_squarefree_part(s: PurempSturmSequence) -> PurempMatrix {
        let c = s.squarefree_part().into_coeffs();
        Matrix::try_new(1, c.len(), c)
    }
}
operation! {
    /// Disjoint (lo, hi] isolating intervals, one per row.
    fn puremp_sturm_sequence_isolate_real_roots(s: PurempSturmSequence) -> PurempMatrix {
        let v = s.isolate_real_roots().into_iter().flat_map(|(lo, hi)| [lo, hi]).collect();
        Matrix::try_new(s.real_root_count(), 2, v)
    }
}
operation! {
    /// Isolating (lo, hi] row at the given zero-based index.
    fn puremp_sturm_sequence_isolate_real_root(s: PurempSturmSequence; index: usize) -> PurempMatrix {
        let (lo, hi) = s.isolate_real_root(index)?;
        Matrix::try_new(1, 2, alloc::vec![lo, hi])
    }
}
operation! {
    /// Rounded distinct real roots, in increasing order.
    fn puremp_sturm_sequence_real_roots(s: PurempSturmSequence; precision: u64, rounding: c_int) -> PurempFMatrix {
        let mode = checked_mode(precision, rounding)?;
        (precision <= 4096).then_some(())?;
        float_row(s.real_roots(precision, mode))
    }
}
operation! {
    /// One rounded real root by zero-based index.
    fn puremp_sturm_sequence_real_root(s: PurempSturmSequence; index: usize, precision: u64, rounding: c_int) -> PurempFloat {
        let mode = checked_mode(precision, rounding)?;
        (precision <= 4096).then_some(())?;
        s.real_root(index, precision, mode)
    }
}

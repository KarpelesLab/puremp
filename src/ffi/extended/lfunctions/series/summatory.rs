//! Exact summatory functions with scalar endpoints and reusable sieves.
use super::*;
use crate::lfunctions::MertensPlan;

constructor!(
    puremp_dirichlet_series_divisor_count_summatory(n: u64) -> PurempInt,
    DirichletSeries::divisor_count_summatory
);
constructor!(
    puremp_dirichlet_series_divisor_sigma_summatory(k: u32, n: u64) -> PurempInt,
    DirichletSeries::divisor_sigma_summatory
);
constructor!(
    puremp_dirichlet_series_mertens(n: u64) -> PurempInt,
    DirichletSeries::mertens
);
constructor!(
    puremp_dirichlet_series_euler_phi_summatory(n: u64) -> PurempInt,
    DirichletSeries::euler_phi_summatory
);

/// Shared sieve for Mertens and totient sums.
pub struct PurempMertensPlan(MertensPlan);
constructor!(
    puremp_mertens_plan_new(through: u64) -> PurempMertensPlan,
    MertensPlan::new
);
aggregate::release!(puremp_mertens_plan_free, PurempMertensPlan);
inspect!(
    puremp_mertens_plan_through(plan: PurempMertensPlan) -> u64,
    u64::MAX,
    plan.through(),
    "Largest supported endpoint, or UINT64_MAX on error."
);
operation! {
    /// Sum of the Möbius function through n.
    fn puremp_mertens_plan_mertens(plan: PurempMertensPlan; n: u64) -> PurempInt {
        plan.mertens(n).ok()
    }
}
operation! {
    /// Sum of Euler's totient through n.
    fn puremp_mertens_plan_euler_phi_summatory(plan: PurempMertensPlan; n: u64) -> PurempInt {
        plan.euler_phi_summatory(n).ok()
    }
}

/// Return M(n) and write the totient sum through n. Both handles are
/// independently owned. On error return null and leave the output untouched.
///
/// # Safety
/// A non-null plan must be live. The output must be null or a writable
/// location for a new handle, disjoint from the plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mertens_plan_mertens_and_totient(
    plan: *const PurempMertensPlan,
    n: u64,
    totient: *mut *mut PurempInt,
) -> *mut PurempInt {
    catch_pointer(|| {
        if totient.is_null() {
            return None;
        }
        let (m, phi) = unsafe { plan.as_ref() }?.0.mertens_and_totient(n).ok()?;
        let result = to_handle(m);
        unsafe { totient.write(to_handle(phi)) };
        Some(result)
    })
}

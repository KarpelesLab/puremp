//! Exact summatory functions with scalar endpoints and reusable sieves.
use super::*;
use crate::lfunctions::{MertensPlan, PowerFreePlan};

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

constructor!(
    puremp_dirichlet_series_squarefree_count(n: u64) -> PurempInt,
    DirichletSeries::squarefree_count
);
constructor!(
    puremp_dirichlet_series_power_free_count(k: u32, n: u64) -> PurempInt,
    DirichletSeries::power_free_count
);

/// Shared sieve for counts of k-free integers.
pub struct PurempPowerFreePlan(PowerFreePlan);
constructor!(
    puremp_power_free_plan_new(k: u32, through: u64) -> PurempPowerFreePlan,
    PowerFreePlan::new
);
aggregate::release!(puremp_power_free_plan_free, PurempPowerFreePlan);
inspect!(
    puremp_power_free_plan_exponent(plan: PurempPowerFreePlan) -> u32,
    0,
    plan.exponent(),
    "Exponent k, or zero on error."
);

/// Write the inclusive bound and return one. All u64 bounds are valid.
/// On error return zero and leave the output untouched.
///
/// # Safety
/// A non-null plan must be live. The output must be null or a writable
/// location for a u64, disjoint from the plan.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_power_free_plan_through(
    plan: *const PurempPowerFreePlan,
    through: *mut u64,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        let plan = unsafe { plan.as_ref() }?;
        if through.is_null() {
            return None;
        }
        unsafe { through.write(plan.0.through()) };
        Some(1)
    }))
    .ok()
    .flatten()
    .unwrap_or(0)
}

operation! {
    /// Count k-free integers at most n in the plan's range.
    fn puremp_power_free_plan_count(plan: PurempPowerFreePlan; n: u64) -> PurempInt {
        plan.count(n).ok()
    }
}

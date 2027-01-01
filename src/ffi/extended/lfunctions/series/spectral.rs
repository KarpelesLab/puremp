//! Reusable verified zero tables and explicit formulas.
use super::*;
use crate::{
    Interval,
    lfunctions::{
        DirichletWeilComparison, DirichletZeroTable, WeilComparison, WeilKernel, ZetaZeroTable,
    },
};

#[derive(Clone)]
enum Table {
    Zeta(ZetaZeroTable),
    Character(DirichletZeroTable<'static>),
}
// The opaque handle already boxes each result. Indirection inside it
// would add a second allocation to both variants.
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
enum Comparison {
    Zeta(WeilComparison),
    Character(DirichletWeilComparison),
}

/// An immutable table. Character tables retain an independent character.
pub struct PurempZeroTable(Table);
/// Arithmetic and spectral enclosures including both error bounds.
pub struct PurempWeilComparison(Comparison);
/// One comparison per successive power, starting with the requested power.
pub struct PurempWeilComparisonList(Vec<Comparison>);
aggregate::release!(puremp_weil_comparison_list_free, PurempWeilComparisonList);
/// A list of complex enclosures, in increasing prime-power order.
pub struct PurempComplexIntervalList(Vec<Complex<Interval>>);
aggregate::release!(puremp_zero_table_free, PurempZeroTable);
aggregate::release!(puremp_weil_comparison_free, PurempWeilComparison);
aggregate::release!(puremp_complex_interval_list_free, PurempComplexIntervalList);

macro_rules! on_table {
    ($t:expr, $method:ident($($arg:expr),*)) => {
        match $t {
            Table::Zeta(v) => v.$method($($arg),*),
            Table::Character(v) => v.$method($($arg),*),
        }
    };
}

operation! {
    /// Isolate the positive zeta ordinates in a nonnegative window.
    fn puremp_zeta_zero_table_isolate(t: PurempInterval, tolerance: PurempFloat; budget: usize) -> PurempZeroTable {
        ZetaZeroTable::isolate(t, tolerance, budget).ok().map(Table::Zeta)
    }
}
operation! {
    /// Isolate signed ordinates for a primitive character.
    fn puremp_character_zero_table_isolate(c: PurempCharacter, t: PurempInterval, tolerance: PurempFloat; budget: usize) -> PurempZeroTable {
        Some(Table::Character(DirichletZeroTable::isolate(c, t, tolerance, budget).ok()?.into_owned()))
    }
}

// Safety: The input array must meet the requirements of handle_refs.
unsafe fn brackets(
    ptr: *const *const PurempInterval,
    count: usize,
    limit: usize,
) -> Option<Vec<Interval>> {
    if count == 0 || count > limit {
        return None;
    }
    let items = unsafe { handle_refs(ptr, count, |x| &x.0) }?;
    Some(items.into_iter().cloned().collect())
}

/// Reverify up to 131072 positive zeta brackets. Returns null on error.
///
/// # Safety
/// A non-null array must hold count pointers to live intervals or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_zeta_zero_table_from_brackets(
    ptr: *const *const PurempInterval,
    count: usize,
) -> *mut PurempZeroTable {
    catch_pointer(|| {
        let items = unsafe { brackets(ptr, count, ZetaZeroTable::MAX_BRACKETS) }?;
        let table = ZetaZeroTable::from_brackets(&items).ok()?;
        Some(Box::into_raw(Box::new(PurempZeroTable(Table::Zeta(table)))))
    })
}

/// Reverify up to 524288 signed brackets. Returns null on error.
///
/// # Safety
/// The character must be live or null. A non-null array must hold
/// count pointers to live intervals or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_character_zero_table_from_brackets(
    c: *const PurempCharacter,
    ptr: *const *const PurempInterval,
    count: usize,
) -> *mut PurempZeroTable {
    catch_pointer(|| {
        let c = &unsafe { c.as_ref() }?.0;
        let items = unsafe { brackets(ptr, count, DirichletZeroTable::MAX_BRACKETS) }?;
        let table = DirichletZeroTable::from_brackets(c, &items)
            .ok()?
            .into_owned();
        Some(Box::into_raw(Box::new(PurempZeroTable(Table::Character(
            table,
        )))))
    })
}
inspect!(
    puremp_zero_table_len(t: PurempZeroTable) -> usize,
    usize::MAX,
    on_table!(t, ordinates()).len(),
    "Number of ordinates, or SIZE_MAX on error."
);
inspect!(
    puremp_zero_table_precision(t: PurempZeroTable) -> u64,
    0,
    on_table!(t, precision()),
    "Output precision, or zero on error."
);
operation! {
    /// Copy the bracket at a zero-based index.
    fn puremp_zero_table_get(t: PurempZeroTable; index: usize) -> PurempInterval {
        on_table!(t,ordinates()).get(index).cloned()
    }
}
operation! {
    /// Combine disjoint tables of the same kind and character, keeping
    /// the higher certified cutoff. The inputs remain independent.
    fn puremp_zero_table_merged(a: PurempZeroTable, b: PurempZeroTable) -> PurempZeroTable {
        match (a, b) {
            (Table::Zeta(x), Table::Zeta(y)) => x.merged(y).ok().map(Table::Zeta),
            (Table::Character(x), Table::Character(y)) => x.merged(y).ok().map(Table::Character),
            _ => None,
        }
    }
}
operation! {
    /// Copy the table and certify its completeness through height h.
    /// Returns null on a mismatch or an inconclusive count.
    fn puremp_zero_table_certified_through(t: PurempZeroTable, h: PurempFloat; budget: usize) -> PurempZeroTable {
        let mut copy = t.clone();
        on_table!(&mut copy,certify_through(h,budget)).ok()?.then_some(copy)
    }
}
operation! {
    /// Highest successful cutoff, or null if none has been certified.
    fn puremp_zero_table_complete_through(t: PurempZeroTable) -> PurempFloat {
        on_table!(t,complete_through()).cloned()
    }
}
operation! {
    /// Remaining reciprocal mass used by the spectral remainder bound.
    fn puremp_zero_table_remaining_reciprocal_mass(t: PurempZeroTable) -> PurempInterval {
        on_table!(t,remaining_reciprocal_mass()).ok()
    }
}
operation! {
    /// Sum exp(i gamma x) over the stored ordinates.
    fn puremp_zero_table_exponential_sum(t: PurempZeroTable, x: PurempFloat) -> PurempComplexInterval {
        on_table!(t,checked_exponential_sum(x)).ok()
    }
}
operation! {
    /// Enclose the finite Landau sum only.
    fn puremp_zero_table_landau_sum(t: PurempZeroTable, h: PurempFloat; m: u64) -> PurempComplexInterval {
        on_table!(t,checked_landau_sum(m,h)).ok()
    }
}

fn real(x: Interval) -> Complex<Interval> {
    let zero = Interval::point(Float::zero(x.precision()));
    Complex::new(x, zero)
}

operation! {
    /// Enclose finite prime-power estimates divided by log p. For zeta
    /// only the real part of the sum enters the estimate.
    fn puremp_zero_table_landau_coefficients(t: PurempZeroTable, h: PurempFloat; prime: usize, through: usize) -> PurempComplexIntervalList {
        match t {
            Table::Zeta(v) => Some(v.checked_landau_coefficients(prime, through, h).ok()?.into_iter().map(real).collect()),
            Table::Character(v) => v.checked_landau_coefficients(prime, through, h).ok(),
        }
    }
}
inspect!(
    puremp_complex_interval_list_len(v: PurempComplexIntervalList) -> usize,
    usize::MAX,
    v.len(),
    "Number of complex intervals, or SIZE_MAX on error."
);
operation! {
    /// Independent copy of one complex interval.
    fn puremp_complex_interval_list_get(v: PurempComplexIntervalList; index: usize) -> PurempComplexInterval {
        v.get(index).cloned()
    }
}

operation! {
    /// Compare the smoothed prime sum with the spectral formula.
    fn puremp_zero_table_compare(t: PurempZeroTable; sigma: u32, power: u32, through: usize) -> PurempWeilComparison {
        let kernel = WeilKernel::new(sigma, power).ok()?;
        match t {
            Table::Zeta(v) => kernel.compare(v, through).ok().map(Comparison::Zeta),
            Table::Character(v) => kernel.compare_character(v, through).ok().map(Comparison::Character),
        }
    }
}
operation! {
    /// Weighted logarithmic derivative sum through the given series prefix.
    fn puremp_dirichlet_series_weil_sum(a: PurempDirichletSeries; sigma: u32, power: u32, precision: u64) -> PurempInterval {
        WeilKernel::new(sigma,power).ok()?.series_sum(a,precision).ok()
    }
}

macro_rules! field {
    ($name:ident, $field:ident, $out:ident) => {
        operation! {
            #[doc=concat!("Copy the ", stringify!($field), " term of the explicit formula.")]
            fn $name(c: PurempWeilComparison) -> $out {
                Some(match c {
                    Comparison::Zeta(v) => v.$field.clone(),
                    Comparison::Character(v) => v.$field.clone(),
                })
            }
        }
    };
}
field!(puremp_weil_comparison_poles, poles, PurempInterval);
field!(
    puremp_weil_comparison_archimedean,
    archimedean,
    PurempInterval
);
field!(puremp_weil_comparison_prime_tail, prime_tail, PurempFloat);
field!(puremp_weil_comparison_zero_tail, zero_tail, PurempFloat);

macro_rules! enclosure {
    ($name:ident, $v:ident, $body:expr) => {
        operation! {
            #[doc=concat!("Independent complex enclosure returned by ", stringify!($name), ".")]
            fn $name(c: PurempWeilComparison) -> PurempComplexInterval {
                Some(match c {
                    Comparison::Zeta($v) => real($body),
                    Comparison::Character($v) => $body,
                })
            }
        }
    };
}
enclosure!(puremp_weil_comparison_primes, v, v.primes.clone());
enclosure!(puremp_weil_comparison_zeros, v, v.zeros.clone());
enclosure!(puremp_weil_comparison_arithmetic, v, v.arithmetic());
enclosure!(puremp_weil_comparison_spectral, v, v.spectral());
enclosure!(
    puremp_weil_comparison_intersection,
    v,
    v.intersection().ok()?
);

operation! {
    /// Compare both sides for all powers from first through last inclusive.
    fn puremp_zero_table_compare_powers(t: PurempZeroTable; sigma:u32,first:u32,last:u32,through:usize) -> PurempWeilComparisonList {
        let kernel=WeilKernel::new(sigma,first).ok()?;
        Some(match t{
            Table::Zeta(v)=>kernel.compare_powers(v,through,last).ok()?.into_iter().map(Comparison::Zeta).collect(),
            Table::Character(v)=>kernel.compare_character_powers(v,through,last).ok()?.into_iter().map(Comparison::Character).collect(),
        })
    }
}
inspect!(
    puremp_weil_comparison_list_len(v: PurempWeilComparisonList) -> usize,
    usize::MAX,
    v.len(),
    "Number of comparisons, or SIZE_MAX on error."
);
operation! {
    /// Independent copy of one comparison at a zero-based index.
    fn puremp_weil_comparison_list_get(v:PurempWeilComparisonList; index:usize)->PurempWeilComparison{
        v.get(index).cloned()
    }
}
operation! {
    /// Weighted finite series sums for consecutive powers.
    fn puremp_dirichlet_series_weil_sums(a:PurempDirichletSeries; sigma:u32,first:u32,last:u32,precision:u64)->PurempIntervalList{
        WeilKernel::new(sigma,first).ok()?.series_sums(a,last,precision).ok()
    }
}

use crate::lfunctions::{MangoldtPlan, MangoldtRecovery, SpectralCoefficient};

/// Prepared recovery, independent of the source table.
pub struct PurempMangoldtPlan(MangoldtPlan<'static>);
/// Certified terms of the compact explicit formula for one index.
pub struct PurempMangoldtRecovery(MangoldtRecovery);
aggregate::release!(puremp_mangoldt_plan_free, PurempMangoldtPlan);
aggregate::release!(puremp_mangoldt_recovery_free, PurempMangoldtRecovery);

operation! {
    /// Cache the reciprocal mass and a copy of the verified ordinates.
    fn puremp_zero_table_mangoldt_plan(t: PurempZeroTable) -> PurempMangoldtPlan {
        Some(on_table!(t, mangoldt_plan()).ok()?.into_owned())
    }
}

/// Suggested even order, or zero on error.
///
/// # Safety
/// The plan must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mangoldt_plan_suggested_order(
    plan: *const PurempMangoldtPlan,
    m: u64,
) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        unsafe { plan.as_ref() }?.0.suggested_order(m).ok()
    }))
    .ok()
    .flatten()
    .unwrap_or(0)
}

operation! {
    /// Bound the omitted zero sum without evaluating stored terms.
    fn puremp_mangoldt_plan_zero_tail_bound(plan: PurempMangoldtPlan; m:u64, order:u32) -> PurempFloat {
        plan.zero_tail_bound(m,order).ok()
    }
}
operation! {
    /// Recover the term at m with a specified even order.
    fn puremp_mangoldt_plan_recover(plan: PurempMangoldtPlan; m:u64, order:u32) -> PurempMangoldtRecovery {
        plan.recover(m,order).ok()
    }
}
inspect!(
    puremp_mangoldt_recovery_index(v: PurempMangoldtRecovery) -> u64,
    0,
    v.index(),
    "Index m, or zero on error."
);
inspect!(
    puremp_mangoldt_recovery_certifies_zero(v: PurempMangoldtRecovery) -> i32,
    -1,
    i32::from(v.certifies_zero().ok()?),
    "One for a certified zero, zero if undecided, or -1 on error."
);

macro_rules! recovery_field {
    ($name:ident, $field:ident, $out:ident) => {
        operation! {
            #[doc=concat!("Copy the ", stringify!($field), " term of the recovery.")]
            fn $name(v: PurempMangoldtRecovery) -> $out {
                Some(v.$field().clone())
            }
        }
    };
}
recovery_field!(puremp_mangoldt_recovery_pole, pole, PurempInterval);
recovery_field!(
    puremp_mangoldt_recovery_trivial_zeros,
    trivial_zeros,
    PurempInterval
);
recovery_field!(puremp_mangoldt_recovery_zeros, zeros, PurempComplexInterval);
recovery_field!(puremp_mangoldt_recovery_zero_tail, zero_tail, PurempFloat);
recovery_field!(puremp_mangoldt_recovery_value, value, PurempComplexInterval);

operation! {
    /// Divide by log p after verifying the index is a positive power of p.
    fn puremp_mangoldt_recovery_prime_power_coefficient(v: PurempMangoldtRecovery; p:u64) -> PurempComplexInterval {
        v.prime_power_coefficient(p).ok()
    }
}

/// Return 2 for exp(2πi exponent/order), 1 for a certified zero,
/// 0 for an inconclusive result, or -1 on error. Writes both outputs
/// only for a root of unity.
///
/// # Safety
/// The recovery must be null or live. Both outputs must be distinct
/// writable locations or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mangoldt_recovery_identify_prime_power(
    v: *const PurempMangoldtRecovery,
    p: u64,
    exponent: *mut usize,
    order: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let v = &unsafe { v.as_ref() }?.0;
        Some(match v.identify_prime_power(p).ok()? {
            None => 0,
            Some(SpectralCoefficient::Zero) => 1,
            Some(SpectralCoefficient::RootOfUnity {
                exponent: e,
                order: n,
            }) => {
                if exponent.is_null() || order.is_null() || exponent == order {
                    return None;
                }
                unsafe {
                    exponent.write(e);
                    order.write(n);
                }
                2
            }
        })
    }))
    .ok()
    .flatten()
    .unwrap_or(-1)
}

use crate::lfunctions::{MangoldtCoefficient, MangoldtSource, von_mangoldt};

/// An exact symbolic coefficient with the origin of the decision.
pub struct PurempMangoldtCoefficient(MangoldtCoefficient);
aggregate::release!(puremp_mangoldt_coefficient_free, PurempMangoldtCoefficient);

/// Evaluate Λ(m) arithmetically. A zero index gives null.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_mangoldt_coefficient_new(m: u64) -> *mut PurempMangoldtCoefficient {
    catch_pointer(|| {
        Some(Box::into_raw(Box::new(PurempMangoldtCoefficient(
            von_mangoldt(m).ok()?,
        ))))
    })
}
operation! {
    /// Evaluate χ(m)Λ(m) arithmetically, including imprimitive characters.
    fn puremp_character_von_mangoldt(c: PurempCharacter; m:u64) -> PurempMangoldtCoefficient {
        c.von_mangoldt(m).ok()
    }
}
operation! {
    /// Use a spectral decision when available, with direct arithmetic as fallback.
    fn puremp_mangoldt_plan_resolve(v: PurempMangoldtPlan; m:u64) -> PurempMangoldtCoefficient {
        v.resolve(m).ok()
    }
}
operation! {
    /// Enclose the exact coefficient using 1 through 8160 bits.
    fn puremp_mangoldt_coefficient_enclosure(v: PurempMangoldtCoefficient; p:u64) -> PurempComplexInterval {
        v.enclosure(p).ok()
    }
}

/// Return 1 and write a new coefficient on success. Return 0 when
/// inconclusive and -1 for an error, leaving the output unchanged.
///
/// # Safety
/// The recovery must be live or null. The output must be a distinct
/// writable pointer slot or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_mangoldt_recovery_identify(
    v: *const PurempMangoldtRecovery,
    out: *mut *mut PurempMangoldtCoefficient,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let v = &unsafe { v.as_ref() }?.0;
        if out.is_null() {
            return None;
        }
        let Some(c) = v.identify().ok()? else {
            return Some(0);
        };
        let value = Box::into_raw(Box::new(PurempMangoldtCoefficient(c)));
        unsafe { out.write(value) };
        Some(1)
    }))
    .ok()
    .flatten()
    .unwrap_or(-1)
}

inspect!(
    puremp_mangoldt_coefficient_index(v: PurempMangoldtCoefficient) -> u64,
    0,
    v.index(),
    "Index m, or zero on error."
);
inspect!(
    puremp_mangoldt_coefficient_prime(v: PurempMangoldtCoefficient) -> u64,
    0,
    v.prime().unwrap_or(0),
    "Base prime, or zero for a vanishing coefficient or error."
);
inspect!(
    puremp_mangoldt_coefficient_power(v: PurempMangoldtCoefficient) -> u32,
    0,
    v.power(),
    "Power of the prime, or zero for a vanishing coefficient or error."
);
inspect!(
    puremp_mangoldt_coefficient_is_spectral(v: PurempMangoldtCoefficient) -> i32,
    -1,
    i32::from(v.source() == MangoldtSource::Spectral),
    "One for a spectral decision, zero for arithmetic, or -1 on error."
);
inspect!(
    puremp_mangoldt_coefficient_exponent(v: PurempMangoldtCoefficient) -> usize,
    usize::MAX,
    match v.phase() {
        SpectralCoefficient::RootOfUnity { exponent, .. } => exponent,
        SpectralCoefficient::Zero => 0,
    },
    "Phase numerator, zero for a vanishing coefficient or SIZE_MAX on error."
);
inspect!(
    puremp_mangoldt_coefficient_order(v: PurempMangoldtCoefficient) -> usize,
    usize::MAX,
    match v.phase() {
        SpectralCoefficient::RootOfUnity { order, .. } => order,
        SpectralCoefficient::Zero => 0,
    },
    "Phase denominator, zero for a vanishing coefficient or SIZE_MAX on error."
);

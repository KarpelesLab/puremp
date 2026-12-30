//! Exact rational Euler factors.
use super::*;
use crate::lfunctions::EulerRatio;

/// Integral local generating function A(X)/B(X).
pub struct PurempEulerRatio(EulerRatio);
aggregate::release!(puremp_euler_ratio_free, PurempEulerRatio);

operation! {
    /// Construct A/B from ascending numerator and denominator rows.
    fn puremp_euler_ratio_new(num: PurempMatrix, den: PurempMatrix) -> PurempEulerRatio {
        EulerRatio::new(integers(entries(num, 4097)?)?, integers(entries(den, 4097)?)?).ok()
    }
}
operation! {
    /// Divide two reciprocal polynomials.
    fn puremp_euler_factor_quotient(a: PurempEulerFactor, b: PurempEulerFactor) -> PurempEulerRatio {
        Some(a.quotient(b))
    }
}
operation! {
    /// Recover a ratio of degree bounds m and n from coefficients.
    fn puremp_euler_ratio_from_coefficients(row: PurempMatrix; m: usize, n: usize) -> PurempEulerRatio {
        EulerRatio::from_coefficients(&integers(entries(row, (1 << 20) + 1)?)?, m, n).ok()
    }
}
operation! {
    /// One row of coefficients, including index zero.
    fn puremp_euler_ratio_coefficients(a: PurempEulerRatio; through: usize) -> PurempMatrix {
        integer_row(a.coefficients(through).ok()?.into_iter())
    }
}
operation! {
    /// Recover a ratio of degree bounds m and n from power sums.
    fn puremp_euler_ratio_from_power_sums(row: PurempMatrix; m: usize, n: usize) -> PurempEulerRatio {
        EulerRatio::from_power_sums(&integers(entries(row, (1 << 20) + 1)?)?, m, n).ok()
    }
}
operation! {
    /// One row of power sums, including index zero.
    fn puremp_euler_ratio_power_sums(a: PurempEulerRatio; through: usize) -> PurempMatrix {
        integer_row(a.power_sums(through).ok()?.into_iter())
    }
}
operation! {
    /// Single coefficient by index.
    fn puremp_euler_ratio_coefficient(a: PurempEulerRatio; index: u64) -> PurempInt {
        a.coefficient(index).ok()
    }
}
operation! {
    /// Single power sum by index.
    fn puremp_euler_ratio_power_sum(a: PurempEulerRatio; index: u64) -> PurempInt {
        a.power_sum(index).ok()
    }
}
operation! {
    /// Ascending integer numerator row.
    fn puremp_euler_ratio_numerator(a: PurempEulerRatio) -> PurempMatrix {
        integer_row(a.numerator().coeffs().iter().cloned())
    }
}
operation! {
    /// Ascending integer denominator row.
    fn puremp_euler_ratio_denominator(a: PurempEulerRatio) -> PurempMatrix {
        integer_row(a.denominator().coeffs().iter().cloned())
    }
}
operation! {
    /// Swap the two polynomials.
    fn puremp_euler_ratio_reciprocal(a: PurempEulerRatio) -> PurempEulerRatio {
        Some(a.reciprocal())
    }
}
operation! {
    /// Cancel the polynomial GCD.
    fn puremp_euler_ratio_reduced(a: PurempEulerRatio) -> PurempEulerRatio {
        a.reduced().ok()
    }
}
operation! {
    /// Convert to 1/P when B/A is a polynomial.
    fn puremp_euler_ratio_to_euler_factor(a: PurempEulerRatio) -> PurempEulerFactor {
        a.to_euler_factor().ok()
    }
}
operation! {
    /// Product of two ratios.
    fn puremp_euler_ratio_mul(a: PurempEulerRatio, b: PurempEulerRatio) -> PurempEulerRatio {
        a.mul(b).ok()
    }
}
operation! {
    /// Quotient of two ratios.
    fn puremp_euler_ratio_div(a: PurempEulerRatio, b: PurempEulerRatio) -> PurempEulerRatio {
        a.div(b).ok()
    }
}
operation! {
    /// Virtual tensor product of two ratios.
    fn puremp_euler_ratio_tensor(a: PurempEulerRatio, b: PurempEulerRatio) -> PurempEulerRatio {
        a.tensor(b).ok()
    }
}
operation! {
    /// Raise parameters to the kth power.
    fn puremp_euler_ratio_base_change(a: PurempEulerRatio; k: usize) -> PurempEulerRatio {
        a.base_change(k).ok()
    }
}
operation! {
    /// Replace X by X raised to the kth power.
    fn puremp_euler_ratio_substitute_power(a: PurempEulerRatio; k: usize) -> PurempEulerRatio {
        a.substitute_power(k).ok()
    }
}
operation! {
    /// Multiply every parameter by a common integer.
    fn puremp_euler_ratio_scale_parameters(a: PurempEulerRatio, scale: PurempInt) -> PurempEulerRatio {
        a.scale_parameters(scale).ok()
    }
}

// SAFETY: Each array must be null or readable for count entries. Each
// non-null ratio must be valid until the end of the call.
unsafe fn expand_ratios(
    primes: *const usize,
    ratios: *const *const PurempEulerRatio,
    count: usize,
    through: usize,
    plan: Option<&EulerProductPlan>,
) -> Option<*mut PurempDirichletSeries> {
    if through > 1 << 20 || count > through.div_ceil(2) {
        return None;
    }
    let series = if through < 2 {
        if count != 0 {
            return None;
        }
        DirichletSeries::unit(through).ok()?
    } else {
        let primes = unsafe { borrow_nonempty(primes, count) }?;
        let ratios = unsafe { borrow_nonempty(ratios, count) }?;
        let mut entries = primes.iter().zip(ratios);
        let local = |p| {
            let (&q, &ratio) = entries.next().ok_or(crate::Error::Domain)?;
            if p != q {
                return Err(crate::Error::Domain);
            }
            Ok(unsafe { ratio.as_ref() }
                .ok_or(crate::Error::Domain)?
                .0
                .clone())
        };
        let result = match plan {
            Some(plan) => plan.expand_ratios(local),
            None => DirichletSeries::from_euler_ratios(through, local),
        }
        .ok()?;
        if entries.len() != 0 {
            return None;
        }
        result
    };
    Some(Box::into_raw(Box::new(PurempDirichletSeries(series))))
}

/// Expand a borrowed ratio per prime in ascending order. Returns null on error.
///
/// # Safety
/// Each array must be null or readable for count entries. Each non-null
/// ratio must be live throughout the call. Zero count allows null arrays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_dirichlet_series_from_ratios(
    primes: *const usize,
    ratios: *const *const PurempEulerRatio,
    count: usize,
    through: usize,
) -> *mut PurempDirichletSeries {
    catch_pointer(|| unsafe { expand_ratios(primes, ratios, count, through, None) })
}

/// Expand borrowed ratios using a reusable plan. Returns null on error.
///
/// # Safety
/// Each array must be null or readable for count entries. Each non-null
/// handle must be live throughout the call. Zero count allows null arrays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_euler_product_plan_expand_ratios(
    plan: *const PurempEulerProductPlan,
    primes: *const usize,
    ratios: *const *const PurempEulerRatio,
    count: usize,
) -> *mut PurempDirichletSeries {
    catch_pointer(|| {
        let plan = &unsafe { plan.as_ref() }?.0;
        unsafe { expand_ratios(primes, ratios, count, plan.through(), Some(plan)) }
    })
}

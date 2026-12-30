//! Local Euler factors, multiplicative tables and level-one forms.
use super::*;
use crate::lfunctions::{
    CriticalPeriods, EulerFactor, EulerProductPlan, LevelOneCuspForm, ManinRelations,
    ModularFormBasis,
};

/// Integer denominator P of a local Euler factor 1/P(X).
pub struct PurempEulerFactor(pub(super) EulerFactor);
/// Reusable table of prime powers for expanding multiple Euler products.
pub struct PurempEulerProductPlan(EulerProductPlan);
/// Level-one modular forms of a fixed weight through a fixed exponent.
pub struct PurempModularFormBasis(ModularFormBasis);
aggregate::release!(puremp_euler_factor_free, PurempEulerFactor);
aggregate::release!(puremp_euler_product_plan_free, PurempEulerProductPlan);
aggregate::release!(puremp_modular_form_basis_free, PurempModularFormBasis);

operation! {
    /// Copies one row of ascending integer denominator coefficients.
    fn puremp_euler_factor_new(row: PurempMatrix) -> PurempEulerFactor {
        EulerFactor::new(integers(entries(row, 4097)?)?).ok()
    }
}
operation! {
    /// Product of linear factors from one row of integer parameters.
    fn puremp_euler_factor_from_parameters(row: PurempMatrix) -> PurempEulerFactor {
        EulerFactor::from_parameters(&integers(entries(row, 4096)?)?).ok()
    }
}
operation! {
    /// Denominator det(I−XA) for an integral square matrix of order at most 128.
    fn puremp_euler_factor_from_matrix(a: PurempMatrix) -> PurempEulerFactor {
        if !a.is_square() || a.rows() > 128 {
            return None;
        }
        let m = Matrix::try_new(a.rows(), a.cols(), integers(a.as_slice())?)?;
        EulerFactor::from_matrix(&m).ok()
    }
}
operation! {
    /// Local denominator of a level-one eigenform at p with given integral eigenvalue.
    fn puremp_euler_factor_hecke(eigenvalue: PurempInt; weight: u32, p: usize) -> PurempEulerFactor {
        EulerFactor::hecke(weight, p, eigenvalue.clone()).ok()
    }
}
constructor!(
    puremp_euler_factor_ramanujan(p: usize) -> PurempEulerFactor,
    EulerFactor::ramanujan
);
inspect!(
    puremp_euler_factor_degree(f: PurempEulerFactor) -> usize,
    usize::MAX,
    f.degree(),
    "Denominator degree, or SIZE_MAX on error."
);
operation! {
    /// One row containing the coefficients of P(X), starting at degree zero.
    fn puremp_euler_factor_polynomial(f: PurempEulerFactor) -> PurempMatrix {
        integer_row(f.polynomial().coeffs().iter().cloned())
    }
}
operation! {
    /// One row of coefficients of 1/P(X) through the requested degree.
    fn puremp_euler_factor_coefficients(f: PurempEulerFactor; through: usize) -> PurempMatrix {
        integer_row(f.coefficients(through).ok()?.into_iter())
    }
}
operation! {
    /// One row of parameter power sums, with the degree at index zero.
    fn puremp_euler_factor_power_sums(f: PurempEulerFactor; through: usize) -> PurempMatrix {
        integer_row(f.power_sums(through).ok()?.into_iter())
    }
}
operation! {
    /// Product of local denominators.
    fn puremp_euler_factor_direct_sum(a: PurempEulerFactor, b: PurempEulerFactor) -> PurempEulerFactor {
        a.direct_sum(b).ok()
    }
}
operation! {
    /// Tensor product of the local parameters.
    fn puremp_euler_factor_tensor(a: PurempEulerFactor, b: PurempEulerFactor) -> PurempEulerFactor {
        a.tensor(b).ok()
    }
}
operation! {
    /// Symmetric power of the local parameters.
    fn puremp_euler_factor_symmetric_power(f: PurempEulerFactor; k: usize) -> PurempEulerFactor {
        f.symmetric_power(k).ok()
    }
}
operation! {
    /// Exterior power of the local parameters.
    fn puremp_euler_factor_exterior_power(f: PurempEulerFactor; k: usize) -> PurempEulerFactor {
        f.exterior_power(k).ok()
    }
}
operation! {
    /// Twist at a prime by a real character.
    fn puremp_euler_factor_twist(f: PurempEulerFactor, c: PurempCharacter; p: usize) -> PurempEulerFactor {
        f.twist(c, p).ok()
    }
}
operation! {
    /// Local Euler factor of a real character at a prime.
    fn puremp_character_euler_factor(c: PurempCharacter; p: usize) -> PurempEulerFactor {
        c.euler_factor(p).ok()
    }
}
operation! {
    /// Local factor recovered from the known prime powers of p.
    fn puremp_dirichlet_series_euler_factor(s: PurempDirichletSeries; p: usize) -> PurempEulerFactor {
        s.euler_factor(p).ok()
    }
}

// Each source supplies exactly one entry in ascending prime order.
// Check the expected prime as we consume each entry. This rejects
// missing factors, duplicates and extra rows in either representation.
fn expand_entries<T>(
    mut entries: impl ExactSizeIterator<Item = T>,
    through: usize,
    plan: Option<&EulerProductPlan>,
    factor: impl Fn(T, usize) -> Option<EulerFactor>,
) -> Option<DirichletSeries> {
    let local = |p| {
        entries
            .next()
            .and_then(|entry| factor(entry, p))
            .ok_or(crate::Error::Domain)
    };
    let series = match plan {
        Some(plan) => plan.expand(local),
        None => DirichletSeries::from_euler_product(through, local),
    }
    .ok()?;
    (entries.len() == 0).then_some(series)
}

// A table uses a row [p, 1, c1, ..., cd] for each prime, padding smaller
// degrees on the right with zeros.
fn expand(
    table: &RatMatrix,
    through: usize,
    plan: Option<&EulerProductPlan>,
) -> Option<DirichletSeries> {
    if table.rows() == 0 {
        return if table.cols() == 0 && through < 2 {
            DirichletSeries::unit(through).ok()
        } else {
            None
        };
    }
    if !(2..=4098).contains(&table.cols()) {
        return None;
    }
    let rows = table.as_slice().chunks_exact(table.cols());
    expand_entries(rows, through, plan, |row, p| {
        if row[0].to_i64() != Some(p as i64) {
            return None;
        }
        EulerFactor::new(integers(&row[1..])?).ok()
    })
}

// SAFETY: Both arrays are readable for count entries, or null. Each
// non-null factor must be live through the call. Clone only the factor
// being expanded. Other handles can alias it, even at many primes.
unsafe fn expand_factors(
    primes: *const usize,
    factors: *const *const PurempEulerFactor,
    count: usize,
    through: usize,
    plan: Option<&EulerProductPlan>,
) -> Option<*mut PurempDirichletSeries> {
    // The only possible primes are 2 and odd numbers starting at 3.
    // Bound both lengths before reading even the first pointer.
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
        let factors = unsafe { borrow_nonempty(factors, count) }?;
        expand_entries(primes.iter().zip(factors), through, plan, |(&q, &f), p| {
            if p != q {
                return None;
            }
            Some(unsafe { f.as_ref() }?.0.clone())
        })?
    };
    Some(Box::into_raw(Box::new(PurempDirichletSeries(series))))
}

/// Expands one borrowed local factor per prime in ascending order.
/// Returns a new series, or null on error.
///
/// # Safety
/// Each array must be null or readable for count entries. Every non-null
/// factor must be live throughout the call. Zero count allows null arrays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_dirichlet_series_from_factors(
    primes: *const usize,
    factors: *const *const PurempEulerFactor,
    count: usize,
    through: usize,
) -> *mut PurempDirichletSeries {
    catch_pointer(|| unsafe { expand_factors(primes, factors, count, through, None) })
}

/// Expands borrowed local factors using a reusable plan.
/// Returns a new series, or null on error.
///
/// # Safety
/// Each array must be null or readable for count entries. Every non-null
/// handle must be live throughout the call. Zero count allows null arrays.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_euler_product_plan_expand_factors(
    plan: *const PurempEulerProductPlan,
    primes: *const usize,
    factors: *const *const PurempEulerFactor,
    count: usize,
) -> *mut PurempDirichletSeries {
    catch_pointer(|| {
        let plan = &unsafe { plan.as_ref() }?.0;
        unsafe { expand_factors(primes, factors, count, plan.through(), Some(plan)) }
    })
}

constructor!(
    puremp_euler_product_plan_new(through: usize) -> PurempEulerProductPlan,
    EulerProductPlan::new
);
inspect!(
    puremp_euler_product_plan_through(plan: PurempEulerProductPlan) -> usize,
    usize::MAX,
    plan.through(),
    "Inclusive upper index, or SIZE_MAX on error."
);
operation! {
    /// Expand a prime-indexed table using the precomputed plan.
    fn puremp_euler_product_plan_expand(plan: PurempEulerProductPlan, table: PurempMatrix) -> PurempDirichletSeries {
        expand(table, plan.through(), Some(plan))
    }
}
operation! {
    /// Expands one local factor per prime through the inclusive bound.
    fn puremp_dirichlet_series_from_euler_product(table: PurempMatrix; through: usize) -> PurempDirichletSeries {
        expand(table, through, None)
    }
}
operation! {
    /// Recover the known Euler product from a multiplicative prefix.
    fn puremp_dirichlet_series_to_euler_product(s: PurempDirichletSeries) -> PurempMatrix {
        let factors = s.to_euler_product().ok()?;
        let rows = factors.len();
        let cols = factors.iter().map(|(_, f)| f.degree() + 2).max().unwrap_or(0);
        let mut data = Vec::new();
        data.try_reserve_exact(rows.checked_mul(cols)?).ok()?;
        for (p, f) in factors {
            let end = data.len() + cols;
            data.push(Rational::from(Int::from(p)));
            data.extend(f.polynomial().coeffs().iter().cloned().map(Rational::from));
            data.resize(end, Rational::ZERO);
        }
        Matrix::try_new(rows, cols, data)
    }
}

constructor!(
    puremp_modular_form_basis_new(weight: u32, through: usize) -> PurempModularFormBasis,
    ModularFormBasis::new
);
inspect!(
    puremp_modular_form_basis_weight(b: PurempModularFormBasis) -> u32,
    u32::MAX,
    b.weight(),
    "Weight, or UINT32_MAX on error."
);
inspect!(
    puremp_modular_form_basis_dimension(b: PurempModularFormBasis) -> usize,
    usize::MAX,
    b.dimension(),
    "Dimension over the rationals, or SIZE_MAX on error."
);
inspect!(
    puremp_modular_form_basis_through(b: PurempModularFormBasis) -> usize,
    usize::MAX,
    b.through(),
    "Inclusive upper exponent, or SIZE_MAX on error."
);
operation! {
    /// Copies one basis form by zero-based index.
    fn puremp_modular_form_basis_form(b: PurempModularFormBasis; index: usize) -> PurempQExpansion {
        b.forms().get(index).cloned()
    }
}
operation! {
    /// Form with coordinates supplied as one rational row in basis order.
    fn puremp_modular_form_basis_compose(b: PurempModularFormBasis, row: PurempMatrix) -> PurempQExpansion {
        b.compose(entries(row, b.dimension())?).ok()
    }
}
operation! {
    /// One row of coordinates of the supplied prefix in this basis.
    fn puremp_modular_form_basis_decompose(b: PurempModularFormBasis, f: PurempQExpansion) -> PurempMatrix {
        let d = b.decompose(f).ok()?;
        Matrix::try_new(1, d.len(), d)
    }
}
operation! {
    /// Matrix of the Hecke operator with basis images in columns.
    fn puremp_modular_form_basis_hecke_matrix(b: PurempModularFormBasis; m: usize) -> PurempMatrix {
        b.hecke_matrix(m).ok()
    }
}

/// A rational linear combination of cusp forms of a fixed even weight.
pub struct PurempLevelOneCuspForm(LevelOneCuspForm);
aggregate::release!(puremp_level_one_cusp_form_free, PurempLevelOneCuspForm);

/// Ramanujan's weight-12 discriminant Δ, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_level_one_cusp_form_discriminant() -> *mut PurempLevelOneCuspForm {
    catch_pointer(|| {
        let form = LevelOneCuspForm::discriminant();
        Some(Box::into_raw(Box::new(PurempLevelOneCuspForm(form))))
    })
}
operation! {
    /// Recover the cusp form in the given space matching the supplied prefix.
    fn puremp_modular_form_basis_cusp_form(b: PurempModularFormBasis, f: PurempQExpansion) -> PurempLevelOneCuspForm {
        b.cusp_form(f).ok()
    }
}
inspect!(
    puremp_level_one_cusp_form_weight(f: PurempLevelOneCuspForm) -> u32,
    u32::MAX,
    f.weight(),
    "Weight, or UINT32_MAX on error."
);
inspect!(
    puremp_level_one_cusp_form_root_number(f: PurempLevelOneCuspForm) -> c_int,
    0,
    f.root_number(),
    "Sign of the functional equation, or zero on error."
);
operation! {
    /// Exact Fourier expansion through the requested exponent.
    fn puremp_level_one_cusp_form_q_expansion(f: PurempLevelOneCuspForm; through: usize) -> PurempQExpansion {
        f.q_expansion(through).ok()
    }
}
evaluate!(puremp_level_one_cusp_form_l(f: PurempLevelOneCuspForm; s: u32) -> PurempFloat,
    LevelOneCuspForm::checked_l);
evaluate!(puremp_level_one_cusp_form_completed_l(f: PurempLevelOneCuspForm; s: u32) -> PurempFloat,
    LevelOneCuspForm::checked_completed_l);
evaluate!(
    puremp_level_one_cusp_form_critical_values(f: PurempLevelOneCuspForm) -> PurempFMatrix,
    LevelOneCuspForm::checked_critical_values
);
evaluate!(
    puremp_level_one_cusp_form_completed_critical_values(
        f: PurempLevelOneCuspForm,
    ) -> PurempFMatrix,
    LevelOneCuspForm::checked_completed_critical_values
);

/// Integral equations on the even and odd completed critical values.
pub struct PurempManinRelations(ManinRelations);
/// Exact critical ratios of a rational level-one T₂ eigenform.
pub struct PurempCriticalPeriods(CriticalPeriods);
aggregate::release!(puremp_manin_relations_free, PurempManinRelations);
aggregate::release!(puremp_critical_periods_free, PurempCriticalPeriods);

fn equations(m: &Matrix<Int>) -> Option<RatMatrix> {
    let data = m.as_slice().iter().cloned().map(Rational::from).collect();
    Matrix::try_new(m.rows(), m.cols(), data)
}

// The kernel of a full-column-rank system still has a known ambient
// dimension. Keep that column count even when there are no basis vectors.
fn kernel(rows: Vec<Vec<Rational>>, cols: usize) -> Option<RatMatrix> {
    Matrix::try_new(rows.len(), cols, rows.into_iter().flatten().collect())
}

constructor!(
    puremp_manin_relations_new(weight: u32) -> PurempManinRelations,
    ManinRelations::new
);
inspect!(
    puremp_manin_relations_weight(a: PurempManinRelations) -> u32,
    u32::MAX,
    a.weight(),
    "Weight, or UINT32_MAX on error."
);
operation! {
    /// Equations on the odd critical integers.
    fn puremp_manin_relations_odd(a: PurempManinRelations) -> PurempMatrix {
        equations(a.odd())
    }
}
operation! {
    /// Equations on the even critical integers.
    fn puremp_manin_relations_even(a: PurempManinRelations) -> PurempMatrix {
        equations(a.even())
    }
}
operation! {
    /// One row per basis vector of the kernel for odd critical integers.
    fn puremp_manin_relations_odd_kernel(a: PurempManinRelations) -> PurempMatrix {
        kernel(a.odd_kernel(), a.odd().cols())
    }
}
operation! {
    /// One row per basis vector of the kernel for even critical integers.
    fn puremp_manin_relations_even_kernel(a: PurempManinRelations) -> PurempMatrix {
        kernel(a.even_kernel(), a.even().cols())
    }
}

operation! {
    /// Exact period ratios of a nonzero rational T₂ eigenform.
    fn puremp_level_one_cusp_form_critical_periods(f: PurempLevelOneCuspForm) -> PurempCriticalPeriods {
        f.critical_periods().ok()
    }
}
inspect!(
    puremp_critical_periods_weight(a: PurempCriticalPeriods) -> u32,
    u32::MAX,
    a.weight(),
    "Weight, or UINT32_MAX on error."
);
operation! {
    /// Eigenvalue of T₂.
    fn puremp_critical_periods_t2_eigenvalue(a: PurempCriticalPeriods) -> PurempInt {
        Some(a.t2_eigenvalue().clone())
    }
}
operation! {
    /// Ratios of completed values to their parity reference, starting with s = 1.
    fn puremp_critical_periods_ratios(a: PurempCriticalPeriods) -> PurempMatrix {
        Matrix::try_new(1, a.ratios().len(), a.ratios().to_vec())
    }
}
operation! {
    /// Λ(f,s) divided by Λ(f,1) for odd s or Λ(f,2) for even s.
    fn puremp_critical_periods_ratio(a: PurempCriticalPeriods; s: u32) -> PurempRat {
        a.ratio(s).cloned()
    }
}
operation! {
    /// Λ(f,s) divided by Λ(f,t) for critical integers of the same parity.
    fn puremp_critical_periods_quotient(a: PurempCriticalPeriods; s: u32, t: u32) -> PurempRat {
        a.quotient(s, t).ok()
    }
}
operation! {
    /// L(f,s) divided by (2π)^(s−t) L(f,t) for critical integers of the same parity.
    fn puremp_critical_periods_scaled_l_quotient(a: PurempCriticalPeriods; s: u32, t: u32) -> PurempRat {
        a.scaled_l_quotient(s, t).ok()
    }
}
operation! {
    /// Normalized even period polynomial in increasing power order.
    fn puremp_critical_periods_even_polynomial(a: PurempCriticalPeriods) -> PurempMatrix {
        let poly = a.even_polynomial();
        Matrix::try_new(1, poly.coeffs().len(), poly.coeffs().to_vec())
    }
}
operation! {
    /// Normalized odd period polynomial in increasing power order.
    fn puremp_critical_periods_odd_polynomial(a: PurempCriticalPeriods) -> PurempMatrix {
        let poly = a.odd_polynomial();
        Matrix::try_new(1, poly.coeffs().len(), poly.coeffs().to_vec())
    }
}

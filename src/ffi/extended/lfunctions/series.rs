//! Truncated Dirichlet series and Laurent expansions.
use super::*;
use crate::lfunctions::{DirichletSeries, QExpansion, ramanujan_tau};

mod enclosure;
mod spectral;
pub use enclosure::*;
pub use spectral::*;

/// Integer coefficients a(1), …, a(N) of a finite Dirichlet series.
pub struct PurempDirichletSeries(DirichletSeries);
/// Rational coefficients at consecutive signed exponents of q.
pub struct PurempQExpansion(QExpansion);
aggregate::release!(puremp_dirichlet_series_free, PurempDirichletSeries);
aggregate::release!(puremp_qexpansion_free, PurempQExpansion);

// Constructors with scalar arguments only. Constructors accepting borrowed
// handles use operation! so their null and lifetime checks are shared.
macro_rules! constructor {
    ($name:ident($($arg:ident: $ty:ty),+) -> $out:ident, $method:path) => {
        #[doc=concat!("Constructs a new handle using `", stringify!($method), "`. Returns null on error.")]
        #[unsafe(no_mangle)]
        pub extern "C" fn $name($($arg:$ty),+) -> *mut $out {
            catch_pointer(|| {
                let value = $method($($arg),+).ok()?;
                Some(Box::into_raw(Box::new($out(value))))
            })
        }
    }
}

// All coefficient vectors use the same one-row matrix convention. Check
// shape and count before copying the entries from the borrowed matrix.
type RatMatrix = Matrix<Rational>;

fn entries(m: &RatMatrix, max_len: usize) -> Option<&[Rational]> {
    (m.rows() == 1 && m.cols() <= max_len).then(|| m.as_slice())
}

fn integers(values: &[Rational]) -> Option<Vec<Int>> {
    let mut v = Vec::new();
    v.try_reserve_exact(values.len()).ok()?;
    for x in values {
        v.push(x.to_integer()?);
    }
    Some(v)
}

/// Exact Ramanujan τ(n), or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_int_ramanujan_tau(n: usize) -> *mut PurempInt {
    catch_pointer(|| ramanujan_tau(n).ok().map(to_handle))
}

operation! {
    /// Copies one row of integral coefficients starting at index 1.
    fn puremp_dirichlet_series_new(row: PurempMatrix) -> PurempDirichletSeries {
        DirichletSeries::new(integers(entries(row, 1 << 20)?)?).ok()
    }
}
constructor!(
    puremp_dirichlet_series_unit(through: usize) -> PurempDirichletSeries,
    DirichletSeries::unit
);
constructor!(
    puremp_dirichlet_series_zeta(through: usize) -> PurempDirichletSeries,
    DirichletSeries::zeta
);
constructor!(
    puremp_dirichlet_series_ramanujan_tau(through: usize) -> PurempDirichletSeries,
    DirichletSeries::ramanujan_tau
);
constructor!(
    puremp_dirichlet_series_divisor_sigma(k: u32, through: usize) -> PurempDirichletSeries,
    DirichletSeries::divisor_sigma
);
operation! {
    /// Tabulates a real character through the requested index.
    fn puremp_dirichlet_series_from_character(c: PurempCharacter; through: usize) -> PurempDirichletSeries {
        DirichletSeries::from_character(c, through).ok()
    }
}
inspect!(
    puremp_dirichlet_series_through(s: PurempDirichletSeries) -> usize,
    usize::MAX,
    s.through(),
    "Inclusive upper index, or SIZE_MAX on error."
);
inspect!(
    puremp_dirichlet_series_is_multiplicative(s: PurempDirichletSeries) -> c_int,
    -1,
    s.is_multiplicative().into(),
    "One for a multiplicative prefix, zero otherwise, −1 on error."
);
operation! {
    /// Copies a(n), with 1 ≤ n ≤ N.
    fn puremp_dirichlet_series_coefficient(s: PurempDirichletSeries; n: usize) -> PurempInt {
        s.coefficient(n).cloned()
    }
}
operation! {
    /// Copies all coefficients, starting at index one.
    fn puremp_dirichlet_series_coefficients(s: PurempDirichletSeries) -> PurempMatrix {
        integer_row(s.coefficients().iter().cloned())
    }
}
operation! {
    /// Row of prime-power coefficients of −F′/F with log(p) omitted.
    fn puremp_dirichlet_series_log_derivative_coefficients(s: PurempDirichletSeries) -> PurempMatrix {
        integer_row(s.log_derivative_coefficients().ok()?.into_iter())
    }
}
operation! {
    /// Recover the normalized multiplicative series from an integral row.
    fn puremp_dirichlet_series_from_log_derivative_coefficients(row: PurempMatrix) -> PurempDirichletSeries {
        DirichletSeries::from_log_derivative_coefficients(&integers(entries(row, 1 << 20)?)?).ok()
    }
}
operation! {
    /// Truncation to a shorter prefix or the original bound.
    fn puremp_dirichlet_series_truncate(s: PurempDirichletSeries; through: usize) -> PurempDirichletSeries {
        s.truncate(through).ok()
    }
}
operation! {
    /// Dirichlet convolution at equal bounds.
    fn puremp_dirichlet_series_convolve(a: PurempDirichletSeries, b: PurempDirichletSeries) -> PurempDirichletSeries {
        a.convolve(b).ok()
    }
}
operation! {
    /// Inverse under Dirichlet convolution.
    fn puremp_dirichlet_series_inverse(s: PurempDirichletSeries) -> PurempDirichletSeries {
        s.inverse().ok()
    }
}
operation! {
    /// Signed power under Dirichlet convolution.
    fn puremp_dirichlet_series_pow(s: PurempDirichletSeries; exponent: i64) -> PurempDirichletSeries {
        s.pow(exponent).ok()
    }
}
operation! {
    /// Exact normalized convolution root through the known bound.
    fn puremp_dirichlet_series_root(s: PurempDirichletSeries; degree: u64) -> PurempDirichletSeries {
        s.root(degree).ok()
    }
}
operation! {
    /// Normalized rational convolution power with integral coefficients.
    fn puremp_dirichlet_series_pow_ratio(s: PurempDirichletSeries; numerator: i64, denominator: u64) -> PurempDirichletSeries {
        s.pow_ratio(numerator, denominator).ok()
    }
}
operation! {
    /// Coefficientwise twist by a real character.
    fn puremp_dirichlet_series_twist(s: PurempDirichletSeries, c: PurempCharacter) -> PurempDirichletSeries {
        s.twist(c).ok()
    }
}
operation! {
    /// Sum of coefficients through n.
    fn puremp_dirichlet_series_summatory(s: PurempDirichletSeries; n: usize) -> PurempInt {
        s.summatory(n).ok()
    }
}
operation! {
    /// Row of partial sums through every known index.
    fn puremp_dirichlet_series_partial_sums(s: PurempDirichletSeries) -> PurempMatrix {
        integer_row(s.partial_sums().ok()?.into_iter())
    }
}
operation! {
    /// One sum per character exponent through index n, including for nonreal twists.
    fn puremp_dirichlet_series_twisted_summatory(s: PurempDirichletSeries, c: PurempCharacter; n: usize) -> PurempMatrix {
        integer_row(s.twisted_summatory(c, n).ok()?.into_iter())
    }
}

operation! {
    /// Exact finite sum of a(n) n^(−x) at integer x.
    fn puremp_dirichlet_series_partial_sum_at_integer(s: PurempDirichletSeries; x: i32) -> PurempRat {
        s.partial_sum_at_integer(x).ok()
    }
}
evaluate!(
    puremp_dirichlet_series_partial_sum(s: PurempDirichletSeries, x: PurempFloat) -> PurempFloat,
    DirichletSeries::checked_partial_sum
);
evaluate!(
    puremp_dirichlet_series_complex_partial_sum(
        s: PurempDirichletSeries,
        x: PurempComplex,
    ) -> PurempComplex,
    DirichletSeries::checked_complex_partial_sum
);
evaluate!(
    puremp_dirichlet_series_partial_sum_derivative(
        s: PurempDirichletSeries,
        x: PurempFloat,
    ) -> PurempFloat,
    DirichletSeries::checked_partial_sum_derivative
);
evaluate!(
    puremp_dirichlet_series_complex_partial_sum_derivative(
        s: PurempDirichletSeries,
        x: PurempComplex,
    ) -> PurempComplex,
    DirichletSeries::checked_complex_partial_sum_derivative
);

operation! {
    /// Copies one row of rational coefficients starting at the given exponent.
    fn puremp_qexpansion_new(row: PurempMatrix; first: i32) -> PurempQExpansion {
        let values = entries(row, 2 * 65_536 + 1)?;
        QExpansion::new(first, values.to_vec()).ok()
    }
}
constructor!(
    puremp_qexpansion_eisenstein(weight: u32, through: usize) -> PurempQExpansion,
    QExpansion::eisenstein
);
constructor!(
    puremp_qexpansion_discriminant(through: usize) -> PurempQExpansion,
    QExpansion::discriminant
);
constructor!(
    puremp_qexpansion_j_invariant(through: usize) -> PurempQExpansion,
    QExpansion::j_invariant
);
constructor!(
    puremp_qexpansion_partitions(through: usize) -> PurempQExpansion,
    QExpansion::partitions
);
constructor!(
    puremp_qexpansion_theta_series(dimension: u32, through: usize) -> PurempQExpansion,
    QExpansion::theta_series
);

fn factors(m: &RatMatrix) -> Option<Vec<(usize, i32)>> {
    if m.rows() > 64 || (m.cols() != 2 && (m.rows(), m.cols()) != (0, 0)) {
        return None;
    }
    m.as_slice()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[d, r]| {
            let d = usize::try_from(d.to_i64()?).ok()?;
            let r = i32::try_from(r.to_i64()?).ok()?;
            Some((d, r))
        })
        .collect()
}

operation! {
    /// Product of dilated Euler functions, with one pair (d,r) per row.
    fn puremp_qexpansion_q_product(pairs: PurempMatrix; through: usize) -> PurempQExpansion {
        QExpansion::q_product(&factors(pairs)?, through).ok()
    }
}
operation! {
    /// Eta quotient with one pair (d,r) per row and an integral leading exponent.
    fn puremp_qexpansion_eta_quotient(pairs: PurempMatrix; through: usize) -> PurempQExpansion {
        QExpansion::eta_quotient(&factors(pairs)?, through).ok()
    }
}
inspect!(
    puremp_qexpansion_first_exponent(f: PurempQExpansion) -> i32,
    i32::MIN,
    f.first_exponent(),
    "First stored exponent, or INT32_MIN on error."
);
inspect!(
    puremp_qexpansion_through(f: PurempQExpansion) -> i32,
    i32::MIN,
    f.through(),
    "Last stored exponent, or INT32_MIN on error."
);
operation! {
    /// Coefficient at the signed exponent n within the stored range.
    fn puremp_qexpansion_coefficient(f: PurempQExpansion; n: i32) -> PurempRat {
        f.coefficient(n).cloned()
    }
}
operation! {
    /// Copies all stored coefficients in increasing exponent order.
    fn puremp_qexpansion_coefficients(f: PurempQExpansion) -> PurempMatrix {
        Matrix::try_new(1, f.coefficients().len(), f.coefficients().to_vec())
    }
}
operation! {
    /// Truncate through a stored exponent.
    fn puremp_qexpansion_truncate(f: PurempQExpansion; through: i32) -> PurempQExpansion {
        f.truncate(through).ok()
    }
}
operation! {
    /// Extract positive-index coefficients, which must be integral.
    fn puremp_qexpansion_to_dirichlet_series(f: PurempQExpansion) -> PurempDirichletSeries {
        f.to_dirichlet_series().ok()
    }
}
operation! {
    /// Sum of Laurent expansions.
    fn puremp_qexpansion_add(a: PurempQExpansion, b: PurempQExpansion) -> PurempQExpansion {
        a.add(b).ok()
    }
}
operation! {
    /// Difference of Laurent expansions.
    fn puremp_qexpansion_sub(a: PurempQExpansion, b: PurempQExpansion) -> PurempQExpansion {
        a.sub(b).ok()
    }
}
operation! {
    /// Product of Laurent expansions.
    fn puremp_qexpansion_mul(a: PurempQExpansion, b: PurempQExpansion) -> PurempQExpansion {
        a.mul(b).ok()
    }
}
operation! {
    /// Multiply by an exact rational scalar.
    fn puremp_qexpansion_scale(f: PurempQExpansion, scalar: PurempRat) -> PurempQExpansion {
        f.scale(scalar).ok()
    }
}
operation! {
    /// Apply q times differentiation with respect to q.
    fn puremp_qexpansion_theta(f: PurempQExpansion) -> PurempQExpansion { f.theta().ok() }
}
operation! {
    /// Serre derivative at the given weight.
    fn puremp_qexpansion_serre_derivative(f: PurempQExpansion; weight: u32) -> PurempQExpansion {
        f.serre_derivative(weight).ok()
    }
}
operation! {
    /// Formal Rankin–Cohen bracket at the specified weights and order.
    fn puremp_qexpansion_rankin_cohen(a: PurempQExpansion, b: PurempQExpansion;
        weight: u32, rhs_weight: u32, order: u32) -> PurempQExpansion {
        a.rankin_cohen(b, weight, rhs_weight, order).ok()
    }
}
operation! {
    /// Twist Laurent coefficients by a real character.
    fn puremp_qexpansion_twist(f: PurempQExpansion, c: PurempCharacter) -> PurempQExpansion {
        f.twist(c).ok()
    }
}
operation! {
    /// Keep coefficients at multiples of m and divide exponents by m.
    fn puremp_qexpansion_u_operator(f: PurempQExpansion; m: usize) -> PurempQExpansion {
        f.u_operator(m).ok()
    }
}
operation! {
    /// Substitute q to the mth power for q.
    fn puremp_qexpansion_v_operator(f: PurempQExpansion; m: usize) -> PurempQExpansion {
        f.v_operator(m).ok()
    }
}
operation! {
    /// Level-one Hecke operator at the specified weight and index.
    fn puremp_qexpansion_hecke(f: PurempQExpansion; weight: u32, m: usize) -> PurempQExpansion {
        f.hecke(weight, m).ok()
    }
}

mod family;
mod forms;
mod inertia;
mod quadratic;
mod summatory;
mod weil_deligne;
pub use family::*;
pub use forms::*;
pub use inertia::*;
pub use quadratic::*;
pub use summatory::*;
pub use weil_deligne::*;

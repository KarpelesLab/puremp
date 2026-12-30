//! Exact Dirichlet characters, finite sums and certified L-functions.
use super::*;
use crate::{
    Complex, Matrix,
    lfunctions::{
        DirichletCharacter, check_modulus, checked_completed_zeta, checked_gamma_c, checked_gamma_r,
    },
};
use alloc::vec::Vec;

type C = Complex<Float>;

/// Exact Bernoulli number with B₁ = −1/2, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_rat_bernoulli(n: u64) -> *mut PurempRat {
    catch_pointer(|| Rational::bernoulli(n).ok().map(rat_handle))
}

/// One row containing B₀ through Bₙ inclusive, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_rat_bernoulli_numbers(n: u64) -> *mut PurempMatrix {
    catch_pointer(|| {
        let values = Rational::bernoulli_numbers(n).ok()?;
        let row = Matrix::try_new(1, values.len(), values)?;
        Some(Box::into_raw(Box::new(PurempMatrix(row))))
    })
}

/// Signed Euler number, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_int_euler_number(n: u64) -> *mut PurempInt {
    catch_pointer(|| Int::euler_number(n).ok().map(to_handle))
}

/// Exact Riemann ζ(−n), or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_rat_riemann_zeta_at_nonpositive(n: u64) -> *mut PurempRat {
    catch_pointer(|| {
        Rational::riemann_zeta_at_nonpositive(n)
            .ok()
            .map(rat_handle)
    })
}

operation! {
    /// Exact Bernoulli polynomial Bₙ(x).
    fn puremp_rat_bernoulli_polynomial(x: PurempRat; n: u64) -> PurempRat {
        x.bernoulli_polynomial(n).ok()
    }
}
operation! {
    /// Exact Euler polynomial Eₙ(x).
    fn puremp_rat_euler_polynomial(x: PurempRat; n: u64) -> PurempRat {
        x.euler_polynomial(n).ok()
    }
}
operation! {
    /// Exact Hurwitz ζ(−n,a) for positive rational a.
    fn puremp_rat_hurwitz_zeta_at_nonpositive(a: PurempRat; n: u64) -> PurempRat {
        a.hurwitz_zeta_at_nonpositive(n).ok()
    }
}
operation! {
    /// Exact sum of kth powers of integers from 1 to the nonnegative endpoint.
    fn puremp_int_power_sum(end: PurempInt; k: u64) -> PurempInt {
        end.power_sum(k).ok()
    }
}

/// One full period of a Dirichlet character, stored as exact roots of unity.
pub struct PurempCharacter(DirichletCharacter);
aggregate::release!(puremp_character_free, PurempCharacter);

fn character_handle(chi: DirichletCharacter) -> *mut PurempCharacter {
    Box::into_raw(Box::new(PurempCharacter(chi)))
}

/// Principal character of modulus 1 through 65,536, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_character_principal(modulus: usize) -> *mut PurempCharacter {
    catch_pointer(|| {
        DirichletCharacter::principal(modulus)
            .ok()
            .map(character_handle)
    })
}

/// Kronecker character of a nonzero discriminant, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_character_quadratic(discriminant: i64) -> *mut PurempCharacter {
    catch_pointer(|| {
        DirichletCharacter::quadratic(discriminant)
            .ok()
            .map(character_handle)
    })
}

/// Copies and validates one period, returning null on error. An entry
/// `usize::MAX` represents zero and every other entry e gives exp(2πi e/order).
///
/// # Safety
/// For a valid modulus and positive order, a non-null table must address
/// `modulus` initialized entries readable for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_character_from_exponents(
    modulus: usize,
    order: usize,
    table: *const usize,
) -> *mut PurempCharacter {
    catch_pointer(|| {
        check_modulus(modulus).ok()?;
        if order == 0 {
            return None;
        }
        let table = unsafe { borrow_nonempty(table, modulus) }?;
        let mut exponents = Vec::new();
        exponents.try_reserve_exact(modulus).ok()?;
        exponents.extend(table.iter().map(|&e| (e != usize::MAX).then_some(e)));
        DirichletCharacter::from_exponents(modulus, order, &exponents)
            .ok()
            .map(character_handle)
    })
}

macro_rules! inspect {
    ($name:ident($handle_arg:ident: $handle:ident $(, $n:ident)*) -> $out:ty, $error:expr, $body:expr, $doc:literal) => {
        #[doc=$doc]
        ///
        /// # Safety
        /// The handle must be null or live and of the indicated type.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($handle_arg: *const $handle $(, $n:usize)*) -> $out {
            catch_unwind(AssertUnwindSafe(|| {
                let $handle_arg = &unsafe { $handle_arg.as_ref() }?.0;
                Some($body)
            }))
            .ok()
            .flatten()
            .unwrap_or($error)
        }
    };
}

inspect!(
    puremp_character_modulus(c: PurempCharacter) -> usize,
    0,
    c.modulus(),
    "Modulus, or zero on error."
);
inspect!(
    puremp_character_order(c: PurempCharacter) -> usize,
    0,
    c.order(),
    "Order, or zero on error."
);
inspect!(
    puremp_character_conductor(c: PurempCharacter) -> usize,
    0,
    c.conductor(),
    "Conductor, or zero on error."
);
inspect!(
    puremp_character_parity(c: PurempCharacter) -> c_int,
    -1,
    c.parity() as c_int,
    "Zero if even, one if odd, −1 on error."
);
inspect!(
    puremp_character_is_real(c: PurempCharacter) -> c_int,
    -1,
    c.is_real().into(),
    "One if real, zero otherwise, −1 on error."
);
inspect!(
    puremp_character_is_principal(c: PurempCharacter) -> c_int,
    -1,
    c.is_principal().into(),
    "One if principal, zero otherwise, −1 on error."
);
inspect!(
    puremp_character_is_primitive(c: PurempCharacter) -> c_int,
    -1,
    c.is_primitive().into(),
    "One if primitive, zero otherwise, −1 on error."
);
inspect!(
    puremp_character_exponent(c: PurempCharacter, n) -> c_int,
    -2,
    c.exponent(n).map_or(-1, |e| e as c_int),
    "Reduced root exponent of χ(n), −1 if χ(n) vanishes, −2 on error."
);
inspect!(
    puremp_character_real_value(c: PurempCharacter, n) -> c_int,
    -2,
    c.real_value(n).ok()?,
    "Value of a real character at n, or −2 on error."
);

operation! {
    /// Primitive character inducing the input.
    fn puremp_character_primitive(c: PurempCharacter) -> PurempCharacter { Some(c.primitive()) }
}
operation! {
    /// Complex conjugate of the character.
    fn puremp_character_conjugate(c: PurempCharacter) -> PurempCharacter { Some(c.conjugate()) }
}
operation! {
    /// Induces a character at a multiple of its modulus.
    fn puremp_character_induce(c: PurempCharacter; modulus: usize) -> PurempCharacter {
        c.induce(modulus).ok()
    }
}
operation! {
    /// Pointwise power on the units, zero on nonunits.
    fn puremp_character_pow(c: PurempCharacter; n: u64) -> PurempCharacter { Some(c.pow(n)) }
}
operation! {
    /// Product at the least common multiple of the two moduli.
    fn puremp_character_mul(a: PurempCharacter, b: PurempCharacter) -> PurempCharacter {
        a.checked_mul(b).ok()
    }
}
fn integer_row(values: impl ExactSizeIterator<Item = Int>) -> Option<Matrix<Rational>> {
    let mut v = Vec::new();
    v.try_reserve_exact(values.len()).ok()?;
    v.extend(values.map(Rational::from));
    Matrix::try_new(1, v.len(), v)
}

operation! {
    /// Exact sum of a real character over 1 through end.
    fn puremp_character_summatory(c: PurempCharacter, end: PurempInt) -> PurempInt {
        c.summatory(end).ok()
    }
}
operation! {
    /// One row counting each nonzero character value over 1 through end.
    fn puremp_character_summatory_coefficients(c: PurempCharacter, end: PurempInt) -> PurempMatrix {
        integer_row(c.summatory_coefficients(end).ok()?.into_iter())
    }
}
operation! {
    /// Exact sum of χ(n) nᵏ for a real character over 1 through end.
    fn puremp_character_power_sum(c: PurempCharacter, end: PurempInt; k: u64) -> PurempInt {
        c.power_sum(end, k).ok()
    }
}
operation! {
    /// One row of sums of nᵏ grouped by the exponent of χ(n).
    fn puremp_character_power_sum_coefficients(c: PurempCharacter, end: PurempInt; k: u64) -> PurempMatrix {
        integer_row(c.power_sum_coefficients(end, k).ok()?.into_iter())
    }
}
operation! {
    /// Exact L(−n,χ) for a real character.
    fn puremp_character_l_at_nonpositive(c: PurempCharacter; n: u64) -> PurempRat {
        c.l_at_nonpositive(n).ok()
    }
}
operation! {
    /// One row of rational coefficients of L(−n,χ) in increasing root powers.
    fn puremp_character_l_at_nonpositive_coefficients(c: PurempCharacter; n: u64) -> PurempMatrix {
        let values = c.l_at_nonpositive_coefficients(n).ok()?;
        Matrix::try_new(1, values.len(), values)
    }
}
operation! {
    /// One row of counts for each root power in the Jacobi sum.
    fn puremp_character_jacobi_sum_coefficients(a: PurempCharacter, b: PurempCharacter) -> PurempMatrix {
        let counts = a.jacobi_sum_coefficients(b).ok()?;
        integer_row(counts.into_iter().map(Int::from))
    }
}

fn checked_mode(precision: u64, code: c_int) -> Option<RoundingMode> {
    if precision == 0 || precision >= 1 << 30 || !(0..=4).contains(&code) {
        return None;
    }
    Some(rounding_from_c(code))
}

fn float_row(values: Vec<Float>) -> Option<Matrix<Float>> {
    if !values.iter().all(Float::is_finite) {
        return None;
    }
    Matrix::try_new(1, values.len(), values)
}

/// Correctly rounded Stieltjes constant γₙ, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_float_stieltjes(
    n: u64,
    precision: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    catch_pointer(|| {
        let mode = checked_mode(precision, rounding)?;
        Float::checked_stieltjes(n, precision, mode)
            .ok()
            .map(flt_handle)
    })
}

/// One row of Stieltjes constants γ₀ through γₙ, or null on error.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_float_stieltjes_constants(
    n: u64,
    precision: u64,
    rounding: c_int,
) -> *mut PurempFMatrix {
    catch_pointer(|| {
        let mode = checked_mode(precision, rounding)?;
        let row = float_row(Float::checked_stieltjes_constants(n, precision, mode).ok()?)?;
        Some(Box::into_raw(Box::new(PurempFMatrix(row))))
    })
}

operation! {
    /// Correctly rounded generalized Stieltjes constant γₙ(a) at an exact rational offset.
    fn puremp_float_generalized_stieltjes_rational(a: PurempRat; n: u64, precision: u64, rounding: c_int) -> PurempFloat {
        let mode = checked_mode(precision, rounding)?;
        Float::checked_generalized_stieltjes_rational(n, a, precision, mode).ok()
    }
}
operation! {
    /// One row of γ₀(a) through γₙ(a) at an exact rational offset.
    fn puremp_float_generalized_stieltjes_constants_rational(a: PurempRat; n: u64, precision: u64, rounding: c_int) -> PurempFMatrix {
        let mode = checked_mode(precision, rounding)?;
        float_row(Float::checked_generalized_stieltjes_constants_rational(n, a, precision, mode).ok()?)
    }
}

// Inputs are borrowed handles followed by an optional integer argument.
// All rounded entry points share the same precision and mode checks.
macro_rules! evaluate {
    ($name:ident($($arg:ident : $ty:ident),+ $(; $n:ident : $type:ty)? $(,)?) -> $out:ident, $method:path) => {
        operation! {
            #[doc=concat!("Correctly rounded evaluation via `", stringify!($method), "`.")]
            fn $name($($arg:$ty),+; $($n:$type,)? precision:u64, rounding:c_int) -> $out {
                let mode = checked_mode(precision, rounding)?;
                let y = $method($($arg,)+ $($n,)? precision, mode).ok()?;
                evaluate!(@output $out, y)
            }
        }
    };
    (@output PurempFloat, $y:ident) => { Some($y) };
    (@output PurempFMatrix, $y:ident) => { float_row($y) };
    (@output PurempComplex, $y:ident) => { aggregate::complex($y) };
}

evaluate!(puremp_float_generalized_stieltjes(a: PurempFloat; n: u64) -> PurempFloat,
    Float::checked_generalized_stieltjes);
evaluate!(puremp_float_generalized_stieltjes_constants(a: PurempFloat; n: u64) -> PurempFMatrix,
    Float::checked_generalized_stieltjes_constants);

evaluate!(puremp_character_value(c: PurempCharacter; n: usize) -> PurempComplex,
    DirichletCharacter::checked_value);
evaluate!(
    puremp_character_complex_summatory(c: PurempCharacter, end: PurempInt) -> PurempComplex,
    DirichletCharacter::checked_summatory
);
evaluate!(
    puremp_character_l(c: PurempCharacter, s: PurempFloat) -> PurempFloat,
    DirichletCharacter::checked_l
);
evaluate!(
    puremp_character_complex_l(c: PurempCharacter, s: PurempComplex) -> PurempComplex,
    DirichletCharacter::checked_complex_l
);
evaluate!(
    puremp_character_l_derivative(c: PurempCharacter, s: PurempFloat) -> PurempFloat,
    DirichletCharacter::checked_l_derivative
);
evaluate!(
    puremp_character_complex_l_derivative(c: PurempCharacter, s: PurempComplex) -> PurempComplex,
    DirichletCharacter::checked_complex_l_derivative
);
evaluate!(
    puremp_character_l_log_derivative(c: PurempCharacter, s: PurempFloat) -> PurempFloat,
    DirichletCharacter::checked_l_log_derivative
);
evaluate!(
    puremp_character_complex_l_log_derivative(
        c: PurempCharacter,
        s: PurempComplex,
    ) -> PurempComplex,
    DirichletCharacter::checked_complex_l_log_derivative
);
evaluate!(
    puremp_character_completed_l(c: PurempCharacter, s: PurempComplex) -> PurempComplex,
    DirichletCharacter::checked_completed_l
);
evaluate!(
    puremp_character_completed_l_derivative(c: PurempCharacter, s: PurempComplex) -> PurempComplex,
    DirichletCharacter::checked_completed_l_derivative
);
evaluate!(
    puremp_character_gauss_sum(c: PurempCharacter) -> PurempComplex,
    DirichletCharacter::checked_gauss_sum
);
evaluate!(puremp_character_gauss_sum_at(c: PurempCharacter; k: i64) -> PurempComplex,
    DirichletCharacter::checked_gauss_sum_at);
evaluate!(
    puremp_character_jacobi_sum(c: PurempCharacter, other: PurempCharacter) -> PurempComplex,
    DirichletCharacter::checked_jacobi_sum
);
evaluate!(
    puremp_character_root_number(c: PurempCharacter) -> PurempComplex,
    DirichletCharacter::checked_root_number
);

evaluate!(
    puremp_complex_gamma_r(s: PurempComplex) -> PurempComplex,
    checked_gamma_r
);
evaluate!(
    puremp_complex_gamma_r_derivative(s: PurempComplex) -> PurempComplex,
    crate::lfunctions::checked_gamma_r_derivative
);
evaluate!(
    puremp_complex_gamma_c(s: PurempComplex) -> PurempComplex,
    checked_gamma_c
);
evaluate!(
    puremp_complex_gamma_c_derivative(s: PurempComplex) -> PurempComplex,
    crate::lfunctions::checked_gamma_c_derivative
);
evaluate!(
    puremp_complex_completed_zeta(s: PurempComplex) -> PurempComplex,
    checked_completed_zeta
);
evaluate!(
    puremp_complex_completed_zeta_derivative(s: PurempComplex) -> PurempComplex,
    crate::lfunctions::checked_completed_zeta_derivative
);
evaluate!(
    puremp_complex_digamma(s: PurempComplex) -> PurempComplex,
    C::checked_digamma
);
evaluate!(puremp_complex_polygamma(s: PurempComplex; n: u64) -> PurempComplex, C::checked_polygamma);
evaluate!(
    puremp_complex_riemann_zeta(s: PurempComplex) -> PurempComplex,
    C::checked_riemann_zeta
);
evaluate!(
    puremp_complex_hurwitz_zeta(s: PurempComplex, a: PurempFloat) -> PurempComplex,
    C::checked_hurwitz_zeta
);

// Pair real and complex variants with the same shift type.
macro_rules! both {
    ($real:ident, $complex:ident, $method:ident $(, $shift:ident)?) => {
        evaluate!($real(s: PurempFloat $(, a:$shift)?) -> PurempFloat, Float::$method);
        evaluate!($complex(s: PurempComplex $(, a:$shift)?) -> PurempComplex, C::$method);
    };
}

both!(
    puremp_float_dirichlet_eta,
    puremp_complex_dirichlet_eta,
    checked_dirichlet_eta
);
both!(
    puremp_float_dirichlet_eta_derivative,
    puremp_complex_dirichlet_eta_derivative,
    checked_dirichlet_eta_derivative
);
both!(
    puremp_float_dirichlet_beta,
    puremp_complex_dirichlet_beta,
    checked_dirichlet_beta
);
both!(
    puremp_float_dirichlet_beta_derivative,
    puremp_complex_dirichlet_beta_derivative,
    checked_dirichlet_beta_derivative
);
both!(
    puremp_float_zeta_regularized,
    puremp_complex_zeta_regularized,
    checked_zeta_regularized
);
both!(
    puremp_float_zeta_derivative,
    puremp_complex_zeta_derivative,
    checked_zeta_derivative
);
both!(
    puremp_float_zeta_log_derivative,
    puremp_complex_zeta_log_derivative,
    checked_zeta_log_derivative
);
both!(
    puremp_float_zeta_regularized_derivative,
    puremp_complex_zeta_regularized_derivative,
    checked_zeta_regularized_derivative
);
both!(
    puremp_float_hurwitz_zeta_rational,
    puremp_complex_hurwitz_zeta_rational,
    checked_hurwitz_zeta_rational,
    PurempRat
);
both!(
    puremp_float_hurwitz_zeta_regularized,
    puremp_complex_hurwitz_zeta_regularized,
    checked_hurwitz_zeta_regularized,
    PurempFloat
);
both!(
    puremp_float_hurwitz_zeta_regularized_rational,
    puremp_complex_hurwitz_zeta_regularized_rational,
    checked_hurwitz_zeta_regularized_rational,
    PurempRat
);
both!(
    puremp_float_hurwitz_zeta_derivative,
    puremp_complex_hurwitz_zeta_derivative,
    checked_hurwitz_zeta_derivative,
    PurempFloat
);
both!(
    puremp_float_hurwitz_zeta_derivative_rational,
    puremp_complex_hurwitz_zeta_derivative_rational,
    checked_hurwitz_zeta_derivative_rational,
    PurempRat
);
both!(
    puremp_float_hurwitz_zeta_regularized_derivative,
    puremp_complex_hurwitz_zeta_regularized_derivative,
    checked_hurwitz_zeta_regularized_derivative,
    PurempFloat
);
both!(
    puremp_float_hurwitz_zeta_regularized_derivative_rational,
    puremp_complex_hurwitz_zeta_regularized_derivative_rational,
    checked_hurwitz_zeta_regularized_derivative_rational,
    PurempRat
);

both!(
    puremp_float_riemann_xi,
    puremp_complex_riemann_xi,
    checked_riemann_xi
);
both!(
    puremp_float_riemann_xi_derivative,
    puremp_complex_riemann_xi_derivative,
    checked_riemann_xi_derivative
);
evaluate!(
    puremp_float_riemann_siegel_theta(t: PurempFloat) -> PurempFloat,
    Float::checked_riemann_siegel_theta
);
evaluate!(
    puremp_float_riemann_siegel_theta_derivative(t: PurempFloat) -> PurempFloat,
    Float::checked_riemann_siegel_theta_derivative
);

/// Correctly rounded Gram point on the increasing branch of Riemann–Siegel theta.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_float_gram_point(
    n: i64,
    precision: u64,
    rounding: c_int,
) -> *mut PurempFloat {
    catch_pointer(|| {
        let mode = checked_mode(precision, rounding)?;
        Float::checked_gram_point(n, precision, mode)
            .ok()
            .map(flt_handle)
    })
}

evaluate!(
    puremp_float_hardy_z(t: PurempFloat) -> PurempFloat,
    Float::checked_hardy_z
);

evaluate!(
    puremp_float_hardy_z_derivative(t: PurempFloat) -> PurempFloat,
    Float::checked_hardy_z_derivative
);

mod periodic;
pub use periodic::*;
mod series;
pub use series::*;
mod sturm;
pub use sturm::*;

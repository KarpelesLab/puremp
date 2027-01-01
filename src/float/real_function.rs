//! Shared named operations for real expressions and the calculator.

use super::{Float, RoundingMode, is_integral};
#[cfg(feature = "lfunctions")]
use crate::lfunctions::QuadraticZeta;
use crate::{Error, Result};

type Evaluator = fn(&[Float], u64, RoundingMode) -> Result<Float>;

/// A named real function or constant available in [`Float::eval`].
/// Look up a name once to evaluate it repeatedly on binary inputs.
/// The available names reflect the enabled features.
///
/// ```
/// use puremp::{Float, RealFunction, RoundingMode::Nearest};
/// let f = RealFunction::get("polygamma").unwrap();
/// assert_eq!(f.parameters(), &["n", "x"]);
/// let one = Float::from_f64(1., 53, Nearest);
/// let y = f.evaluate(&[one.clone(), one], 128, Nearest)?;
/// assert_eq!(y, Float::eval("zeta(2)", 128, Nearest)?);
/// # Ok::<(), puremp::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct RealFunction {
    name: &'static str,
    parameters: &'static [&'static str],
    evaluate: Evaluator,
}

impl RealFunction {
    /// Look up a case-sensitive ASCII expression name.
    pub fn get(name: &str) -> Option<Self> {
        Self::ALL.iter().find(|f| f.name == name).copied()
    }

    /// Expression name, without parentheses.
    pub const fn name(self) -> &'static str {
        self.name
    }

    /// Names of the positional arguments, empty for a constant.
    /// Parameters named `n` (order, index or numerator) or `d`
    /// (discriminant or denominator) must be integers.
    /// The elliptic parameter is the squared modulus.
    pub const fn parameters(self) -> &'static [&'static str] {
        self.parameters
    }

    /// Apply this operation at the requested output precision. Inputs
    /// retain their original precision. Constants take an empty slice.
    /// The wrong argument count gives [`Error::Parse`], zero precision
    /// or a nonintegral order gives [`Error::Domain`]. Other errors
    /// propagate from the underlying checked operation.
    pub fn evaluate(self, args: &[Float], precision: u64, mode: RoundingMode) -> Result<Float> {
        if precision == 0 {
            return Err(Error::Domain);
        }
        (self.evaluate)(args, precision, mode)
    }
}

fn integer<T: TryFrom<i64>>(x: &Float) -> Result<T> {
    if !is_integral(x) {
        return Err(Error::Domain);
    }
    // Reject large orders before truncation would materialize a huge integer.
    if x.exponent()
        .is_some_and(|e| i128::from(e) + i128::from(x.precision()) > 64)
    {
        return Err(Error::ResourceLimit);
    }
    let n = x
        .trunc()
        .and_then(|v| v.to_i64())
        .ok_or(Error::ResourceLimit)?;
    T::try_from(n).map_err(|_| {
        if n < 0 {
            Error::Domain
        } else {
            Error::ResourceLimit
        }
    })
}

#[cfg(feature = "lfunctions")]
fn real_axis(s: &Float) -> crate::Complex<Float> {
    crate::Complex::new(s.clone(), Float::zero(1))
}

macro_rules! functions {
    (|$p:ident, $m:ident| $( $(#[$attr:meta])* $name:ident ( $( $arg:ident ),* ) => $value:expr; )*) => {
        impl RealFunction {
            /// All supported constants and functions, including parameter names.
            pub const ALL: &'static [Self] = &[
                $(
                    $(#[$attr])*
                    Self {
                        name: stringify!($name),
                        parameters: &[$(stringify!($arg)),*],
                        evaluate: |args, $p, $m| {
                            let [$( $arg ),*] = args else {return Err(Error::Parse)};
                            $value
                        },
                    },
                )*
            ];
        }
    }
}

functions! { |p, m|
    pi() => Float::checked_pi(p, m);
    pi_machin() => Float::checked_pi_machin(p, m);
    pi_chudnovsky() => Float::checked_pi_chudnovsky(p, m);
    tau() => Float::checked_tau(p, m);
    sqrt_pi() => Float::checked_sqrt_pi(p, m);
    inv_pi() => Float::checked_inv_pi(p, m);
    golden_ratio() => Float::checked_golden_ratio(p, m);
    apery() => Float::checked_apery(p, m);
    glaisher() => Float::checked_glaisher(p, m);
    khinchin() => Float::checked_khinchin(p, m);
    e() => Float::checked_e(p, m);
    ln2() => Float::checked_ln2(p, m);
    euler_gamma() => Float::checked_euler_gamma(p, m);
    catalan() => Float::checked_catalan(p, m);

    abs(x) => x.abs().checked_round(p, m);
    cbrt(x) => x.checked_cbrt(p, m);
    recip_sqrt(x) => x.checked_recip_sqrt(p, m);
    exp10(x) => x.checked_exp10(p, m);
    log10(x) => x.checked_log10(p, m);
    sqrt(x) => x.checked_sqrt(p, m);
    exp(x) => x.checked_exp(p, m);
    exp2(x) => x.checked_exp2(p, m);
    expm1(x) => x.checked_expm1(p, m);
    expm1mx(x) => x.checked_expm1mx(p, m);
    exp2m1(x) => x.checked_exp2m1(p, m);
    exp10m1(x) => x.checked_exp10m1(p, m);
    exprel(x) => x.checked_exprel(p, m);
    ln(x) => x.checked_ln(p, m);
    log2(x) => x.checked_log2(p, m);
    log1p(x) => x.checked_log1p(p, m);
    log2p1(x) => x.checked_log2p1(p, m);
    log10p1(x) => x.checked_log10p1(p, m);
    log1pmx(x) => x.checked_log1pmx(p, m);
    sigmoid(x) => x.checked_sigmoid(p, m);
    sigmoid_derivative(x) => x.checked_sigmoid_derivative(p, m);
    binary_cross_entropy_with_logits(x, target) => x.checked_binary_cross_entropy_with_logits(target, p, m);
    silu(x) => x.checked_silu(p, m);
    silu_derivative(x) => x.checked_silu_derivative(p, m);
    gelu(x) => x.checked_gelu(p, m);
    gelu_derivative(x) => x.checked_gelu_derivative(p, m);
    softplus(x) => x.checked_softplus(p, m);
    log_sigmoid(x) => x.checked_log_sigmoid(p, m);
    logit(x) => x.checked_logit(p, m);
    sin(x) => x.checked_sin(p, m);
    cos(x) => x.checked_cos(p, m);
    cosm1(x) => x.checked_cosm1(p, m);
    tan(x) => x.checked_tan(p, m);
    tanpi(x) => x.checked_tanpi(p, m);
    asinpi(x) => x.checked_asinpi(p, m);
    acospi(x) => x.checked_acospi(p, m);
    atanpi(x) => x.checked_atanpi(p, m);
    erfcx(x) => x.checked_erfcx(p, m);
    log1mexp(x) => x.checked_log1mexp(p, m);
    sinpi(x) => x.checked_sinpi(p, m);
    sinc(x) => x.checked_sinc(p, m);
    sincpi(x) => x.checked_sincpi(p, m);
    cospi(x) => x.checked_cospi(p, m);
    cospi_m1(x) => x.checked_cospi_m1(p, m);
    asin(x) => x.checked_asin(p, m);
    acos(x) => x.checked_acos(p, m);
    atan(x) => x.checked_atan(p, m);
    si(x) => x.checked_si(p, m);
    ci(x) => x.checked_ci(p, m);
    cin(x) => x.checked_cin(p, m);
    shi(x) => x.checked_shi(p, m);
    chi(x) => x.checked_chi(p, m);
    ei(x) => x.checked_ei(p, m);
    e1(x) => x.checked_e1(p, m);
    fresnel_c(x) => x.checked_fresnel_c(p, m);
    fresnel_s(x) => x.checked_fresnel_s(p, m);
    coshm1(x) => x.checked_coshm1(p, m);
    sinhc(x) => x.checked_sinhc(p, m);
    tanhc(x) => x.checked_tanhc(p, m);
    asinhc(x) => x.checked_asinhc(p, m);
    sinh(x) => x.checked_sinh(p, m);
    cosh(x) => x.checked_cosh(p, m);
    tanh(x) => x.checked_tanh(p, m);
    asinh(x) => x.checked_asinh(p, m);
    acosh(x) => x.checked_acosh(p, m);
    atanh(x) => x.checked_atanh(p, m);
    erf(x) => x.checked_erf(p, m);
    erfc(x) => x.checked_erfc(p, m);
    gamma(x) => x.checked_gamma(p, m);
    ln_gamma(x) => x.checked_ln_gamma(p, m);
    zeta(x) => x.checked_riemann_zeta(p, m);
    digamma(x) => x.checked_digamma(p, m);
    erf_inv(x) => x.checked_erf_inv(p, m);
    erfc_inv(x) => x.checked_erfc_inv(p, m);
    erfi(x) => x.checked_erfi(p, m);
    dawson(x) => x.checked_dawson(p, m);
    airy_ai(x) => x.checked_airy_ai(p, m);
    airy_bi(x) => x.checked_airy_bi(p, m);
    lambert_w(x) => x.checked_lambert_w(p, m);
    lambert_wm1(x) => x.checked_lambert_wm1(p, m);
    elliptic_k(x) => x.checked_elliptic_k(p, m);
    elliptic_e(x) => x.checked_elliptic_e(p, m);

    atan2(y, x) => y.checked_atan2(x, p, m);
    atan2pi(y, x) => y.checked_atan2pi(x, p, m);
    agm(x, y) => x.checked_agm(y, p, m);
    fmod(x, y) => x.checked_fmod(y, p, m);
    remainder(x, y) => x.checked_remainder(y, p, m);
    sqrt_ratio(x, y) => x.checked_sqrt_ratio(y, p, m);
    hypot(x, y) => x.checked_hypot(y, p, m);
    logaddexp(x, y) => x.checked_logaddexp(y, p, m);
    logsubexp(x, y) => x.checked_logsubexp(y, p, m);
    pow(x, y) => x.checked_pow(y, p, m);
    powi(x, n) => x.checked_powi(integer(n)?, p, m);
    pow_ratio(x, n, d) => x.checked_pow_ratio(integer(n)?, integer(d)?, p, m);
    gamma_p(a, x) => a.checked_gamma_p(x, p, m);
    gamma_q(a, x) => a.checked_gamma_q(x, p, m);
    gamma_p_inv(a, x) => a.checked_gamma_p_inv(x, p, m);
    gamma_q_inv(a, x) => a.checked_gamma_q_inv(x, p, m);
    lower_incomplete_gamma(a, x) => a.checked_lower_incomplete_gamma(x, p, m);
    upper_incomplete_gamma(a, x) => a.checked_upper_incomplete_gamma(x, p, m);
    hurwitz_zeta(s, a) => s.checked_hurwitz_zeta(a, p, m);
    stieltjes(n) => Float::checked_stieltjes(integer(n)?, p, m);
    generalized_stieltjes(n, a) => a.checked_generalized_stieltjes(integer(n)?, p, m);
    midpoint(x, y) => x.checked_midpoint(y, p, m);
    lerp(x, y, t) => x.checked_lerp(y, t, p, m);
    fma(x, y, z) => x.checked_fma(y, z, p, m);
    rootn(x, n) => x.checked_rootn(integer(n)?, p, m);
    elliptic_f(phi, parameter) => parameter.checked_elliptic_f(phi, p, m);
    elliptic_pi(characteristic, parameter) => parameter.checked_elliptic_pi(characteristic, p, m);
    incomplete_elliptic_e(phi, parameter) => parameter.checked_incomplete_elliptic_e(phi, p, m);
    incomplete_elliptic_pi(characteristic, phi, parameter) => parameter.checked_incomplete_elliptic_pi(characteristic, phi, p, m);
    jacobi_sn(u, parameter) => parameter.checked_jacobi_sn(u, p, m);
    jacobi_cn(u, parameter) => parameter.checked_jacobi_cn(u, p, m);
    jacobi_dn(u, parameter) => parameter.checked_jacobi_dn(u, p, m);
    hypergeometric_0f1(b, x) => x.checked_hypergeometric_0f1(b, p, m);
    hypergeometric_1f1(a, b, x) => x.checked_hypergeometric_1f1(a, b, p, m);
    hypergeometric_2f1(a, b, c, x) => x.checked_hypergeometric_2f1(a, b, c, p, m);
    regularized_beta(a, b, x) => a.checked_regularized_beta(b, x, p, m);
    incomplete_beta(a, b, x) => a.checked_incomplete_beta(b, x, p, m);
    regularized_beta_complement(a, b, x) => a.checked_regularized_beta_complement(b, x, p, m);
    regularized_beta_inv(a, b, x) => a.checked_regularized_beta_inv(b, x, p, m);
    regularized_beta_complement_inv(a, b, x) => a.checked_regularized_beta_complement_inv(b, x, p, m);

    polygamma(n, x) => x.checked_polygamma(integer(n)?, p, m);
    polylog(n, x) => x.checked_polylog(integer(n)?, p, m);
    bessel_j(n, x) => x.checked_bessel_j(integer(n)?, p, m);
    bessel_y(n, x) => x.checked_bessel_y(integer(n)?, p, m);
    bessel_i(n, x) => x.checked_bessel_i(integer(n)?, p, m);
    bessel_k(n, x) => x.checked_bessel_k(integer(n)?, p, m);
    spherical_bessel_j(n, x) => x.checked_spherical_bessel_j(integer(n)?, p, m);
    spherical_bessel_y(n, x) => x.checked_spherical_bessel_y(integer(n)?, p, m);
    spherical_bessel_i(n, x) => x.checked_spherical_bessel_i(integer(n)?, p, m);
    spherical_bessel_k(n, x) => x.checked_spherical_bessel_k(integer(n)?, p, m);
    struve_h(n, x) => x.checked_struve_h(integer(n)?, p, m);
    struve_l(n, x) => x.checked_struve_l(integer(n)?, p, m);
    legendre(n, x) => x.checked_legendre(integer(n)?, p, m);
    laguerre(n, x) => x.checked_laguerre(integer(n)?, p, m);
    hermite(n, x) => x.checked_hermite(integer(n)?, p, m);
    chebyshev_t(n, x) => x.checked_chebyshev_t(integer(n)?, p, m);
    chebyshev_u(n, x) => x.checked_chebyshev_u(integer(n)?, p, m);

    #[cfg(feature = "complex")]
    zeta_regularized(s) => s.checked_zeta_regularized(p, m);
    #[cfg(feature = "complex")]
    zeta_derivative(s) => s.checked_zeta_derivative(p, m);
    #[cfg(feature = "complex")]
    zeta_log_derivative(s) => s.checked_zeta_log_derivative(p, m);
    #[cfg(feature = "complex")]
    zeta_regularized_derivative(s) => s.checked_zeta_regularized_derivative(p, m);
    #[cfg(feature = "complex")]
    riemann_xi(s) => s.checked_riemann_xi(p, m);
    #[cfg(feature = "complex")]
    riemann_xi_derivative(s) => s.checked_riemann_xi_derivative(p, m);
    #[cfg(feature = "complex")]
    riemann_siegel_theta(t) => t.checked_riemann_siegel_theta(p, m);
    #[cfg(feature = "complex")]
    riemann_siegel_theta_derivative(t) => t.checked_riemann_siegel_theta_derivative(p, m);
    #[cfg(feature = "complex")]
    gram_point(n) => Float::checked_gram_point(integer(n)?, p, m);
    #[cfg(feature = "complex")]
    hardy_z(t) => t.checked_hardy_z(p, m);
    #[cfg(feature = "complex")]
    hardy_z_derivative(t) => t.checked_hardy_z_derivative(p, m);
    #[cfg(feature = "complex")]
    hurwitz_zeta_derivative(s, a) => s.checked_hurwitz_zeta_derivative(a, p, m);
    #[cfg(feature = "complex")]
    hurwitz_zeta_regularized(s, a) => s.checked_hurwitz_zeta_regularized(a, p, m);
    #[cfg(feature = "complex")]
    hurwitz_zeta_regularized_derivative(s, a) => s.checked_hurwitz_zeta_regularized_derivative(a, p, m);
    #[cfg(feature = "lfunctions")]
    dirichlet_eta(s) => s.checked_dirichlet_eta(p, m);
    #[cfg(feature = "lfunctions")]
    dirichlet_eta_derivative(s) => s.checked_dirichlet_eta_derivative(p, m);
    #[cfg(feature = "lfunctions")]
    dirichlet_beta(s) => s.checked_dirichlet_beta(p, m);
    #[cfg(feature = "lfunctions")]
    dirichlet_beta_derivative(s) => s.checked_dirichlet_beta_derivative(p, m);
    #[cfg(feature = "lfunctions")]
    gamma_r(s) => Ok(crate::lfunctions::checked_gamma_r(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    gamma_r_derivative(s) => Ok(crate::lfunctions::checked_gamma_r_derivative(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    gamma_c(s) => Ok(crate::lfunctions::checked_gamma_c(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    gamma_c_derivative(s) => Ok(crate::lfunctions::checked_gamma_c_derivative(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    completed_zeta(s) => Ok(crate::lfunctions::checked_completed_zeta(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    completed_zeta_derivative(s) => Ok(crate::lfunctions::checked_completed_zeta_derivative(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    quadratic_completed_l(d, s) => Ok(crate::lfunctions::DirichletCharacter::quadratic(integer(d)?)?.checked_completed_l(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    quadratic_completed_l_derivative(d, s) => Ok(crate::lfunctions::DirichletCharacter::quadratic(integer(d)?)?.checked_completed_l_derivative(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    quadratic_l(d, s) => crate::lfunctions::DirichletCharacter::quadratic(integer(d)?)?.checked_l(s, p, m);
    #[cfg(feature = "lfunctions")]
    quadratic_l_derivative(d, s) => crate::lfunctions::DirichletCharacter::quadratic(integer(d)?)?.checked_l_derivative(s, p, m);
    #[cfg(feature = "lfunctions")]
    quadratic_l_log_derivative(d, s) => crate::lfunctions::DirichletCharacter::quadratic(integer(d)?)?.checked_l_log_derivative(s, p, m);
    #[cfg(feature = "lfunctions")]
    quadratic_zeta(d, s) => QuadraticZeta::new(integer(d)?)?.checked_zeta(s, p, m);
    #[cfg(feature = "lfunctions")]
    quadratic_zeta_derivative(d, s) => QuadraticZeta::new(integer(d)?)?.checked_zeta_derivative(s, p, m);
    #[cfg(feature = "lfunctions")]
    quadratic_zeta_residue(d) => QuadraticZeta::new(integer(d)?)?.checked_residue(p, m);
    #[cfg(feature = "lfunctions")]
    quadratic_zeta_finite_part(d) => QuadraticZeta::new(integer(d)?)?.checked_finite_part(p, m);
    #[cfg(feature = "lfunctions")]
    quadratic_euler_kronecker(d) => QuadraticZeta::new(integer(d)?)?.checked_euler_kronecker(p, m);
    #[cfg(feature = "lfunctions")]
    quadratic_completed_zeta(d, s) => Ok(QuadraticZeta::new(integer(d)?)?.checked_completed_zeta(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    quadratic_completed_zeta_derivative(d, s) => Ok(QuadraticZeta::new(integer(d)?)?.checked_completed_zeta_derivative(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    quadratic_xi(d, s) => Ok(QuadraticZeta::new(integer(d)?)?.checked_xi(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    quadratic_xi_derivative(d, s) => Ok(QuadraticZeta::new(integer(d)?)?.checked_xi_derivative(&real_axis(s), p, m)?.re);
    #[cfg(feature = "lfunctions")]
    delta_l(n) => crate::lfunctions::LevelOneCuspForm::discriminant().checked_l(integer(n)?, p, m);
    #[cfg(feature = "lfunctions")]
    delta_completed_l(n) => crate::lfunctions::LevelOneCuspForm::discriminant().checked_completed_l(integer(n)?, p, m);
}

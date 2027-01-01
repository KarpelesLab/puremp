//! Real special functions, expressions and distribution probabilities.
use super::{F, Float, FloatVector, JsResult, bits, bounded, rounding};
use puremp::stats::{
    Beta, Binomial, Cauchy, ChiSquared, Exponential, FisherF, Gamma, LogNormal, Logistic,
    NegativeBinomial, Normal, Poisson, StudentT, Uniform, Weibull,
};
use puremp::stats::{Geometric, Hypergeometric, Pareto};
use wasm_bindgen::prelude::*;

float_methods! {
    erfi => erfi: checked_erfi;
    erfcx => erfcx: checked_erfcx;
    log1mexp => log1mexp: checked_log1mexp;
    logaddexp => logaddexp: checked_logaddexp, other;
    logsubexp => logsubexp: checked_logsubexp, other;
    tanpi => tanpi: checked_tanpi;
    asinpi => asinpi: checked_asinpi;
    acospi => acospi: checked_acospi;
    atanpi => atanpi: checked_atanpi;
    atan2pi => atan2pi: checked_atan2pi, x;
    fmod => fmod: checked_fmod, other;
    remainder => remainder: checked_remainder, other;
    dawson => dawson: checked_dawson;
    hypergeometric_0f1 => hypergeometric0F1: checked_hypergeometric_0f1, b;
    hypergeometric_1f1 => hypergeometric1F1: checked_hypergeometric_1f1, a, b;
    hypergeometric_2f1 => hypergeometric2F1: checked_hypergeometric_2f1, a, b, c;
    erf_inv => erfInv: checked_erf_inv;
    erfc_inv => erfcInv: checked_erfc_inv;
    riemann_zeta => riemannZeta: checked_riemann_zeta;
    hurwitz_zeta => hurwitzZeta: checked_hurwitz_zeta, a;
    digamma => digamma: checked_digamma;
    airy_ai => airyAi: checked_airy_ai;
    airy_bi => airyBi: checked_airy_bi;
    gamma_p => gammaP: checked_gamma_p, x;
    gamma_q => gammaQ: checked_gamma_q, x;
    lower_incomplete_gamma => lowerIncompleteGamma: checked_lower_incomplete_gamma, x;
    upper_incomplete_gamma => upperIncompleteGamma: checked_upper_incomplete_gamma, x;
    incomplete_beta => incompleteBeta: checked_incomplete_beta, b, x;
    regularized_beta => regularizedBeta: checked_regularized_beta, b, x;
    regularized_beta_complement => regularizedBetaComplement: checked_regularized_beta_complement, b, x;
    gamma_p_inv => gammaPInv: checked_gamma_p_inv, q;
    gamma_q_inv => gammaQInv: checked_gamma_q_inv, q;
    regularized_beta_inv => regularizedBetaInv: checked_regularized_beta_inv, b, q;
    regularized_beta_complement_inv => regularizedBetaComplementInv: checked_regularized_beta_complement_inv, b, q;
    elliptic_k => ellipticK: checked_elliptic_k;
    elliptic_e => ellipticE: checked_elliptic_e;
    elliptic_pi => ellipticPi: checked_elliptic_pi, n;
    elliptic_f => ellipticF: checked_elliptic_f, phi;
    incomplete_elliptic_e => incompleteEllipticE: checked_incomplete_elliptic_e, phi;
    incomplete_elliptic_pi => incompleteEllipticPi: checked_incomplete_elliptic_pi, n, phi;
    jacobi_sn => jacobiSn: checked_jacobi_sn, u;
    jacobi_cn => jacobiCn: checked_jacobi_cn, u;
    jacobi_dn => jacobiDn: checked_jacobi_dn, u;
    ei => ei: checked_ei;
    e1 => e1: checked_e1;
    si => si: checked_si;
    ci => ci: checked_ci;
    cin => cin: checked_cin;
    shi => shi: checked_shi;
    chi => chi: checked_chi;
    fresnel_c => fresnelC: checked_fresnel_c;
    fresnel_s => fresnelS: checked_fresnel_s;
    lambert_w => lambertW: checked_lambert_w;
    lambert_wm1 => lambertWm1: checked_lambert_wm1;
}

macro_rules! unsigned_order {
    ($max:literal, $($name:ident => $js:ident: $method:ident;)*) => {
        #[wasm_bindgen]
        impl Float {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, n:f64, precision: Option<f64>, mode: Option<String>) -> JsResult<Float> {
                    let degree = bounded(n, 0, $max, "order")?;
                    Self::wrap(self.0.$method(degree, self.p(precision)?, rounding(mode)?)?)
                }
            )*
        }
    }
}
unsigned_order! {65536,
    spherical_bessel_j => sphericalBesselJ: checked_spherical_bessel_j;
    spherical_bessel_y => sphericalBesselY: checked_spherical_bessel_y;
    spherical_bessel_i => sphericalBesselI: checked_spherical_bessel_i;
    spherical_bessel_k => sphericalBesselK: checked_spherical_bessel_k;
}
unsigned_order! {4096,
    legendre => legendre: checked_legendre;
    laguerre => laguerre: checked_laguerre;
    hermite => hermite: checked_hermite;
    chebyshev_t => chebyshevT: checked_chebyshev_t;
    chebyshev_u => chebyshevU: checked_chebyshev_u;
}

macro_rules! ordered {
    ($($name:ident => $js:ident: $method:ident;)*) => {
        #[wasm_bindgen]
        impl Float {
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self, n:f64, precision: Option<f64>, mode: Option<String>) -> JsResult<Float> {
                    bounded(n.abs(), 0, 65536, "absolute order")?;
                    Self::wrap(self.0.$method(n as i64, self.p(precision)?, rounding(mode)?)?)
                }
            )*
        }
    }
}
ordered! {
    struve_h => struveH: checked_struve_h;
    struve_l => struveL: checked_struve_l;
    bessel_j => besselJ: checked_bessel_j;
    bessel_i => besselI: checked_bessel_i;
    bessel_y => besselY: checked_bessel_y;
    bessel_k => besselK: checked_bessel_k;
    polylog => polylog: checked_polylog;
}

#[wasm_bindgen]
impl Float {
    /// Evaluate a real expression at fixed binary precision.
    pub fn eval(expression: &str, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Self::wrap(F::eval(expression, bits(precision)?, rounding(mode)?)?)
    }
    pub fn polygamma(
        &self,
        n: f64,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        let n = bounded(n, 0, 65536, "order")?;
        Self::wrap(
            self.0
                .checked_polygamma(n.into(), self.p(precision)?, rounding(mode)?)?,
        )
    }
}

#[wasm_bindgen]
impl Float {
    #[wasm_bindgen(js_name=hypergeometricPFQ)]
    pub fn hypergeometric_pfq(
        &self,
        upper: &FloatVector,
        lower: &FloatVector,
        precision: Option<f64>,
        mode: Option<String>,
    ) -> JsResult<Float> {
        let p = match precision {
            Some(n) => bits(n)?,
            None => upper
                .0
                .iter()
                .chain(&lower.0)
                .fold(self.0.precision(), |p, x| p.max(x.precision())),
        };
        Self::wrap(
            self.0
                .checked_hypergeometric_pfq(&upper.0, &lower.0, p, rounding(mode)?)?,
        )
    }
}

mod fit;

enum Law {
    Pareto(Pareto),
    Exponential(Exponential),
    Uniform(Uniform),
    Normal(Normal),
    Student(StudentT),
    Chi(ChiSquared),
    Fisher(FisherF),
    Gamma(Gamma),
    Beta(Beta),
    Weibull(Weibull),
    LogNormal(LogNormal),
    Cauchy(Cauchy),
    Logistic(Logistic),
}

/// Continuous probability distribution with finite parameters.
#[wasm_bindgen]
pub struct Distribution(Law);

#[wasm_bindgen]
impl Distribution {
    pub fn pareto(minimum: &Float, shape: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Pareto(Pareto::new(
            minimum.0.clone(),
            shape.0.clone(),
        )?)))
    }
    /// Gamma distribution with positive shape and scale.
    pub fn gamma(shape: &Float, scale: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Gamma(Gamma::new(
            shape.0.clone(),
            scale.0.clone(),
        )?)))
    }
    /// Beta distribution on the unit interval with positive shapes.
    pub fn beta(alpha: &Float, beta: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Beta(Beta::new(alpha.0.clone(), beta.0.clone())?)))
    }
    /// Weibull distribution with positive shape and scale.
    pub fn weibull(shape: &Float, scale: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Weibull(Weibull::new(
            shape.0.clone(),
            scale.0.clone(),
        )?)))
    }
    /// Lognormal distribution with log mean mu and log standard deviation sigma.
    #[wasm_bindgen(js_name=logNormal)]
    pub fn log_normal(mu: &Float, sigma: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::LogNormal(LogNormal::new(
            mu.0.clone(),
            sigma.0.clone(),
        )?)))
    }
    /// Cauchy distribution with finite location and positive scale.
    pub fn cauchy(location: &Float, scale: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Cauchy(Cauchy::new(
            location.0.clone(),
            scale.0.clone(),
        )?)))
    }
    /// Logistic distribution with finite location and positive scale.
    pub fn logistic(location: &Float, scale: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Logistic(Logistic::new(
            location.0.clone(),
            scale.0.clone(),
        )?)))
    }
    pub fn exponential(rate: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Exponential(Exponential::new(rate.0.clone())?)))
    }
    pub fn uniform(low: &Float, high: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Uniform(Uniform::new(
            low.0.clone(),
            high.0.clone(),
        )?)))
    }
    pub fn normal(mean: &Float, sigma: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Normal(Normal::new(
            mean.0.clone(),
            sigma.0.clone(),
        )?)))
    }
    #[wasm_bindgen(js_name=studentT)]
    pub fn student_t(df: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Student(StudentT::new(df.0.clone())?)))
    }
    #[wasm_bindgen(js_name=chiSquared)]
    pub fn chi_squared(df: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Chi(ChiSquared::new(df.0.clone())?)))
    }
    #[wasm_bindgen(js_name=fisherF)]
    pub fn fisher_f(numerator: &Float, denominator: &Float) -> JsResult<Distribution> {
        Ok(Self(Law::Fisher(FisherF::new(
            numerator.0.clone(),
            denominator.0.clone(),
        )?)))
    }
}

macro_rules! evaluate_distribution {
    ($model:expr, $evaluate:ident) => {
        match $model {
            Law::Pareto(law) => $evaluate!(law),
            Law::Gamma(law) => $evaluate!(law),
            Law::Beta(law) => $evaluate!(law),
            Law::Weibull(law) => $evaluate!(law),
            Law::LogNormal(law) => $evaluate!(law),
            Law::Cauchy(law) => $evaluate!(law),
            Law::Logistic(law) => $evaluate!(law),
            Law::Normal(law) => $evaluate!(law),
            Law::Student(law) => $evaluate!(law),
            Law::Chi(law) => $evaluate!(law),
            Law::Fisher(law) => $evaluate!(law),
            Law::Uniform(law) => $evaluate!(law),
            Law::Exponential(law) => $evaluate!(law),
        }
    };
}

macro_rules! probability {
    ($($method:ident => $checked:ident),* $(,)?) => {
        #[wasm_bindgen]
        impl Distribution {
            $(
                /// Omit mode for the fast estimate. An explicit mode requests certified rounding.
                pub fn $method(&self, x: &Float, precision: f64, mode: Option<String>) -> JsResult<Float> {
                    let p = bits(precision)?;
                    let dir = mode.map(|m| rounding(Some(m))).transpose()?;
                    macro_rules! evaluate {
                        ($law:expr) => {
                            match dir {
                                Some(m) => $law.$checked(&x.0, p, m),
                                None => $law.$method(&x.0, p),
                            }
                        }
                    }
                    Float::wrap(evaluate_distribution!(&self.0, evaluate)?)
                }
            )*
        }
    }
}
probability! {
    logpdf => checked_logpdf,
    logcdf => checked_logcdf,
    logsf => checked_logsf,
    pdf => checked_pdf,
    cdf => checked_cdf,
    sf => checked_sf,
    quantile => checked_quantile,
    isf => checked_isf,
}

enum CountLaw {
    Geometric(Geometric),
    Hypergeometric(Hypergeometric),
    Binomial(Binomial),
    Poisson(Poisson),
    NegativeBinomial(NegativeBinomial),
}

// Require JavaScript safe integers. Return BigInt for inverse probabilities,
// which may require every bit of a u64 even for small inputs.
fn count(n: f64) -> JsResult<u64> {
    if n.fract() != 0. || !(0.0..=9_007_199_254_740_991.0).contains(&n) {
        return Err(JsError::new("expected a nonnegative safe integer count"));
    }
    Ok(n as u64)
}

/// Distribution on nonnegative integers.
#[wasm_bindgen]
pub struct DiscreteDistribution(CountLaw);

macro_rules! evaluate_count {
    ($law:expr, $method:ident, $($arg:expr),+) => {
        match $law {
            CountLaw::Geometric(law) => law.$method($($arg),+),
            CountLaw::Hypergeometric(law) => law.$method($($arg),+),
            CountLaw::Binomial(law) => law.$method($($arg),+),
            CountLaw::Poisson(law) => law.$method($($arg),+),
            CountLaw::NegativeBinomial(law) => law.$method($($arg),+),
        }
    };
}

#[wasm_bindgen]
impl DiscreteDistribution {
    pub fn geometric(p: &Float) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::Geometric(Geometric::new(p.0.clone())?)))
    }
    pub fn hypergeometric(
        population: f64,
        successes: f64,
        draws: f64,
    ) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::Hypergeometric(Hypergeometric::new(
            count(population)?,
            count(successes)?,
            count(draws)?,
        )?)))
    }
    pub fn binomial(n: f64, p: &Float) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::Binomial(Binomial::new(
            count(n)?,
            p.0.clone(),
        )?)))
    }
    pub fn poisson(rate: &Float) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::Poisson(Poisson::new(rate.0.clone())?)))
    }
    #[wasm_bindgen(js_name=negativeBinomial)]
    pub fn negative_binomial(r: &Float, p: &Float) -> JsResult<DiscreteDistribution> {
        Ok(Self(CountLaw::NegativeBinomial(NegativeBinomial::new(
            r.0.clone(),
            p.0.clone(),
        )?)))
    }

    /// Least support point with CDF at least q.
    pub fn quantile(&self, q: &Float) -> JsResult<u64> {
        Ok(evaluate_count!(&self.0, quantile, &q.0)?)
    }
    /// Least support point with SF at most q.
    pub fn isf(&self, q: &Float) -> JsResult<u64> {
        Ok(evaluate_count!(&self.0, isf, &q.0)?)
    }
}

macro_rules! count_methods {
    ($($name:ident => $method:ident),+ $(,)?) => {
        #[wasm_bindgen]
        impl DiscreteDistribution {
            $(
                pub fn $name(&self,k:f64,precision:f64,mode:Option<String>) -> JsResult<Float> {
                    let (k, p, m)=(count(k)?,bits(precision)?,rounding(mode)?);
                    Float::wrap(evaluate_count!(&self.0,$method,k,p,m)?)
                }
            )+
        }
    };
}
count_methods! {
    pmf => checked_pmf,
    cdf => checked_cdf,
    sf => checked_sf,
    logpmf => checked_logpmf,
    logcdf => checked_logcdf,
    logsf => checked_logsf,
}

mod inference;
mod order;

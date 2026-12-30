//! Exact Fourier coefficients of level-one modular forms.
use super::{
    RationalVector,
    characters::DirichletCharacter,
    series::{DirichletSeries, EulerFactor},
    signed, unsigned,
};
use crate::{
    Float, FloatVector, Int, JsResult, Q, Rational, bits, bounded,
    lattice::{IntMatrix, IntVector},
    rounding,
};
use puremp::{
    Matrix,
    lfunctions::{self, ModularFormBasis as Basis, QExpansion as Expansion},
};
use wasm_bindgen::prelude::*;

mod eigenforms;
mod eisenstein;
mod periods;

fn index(n: f64) -> JsResult<i32> {
    Ok(signed(n, i32::MAX as u32, "absolute q exponent")? as i32)
}

fn weight(k: f64) -> JsResult<u32> {
    bounded(k, 0, 512, "weight")
}

fn factors(pairs: &[f64]) -> JsResult<Vec<(usize, i32)>> {
    let (pairs, tail) = pairs.as_chunks::<2>();
    if !tail.is_empty() || pairs.len() > 64 {
        return Err(JsError::new("expected up to 64 dilation and power pairs"));
    }
    pairs
        .iter()
        .map(|&[d, r]| {
            Ok((
                unsigned(d, "dilation")?,
                signed(r, 512, "absolute power")? as i32,
            ))
        })
        .collect()
}

#[wasm_bindgen(js_name=ramanujanTau)]
pub fn ramanujan_tau(n: f64) -> JsResult<Int> {
    Ok(Int(lfunctions::ramanujan_tau(unsigned(n, "index")?)?))
}

/// A finite window of exact Laurent coefficients.
#[wasm_bindgen]
pub struct QExpansion(Expansion);

#[wasm_bindgen]
impl QExpansion {
    #[wasm_bindgen(constructor)]
    pub fn new(first: f64, coefficients: &RationalVector) -> JsResult<Self> {
        Ok(Self(Expansion::new(index(first)?, coefficients.0.clone())?))
    }

    pub fn eisenstein(k: f64, through: f64) -> JsResult<Self> {
        Ok(Self(Expansion::eisenstein(
            weight(k)?,
            unsigned(through, "through")?,
        )?))
    }

    pub fn discriminant(through: f64) -> JsResult<Self> {
        Ok(Self(Expansion::discriminant(unsigned(
            through, "through",
        )?)?))
    }

    #[wasm_bindgen(js_name=jInvariant)]
    pub fn j_invariant(through: f64) -> JsResult<Self> {
        Ok(Self(Expansion::j_invariant(unsigned(through, "through")?)?))
    }

    /// Flat pairs (dilation, power), excluding the leading q shift.
    #[wasm_bindgen(js_name=qProduct)]
    pub fn q_product(pairs: &[f64], through: f64) -> JsResult<Self> {
        Ok(Self(Expansion::q_product(
            &factors(pairs)?,
            unsigned(through, "through")?,
        )?))
    }

    /// Flat pairs (dilation, power), including the leading q shift.
    #[wasm_bindgen(js_name=etaQuotient)]
    pub fn eta_quotient(pairs: &[f64], through: f64) -> JsResult<Self> {
        Ok(Self(Expansion::eta_quotient(
            &factors(pairs)?,
            unsigned(through, "through")?,
        )?))
    }

    pub fn partitions(through: f64) -> JsResult<Self> {
        Ok(Self(Expansion::partitions(unsigned(through, "through")?)?))
    }

    #[wasm_bindgen(js_name=thetaSeries)]
    pub fn theta_series(dimension: f64, through: f64) -> JsResult<Self> {
        Ok(Self(Expansion::theta_series(
            bounded(dimension, 0, 512, "dimension")?,
            unsigned(through, "through")?,
        )?))
    }

    #[wasm_bindgen(getter,js_name=firstExponent)]
    pub fn first_exponent(&self) -> i32 {
        self.0.first_exponent()
    }

    #[wasm_bindgen(getter)]
    pub fn through(&self) -> i32 {
        self.0.through()
    }

    /// Signed exponent lookup. Returns undefined outside the stored range.
    pub fn coefficient(&self, n: f64) -> JsResult<Option<Rational>> {
        Ok(self.0.coefficient(index(n)?).cloned().map(Rational))
    }

    pub fn coefficients(&self) -> RationalVector {
        RationalVector(self.0.coefficients().to_vec())
    }

    pub fn truncate(&self, through: f64) -> JsResult<Self> {
        Ok(Self(self.0.truncate(index(through)?)?))
    }

    #[wasm_bindgen(js_name=toDirichletSeries)]
    pub fn to_dirichlet_series(&self) -> JsResult<DirichletSeries> {
        Ok(DirichletSeries(self.0.to_dirichlet_series()?))
    }

    pub fn add(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.add(&other.0)?))
    }

    pub fn sub(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.sub(&other.0)?))
    }

    pub fn mul(&self, other: &Self) -> JsResult<Self> {
        Ok(Self(self.0.mul(&other.0)?))
    }

    pub fn scale(&self, scalar: &Rational) -> JsResult<Self> {
        Ok(Self(self.0.scale(&scalar.0)?))
    }

    pub fn theta(&self) -> JsResult<Self> {
        Ok(Self(self.0.theta()?))
    }

    /// Rankin–Cohen bracket of order n with weights k and l.
    #[wasm_bindgen(js_name=rankinCohen)]
    pub fn rankin_cohen(&self, other: &Self, k: f64, l: f64, n: f64) -> JsResult<Self> {
        Ok(Self(self.0.rankin_cohen(
            &other.0,
            weight(k)?,
            weight(l)?,
            bounded(n, 0, 512, "order")?,
        )?))
    }

    #[wasm_bindgen(js_name=serreDerivative)]
    pub fn serre_derivative(&self, k: f64) -> JsResult<Self> {
        Ok(Self(self.0.serre_derivative(weight(k)?)?))
    }

    pub fn twist(&self, chi: &DirichletCharacter) -> JsResult<Self> {
        Ok(Self(self.0.twist(&chi.0)?))
    }

    #[wasm_bindgen(js_name=uOperator)]
    pub fn u_operator(&self, m: f64) -> JsResult<Self> {
        Ok(Self(self.0.u_operator(unsigned(m, "index")?)?))
    }

    #[wasm_bindgen(js_name=vOperator)]
    pub fn v_operator(&self, m: f64) -> JsResult<Self> {
        Ok(Self(self.0.v_operator(unsigned(m, "index")?)?))
    }

    pub fn hecke(&self, k: f64, m: f64) -> JsResult<Self> {
        Ok(Self(self.0.hecke(weight(k)?, unsigned(m, "index")?)?))
    }
}

/// A triangular basis for level-one holomorphic modular forms.
#[wasm_bindgen]
pub struct ModularFormBasis(Basis);

#[wasm_bindgen]
impl ModularFormBasis {
    #[wasm_bindgen(constructor)]
    pub fn new(k: f64, through: f64) -> JsResult<Self> {
        Ok(Self(Basis::new(weight(k)?, unsigned(through, "through")?)?))
    }

    #[wasm_bindgen(getter)]
    pub fn weight(&self) -> u32 {
        self.0.weight()
    }

    #[wasm_bindgen(getter)]
    pub fn through(&self) -> usize {
        self.0.through()
    }

    #[wasm_bindgen(getter)]
    pub fn dimension(&self) -> usize {
        self.0.dimension()
    }

    /// Dimension of the cusp space.
    #[wasm_bindgen(getter,js_name=cuspDimension)]
    pub fn cusp_dimension(&self) -> usize {
        self.0.cusp_dimension()
    }

    /// Integral T_m action, with one column per cusp basis element.
    #[wasm_bindgen(js_name=cuspHeckeMatrix)]
    pub fn cusp_hecke_matrix(&self, m: f64) -> JsResult<IntMatrix> {
        IntMatrix::copy_matrix(&self.0.cusp_hecke_matrix(unsigned(m, "index")?)?)
    }

    /// Trace of T_m on the cusp space.
    #[wasm_bindgen(js_name=cuspHeckeTrace)]
    pub fn cusp_hecke_trace(&self, m: f64) -> JsResult<Int> {
        Ok(Int(self.0.cusp_hecke_trace(unsigned(m, "index")?)?))
    }

    /// Traces of T_1 through T_N on the cusp space, for N up to 65536.
    #[wasm_bindgen(js_name=cuspHeckeTraces)]
    pub fn cusp_hecke_traces(&self, through: f64) -> JsResult<DirichletSeries> {
        Ok(DirichletSeries(
            self.0.cusp_hecke_traces(unsigned(through, "through")?)?,
        ))
    }

    /// Coefficients of det(XI − T_m) in ascending order on the cusp space.
    #[wasm_bindgen(js_name=cuspHeckePolynomial)]
    pub fn cusp_hecke_polynomial(&self, m: f64) -> JsResult<IntVector> {
        Ok(IntVector(
            self.0
                .cusp_hecke_polynomial(unsigned(m, "index")?)?
                .coeffs()
                .to_vec(),
        ))
    }

    /// Product of the local factors of all normalized cusp eigenforms.
    #[wasm_bindgen(js_name=cuspEulerFactor)]
    pub fn cusp_euler_factor(&self, prime: f64) -> JsResult<EulerFactor> {
        Ok(EulerFactor(
            self.0.cusp_euler_factor(unsigned(prime, "prime")?)?,
        ))
    }

    /// Copy the basis element with leading term q^j.
    pub fn form(&self, j: f64) -> JsResult<QExpansion> {
        self.0
            .forms()
            .get(unsigned(j, "index")?)
            .cloned()
            .map(QExpansion)
            .ok_or_else(|| JsError::new("index out of bounds"))
    }

    pub fn compose(&self, coordinates: &RationalVector) -> JsResult<QExpansion> {
        Ok(QExpansion(self.0.compose(&coordinates.0)?))
    }

    pub fn decompose(&self, form: &QExpansion) -> JsResult<RationalVector> {
        Ok(RationalVector(self.0.decompose(&form.0)?))
    }

    /// Column j gives the coordinates of T_m applied to form(j).
    #[wasm_bindgen(js_name=heckeMatrix)]
    pub fn hecke_matrix(&self, m: f64) -> JsResult<RationalMatrix> {
        Ok(RationalMatrix(self.0.hecke_matrix(unsigned(m, "index")?)?))
    }
}

/// An exact matrix with zero-based entry access.
#[wasm_bindgen]
pub struct RationalMatrix(Matrix<Q>);

#[wasm_bindgen]
impl RationalMatrix {
    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.0.rows()
    }

    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.0.cols()
    }

    pub fn get(&self, i: f64, j: f64) -> JsResult<Rational> {
        self.0
            .try_get(unsigned(i, "row")?, unsigned(j, "column")?)
            .cloned()
            .map(Rational)
            .ok_or_else(|| JsError::new("index out of bounds"))
    }
}

#[wasm_bindgen]
impl ModularFormBasis {
    /// Recover the exact cusp form matching every coefficient of the prefix.
    #[wasm_bindgen(js_name=cuspForm)]
    pub fn cusp_form(&self, f: &QExpansion) -> JsResult<LevelOneCuspForm> {
        Ok(LevelOneCuspForm(self.0.cusp_form(&f.0)?))
    }
}

/// A rational level-one cusp form with critical integers 1 through weight−1.
#[wasm_bindgen]
pub struct LevelOneCuspForm(lfunctions::LevelOneCuspForm);

#[wasm_bindgen]
impl LevelOneCuspForm {
    pub fn discriminant() -> Self {
        Self(lfunctions::LevelOneCuspForm::discriminant())
    }

    #[wasm_bindgen(getter)]
    pub fn weight(&self) -> u32 {
        self.0.weight()
    }

    #[wasm_bindgen(js_name=rootNumber)]
    pub fn root_number(&self) -> i32 {
        self.0.root_number()
    }

    /// T_m applied to this form, retaining its weight.
    pub fn hecke(&self, m: f64) -> JsResult<Self> {
        Ok(Self(self.0.hecke(unsigned(m, "index")?)?))
    }

    #[wasm_bindgen(js_name=qExpansion)]
    pub fn q_expansion(&self, through: f64) -> JsResult<QExpansion> {
        Ok(QExpansion(
            self.0.q_expansion(unsigned(through, "through")?)?,
        ))
    }

    pub fn l(&self, s: f64, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(self.0.checked_l(
            bounded(s, 1, self.weight() - 1, "critical integer")?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    #[wasm_bindgen(js_name=completedL)]
    pub fn completed_l(&self, s: f64, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(self.0.checked_completed_l(
            bounded(s, 1, self.weight() - 1, "critical integer")?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// All L-values, starting with L(f,1) at index zero.
    #[wasm_bindgen(js_name=criticalValues)]
    pub fn critical_values(&self, precision: f64, mode: Option<String>) -> JsResult<FloatVector> {
        Ok(FloatVector(self.0.checked_critical_values(
            bits(precision)?,
            rounding(mode)?,
        )?))
    }

    /// All completed values, starting with Λ(f,1) at index zero.
    #[wasm_bindgen(js_name=completedCriticalValues)]
    pub fn completed_critical_values(
        &self,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatVector> {
        Ok(FloatVector(self.0.checked_completed_critical_values(
            bits(precision)?,
            rounding(mode)?,
        )?))
    }
}

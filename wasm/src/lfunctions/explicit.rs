//! Certified critical-line zero tables and spectral recovery.
use super::{
    characters::DirichletCharacter,
    interval::{ComplexInterval, Interval},
    series::term_index,
    unsigned,
};
use crate::{Float, FloatVector, JsResult, bits, bounded, matrix::index};
use puremp::{
    Interval as Bounds,
    lfunctions::{self as l, SpectralCoefficient},
};
use wasm_bindgen::prelude::*;

fn brackets(data: &FloatVector, limit: usize) -> JsResult<Vec<Bounds>> {
    if data.0.len() > 2 * limit {
        return Err(puremp::Error::ResourceLimit.into());
    }
    let (pairs, tail) = data.0.as_chunks::<2>();
    if !tail.is_empty() {
        return Err(JsError::new(
            "expected consecutive lower and upper endpoints",
        ));
    }
    pairs
        .iter()
        .map(|pair| {
            if pair[0] > pair[1] {
                return Err(puremp::Error::Domain.into());
            }
            Ok(Bounds::new(
                pair[0].clone(),
                pair[1].clone(),
                pair[0].precision().max(pair[1].precision()),
            ))
        })
        .collect()
}

/// Positive, simple critical-line zeros of zeta.
#[wasm_bindgen]
pub struct ZetaZeroTable(l::ZetaZeroTable);

#[wasm_bindgen]
impl ZetaZeroTable {
    pub fn isolate(window: &Interval, tolerance: &Float, budget: f64) -> JsResult<Self> {
        Ok(Self(l::ZetaZeroTable::isolate(
            &window.0,
            &tolerance.0,
            unsigned(budget, "budget")?,
        )?))
    }

    /// Verify a vector of consecutive lower and upper endpoints.
    #[wasm_bindgen(js_name=fromBrackets)]
    pub fn from_brackets(data: &FloatVector) -> JsResult<Self> {
        let row = brackets(data, l::ZetaZeroTable::MAX_BRACKETS)?;
        Ok(Self(l::ZetaZeroTable::from_brackets(&row)?))
    }
}

/// Signed, simple critical-line zeros of a primitive character.
#[wasm_bindgen]
pub struct DirichletZeroTable(l::DirichletZeroTable<'static>);

#[wasm_bindgen]
impl DirichletZeroTable {
    pub fn isolate(
        chi: &DirichletCharacter,
        window: &Interval,
        tolerance: &Float,
        budget: f64,
    ) -> JsResult<Self> {
        Ok(Self(
            l::DirichletZeroTable::isolate(
                &chi.0,
                &window.0,
                &tolerance.0,
                unsigned(budget, "budget")?,
            )?
            .into_owned(),
        ))
    }

    /// Verify a vector of consecutive lower and upper endpoints.
    #[wasm_bindgen(js_name=fromBrackets)]
    pub fn from_brackets(chi: &DirichletCharacter, data: &FloatVector) -> JsResult<Self> {
        let row = brackets(data, l::DirichletZeroTable::MAX_BRACKETS)?;
        Ok(Self(
            l::DirichletZeroTable::from_brackets(&chi.0, &row)?.into_owned(),
        ))
    }

    #[wasm_bindgen(getter)]
    pub fn character(&self) -> DirichletCharacter {
        DirichletCharacter(self.0.character().clone())
    }
}

macro_rules! table {
    ($name:ident,$coefficient:ident) => {
        #[wasm_bindgen]
        impl $name {
            #[wasm_bindgen(getter)]
            pub fn length(&self) -> usize {
                self.0.ordinates().len()
            }

            #[wasm_bindgen(getter)]
            pub fn precision(&self) -> u32 {
                self.0.precision() as u32
            }

            /// Independent copy of one certified bracket.
            pub fn get(&self, i: f64) -> JsResult<Interval> {
                self.0
                    .ordinates()
                    .get(index(i)?)
                    .cloned()
                    .map(Interval)
                    .ok_or_else(|| JsError::new("index out of bounds"))
            }

            /// Combine disjoint verified tables, keeping the higher certified cutoff.
            pub fn merged(&self, other: &$name) -> JsResult<Self> {
                Ok(Self(self.0.merged(&other.0)?))
            }

            /// Compare the known zeros with a full-strip contour count.
            #[wasm_bindgen(js_name=certifyThrough)]
            pub fn certify_through(&mut self, t: &Float, budget: f64) -> JsResult<bool> {
                Ok(self.0.certify_through(&t.0, unsigned(budget, "budget")?)?)
            }

            /// Highest certified cutoff, or undefined.
            #[wasm_bindgen(getter,js_name=completeThrough)]
            pub fn complete_through(&self) -> JsResult<Option<Float>> {
                self.0
                    .complete_through()
                    .cloned()
                    .map(Float::wrap)
                    .transpose()
            }

            #[wasm_bindgen(js_name=remainingReciprocalMass)]
            pub fn remaining_reciprocal_mass(&self) -> JsResult<Interval> {
                Ok(Interval(self.0.remaining_reciprocal_mass()?))
            }

            #[wasm_bindgen(js_name=exponentialSum)]
            pub fn exponential_sum(&self, x: &Float) -> JsResult<ComplexInterval> {
                Ok(ComplexInterval(self.0.checked_exponential_sum(&x.0)?))
            }

            /// Finite Landau estimate only, without a bound on missing zeros.
            #[wasm_bindgen(js_name=landauSum)]
            pub fn landau_sum(&self, m: JsValue, height: &Float) -> JsResult<ComplexInterval> {
                Ok(ComplexInterval(
                    self.0.checked_landau_sum(term_index(m)?, &height.0)?,
                ))
            }

            /// Finite estimates for successive prime powers normalized by log(prime).
            #[wasm_bindgen(js_name=landauCoefficients)]
            pub fn landau_coefficients(
                &self,
                prime: f64,
                through: f64,
                height: &Float,
            ) -> JsResult<Vec<$coefficient>> {
                let row = self.0.checked_landau_coefficients(
                    unsigned(prime, "prime")?,
                    unsigned(through, "through")?,
                    &height.0,
                )?;
                Ok(row.into_iter().map($coefficient).collect())
            }

            /// Snapshot the table and its current completeness certificate.
            #[wasm_bindgen(js_name=mangoldtPlan)]
            pub fn mangoldt_plan(&self) -> JsResult<MangoldtPlan> {
                Ok(MangoldtPlan(self.0.mangoldt_plan()?.into_owned()))
            }
        }
    };
}
table!(ZetaZeroTable, Interval);
table!(DirichletZeroTable, ComplexInterval);

/// Exact von Mangoldt function at a positive safe integer or u64 BigInt.
#[wasm_bindgen(js_name=vonMangoldt)]
pub fn von_mangoldt(m: JsValue) -> JsResult<MangoldtCoefficient> {
    Ok(MangoldtCoefficient(l::von_mangoldt(term_index(m)?)?))
}

#[wasm_bindgen]
impl DirichletCharacter {
    /// Exact χ(m)Λ(m), also for imprimitive characters.
    #[wasm_bindgen(js_name=vonMangoldt)]
    pub fn von_mangoldt(&self, m: JsValue) -> JsResult<MangoldtCoefficient> {
        Ok(MangoldtCoefficient(self.0.von_mangoldt(term_index(m)?)?))
    }
}

/// Exact root of unity times log(prime), or zero.
#[wasm_bindgen]
pub struct MangoldtCoefficient(l::MangoldtCoefficient);

#[wasm_bindgen]
impl MangoldtCoefficient {
    #[wasm_bindgen(getter)]
    pub fn index(&self) -> u64 {
        self.0.index()
    }

    #[wasm_bindgen(js_name=isZero)]
    pub fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Base prime as a BigInt, or undefined for zero.
    #[wasm_bindgen(getter)]
    pub fn prime(&self) -> Option<u64> {
        self.0.prime()
    }

    #[wasm_bindgen(getter)]
    pub fn power(&self) -> u32 {
        self.0.power()
    }

    /// Phase numerator, or undefined for zero.
    #[wasm_bindgen(getter)]
    pub fn exponent(&self) -> Option<usize> {
        match self.0.phase() {
            SpectralCoefficient::Zero => None,
            SpectralCoefficient::RootOfUnity { exponent, .. } => Some(exponent),
        }
    }

    /// Phase denominator, or undefined for zero.
    #[wasm_bindgen(getter)]
    pub fn order(&self) -> Option<usize> {
        match self.0.phase() {
            SpectralCoefficient::Zero => None,
            SpectralCoefficient::RootOfUnity { order, .. } => Some(order),
        }
    }

    #[wasm_bindgen(getter)]
    pub fn source(&self) -> String {
        match self.0.source() {
            l::MangoldtSource::Spectral => "spectral",
            l::MangoldtSource::Arithmetic => "arithmetic",
        }
        .into()
    }
    pub fn enclosure(&self, precision: f64) -> JsResult<ComplexInterval> {
        Ok(ComplexInterval(self.0.enclosure(bits(precision)?)?))
    }
}

/// Reusable spectral data for individual coefficients.
#[wasm_bindgen]
pub struct MangoldtPlan(l::MangoldtPlan<'static>);

impl MangoldtPlan {
    fn args(&self, m: JsValue, n: Option<f64>) -> JsResult<(u64, u32)> {
        let m = term_index(m)?;
        let n = match n {
            Some(k) => bounded(k, 0, u32::MAX, "order")?,
            None => self.0.suggested_order(m)?,
        };
        Ok((m, n))
    }
}

#[wasm_bindgen]
impl MangoldtPlan {
    #[wasm_bindgen(js_name=suggestedOrder)]
    pub fn suggested_order(&self, m: JsValue) -> JsResult<u32> {
        Ok(self.0.suggested_order(term_index(m)?)?)
    }

    #[wasm_bindgen(js_name=zeroTailBound)]
    pub fn zero_tail_bound(&self, m: JsValue, order: Option<f64>) -> JsResult<Float> {
        let (m, n) = self.args(m, order)?;
        Float::wrap(self.0.zero_tail_bound(m, n)?)
    }

    /// Spectral enclosure at an optional even spline order in 2..=256.
    pub fn recover(&self, m: JsValue, order: Option<f64>) -> JsResult<MangoldtRecovery> {
        let (m, n) = self.args(m, order)?;
        Ok(MangoldtRecovery(self.0.recover(m, n)?))
    }

    /// Use a direct arithmetic fallback if spectral identification is inconclusive.
    pub fn resolve(&self, m: JsValue) -> JsResult<MangoldtCoefficient> {
        Ok(MangoldtCoefficient(self.0.resolve(term_index(m)?)?))
    }
}

/// Explicit formula terms and the enclosure including the omitted zeros.
#[wasm_bindgen]
pub struct MangoldtRecovery(l::MangoldtRecovery);

#[wasm_bindgen]
impl MangoldtRecovery {
    #[wasm_bindgen(getter)]
    pub fn index(&self) -> u64 {
        self.0.index()
    }

    #[wasm_bindgen(getter)]
    pub fn pole(&self) -> Interval {
        Interval(self.0.pole().clone())
    }

    #[wasm_bindgen(getter,js_name=trivialZeros)]
    pub fn trivial_zeros(&self) -> Interval {
        Interval(self.0.trivial_zeros().clone())
    }

    #[wasm_bindgen(getter)]
    pub fn zeros(&self) -> ComplexInterval {
        ComplexInterval(self.0.zeros().clone())
    }

    #[wasm_bindgen(getter,js_name=zeroTail)]
    pub fn zero_tail(&self) -> JsResult<Float> {
        Float::wrap(self.0.zero_tail().clone())
    }

    #[wasm_bindgen(getter)]
    pub fn value(&self) -> ComplexInterval {
        ComplexInterval(self.0.value().clone())
    }

    #[wasm_bindgen(js_name=certifiesZero)]
    pub fn certifies_zero(&self) -> JsResult<bool> {
        Ok(self.0.certifies_zero()?)
    }

    #[wasm_bindgen(js_name=primePowerCoefficient)]
    pub fn prime_power_coefficient(&self, prime: JsValue) -> JsResult<ComplexInterval> {
        Ok(ComplexInterval(
            self.0.prime_power_coefficient(term_index(prime)?)?,
        ))
    }

    /// Exact decision from the enclosure alone, or undefined when inconclusive.
    pub fn identify(&self) -> JsResult<Option<MangoldtCoefficient>> {
        Ok(self.0.identify()?.map(MangoldtCoefficient))
    }
}

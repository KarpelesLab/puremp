//! Reusable exact counts and root rounding for rational polynomials.
use super::{RationalVector, unsigned};
use crate::{Float, FloatVector, JsResult, Rational, bounded, rounding};
use puremp::SturmSequence as Chain;
use wasm_bindgen::prelude::*;

fn precision(p: f64) -> JsResult<u64> {
    Ok(u64::from(bounded(p, 1, 4096, "precision")?))
}

/// Cached Sturm chain for a polynomial with ascending rational coefficients.
#[wasm_bindgen]
pub struct SturmSequence(Chain);

#[wasm_bindgen]
impl SturmSequence {
    /// Copy up to 129 coefficients, subject to a height check.
    #[wasm_bindgen(constructor)]
    pub fn new(coefficients: &RationalVector) -> JsResult<Self> {
        Ok(Self(Chain::checked_from_coefficients(&coefficients.0)?))
    }

    /// Number of distinct complex roots, including real ones.
    #[wasm_bindgen(getter, js_name = distinctDegree)]
    pub fn distinct_degree(&self) -> usize {
        self.0.distinct_degree()
    }

    #[wasm_bindgen(getter, js_name = realRootCount)]
    pub fn real_root_count(&self) -> usize {
        self.0.real_root_count()
    }

    /// Count distinct real roots in (lo, hi].
    #[wasm_bindgen(js_name = countRealRootsIn)]
    pub fn count_real_roots_in(&self, lo: &Rational, hi: &Rational) -> usize {
        self.0.count_real_roots_in(&lo.0, &hi.0)
    }

    /// Count distinct real roots less than or equal to x.
    #[wasm_bindgen(js_name = countRealRootsAtMost)]
    pub fn count_real_roots_at_most(&self, x: &Rational) -> usize {
        self.0.count_real_roots_at_most(&x.0)
    }

    /// Count distinct real roots strictly greater than x.
    #[wasm_bindgen(js_name = countRealRootsGreaterThan)]
    pub fn count_real_roots_greater_than(&self, x: &Rational) -> usize {
        self.0.count_real_roots_greater_than(&x.0)
    }

    /// Sum sign(Q(r)) over the distinct real roots r in (lo, hi].
    /// Q takes up to 129 ascending coefficients subject to a combined height check.
    #[wasm_bindgen(js_name = tarskiQuery)]
    pub fn tarski_query(
        &self,
        q: &RationalVector,
        lo: &Rational,
        hi: &Rational,
    ) -> JsResult<isize> {
        Ok(self.0.checked_tarski_query(&q.0, &lo.0, &hi.0)?)
    }

    /// Test that every root is real and belongs to [lo, hi].
    #[wasm_bindgen(js_name = hasAllRootsIn)]
    pub fn has_all_roots_in(&self, lo: &Rational, hi: &Rational) -> bool {
        self.0.has_all_roots_in(&lo.0, &hi.0)
    }

    /// Monic squarefree part, constant term first.
    #[wasm_bindgen(js_name = squarefreePart)]
    pub fn squarefree_part(&self) -> RationalVector {
        RationalVector(self.0.squarefree_part().into_coeffs())
    }

    /// Flat pairs of rational endpoints (lo, hi], in ascending root order.
    #[wasm_bindgen(js_name = isolateRealRoots)]
    pub fn isolate_real_roots(&self) -> RationalVector {
        RationalVector(
            self.0
                .isolate_real_roots()
                .into_iter()
                .flat_map(|(a, b)| [a, b])
                .collect(),
        )
    }

    /// Isolate only the distinct real root at a zero-based index.
    #[wasm_bindgen(js_name = isolateRealRoot)]
    pub fn isolate_real_root(&self, index: f64) -> JsResult<RationalVector> {
        let (lo, hi) = self
            .0
            .isolate_real_root(unsigned(index, "index")?)
            .ok_or_else(|| JsError::new("real root index out of bounds"))?;
        Ok(RationalVector(vec![lo, hi]))
    }

    /// Round each distinct real root to 1 through 4096 bits.
    #[wasm_bindgen(js_name = realRoots)]
    pub fn real_roots(&self, bits: f64, mode: Option<String>) -> JsResult<FloatVector> {
        Ok(FloatVector(
            self.0.real_roots(precision(bits)?, rounding(mode)?),
        ))
    }

    /// Round just one distinct real root by zero-based index.
    #[wasm_bindgen(js_name = realRoot)]
    pub fn real_root(&self, index: f64, bits: f64, mode: Option<String>) -> JsResult<Float> {
        let value = self
            .0
            .real_root(unsigned(index, "index")?, precision(bits)?, rounding(mode)?)
            .ok_or_else(|| JsError::new("real root index out of bounds"))?;
        Float::wrap(value)
    }
}

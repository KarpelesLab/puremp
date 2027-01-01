//! High-precision activations, vector derivatives and attention.
use super::{
    F, Float, FloatVector, JsResult, bits, bounded,
    matrix::{FloatMatrix, MAX_ENTRIES, index, shape},
    rounding,
};
use puremp::{AttentionMask as Mask, Matrix};
use wasm_bindgen::prelude::*;

mod formats;

fn vector(xs: Vec<F>) -> JsResult<FloatVector> {
    for x in &xs {
        Float::validate(x)?;
    }
    Ok(FloatVector(xs))
}

macro_rules! vectors {
    ($($name:ident => $js:ident : $method:ident $(,$arg:ident : $kind:ident)*;)*)=>{
        #[wasm_bindgen]
        impl FloatVector{
            $(
                #[wasm_bindgen(js_name=$js)]
                pub fn $name(&self,$($arg:&$kind,)* precision:f64,mode:Option<String>)->JsResult<FloatVector>{
                    vector(F::$method(&self.0,$(&$arg.0,)*bits(precision)?,rounding(mode)?)?)
                }
            )*
        }
    }
}

vectors! {
    sparsemax => sparsemax: checked_sparsemax;
    sparsemax_jvp => sparsemaxJvp: checked_sparsemax_jvp, direction:FloatVector;
    sparsemax_directional => sparsemaxDirectionalDerivative: checked_sparsemax_directional_derivative, direction:FloatVector;
    entmax15 => entmax15: checked_entmax15;
    entmax15_jvp => entmax15Jvp: checked_entmax15_jvp, direction:FloatVector;
    softmax => softmax: checked_softmax;
    log_softmax => logSoftmax: checked_log_softmax;
    softmax_jvp => softmaxJvp: checked_softmax_jvp, direction:FloatVector;
    log_softmax_jvp => logSoftmaxJvp: checked_log_softmax_jvp, direction:FloatVector;
    log_softmax_vjp => logSoftmaxVjp: checked_log_softmax_vjp, upstream:FloatVector;
    l2_normalize => l2Normalize: checked_l2_normalize;
    l2_normalize_jvp => l2NormalizeJvp: checked_l2_normalize_jvp, direction:FloatVector;
    layer_norm => layerNorm: checked_layer_norm, epsilon:Float;
    layer_norm_jvp => layerNormJvp: checked_layer_norm_jvp, direction:FloatVector, epsilon:Float;
    rms_norm => rmsNorm: checked_rms_norm, epsilon:Float;
    rms_norm_jvp => rmsNormJvp: checked_rms_norm_jvp, direction:FloatVector, epsilon:Float;
}

/// Loss and gradient with respect to the input logits.
#[wasm_bindgen]
pub struct LossGradient(Float, FloatVector);

#[wasm_bindgen]
impl LossGradient {
    #[wasm_bindgen(getter)]
    pub fn loss(&self) -> JsResult<Float> {
        Float::wrap(self.0.0.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn gradient(&self) -> FloatVector {
        self.1.copy()
    }
}

macro_rules! categorical {
    ($loss:ident => $loss_js:ident: $one:ident, $pair:ident => $pair_js:ident: $both:ident) => {
        #[wasm_bindgen]
        impl FloatVector {
            #[wasm_bindgen(js_name=$loss_js)]
            pub fn $loss(
                &self,
                target: f64,
                precision: f64,
                mode: Option<String>,
            ) -> JsResult<Float> {
                Float::wrap(F::$one(
                    &self.0,
                    index(target)?,
                    bits(precision)?,
                    rounding(mode)?,
                )?)
            }
            #[wasm_bindgen(js_name=$pair_js)]
            pub fn $pair(
                &self,
                target: f64,
                precision: f64,
                mode: Option<String>,
            ) -> JsResult<LossGradient> {
                let (loss, g) =
                    F::$both(&self.0, index(target)?, bits(precision)?, rounding(mode)?)?;
                Ok(LossGradient(Float::wrap(loss)?, vector(g)?))
            }
        }
    };
}
categorical!(
    softmax_cross_entropy => softmaxCrossEntropy: checked_softmax_cross_entropy,
    softmax_gradient => softmaxCrossEntropyWithGradient: checked_softmax_cross_entropy_with_gradient
);
categorical!(
    sparsemax_loss => sparsemaxLoss: checked_sparsemax_loss,
    sparsemax_gradient => sparsemaxLossWithGradient: checked_sparsemax_loss_with_gradient
);
categorical!(
    entmax15_loss => entmax15Loss: checked_entmax15_loss,
    entmax15_gradient => entmax15LossWithGradient: checked_entmax15_loss_with_gradient
);

/// A scalar and its two gradients, in input order.
#[wasm_bindgen]
pub struct PairGradients(Float, FloatVector, FloatVector);

impl PairGradients {
    fn wrap((value, dx, dy): (F, Vec<F>, Vec<F>)) -> JsResult<Self> {
        Ok(Self(Float::wrap(value)?, vector(dx)?, vector(dy)?))
    }
}

#[wasm_bindgen]
impl PairGradients {
    #[wasm_bindgen(getter)]
    pub fn value(&self) -> JsResult<Float> {
        Float::wrap(self.0.0.clone())
    }
    #[wasm_bindgen(getter)]
    pub fn dx(&self) -> FloatVector {
        self.1.copy()
    }
    #[wasm_bindgen(getter)]
    pub fn dy(&self) -> FloatVector {
        self.2.copy()
    }
}

macro_rules! divergence {
    ($value:ident=>$js:ident:$method:ident, $both:ident=>$grad:ident:$gradient:ident) => {
        #[wasm_bindgen]
        impl FloatVector {
            #[wasm_bindgen(js_name=$js)]
            pub fn $value(
                &self,
                other: &FloatVector,
                precision: f64,
                mode: Option<String>,
            ) -> JsResult<Float> {
                Float::wrap(F::$method(
                    &self.0,
                    &other.0,
                    bits(precision)?,
                    rounding(mode)?,
                )?)
            }
            #[wasm_bindgen(js_name=$grad)]
            pub fn $both(
                &self,
                other: &FloatVector,
                precision: f64,
                mode: Option<String>,
            ) -> JsResult<PairGradients> {
                PairGradients::wrap(F::$gradient(
                    &self.0,
                    &other.0,
                    bits(precision)?,
                    rounding(mode)?,
                )?)
            }
        }
    };
}
divergence!(
    softmax_jensen_shannon_divergence => softmaxJensenShannonDivergence: checked_softmax_jensen_shannon_divergence,
    softmax_jensen_shannon_divergence_with_gradients => softmaxJensenShannonDivergenceWithGradients: checked_softmax_jensen_shannon_divergence_with_gradients
);
divergence!(
    softmax_squared_hellinger_distance => softmaxSquaredHellingerDistance: checked_softmax_squared_hellinger_distance,
    softmax_squared_hellinger_distance_with_gradients => softmaxSquaredHellingerDistanceWithGradients: checked_softmax_squared_hellinger_distance_with_gradients
);
divergence!(
    softmax_bhattacharyya_distance => softmaxBhattacharyyaDistance: checked_softmax_bhattacharyya_distance,
    softmax_bhattacharyya_distance_with_gradients => softmaxBhattacharyyaDistanceWithGradients: checked_softmax_bhattacharyya_distance_with_gradients
);
divergence!(
    softmax_bhattacharyya_coefficient => softmaxBhattacharyyaCoefficient: checked_softmax_bhattacharyya_coefficient,
    softmax_bhattacharyya_coefficient_with_gradients => softmaxBhattacharyyaCoefficientWithGradients: checked_softmax_bhattacharyya_coefficient_with_gradients
);
divergence!(
    softmax_triangular_discrimination => softmaxTriangularDiscrimination: checked_softmax_triangular_discrimination,
    softmax_triangular_discrimination_with_gradients => softmaxTriangularDiscriminationWithGradients: checked_softmax_triangular_discrimination_with_gradients
);
divergence!(
    softmax_total_variation_distance => softmaxTotalVariationDistance: checked_softmax_total_variation_distance,
    softmax_total_variation_distance_with_gradients => softmaxTotalVariationDistanceWithGradients: checked_softmax_total_variation_distance_with_gradients
);

#[wasm_bindgen]
impl FloatVector {
    #[wasm_bindgen(js_name=softmaxEntropyWithGradient)]
    pub fn entropy_gradient(&self, precision: f64, mode: Option<String>) -> JsResult<LossGradient> {
        let (h, g) =
            F::checked_softmax_entropy_with_gradient(&self.0, bits(precision)?, rounding(mode)?)?;
        Ok(LossGradient(Float::wrap(h)?, vector(g)?))
    }
    #[wasm_bindgen(js_name=softmaxKlDivergenceWithGradients)]
    pub fn kl_gradients(
        &self,
        other: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<PairGradients> {
        PairGradients::wrap(F::checked_softmax_kl_divergence_with_gradients(
            &self.0,
            &other.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[wasm_bindgen(js_name=cosineSimilarityWithGradients)]
    pub fn cosine_gradients(
        &self,
        other: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<PairGradients> {
        PairGradients::wrap(F::checked_cosine_similarity_with_gradients(
            &self.0,
            &other.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[wasm_bindgen(js_name=softmaxEntropy)]
    pub fn softmax_entropy(&self, precision: f64, mode: Option<String>) -> JsResult<Float> {
        Float::wrap(F::checked_softmax_entropy(
            &self.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[wasm_bindgen(js_name=softmaxKlDivergence)]
    pub fn softmax_kl(
        &self,
        other: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Float::wrap(F::checked_softmax_kl_divergence(
            &self.0,
            &other.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[wasm_bindgen(js_name=softmaxWeightedCrossEntropy)]
    pub fn weighted_loss(
        &self,
        weights: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Float::wrap(F::checked_softmax_weighted_cross_entropy(
            &self.0,
            &weights.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[wasm_bindgen(js_name=softmaxWeightedCrossEntropyWithGradient)]
    pub fn weighted_gradient(
        &self,
        weights: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<LossGradient> {
        let (loss, g) = F::checked_softmax_weighted_cross_entropy_with_gradient(
            &self.0,
            &weights.0,
            bits(precision)?,
            rounding(mode)?,
        )?;
        Ok(LossGradient(Float::wrap(loss)?, vector(g)?))
    }
    #[wasm_bindgen(js_name=cosineSimilarity)]
    pub fn cosine(
        &self,
        other: &FloatVector,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<Float> {
        Float::wrap(F::checked_cosine_similarity(
            &self.0,
            &other.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
}

enum Visibility {
    Full,
    Causal(usize),
    Explicit(Matrix<bool>),
}

/// Visibility of query/key pairs in a single attention head.
#[wasm_bindgen]
pub struct AttentionMask(Visibility);

impl AttentionMask {
    fn mask(&self) -> Mask<'_> {
        match &self.0 {
            Visibility::Full => Mask::Full,
            Visibility::Causal(offset) => Mask::Causal { offset: *offset },
            Visibility::Explicit(v) => Mask::Explicit(v),
        }
    }
}
#[wasm_bindgen]
impl AttentionMask {
    pub fn full() -> AttentionMask {
        Self(Visibility::Full)
    }
    pub fn causal(offset: f64) -> JsResult<AttentionMask> {
        Ok(Self(Visibility::Causal(index(offset)?)))
    }
    /// One byte per pair in row-major order, 1 for visible and 0 for hidden.
    pub fn explicit(rows: f64, cols: f64, data: &[u8]) -> JsResult<AttentionMask> {
        let rows = bounded(rows, 0, MAX_ENTRIES, "rows")? as usize;
        let cols = bounded(cols, 0, MAX_ENTRIES, "columns")? as usize;
        if shape(rows, cols)? != data.len() || data.iter().any(|&b| b > 1) {
            return Err(JsError::new("expected one 0 or 1 per query/key pair"));
        }
        Ok(Self(Visibility::Explicit(Matrix::new(
            rows,
            cols,
            data.iter().map(|&b| b == 1).collect(),
        ))))
    }
}

/// Reverse-mode gradients, with independent matrix accessors.
#[wasm_bindgen]
pub struct AttentionGradients(FloatMatrix, FloatMatrix, FloatMatrix);

#[wasm_bindgen]
impl AttentionGradients {
    #[wasm_bindgen(getter)]
    pub fn queries(&self) -> FloatMatrix {
        self.0.copy()
    }
    #[wasm_bindgen(getter)]
    pub fn keys(&self) -> FloatMatrix {
        self.1.copy()
    }
    #[wasm_bindgen(getter)]
    pub fn values(&self) -> FloatMatrix {
        self.2.copy()
    }
}

#[wasm_bindgen]
impl FloatMatrix {
    #[wasm_bindgen(js_name=attentionWeights)]
    pub fn attention_weights(
        &self,
        keys: &FloatMatrix,
        mask: &AttentionMask,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(self.rows(), keys.rows())?;
        Self::wrap(self.0.checked_attention_weights(
            &keys.0,
            mask.mask(),
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[wasm_bindgen(js_name=scaledDotProductAttention)]
    pub fn attention(
        &self,
        keys: &FloatMatrix,
        values: &FloatMatrix,
        mask: &AttentionMask,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(self.rows(), values.cols())?;
        Self::wrap(self.0.checked_scaled_dot_product_attention(
            &keys.0,
            &values.0,
            mask.mask(),
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=scaledDotProductAttentionJvp)]
    pub fn attention_jvp(
        &self,
        keys: &FloatMatrix,
        values: &FloatMatrix,
        dq: &FloatMatrix,
        dk: &FloatMatrix,
        dv: &FloatMatrix,
        mask: &AttentionMask,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(self.rows(), values.cols())?;
        Self::wrap(self.0.checked_scaled_dot_product_attention_jvp(
            &keys.0,
            &values.0,
            (&dq.0, &dk.0, &dv.0),
            mask.mask(),
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
    #[wasm_bindgen(js_name=scaledDotProductAttentionVjp)]
    pub fn attention_vjp(
        &self,
        keys: &FloatMatrix,
        values: &FloatMatrix,
        upstream: &FloatMatrix,
        mask: &AttentionMask,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<AttentionGradients> {
        let (q, k, v) = self.0.checked_scaled_dot_product_attention_vjp(
            &keys.0,
            &values.0,
            &upstream.0,
            mask.mask(),
            bits(precision)?,
            rounding(mode)?,
        )?;
        Ok(AttentionGradients(
            Self::wrap(q)?,
            Self::wrap(k)?,
            Self::wrap(v)?,
        ))
    }
}

/// Aligned key and value matrices for repeated attention queries.
#[wasm_bindgen]
pub struct AttentionPlan(puremp::AttentionPlan);

#[wasm_bindgen]
impl AttentionPlan {
    /// Copy and align the key and value matrices.
    #[wasm_bindgen(constructor)]
    pub fn new(keys: &FloatMatrix, values: &FloatMatrix) -> JsResult<AttentionPlan> {
        Ok(Self(puremp::AttentionPlan::new(&keys.0, &values.0)?))
    }

    pub fn apply(
        &self,
        q: &FloatMatrix,
        mask: &AttentionMask,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(q.rows(), self.0.value_width())?;
        FloatMatrix::wrap(
            self.0
                .apply(&q.0, mask.mask(), bits(precision)?, rounding(mode)?)?,
        )
    }

    pub fn weights(
        &self,
        q: &FloatMatrix,
        mask: &AttentionMask,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(q.rows(), self.0.key_count())?;
        FloatMatrix::wrap(
            self.0
                .weights(&q.0, mask.mask(), bits(precision)?, rounding(mode)?)?,
        )
    }

    /// Compact probabilities from the oldest visible key, with zeros on the right.
    #[wasm_bindgen(js_name=weightsWindow)]
    pub fn weights_window(
        &self,
        q: &FloatMatrix,
        offset: f64,
        width: f64,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        let width = index(width)?;
        shape(q.rows(), self.0.key_count().min(width))?;
        FloatMatrix::wrap(self.0.weights_window(
            &q.0,
            index(offset)?,
            width,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// A positive causal width including the query's own position.
    #[wasm_bindgen(js_name=applyWindow)]
    pub fn apply_window(
        &self,
        q: &FloatMatrix,
        offset: f64,
        width: f64,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(q.rows(), self.0.value_width())?;
        FloatMatrix::wrap(self.0.apply_window(
            &q.0,
            index(offset)?,
            index(width)?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    /// Current number of cached keys.
    #[wasm_bindgen(getter, js_name=keyCount)]
    pub fn key_count(&self) -> usize {
        self.0.key_count()
    }

    /// Add rows for a new chunk, retaining the original data on error.
    pub fn append(&mut self, keys: &FloatMatrix, values: &FloatMatrix) -> JsResult<()> {
        let n = self.key_count().saturating_add(keys.rows());
        shape(n, self.0.key_width())?;
        shape(n, self.0.value_width())?;
        Ok(self.0.append(&keys.0, &values.0)?)
    }

    /// Copy a nonempty range into a separate plan with positions starting at zero.
    pub fn slice(&self, start: f64, count: f64) -> JsResult<AttentionPlan> {
        Ok(Self(self.0.slice(index(start)?, index(count)?)?))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn jvp(
        &self,
        q: &FloatMatrix,
        dq: &FloatMatrix,
        dk: &FloatMatrix,
        dv: &FloatMatrix,
        mask: &AttentionMask,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(q.rows(), self.0.value_width())?;
        FloatMatrix::wrap(self.0.jvp(
            &q.0,
            (&dq.0, &dk.0, &dv.0),
            mask.mask(),
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name=jvpWindow)]
    pub fn jvp_window(
        &self,
        q: &FloatMatrix,
        dq: &FloatMatrix,
        dk: &FloatMatrix,
        dv: &FloatMatrix,
        offset: f64,
        width: f64,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(q.rows(), self.0.value_width())?;
        FloatMatrix::wrap(self.0.jvp_window(
            &q.0,
            (&dq.0, &dk.0, &dv.0),
            index(offset)?,
            index(width)?,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }

    pub fn vjp(
        &self,
        q: &FloatMatrix,
        upstream: &FloatMatrix,
        mask: &AttentionMask,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<AttentionGradients> {
        let (q, k, v) = self.0.vjp(
            &q.0,
            &upstream.0,
            mask.mask(),
            bits(precision)?,
            rounding(mode)?,
        )?;
        Ok(AttentionGradients(
            FloatMatrix::wrap(q)?,
            FloatMatrix::wrap(k)?,
            FloatMatrix::wrap(v)?,
        ))
    }

    #[wasm_bindgen(js_name=vjpWindow)]
    pub fn vjp_window(
        &self,
        q: &FloatMatrix,
        upstream: &FloatMatrix,
        offset: f64,
        width: f64,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<AttentionGradients> {
        let (q, k, v) = self.0.vjp_window(
            &q.0,
            &upstream.0,
            index(offset)?,
            index(width)?,
            bits(precision)?,
            rounding(mode)?,
        )?;
        Ok(AttentionGradients(
            FloatMatrix::wrap(q)?,
            FloatMatrix::wrap(k)?,
            FloatMatrix::wrap(v)?,
        ))
    }
}

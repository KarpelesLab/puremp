//! Direct rounding to low-precision formats and packed block products.
use super::*;
use puremp::{FloatFormat as Format, FloatOverflow, MxMatrix as Packed, MxPacking};

fn packing(packed: Option<bool>) -> MxPacking {
    if packed.unwrap_or(true) {
        MxPacking::Packed
    } else {
        MxPacking::Bytes
    }
}

fn overflow(name: Option<String>) -> JsResult<FloatOverflow> {
    match name.as_deref().unwrap_or("native") {
        "native" => Ok(FloatOverflow::Native),
        "saturate" => Ok(FloatOverflow::Saturate),
        _ => Err(JsError::new("invalid overflow policy")),
    }
}

/// A binary interchange format with direct rounding from a Float.
#[wasm_bindgen]
pub struct FloatFormat(Format);

#[wasm_bindgen]
impl FloatFormat {
    #[wasm_bindgen(constructor)]
    pub fn new(name: &str) -> JsResult<FloatFormat> {
        Ok(Self(match name {
            "binary64" => Format::Binary64,
            "binary32" => Format::Binary32,
            "binary16" => Format::Binary16,
            "bfloat16" => Format::BFloat16,
            "e5m2" => Format::E5M2,
            "e4m3fn" => Format::E4M3Fn,
            "e3m2" => Format::E3M2,
            "e2m3" => Format::E2M3,
            "e2m1" => Format::E2M1,
            _ => return Err(JsError::new("unknown float format")),
        }))
    }
    #[wasm_bindgen(getter,js_name=bitWidth)]
    pub fn bit_width(&self) -> u32 {
        self.0.bit_width()
    }
    #[wasm_bindgen(getter)]
    pub fn precision(&self) -> u32 {
        self.0.precision() as u32
    }
    pub fn encode(
        &self,
        value: &Float,
        mode: Option<String>,
        policy: Option<String>,
    ) -> JsResult<u64> {
        Ok(self
            .0
            .encode(&value.0, rounding(mode)?, overflow(policy)?)?)
    }
    /// Decode a finite bit pattern. Use BigInt for values above 2^53−1.
    pub fn decode(&self, code: JsValue) -> JsResult<Float> {
        let n = match code.as_f64() {
            Some(x) if x.fract() == 0. && (0.0..=9_007_199_254_740_991.0).contains(&x) => x as u64,
            Some(_) => return Err(JsError::new("expected a nonnegative safe integer")),
            None => u64::try_from(code)
                .map_err(|_| JsError::new("expected an unsigned 64-bit BigInt"))?,
        };
        Float::wrap(self.0.decode(n)?)
    }
    pub fn quantize(
        &self,
        value: &Float,
        mode: Option<String>,
        policy: Option<String>,
    ) -> JsResult<Float> {
        Float::wrap(
            self.0
                .quantize(&value.0, rounding(mode)?, overflow(policy)?)?,
        )
    }
}

/// Packed rows of blocks of 32 FP4, FP6 or FP8 elements with E8M0 scales.
#[wasm_bindgen]
pub struct MxMatrix(Packed);

#[wasm_bindgen]
impl MxMatrix {
    #[wasm_bindgen(constructor)]
    pub fn new(format: &FloatFormat, x: &FloatMatrix, mode: Option<String>) -> JsResult<MxMatrix> {
        Ok(Self(Packed::quantize(format.0, &x.0, rounding(mode)?)?))
    }
    #[wasm_bindgen(js_name=withScales)]
    pub fn with_scales(
        format: &FloatFormat,
        x: &FloatMatrix,
        scales: &[u8],
        mode: Option<String>,
    ) -> JsResult<MxMatrix> {
        Ok(Self(Packed::quantize_with_scales(
            format.0,
            scales,
            &x.0,
            rounding(mode)?,
        )?))
    }
    /// Quantize rows of any positive width. Omit scales for automatic scaling.
    #[wasm_bindgen(js_name=quantizePadded)]
    pub fn quantize_padded(
        format: &FloatFormat,
        x: &FloatMatrix,
        scales: Option<Vec<u8>>,
        mode: Option<String>,
    ) -> JsResult<MxMatrix> {
        Ok(Self(Packed::quantize_padded(
            format.0,
            &x.0,
            scales.as_deref(),
            rounding(mode)?,
        )?))
    }

    /// Two separate row-major planes. Omit packed for low-bit-first encoding.
    #[wasm_bindgen(js_name=fromPlanes)]
    pub fn from_planes(
        format: &FloatFormat,
        rows: f64,
        cols: f64,
        elements: &[u8],
        scales: &[u8],
        packed: Option<bool>,
    ) -> JsResult<MxMatrix> {
        let rows = bounded(rows, 0, MAX_ENTRIES, "rows")? as usize;
        let cols = bounded(cols, 1, MAX_ENTRIES, "columns")? as usize;
        shape(rows, cols)?;
        Ok(Self(Packed::from_planes(
            format.0,
            rows,
            cols,
            packing(packed),
            elements,
            scales,
        )?))
    }

    #[wasm_bindgen(getter, js_name=blocksPerRow)]
    pub fn blocks_per_row(&self) -> usize {
        self.0.blocks_per_row()
    }

    /// Return the element plane. Pass false for one code per byte.
    pub fn elements(&self, packed: Option<bool>) -> Vec<u8> {
        let layout = packing(packed);
        let mut out = vec![0; self.0.element_byte_len(layout)];
        self.0
            .write_elements(layout, &mut out)
            .expect("exact length");
        out
    }

    /// Return one E8M0 byte per block.
    pub fn scales(&self) -> Vec<u8> {
        self.0.blocks().iter().map(|b| b.scale_bits()).collect()
    }

    #[wasm_bindgen(js_name=fromBytes)]
    pub fn from_bytes(
        format: &FloatFormat,
        rows: f64,
        cols: f64,
        bytes: &[u8],
    ) -> JsResult<MxMatrix> {
        let rows = bounded(rows, 0, MAX_ENTRIES, "rows")? as usize;
        let cols = bounded(cols, 0, MAX_ENTRIES, "columns")? as usize;
        shape(rows, cols)?;
        Ok(Self(Packed::from_bytes(format.0, rows, cols, bytes)?))
    }
    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.0.rows()
    }
    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.0.cols()
    }
    #[wasm_bindgen(getter)]
    pub fn format(&self) -> FloatFormat {
        FloatFormat(self.0.format())
    }
    #[wasm_bindgen(js_name=toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
    pub fn decode(&self) -> JsResult<FloatMatrix> {
        FloatMatrix::wrap(self.0.decode()?)
    }
    #[wasm_bindgen(js_name=matmulTransposed)]
    pub fn matmul_transposed(
        &self,
        rhs: &MxMatrix,
        precision: f64,
        mode: Option<String>,
    ) -> JsResult<FloatMatrix> {
        shape(self.rows(), rhs.rows())?;
        FloatMatrix::wrap(self.0.checked_matmul_transposed(
            &rhs.0,
            bits(precision)?,
            rounding(mode)?,
        )?)
    }
}

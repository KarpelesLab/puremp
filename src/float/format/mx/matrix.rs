//! Row-major quantized matrices for linear layers.
use super::{Float, FloatFormat, MxBlock, RoundingMode, limits};
use crate::{Error, Matrix, Result};
use alloc::vec::Vec;

mod planes;
pub use planes::MxPacking;

/// A row-major matrix with one [`MxBlock`] per 32 consecutive columns.
/// All blocks share an element format and have independent scales.
/// Rows store complete feature vectors, so a linear layer can use
/// [`Self::checked_matmul_transposed`] without unpacking the weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxMatrix {
    format: FloatFormat,
    rows: usize,
    cols: usize,
    blocks: Vec<MxBlock>,
}

fn block_count(format: FloatFormat, rows: usize, cols: usize) -> Result<usize> {
    limits(format, 127)?;
    if cols == 0 {
        return Err(Error::Domain);
    }
    rows.checked_mul(cols).ok_or(Error::Overflow)?;
    Ok(rows * cols.div_ceil(32))
}

impl MxMatrix {
    /// Quantize finite rows, selecting each scale independently. The
    /// number of columns must be a positive multiple of 32.
    pub fn quantize(format: FloatFormat, x: &Matrix<Float>, mode: RoundingMode) -> Result<Self> {
        Self::build(format, x, None, mode)
    }

    /// As [`Self::quantize`], with one supplied E8M0 code per block
    /// in row-major order.
    pub fn quantize_with_scales(
        format: FloatFormat,
        scales: &[u8],
        x: &Matrix<Float>,
        mode: RoundingMode,
    ) -> Result<Self> {
        Self::build(format, x, Some(scales), mode)
    }

    fn build(
        format: FloatFormat,
        x: &Matrix<Float>,
        scales: Option<&[u8]>,
        mode: RoundingMode,
    ) -> Result<Self> {
        if !x.cols().is_multiple_of(32) {
            return Err(Error::Domain);
        }
        Self::quantize_padded(format, x, scales, mode)
    }

    /// Quantize rows of any positive width, padding the last block
    /// in each row with positive zeros. Decoding and multiplication
    /// use the original width. Supply one E8M0 scale per block or
    /// `None` to select each scale from the active values.
    pub fn quantize_padded(
        format: FloatFormat,
        x: &Matrix<Float>,
        scales: Option<&[u8]>,
        mode: RoundingMode,
    ) -> Result<Self> {
        let (rows, cols) = (x.rows(), x.cols());
        let count = block_count(format, rows, cols)?;
        if scales.is_some_and(|s| s.len() != count) {
            return Err(Error::Domain);
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| Error::ResourceLimit)?;
        for row in x.as_slice().chunks_exact(cols) {
            for chunk in row.chunks(32) {
                let scale = scales.map(|s| s[blocks.len()]);
                blocks.push(MxBlock::quantize_chunk(format, scale, chunk, mode)?);
            }
        }
        Ok(Self {
            format,
            rows,
            cols,
            blocks,
        })
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of scalar columns, before grouping into blocks.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Element format.
    pub fn format(&self) -> FloatFormat {
        self.format
    }

    /// Width of the E8M0 scale tensor.
    pub fn blocks_per_row(&self) -> usize {
        self.cols.div_ceil(32)
    }

    /// Consecutive blocks in row-major order. The unused lanes of a
    /// partial block are positive zeros.
    pub fn blocks(&self) -> &[MxBlock] {
        &self.blocks
    }

    /// Decode the scaled entries exactly at their native precision.
    pub fn decode(&self) -> Result<Matrix<Float>> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.rows * self.cols)
            .map_err(|_| Error::ResourceLimit)?;
        for row in self.blocks.chunks_exact(self.blocks_per_row()) {
            data.extend(row.iter().flat_map(MxBlock::values).take(self.cols));
        }
        Ok(Matrix::new(self.rows, self.cols, data))
    }

    /// Concatenated [`MxBlock::to_bytes`] in row-major order.
    /// Store the dimensions and element format separately.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut data = alloc::vec![0; self.byte_len()];
        self.write_bytes(&mut data).expect("exact byte length");
        data
    }

    /// Write successive packed blocks into an exact-size buffer. An
    /// incorrect length leaves the destination unchanged.
    pub fn write_bytes(&self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.byte_len() {
            return Err(Error::Domain);
        }
        let stride = 1 + 4 * self.format.bit_width() as usize;
        for (block, dst) in self.blocks.iter().zip(out.chunks_exact_mut(stride)) {
            block.pack_block(dst);
        }
        Ok(())
    }

    /// Size of the packed payload, including scale bytes.
    pub fn byte_len(&self) -> usize {
        self.blocks.len() * (1 + 4 * self.format.bit_width() as usize)
    }

    /// Read exactly one packed matrix. Reject trailing or missing bytes,
    /// unsupported element formats and nonfinite scales or elements.
    /// A partial row ends with a full block whose unused codes must be zero.
    pub fn from_bytes(format: FloatFormat, rows: usize, cols: usize, data: &[u8]) -> Result<Self> {
        let count = block_count(format, rows, cols)?;
        let stride = 1 + 4 * format.bit_width() as usize;
        if count.checked_mul(stride).ok_or(Error::Overflow)? != data.len() {
            return Err(Error::Domain);
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| Error::ResourceLimit)?;
        for bytes in data.chunks_exact(stride) {
            blocks.push(MxBlock::from_bytes(format, bytes)?);
        }
        let tail = cols % 32;
        if tail != 0
            && blocks
                .chunks_exact(cols.div_ceil(32))
                .any(|row| row[row.len() - 1].codes()[tail..].iter().any(|&b| b != 0))
        {
            return Err(Error::Domain);
        }
        Ok(Self {
            format,
            rows,
            cols,
            blocks,
        })
    }

    fn row(&self, i: usize) -> &[MxBlock] {
        let w = self.blocks_per_row();
        &self.blocks[i * w..(i + 1) * w]
    }

    /// Compute X Wᵀ with one rounding per entry, directly on the block
    /// codes. Each row of W is a feature vector of the same length as
    /// a row of X. The two element formats can differ. A self-product
    /// uses symmetry to evaluate each unordered pair just once.
    ///
    /// ```
    /// use puremp::{Float, FloatFormat::E2M1, Matrix, MxMatrix, RoundingMode::Nearest};
    /// let x = Matrix::filled(Float::from_f64(1., 53, Nearest), 2, 64);
    /// let a = MxMatrix::quantize(E2M1, &x, Nearest)?;
    /// let gram = a.checked_matmul_transposed(&a, 53, Nearest)?;
    /// assert_eq!(gram.get(0, 1).to_f64(), 64.);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn checked_matmul_transposed(
        &self,
        weights: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Matrix<Float>> {
        self.multiply::<false>(weights, p, mode)
    }

    /// Parallel [`Self::checked_matmul_transposed`], using the current thread limit.
    #[cfg(feature = "parallel")]
    pub fn checked_matmul_transposed_parallel(
        &self,
        weights: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Matrix<Float>> {
        self.multiply::<true>(weights, p, mode)
    }

    fn multiply<const PAR: bool>(
        &self,
        weights: &Self,
        p: u64,
        mode: RoundingMode,
    ) -> Result<Matrix<Float>> {
        if weights.cols != self.cols || p == 0 {
            return Err(Error::Domain);
        }
        if p > 1 << 24 {
            return Err(Error::ResourceLimit);
        }
        let (m, n) = (self.rows, weights.rows);
        let len = m.checked_mul(n).ok_or(Error::Overflow)?;
        let mut out = Vec::<Float>::new();
        out.try_reserve_exact(len)
            .map_err(|_| Error::ResourceLimit)?;
        let symmetric = core::ptr::eq(self, weights);
        let padding = self.cols.wrapping_neg() % 32;
        let dot = |i, j| MxBlock::dot_active(self.row(i), weights.row(j), padding, p, mode);
        #[cfg(feature = "parallel")]
        if PAR {
            // Split by entries to support a single query with many weights.
            let grain = (32768 / self.cols).max(1);
            if crate::parallel::workers(len, grain) > 1 {
                for part in crate::parallel::chunks(len, grain, |range| -> Result<Vec<Float>> {
                    let mut values = Vec::with_capacity(range.len());
                    for index in range {
                        let (i, j) = (index / n, index % n);
                        values.push(if symmetric && j < i {
                            Float::zero(p)
                        } else {
                            dot(i, j)?
                        });
                    }
                    Ok(values)
                }) {
                    out.extend(part?);
                }
                if symmetric {
                    for i in 1..m {
                        for j in 0..i {
                            out[i * n + j] = out[j * n + i].clone();
                        }
                    }
                }
                return Ok(Matrix::new(m, n, out));
            }
        }
        for i in 0..m {
            for j in 0..n {
                out.push(if symmetric && j < i {
                    out[j * n + i].clone()
                } else {
                    dot(i, j)?
                });
            }
        }
        Ok(Matrix::new(m, n, out))
    }
}

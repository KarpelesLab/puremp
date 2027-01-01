//! Separate element and E8M0 tensors for microscaling interchange.
use super::{Error, FloatFormat, MxBlock, MxMatrix, Result, block_count};
use alloc::{vec, vec::Vec};

/// Encoding of the element plane of an [`MxMatrix`]. The scale plane
/// always contains one E8M0 byte per block in row-major order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MxPacking {
    /// Contiguous low-bit-first elements, as in ONNX tensor raw data.
    Packed,
    /// One byte per element, with unused high bits zero.
    Bytes,
}

impl MxPacking {
    fn bytes(self, format: FloatFormat, count: usize) -> usize {
        // Round only the final byte. Divide first to avoid overflow.
        let width = self.stride(format) / 4;
        count / 8 * width + (count % 8 * width).div_ceil(8)
    }

    fn stride(self, format: FloatFormat) -> usize {
        match self {
            Self::Packed => 4 * format.bit_width() as usize,
            Self::Bytes => 32,
        }
    }
}

impl MxMatrix {
    /// Import a matrix from separate element and E8M0 tensors.
    /// Each plane must have exactly the required length. Nonfinite
    /// values and nonzero unused bits are rejected. Partial blocks
    /// take one scale each. The element plane has no row padding.
    pub fn from_planes(
        format: FloatFormat,
        rows: usize,
        cols: usize,
        packing: MxPacking,
        elements: &[u8],
        scales: &[u8],
    ) -> Result<Self> {
        let count = block_count(format, rows, cols)?;
        let stride = packing.stride(format);
        if scales.len() != count || elements.len() != packing.bytes(format, rows * cols) {
            return Err(Error::Domain);
        }
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| Error::ResourceLimit)?;
        if !cols.is_multiple_of(32) {
            // A packed element may straddle a row boundary in the byte
            // stream. Only the final byte can contain unused bits.
            let width = stride / 4;
            let mut input = elements.iter();
            let (mut bits, mut pending) = (0u16, 0);
            for row in scales.chunks_exact(cols.div_ceil(32)) {
                for (i, &scale) in row.iter().enumerate() {
                    let mut codes = [0; 32];
                    for dst in &mut codes[..(cols - 32 * i).min(32)] {
                        if pending < width {
                            bits |= u16::from(*input.next().ok_or(Error::Domain)?) << pending;
                            pending += 8;
                        }
                        *dst = (bits & ((1 << width) - 1)) as u8;
                        bits >>= width;
                        pending -= width;
                    }
                    blocks.push(MxBlock::from_codes(format, scale, codes)?);
                }
            }
            if bits != 0 {
                return Err(Error::Domain);
            }
        } else {
            for (&scale, data) in scales.iter().zip(elements.chunks_exact(stride)) {
                blocks.push(match packing {
                    MxPacking::Packed => MxBlock::from_elements(format, scale, data)?,
                    MxPacking::Bytes => {
                        MxBlock::from_codes(format, scale, data.try_into().expect("32 codes"))?
                    }
                });
            }
        }
        Ok(Self {
            format,
            rows,
            cols,
            blocks,
        })
    }

    /// Number of bytes in the separate element plane.
    pub fn element_byte_len(&self, packing: MxPacking) -> usize {
        packing.bytes(self.format, self.rows * self.cols)
    }

    /// Write the element tensor in row-major order. Requires an
    /// exact-size destination and leaves it unchanged on error.
    pub fn write_elements(&self, packing: MxPacking, out: &mut [u8]) -> Result<()> {
        if out.len() != self.element_byte_len(packing) {
            return Err(Error::Domain);
        }
        let stride = packing.stride(self.format);
        if !self.cols.is_multiple_of(32) {
            let width = stride / 4;
            let mut pos = 0;
            let (mut bits, mut pending) = (0u16, 0);
            for row in self.blocks.chunks_exact(self.blocks_per_row()) {
                for &code in row.iter().flat_map(MxBlock::codes).take(self.cols) {
                    bits |= u16::from(code) << pending;
                    pending += width;
                    if pending >= 8 {
                        out[pos] = bits as u8;
                        pos += 1;
                        bits >>= 8;
                        pending -= 8;
                    }
                }
            }
            if pending != 0 {
                out[pos] = bits as u8;
            }
            return Ok(());
        }
        for (b, dst) in self.blocks.iter().zip(out.chunks_exact_mut(stride)) {
            match packing {
                MxPacking::Packed => b.pack_elements(dst),
                MxPacking::Bytes => dst.copy_from_slice(b.codes()),
            }
        }
        Ok(())
    }

    /// Write one E8M0 scale byte per block. Requires an exact-size
    /// destination and leaves it unchanged on error.
    pub fn write_scales(&self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.blocks.len() {
            return Err(Error::Domain);
        }
        for (b, dst) in self.blocks.iter().zip(out) {
            *dst = b.scale_bits();
        }
        Ok(())
    }

    /// Return the separate (elements, scales) byte buffers.
    ///
    /// ```
    /// use puremp::{FloatFormat::E2M1, MxMatrix, MxPacking::{Bytes, Packed}};
    /// let codes = (0..64).map(|i| i % 16).collect::<Vec<u8>>();
    /// let x = MxMatrix::from_planes(E2M1, 2, 32, Bytes, &codes, &[127, 129])?;
    /// let (elements, scales) = x.to_planes(Packed);
    /// assert_eq!(&elements[..2], &[0x10, 0x32]);
    /// assert_eq!(scales, [127, 129]);
    /// assert_eq!(MxMatrix::from_planes(E2M1, 2, 32, Packed, &elements, &scales)?, x);
    /// # Ok::<(), puremp::Error>(())
    /// ```
    pub fn to_planes(&self, packing: MxPacking) -> (Vec<u8>, Vec<u8>) {
        let mut elements = vec![0; self.element_byte_len(packing)];
        let mut scales = vec![0; self.blocks.len()];
        self.write_elements(packing, &mut elements)
            .expect("exact element length");
        self.write_scales(&mut scales).expect("exact scale length");
        (elements, scales)
    }
}

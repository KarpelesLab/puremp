//! Fixed-width little-endian groups shared by blocks and element planes.
use super::{Error, FloatFormat, MxBlock, Result};
use alloc::{vec, vec::Vec};

impl MxBlock {
    /// Pack the scale byte followed by 32 consecutive low-bit-first
    /// element fields into 17, 25 or 33 bytes. The format is external.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.byte_len()];
        self.pack_block(&mut bytes);
        bytes
    }

    /// Byte count of the scale and all 32 packed elements.
    pub fn byte_len(&self) -> usize {
        1 + 4 * self.format.bit_width() as usize
    }

    /// Write the same bytes as [`Self::to_bytes`] into an exact-size
    /// buffer. An incorrect length leaves the destination unchanged.
    pub fn write_bytes(&self, out: &mut [u8]) -> Result<()> {
        if out.len() != self.byte_len() {
            return Err(Error::Domain);
        }
        self.pack_block(out);
        Ok(())
    }

    #[inline]
    pub(super) fn pack_block(&self, out: &mut [u8]) {
        out[0] = self.scale;
        self.pack_elements(&mut out[1..]);
    }

    #[inline]
    pub(super) fn pack_elements(&self, out: &mut [u8]) {
        match out.len() {
            16 => {
                for (d, &[a, b]) in out.iter_mut().zip(self.codes.as_chunks::<2>().0) {
                    *d = a | b << 4;
                }
            }
            24 => {
                // Compact eight 6-bit lanes into six bytes in three
                // stages, joining pairs, groups of four and finally eight.
                for (dst, src) in out
                    .as_chunks_mut::<6>()
                    .0
                    .iter_mut()
                    .zip(self.codes.as_chunks::<8>().0)
                {
                    let x = u64::from_le_bytes(*src);
                    let x = (x & 0x003f_003f_003f_003f) | ((x >> 2) & 0x0fc0_0fc0_0fc0_0fc0);
                    let x = (x & 0x0000_0fff_0000_0fff) | ((x >> 4) & 0x00ff_f000_00ff_f000);
                    let x = (x & 0x00ff_ffff) | ((x >> 8) & 0xffff_ff00_0000);
                    dst.copy_from_slice(&x.to_le_bytes()[..6]);
                }
            }
            32 => out.copy_from_slice(&self.codes),
            _ => unreachable!("validated block width"),
        }
    }

    /// Inverse of [`Self::to_bytes`] for the specified element format.
    /// Rejects invalid lengths, nonfinite codes and unsupported formats.
    pub fn from_bytes(format: FloatFormat, bytes: &[u8]) -> Result<Self> {
        let (&scale, data) = bytes.split_first().ok_or(Error::Domain)?;
        Self::from_elements(format, scale, data)
    }

    #[inline]
    pub(super) fn from_elements(format: FloatFormat, scale: u8, data: &[u8]) -> Result<Self> {
        if scale == 255 || data.len() != 4 * format.bit_width() as usize {
            return Err(Error::Domain);
        }
        let mut codes = [0; 32];
        match data.len() {
            16 => {
                for (dst, &b) in codes.as_chunks_mut::<2>().0.iter_mut().zip(data) {
                    *dst = [b & 15, b >> 4];
                }
            }
            24 => {
                // Reverse the three stages above. The final mask
                // clears the two high bits of every element byte.
                for (dst, src) in codes
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(data.as_chunks::<6>().0)
                {
                    let mut word = [0; 8];
                    word[..6].copy_from_slice(src);
                    let x = u64::from_le_bytes(word);
                    let x = (x & 0x00ff_ffff) | ((x << 8) & 0x00ff_ffff_0000_0000);
                    let x = (x & 0x0000_0fff_0000_0fff) | ((x << 4) & 0x0fff_0000_0fff_0000);
                    *dst = ((x & 0x003f_003f_003f_003f) | ((x << 2) & 0x3f00_3f00_3f00_3f00))
                        .to_le_bytes();
                }
            }
            32 => {
                codes.copy_from_slice(data);
                return Self::from_codes(format, scale, codes);
            }
            _ => return Err(Error::Domain),
        }
        // Every FP4 and FP6 bit pattern is finite.
        Ok(Self {
            format,
            scale,
            codes,
        })
    }
}

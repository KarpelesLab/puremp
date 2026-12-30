//! Exact Hecke operators on the full level-one cusp space.
use super::super::hecke::index;
use super::ModularFormBasis;
use crate::{Int, Result};

mod trace;
use trace::TraceFormula;

impl ModularFormBasis {
    /// Dimension of the cusp space. Its basis omits the constant-term
    /// vector and starts at q¹ whenever the dimension is positive.
    pub fn cusp_dimension(&self) -> usize {
        self.dimension().saturating_sub(1)
    }

    /// Trace of Tₘ on all cusp forms of this weight, using the level-one
    /// Eichler–Selberg formula. Supports 1 ≤ m ≤ 65,536 independently
    /// of the stored Fourier precision.
    pub fn cusp_hecke_trace(&self, m: usize) -> Result<Int> {
        index(m)?;
        if self.cusp_dimension() == 0 {
            return Ok(Int::ZERO);
        }
        Ok(TraceFormula::new(self.weight(), m).trace(m))
    }
}

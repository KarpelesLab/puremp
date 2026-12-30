//! Polynomial representations of the local parameter matrix.

use super::{EulerFactor, MAX_DEGREE, MAX_LIMBS, MAX_PRODUCTS, charge, newton};
use crate::{Error, Int, Limits, Matrix, Result};
use alloc::{vec, vec::Vec};

impl EulerFactor {
    /// Trace of the Schur functor of the given partition on the local
    /// parameters. This is the Schur polynomial s_λ(α₁,…,αₙ).
    ///
    /// Computes a single trace without building the transformed
    /// denominator, even when its degree would exceed 4096. See
    /// [`Self::schur_functor`] for the partition convention.
    pub fn schur_trace(&self, partition: &[usize]) -> Result<Int> {
        let Some((parts, scale)) = self.reduced_shape(partition)? else {
            return Ok(Int::ZERO);
        };
        let trace = if parts.is_empty() {
            return Ok(scale);
        } else if parts[0] == 1 {
            let k = parts.len();
            let c = &self.polynomial().coeffs()[k];
            if k.is_multiple_of(2) { c.clone() } else { -c }
        } else if parts.len() == 1 {
            let k = parts[0];
            match self.coefficient(k as u64) {
                // Preserve the table path for very wide intermediates.
                Err(Error::ResourceLimit) => self.coefficients(k)?.swap_remove(k),
                result => result?,
            }
        } else {
            let plan = JacobiTrudi::new(&parts, self.degree(), 1)?;
            if plan.dual {
                plan.evaluate(self.polynomial().coeffs())?
            } else {
                plan.evaluate(&self.coefficients(plan.order)?)?
            }
        };
        Limits::new(0, 64 * MAX_LIMBS as u64, 0).mul(&trace, &scale)
    }

    /// Local factor of the polynomial representation of GLₙ with highest
    /// weight λ. Pass weakly decreasing row lengths, allowing trailing
    /// zeros. A rise gives [`Error::Domain`]. The empty partition gives
    /// 1/(1−X), while more than n nonzero rows give the factor one.
    ///
    /// A single row gives a symmetric power and a single column gives
    /// an exterior power. For other shapes the method uses the smaller
    /// Jacobi–Trudi determinant and Newton identities. The output degree
    /// and work limits on [`EulerFactor`] apply.
    pub fn schur_functor(&self, partition: &[usize]) -> Result<Self> {
        let Some((parts, scale)) = self.reduced_shape(partition)? else {
            return Self::new(vec![Int::ONE]);
        };
        let result = if parts.is_empty() {
            return Self::new(vec![Int::ONE, -scale]);
        } else if parts.len() == 1 {
            self.symmetric_power(parts[0])?
        } else if parts[0] == 1 {
            self.exterior_power(parts.len())?
        } else {
            let d = dimension(&parts, self.degree())?;
            let plan = JacobiTrudi::new(&parts, self.degree(), d)?;
            let sums = self.power_sums(d * plan.order)?;
            let mut traces = Vec::with_capacity(d + 1);
            traces.push(Int::from(d));
            let mut remaining = MAX_LIMBS - 1;
            for j in 1..=d {
                // Tr(S_λ(A)^j) = s_λ(α₁^j,…,αₙ^j). The i-th power
                // sum of the arguments is the (ij)-th sum of the input.
                let row = newton(&sums, plan.order, j, !plan.dual)?;
                let trace = plan.evaluate(&row)?;
                charge(&mut remaining, &trace)?;
                traces.push(trace);
            }
            Self::new(newton(&traces, d, 1, false)?)?
        };
        if scale.is_one() {
            Ok(result)
        } else {
            result.scale_parameters(&scale)
        }
    }

    // Each column of height n contributes one copy of the determinant.
    // Remove these before bounding the dimensions of the smaller problem.
    fn reduced_shape(&self, partition: &[usize]) -> Result<Option<(Vec<usize>, Int)>> {
        if partition.windows(2).any(|w| w[0] < w[1]) {
            return Err(Error::Domain);
        }
        let height = partition.partition_point(|&r| r != 0);
        let n = self.degree();
        if height > n {
            return Ok(None);
        }
        let shift = if height == n && n > 0 {
            partition[n - 1]
        } else {
            0
        };
        let scale = if shift == 0 {
            Int::ONE
        } else {
            let c = &self.polynomial().coeffs()[n];
            let v = Limits::new(0, 1 << 24, 0).pow(c, shift as u64)?;
            if n % 2 == 1 && shift % 2 == 1 { -v } else { v }
        };
        let parts = partition[..height]
            .iter()
            .take_while(|&&r| r > shift)
            .map(|r| r - shift)
            .collect();
        Ok(Some((parts, scale)))
    }
}

// Weyl's dimension formula. Appending a row at rank j introduces
// precisely the factors (λᵢ−λⱼ+j−i)/(j−i), i < j. The product through
// each complete rank is a positive integer and never decreases.
fn dimension(parts: &[usize], n: usize) -> Result<usize> {
    if parts[0] > MAX_DEGREE {
        return Err(Error::ResourceLimit);
    }
    let mut degree = 1;
    for j in 1..n {
        let row = parts.get(j).copied().unwrap_or(0);
        if parts[0] == row {
            continue;
        }
        let mut numerator = Int::from(degree);
        let mut denominator = Int::ONE;
        for (i, &r) in parts.iter().take(j).enumerate() {
            if r == row {
                break;
            }
            numerator.mul_assign_u64((r - row + j - i) as u64);
            denominator.mul_assign_u64((j - i) as u64);
        }
        degree = numerator
            .div_exact(&denominator)
            .to_u64()
            .filter(|&d| d <= MAX_DEGREE as u64)
            .ok_or(Error::ResourceLimit)? as usize;
    }
    Ok(degree)
}

struct JacobiTrudi {
    rows: Vec<usize>,
    dual: bool,
    order: usize,
}

impl JacobiTrudi {
    fn new(parts: &[usize], rank: usize, degree: usize) -> Result<Self> {
        let width = parts[0];
        let height = parts.len();
        let dual = width < height;
        let side = width.min(height);
        let mut order = width.checked_add(height - 1).ok_or(Error::ResourceLimit)?;
        if dual {
            order = order.min(rank);
        }
        if side > 128
            || degree.saturating_mul(order).saturating_mul(order) > MAX_PRODUCTS
            || degree.saturating_mul(side.pow(3)) > MAX_PRODUCTS
        {
            return Err(Error::ResourceLimit);
        }
        let rows = if dual {
            (0..width)
                .map(|i| parts.partition_point(|&r| r > i))
                .collect()
        } else {
            parts.to_vec()
        };
        Ok(Self { rows, dual, order })
    }

    // The ordinary formula uses h_{λᵢ−i+j}. The dual formula uses
    // e_{λ'ᵢ−i+j}. Here the supplied denominator has (-1)^k e_k,
    // so every determinant term has the same extra sign (-1)^|λ|.
    fn evaluate(&self, values: &[Int]) -> Result<Int> {
        let n = self.rows.len();
        let mut matrix = Vec::with_capacity(n * n);
        let mut remaining = MAX_LIMBS / (n * n);
        for (i, &r) in self.rows.iter().enumerate() {
            let mut largest = 0;
            for j in 0..n {
                let v = (r + j).checked_sub(i).and_then(|k| values.get(k));
                let x = v.unwrap_or(&Int::ZERO);
                largest = largest.max(x.limbs().len());
                if largest >= remaining {
                    return Err(Error::ResourceLimit);
                }
                matrix.push(x.clone());
            }
            // Minor sizes are bounded by the sum of the maximum
            // entry lengths per row plus one spare limb per row.
            remaining -= largest + 1;
        }
        let result = Matrix::new(n, n, matrix).determinant();
        if self.dual && self.rows.iter().sum::<usize>() % 2 == 1 {
            Ok(-result)
        } else {
            Ok(result)
        }
    }
}

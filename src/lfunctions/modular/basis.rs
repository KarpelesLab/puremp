//! Triangular bases over the rationals for level-one modular forms.

use super::{MAX_LIMBS, MAX_WEIGHT, QExpansion, charge_rational, hecke};
use crate::{Error, Int, Matrix, Rational, Result, lfunctions::DirichletSeries};
use alloc::{vec, vec::Vec};

// Write k = 12m + r with r in {0, 4, 6, 8, 10, 14}. In these
// weights the normalized E_r is the required E₄ᵃ E₆ᵇ.
fn split(weight: u32) -> (usize, u32) {
    let r = if weight % 12 == 2 { 14 } else { weight % 12 };
    (((weight - r) / 12) as usize, r)
}

// 691 E₄³ = 691 E₁₂ + 432000 Δ. When Δ is already available,
// only divisor sums and exact divisions by a single word remain.
fn e4_cube(delta: &QExpansion) -> Result<QExpansion> {
    let sigma = DirichletSeries::divisor_sigma(11, delta.through() as usize)?;
    let d = Int::from(691);
    QExpansion::tabulate(0, delta.through(), |n| {
        if n == 0 {
            return Rational::ONE;
        }
        let mut x = sigma.coefficients()[n as usize - 1].mul_u64(65520);
        x += delta.coefficients[n as usize].numerator().mul_u64(432000);
        Rational::from(x.div_exact(&d))
    })
}

// Compute E_r (E₄³)^(m-j) Δ^j without constructing the other rows.
// Remove q^j before multiplication to keep every intermediate truncated
// to the requested order and each constant coefficient equal to one.
pub(super) fn element(weight: u32, j: usize, through: usize) -> Result<QExpansion> {
    if weight == 12 {
        return QExpansion::discriminant(through);
    }
    if through < j {
        return QExpansion::new(0, vec![Rational::ZERO; through + 1]);
    }
    let (m, r) = split(weight);
    let order = through - j;
    let delta_power = super::jacobi_power(8 * j as i64, order)?;
    let mut f = QExpansion::new(0, delta_power.into_iter().map(Rational::from).collect())?;
    if r != 0 {
        f = f.mul(&QExpansion::eisenstein(r, order)?)?;
    }
    let mut power = m - j;
    if power > 0 {
        let mut base = e4_cube(&QExpansion::discriminant(order)?)?;
        loop {
            if power % 2 == 1 {
                f = f.mul(&base)?;
            }
            power >>= 1;
            if power == 0 {
                break;
            }
            base = base.mul(&base)?;
        }
    }
    let mut shifted = Vec::with_capacity(through + 1);
    shifted.resize(j, Rational::ZERO);
    shifted.extend(f.coefficients);
    QExpansion::new(0, shifted)
}

// With the leading power q^j removed, adjacent basis rows satisfy
// g_{j−1} = (q J) g_j, where J = E₄³/Δ is the modular invariant.
// Keep the full normalized precision at each step. The extra terms
// discarded from the stored q^j g_j are needed by subsequent rows.
fn rows_from_j(m: usize, r: u32, through: usize) -> Result<Vec<QExpansion>> {
    let mut ratio = QExpansion::j_invariant(through - 1)?;
    ratio.first = 0; // multiply by q
    let delta = super::jacobi_power(8 * m as i64, through)?;
    let mut row = QExpansion::new(0, delta.into_iter().map(Rational::from).collect())?;
    if r != 0 {
        row = row.mul(&QExpansion::eisenstein(r, through)?)?;
    }
    let mut remaining = MAX_LIMBS;
    let mut forms = Vec::with_capacity(m + 1);
    for j in (0..=m).rev() {
        let mut coefficients = Vec::with_capacity(through + 1);
        coefficients.resize(j, Rational::ZERO);
        coefficients.extend_from_slice(&row.coefficients[..=through - j]);
        for c in &coefficients {
            charge_rational(&mut remaining, c)?;
        }
        forms.push(QExpansion {
            first: 0,
            coefficients,
        });
        if j != 0 {
            row = row.mul(&ratio)?;
        }
    }
    forms.reverse();
    Ok(forms)
}

/// A basis for holomorphic modular forms on SL₂(ℤ) of a fixed weight.
///
/// The jth basis vector, indexed from zero, is E₄ᵃ E₆ᵇ Δʲ with
/// 4a + 6b + 12j = k and b either 0 or 1. Its first nonzero term is qʲ.
/// All columns except the first span the cusp forms. Odd weights and
/// weight two give the zero space.
///
/// See [`QExpansion`] for examples of decomposition and Hecke matrices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModularFormBasis {
    weight: u32,
    through: usize,
    forms: Vec<QExpansion>,
}

impl ModularFormBasis {
    /// Compute a basis through qᴺ. The bound N must be at least the
    /// largest leading exponent, i.e. dimension − 1. The weight is
    /// limited to 512 and N to 8192. The complete basis shares the
    /// limb budget of one [`QExpansion`].
    pub fn new(weight: u32, through: usize) -> Result<Self> {
        if weight > MAX_WEIGHT || through > 8192 {
            return Err(Error::ResourceLimit);
        }
        if weight == 2 || !weight.is_multiple_of(2) {
            return Ok(Self {
                weight,
                through,
                forms: Vec::new(),
            });
        }
        let (m, r) = split(weight);
        if through < m {
            return Err(Error::Domain);
        }
        // The J recurrence saves two products per row for large spaces.
        // At high orders in smaller weights, the coefficients of J are
        // much wider than those of E₄³ and Δ. Keep shorter slots there.
        if m >= 4 && through <= m.pow(3).min(4096) {
            let forms = rows_from_j(m, r, through)?;
            return Ok(Self {
                weight,
                through,
                forms,
            });
        }
        let seed = if r == 0 {
            let mut c = vec![Rational::ZERO; through + 1];
            c[0] = Rational::ONE;
            QExpansion::new(0, c)?
        } else {
            QExpansion::eisenstein(r, through)?
        };

        let mut remaining = MAX_LIMBS;
        let mut forms = Vec::with_capacity(m + 1);
        let charge = |remaining: &mut usize, form: &QExpansion| -> Result<()> {
            for c in form.coefficients() {
                charge_rational(remaining, c)?;
            }
            Ok(())
        };
        charge(&mut remaining, &seed)?;
        forms.push(seed);
        if m > 0 {
            // Generate E_r (E₄³)^i once per i. Reverse the rows and
            // multiply them in place by successive powers of Δ.
            let delta = QExpansion::discriminant(through)?;
            let cube = e4_cube(&delta)?;
            for i in 0..m {
                let next = if r == 0 && i == 0 {
                    cube.clone()
                } else {
                    forms[i].mul(&cube)?
                };
                charge(&mut remaining, &next)?;
                forms.push(next);
            }
            forms.reverse();
            let mut power = delta.clone();
            for (j, row) in forms.iter_mut().enumerate().skip(1) {
                if j > 1 {
                    power = power.mul(&delta)?.truncate(through as i32)?;
                }
                for c in row.coefficients() {
                    remaining += c.numerator().limbs().len() + c.denominator().limbs().len();
                }
                *row = if r == 0 && j == m {
                    power.clone()
                } else {
                    row.mul(&power)?
                };
                charge(&mut remaining, row)?;
            }
        }
        Ok(Self {
            weight,
            through,
            forms,
        })
    }

    /// Weight of this space.
    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// Largest exponent stored in each basis vector, inclusive.
    pub fn through(&self) -> usize {
        self.through
    }

    /// Dimension over the rationals.
    pub fn dimension(&self) -> usize {
        self.forms.len()
    }

    /// The basis forms in order of increasing vanishing at infinity.
    pub fn forms(&self) -> &[QExpansion] {
        &self.forms
    }

    /// Form a linear combination through the basis precision.
    /// The coordinate count must equal the dimension.
    pub fn compose(&self, coordinates: &[Rational]) -> Result<QExpansion> {
        if coordinates.len() != self.dimension() {
            return Err(Error::Domain);
        }
        let mut remaining = MAX_LIMBS;
        for c in coordinates {
            charge_rational(&mut remaining, c)?;
        }
        QExpansion::tabulate(0, self.through as i32, |n| {
            let mut x = Rational::ZERO;
            for (c, f) in coordinates.iter().zip(&self.forms).take(n as usize + 1) {
                x.addmul(c, &f.coefficients[n as usize]);
            }
            x
        })
    }

    /// Recover coordinates by triangular elimination. A nonzero principal
    /// part, insufficient precision, extra coefficients beyond the basis
    /// bound, or a mismatch at any known exponent gives [`Error::Domain`].
    /// Agreement of a finite prefix alone does not prove modularity.
    pub fn decompose(&self, f: &QExpansion) -> Result<Vec<Rational>> {
        if f.through() < 0
            || f.through() as usize > self.through
            || (f.through() as usize + 1) < self.dimension()
            || f.coefficients
                .iter()
                .take((-f.first).max(0) as usize)
                .any(|x| !x.is_zero())
        {
            return Err(Error::Domain);
        }
        let mut remaining = MAX_LIMBS;
        let mut coordinates = Vec::with_capacity(self.dimension());
        for n in 0..=f.through() {
            let mut x = f.coefficient(n).cloned().unwrap_or(Rational::ZERO);
            for (c, form) in coordinates.iter().zip(&self.forms) {
                x.submul(c, &form.coefficients[n as usize]);
            }
            if coordinates.len() < self.dimension() {
                charge_rational(&mut remaining, &x)?;
                coordinates.push(x);
            } else if !x.is_zero() {
                return Err(Error::Domain);
            }
        }
        Ok(coordinates)
    }

    /// Matrix of Tₘ, whose jth column gives the image of basis vector j.
    /// This needs coefficients through m times the largest leading
    /// exponent. The index is in 1..=65,536.
    pub fn hecke_matrix(&self, m: usize) -> Result<Matrix<Rational>> {
        hecke::index(m)?;
        if self.through / m + 1 < self.dimension() {
            return Err(Error::Domain);
        }
        let mut columns = Vec::with_capacity(self.dimension());
        for f in &self.forms {
            columns.push(self.decompose(&f.hecke(self.weight, m)?)?);
        }
        Ok(Matrix::from_rows(columns).transpose())
    }
}

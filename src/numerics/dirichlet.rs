//! Sine diagonalization of the five-point negative Laplacian.
use super::{
    gaussian::{cosine_nodes, working},
    optimize::check,
};
use crate::{
    Error, Float, FloatScratch, Int, Matrix, Result,
    RoundingMode::Nearest,
    fft::{DstI2Plan, Fft2Workspace},
};
use alloc::vec::Vec;
use core::mem::swap;

struct Axis {
    inverse_square: Float,
    eigenvalues: Vec<Float>,
}

impl Axis {
    fn new(n: usize, step: &Float, w: u64) -> Result<Self> {
        // The second-kind nodes are -cos(k pi/(n+1)), k=1,...,n.
        // The smallest 1-cos loses about 2 log2(n+1) bits.
        let bits = w + 8 + 2 * u64::from(usize::BITS - n.leading_zeros());
        if bits >= 1 << 30 {
            return Err(Error::ResourceLimit);
        }
        let one = Float::from_int(&Int::ONE, bits, Nearest);
        let square = step.checked_mul(step, bits, Nearest)?;
        let scale = one.checked_div(&square, bits, Nearest)?;
        let eigenvalues = cosine_nodes(n, bits, true)?
            .into_iter()
            .map(|node| (&one + node).ldexp(1).checked_mul(&scale, w, Nearest))
            .collect::<Result<_>>()?;
        Ok(Self {
            inverse_square: scale.checked_round(w, Nearest)?,
            eigenvalues,
        })
    }

    fn decay(&self, time: &Float, w: u64) -> Result<Vec<Float>> {
        let t = -time;
        self.eigenvalues
            .iter()
            .map(|v| v.checked_mul(&t, w, Nearest)?.checked_exp(w, Nearest))
            .collect()
    }
}

/// Solve −Δₕu = f on a rectangular grid with zero boundary values.
/// The input matrix holds only interior samples. Row and column spacings
/// are the distances between adjacent nodes along the corresponding axes.
/// See [`Dirichlet2Plan`] for repeated solves and nonzero boundaries.
pub fn poisson2(
    rhs: &Matrix<Float>,
    row_spacing: &Float,
    col_spacing: &Float,
    precision: u64,
) -> Result<Matrix<Float>> {
    Dirichlet2Plan::new(rhs.rows(), rhs.cols(), row_spacing, col_spacing, precision)?.solve(rhs)
}

/// Poisson, screened Poisson and heat equations on a uniform rectangular
/// grid with prescribed boundary values. The plan diagonalizes the
/// five-point negative Laplacian L = −Δₕ using a type-I sine transform
/// on each axis. The spacings may differ between axes.
///
/// An m × n matrix stores only the interior. The domain has lengths
/// (m+1) times the row spacing and (n+1) times the column spacing.
/// Each solve takes O(mn log(mn)) work and the plan takes O(m+n) storage.
/// Results approximate the **discrete** equations. To check spatial
/// discretization error, refine the grid independently of the precision.
///
/// ```
/// use puremp::{Dirichlet2Plan, Float, Matrix, RoundingMode::Nearest};
/// let f = |x| Float::from_f64(x, 112, Nearest);
/// let plan = Dirichlet2Plan::new(2, 2, &f(1.), &f(1.), 112)?;
/// // At each point two neighbors have value 1 and two have value 0.
/// let rhs = Matrix::filled(f(2.), 2, 2);
/// assert_eq!(plan.solve(&rhs)?, Matrix::filled(f(1.), 2, 2));
/// assert_eq!(plan.solve_shifted(&rhs, &f(2.))?, Matrix::filled(f(0.5), 2, 2));
/// # Ok::<(), puremp::Error>(())
/// ```
pub struct Dirichlet2Plan {
    transform: DstI2Plan,
    row: Axis,
    col: Axis,
    precision: u64,
}

enum Action<'a> {
    Solve(Option<&'a Float>),
    Heat(&'a Float),
}

impl Dirichlet2Plan {
    /// Prepare the discrete eigenvalues and transform phases. Dimensions
    /// and precision must be positive. Both spacings must be finite and
    /// positive. Invalid inputs give [`Error::Domain`]. Input exponents
    /// with magnitude at least 2⁵⁶ give [`Error::Overflow`].
    pub fn new(
        rows: usize,
        cols: usize,
        row_spacing: &Float,
        col_spacing: &Float,
        precision: u64,
    ) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(Error::Domain);
        }
        for h in [row_spacing, col_spacing] {
            check(h)?;
            if h.is_zero() || h.is_sign_negative() {
                return Err(Error::Domain);
            }
        }
        let w = working(
            rows.max(cols),
            precision,
            row_spacing.precision().max(col_spacing.precision()),
        )?;
        Ok(Self {
            transform: DstI2Plan::new(rows, cols, w)?,
            row: Axis::new(rows, row_spacing, w)?,
            col: Axis::new(cols, col_spacing, w)?,
            precision,
        })
    }

    /// Number of interior rows.
    pub fn rows(&self) -> usize {
        self.transform.rows()
    }
    /// Number of interior columns.
    pub fn cols(&self) -> usize {
        self.transform.cols()
    }
    /// Output precision in bits.
    pub fn precision(&self) -> u64 {
        self.precision
    }
    /// Allocate reusable transform storage for in-place solves.
    pub fn workspace(&self) -> Fft2Workspace {
        self.transform.workspace()
    }

    /// Solve Lu = f with zero boundary values.
    pub fn solve(&self, rhs: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.apply::<false>(rhs, Action::Solve(None))
    }

    /// Parallel [`Self::solve`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn solve_parallel(&self, rhs: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.apply::<true>(rhs, Action::Solve(None))
    }

    /// Overwrite the interior right-hand side with the solution of Lu = f.
    /// Shape and input validation errors leave the matrix unchanged.
    pub fn solve_in_place(&self, rhs: &mut Matrix<Float>, work: &mut Fft2Workspace) -> Result<()> {
        self.validate(rhs)?;
        self.run::<false>(rhs, Action::Solve(None), work)
    }

    /// Parallel [`Self::solve_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn solve_in_place_parallel(
        &self,
        rhs: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.validate(rhs)?;
        self.run::<true>(rhs, Action::Solve(None), work)
    }

    /// Solve (L + shift I)u = f with zero boundary values. The shift
    /// must be finite and nonnegative.
    pub fn solve_shifted(&self, rhs: &Matrix<Float>, shift: &Float) -> Result<Matrix<Float>> {
        self.apply::<false>(rhs, Action::Solve(Some(shift)))
    }

    /// Parallel [`Self::solve_shifted`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn solve_shifted_parallel(
        &self,
        rhs: &Matrix<Float>,
        shift: &Float,
    ) -> Result<Matrix<Float>> {
        self.apply::<true>(rhs, Action::Solve(Some(shift)))
    }

    /// Evolve u′ = −Lu for finite nonnegative time with zero boundary
    /// values. Uses exp(−time L) directly, without time stepping. For
    /// constant diffusivity multiply time by the diffusivity first.
    /// Unrepresentable decay factors can give [`Error::Overflow`].
    pub fn heat(&self, initial: &Matrix<Float>, time: &Float) -> Result<Matrix<Float>> {
        self.apply::<false>(initial, Action::Heat(time))
    }

    /// Parallel [`Self::heat`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn heat_parallel(&self, initial: &Matrix<Float>, time: &Float) -> Result<Matrix<Float>> {
        self.apply::<true>(initial, Action::Heat(time))
    }

    /// Solve Lu = f with prescribed values along all four sides.
    /// Top and bottom run from left to right with one entry per column.
    /// Left and right run from top to bottom with one entry per row.
    /// Omit the four corners, which do not enter the five-point stencil.
    pub fn solve_with_boundary(
        &self,
        rhs: &Matrix<Float>,
        top: &[Float],
        bottom: &[Float],
        left: &[Float],
        right: &[Float],
    ) -> Result<Matrix<Float>> {
        self.validate(rhs)?;
        let (m, n) = (self.rows(), self.cols());
        if top.len() != n || bottom.len() != n || left.len() != m || right.len() != m {
            return Err(Error::Domain);
        }
        for x in top.iter().chain(bottom).chain(left).chain(right) {
            check(x)?;
        }
        let w = self.transform.precision();
        let mut data = rhs.clone();
        // Sum all incoming boundary terms with the source in one
        // rounding. Opposite sides meet when a dimension is one, and
        // large terms can cancel around a much smaller source.
        let scales = [
            Float::from_int(&Int::ONE, w, Nearest),
            self.row.inverse_square.clone(),
            self.row.inverse_square.clone(),
            self.col.inverse_square.clone(),
            self.col.inverse_square.clone(),
        ];
        let mut adjust = |i: usize, j: usize| -> Result<()> {
            let term = |on_side: bool, x: &Float| if on_side { x.clone() } else { Float::zero(w) };
            let values = [
                rhs.get(i, j).clone(),
                term(i == 0, &top[j]),
                term(i == m - 1, &bottom[j]),
                term(j == 0, &left[i]),
                term(j == n - 1, &right[i]),
            ];
            data.set(i, j, Float::checked_dot(&values, &scales, w, Nearest)?);
            Ok(())
        };
        for j in 0..n {
            adjust(0, j)?;
            if m > 1 {
                adjust(m - 1, j)?;
            }
        }
        for i in 1..m - 1 {
            adjust(i, 0)?;
            if n > 1 {
                adjust(i, n - 1)?;
            }
        }
        self.run::<false>(&mut data, Action::Solve(None), &mut self.workspace())?;
        Ok(data)
    }

    fn validate(&self, data: &Matrix<Float>) -> Result<()> {
        if (data.rows(), data.cols()) != (self.rows(), self.cols()) {
            return Err(Error::Domain);
        }
        data.as_slice().iter().try_for_each(check)
    }

    fn apply<const PAR: bool>(
        &self,
        input: &Matrix<Float>,
        op: Action<'_>,
    ) -> Result<Matrix<Float>> {
        self.validate(input)?;
        if let Action::Solve(Some(x)) | Action::Heat(x) = op {
            check(x)?;
            if x.is_sign_negative() && !x.is_zero() {
                return Err(Error::Domain);
            }
        }
        let mut data = input.clone();
        self.run::<PAR>(&mut data, op, &mut self.workspace())?;
        Ok(data)
    }

    fn transform<const PAR: bool>(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
        inverse: bool,
    ) -> Result<()> {
        #[cfg(feature = "parallel")]
        if PAR {
            return if inverse {
                self.transform.idst_i2_in_place_parallel(data, work)
            } else {
                self.transform.dst_i2_in_place_parallel(data, work)
            };
        }
        if inverse {
            self.transform.idst_i2_in_place(data, work)
        } else {
            self.transform.dst_i2_in_place(data, work)
        }
    }

    fn run<const PAR: bool>(
        &self,
        data: &mut Matrix<Float>,
        op: Action<'_>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        if !matches!(op, Action::Heat(t) if t.is_zero()) {
            self.transform::<PAR>(data, work, false)?;
            self.filter(data, op)?;
            self.transform::<PAR>(data, work, true)?;
        }
        for y in data.as_mut_slice() {
            y.round_assign(self.precision, Nearest)?;
        }
        Ok(())
    }

    fn filter(&self, data: &mut Matrix<Float>, op: Action<'_>) -> Result<()> {
        let w = self.transform.precision();
        let mut scratch = FloatScratch::new();
        let mut temp = Float::zero(w);
        let mut factor = Float::zero(w);
        match op {
            Action::Solve(shift) => {
                for (row, a) in data
                    .as_mut_slice()
                    .chunks_exact_mut(self.cols())
                    .zip(&self.row.eigenvalues)
                {
                    for (v, b) in row.iter_mut().zip(&self.col.eigenvalues) {
                        scratch.add_into(&mut factor, a, b, Nearest)?;
                        if let Some(s) = shift {
                            scratch.add_into(&mut temp, &factor, s, Nearest)?;
                            swap(&mut factor, &mut temp);
                        }
                        scratch.div_into(&mut temp, v, &factor, Nearest)?;
                        swap(v, &mut temp);
                    }
                }
            }
            Action::Heat(t) => {
                // exp(-t (a+b)) separates, so only m+n exponentials are needed.
                let cols = self.col.decay(t, w)?;
                let rows = self.row.decay(t, w)?;
                for (row, a) in data.as_mut_slice().chunks_exact_mut(self.cols()).zip(&rows) {
                    for (v, b) in row.iter_mut().zip(&cols) {
                        scratch.mul_into(&mut factor, a, b, Nearest)?;
                        scratch.mul_into(&mut temp, v, &factor, Nearest)?;
                        swap(v, &mut temp);
                    }
                }
            }
        }
        Ok(())
    }
}

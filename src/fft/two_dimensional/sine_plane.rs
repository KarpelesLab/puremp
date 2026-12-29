//! Separable sine transforms on an interior rectangular grid.
use super::*;

/// Unscaled type-I sine transform along both matrix axes.
///
/// Each axis uses the interior points of [`dst_i`]. Implicit zeros on
/// all four boundaries are omitted from the input and output. The result
/// has the input shape, including empty dimensions. See [`DstI2Plan`] for
/// precision and error conventions.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, fft::DstI2Plan};
/// let f = |x| Float::from_f64(x, 96, Nearest);
/// let x = Matrix::new(1, 3, [1., 0., -1.].map(f).to_vec());
/// let plan = DstI2Plan::new(1, 3, 96)?;
/// let mut work = plan.workspace();
/// let mut y = plan.dst_i2(&x)?;
/// assert_eq!(y.get(0, 1), &f(2.));
/// plan.idst_i2_in_place(&mut y, &mut work)?;
/// assert_eq!(y, x);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn dst_i2(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    DstI2Plan::new(input.rows(), input.cols(), precision)?.dst_i2(input)
}

/// Inverts [`dst_i2`] with a normalized type-I sine transform along
/// each axis. Each pass uses the weighting and scaling of [`idst_i`].
pub fn idst_i2(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    DstI2Plan::new(input.rows(), input.cols(), precision)?.idst_i2(input)
}

/// Parallel [`dst_i2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn dst_i2_parallel(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    DstI2Plan::new_parallel(input.rows(), input.cols(), precision)?.dst_i2_parallel(input)
}

/// Parallel [`idst_i2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn idst_i2_parallel(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    DstI2Plan::new_parallel(input.rows(), input.cols(), precision)?.idst_i2_parallel(input)
}

/// Reusable two-dimensional sine transforms for a fixed matrix shape.
///
/// Each axis uses [`DstIPlan`]. Guard bits are retained between the row
/// and column transforms. A square matrix shares a single set of phases.
/// Precision, exponent and storage limits follow [`Fft2Plan`].
/// Nonfinite samples or an incorrect shape give [`Error::Domain`].
/// In-place methods validate the whole matrix before writing.
pub struct DstI2Plan(RealPlane<DstIPlan>);

impl DstI2Plan {
    /// Precomputes forward and inverse transforms for a `rows` by `cols` matrix.
    pub fn new(rows: usize, cols: usize, precision: u64) -> Result<Self> {
        Self::build::<false>(rows, cols, precision)
    }

    /// As [`Self::new`], with parallel setup of any Bluestein kernels.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(rows: usize, cols: usize, precision: u64) -> Result<Self> {
        Self::build::<true>(rows, cols, precision)
    }

    fn build<const PAR: bool>(rows: usize, cols: usize, precision: u64) -> Result<Self> {
        let (row, column) = axes(rows, cols, precision, |n, w| {
            DstIPlan::build_at::<PAR>(n, w, w)
        })?;
        Ok(Self(RealPlane {
            rows,
            cols,
            precision,
            row,
            column,
        }))
    }

    /// Number of rows in the input and output.
    pub fn rows(&self) -> usize {
        self.0.rows
    }

    /// Number of columns in the input and output.
    pub fn cols(&self) -> usize {
        self.0.cols
    }

    /// Output precision in bits per coefficient or sample.
    pub fn precision(&self) -> u64 {
        self.0.precision
    }

    /// Preallocates one set of serial line and column buffers.
    pub fn workspace(&self) -> Fft2Workspace {
        let scratch = self
            .0
            .row
            .workspace_len()
            .max(self.0.column().workspace_len());
        Fft2Workspace {
            workers: vec![Scratch {
                line: LineScratch {
                    fft: FftWorkspace {
                        buffer: Vec::with_capacity(scratch),
                    },
                    ..LineScratch::default()
                },
                real_column: Vec::with_capacity(self.0.column().len()),
            }],
        }
    }

    /// Forward transform as in [`dst_i2`].
    pub fn dst_i2(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.0.transform::<false>(input, false)
    }

    /// Normalized inverse as in [`idst_i2`].
    pub fn idst_i2(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.0.transform::<false>(input, true)
    }

    /// Forward transform using caller-owned storage.
    pub fn dst_i2_in_place(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.0.in_place::<false>(data, work, false)
    }

    /// Normalized inverse using caller-owned storage.
    pub fn idst_i2_in_place(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.0.in_place::<false>(data, work, true)
    }

    /// Parallel [`Self::dst_i2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dst_i2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.0.transform::<true>(input, false)
    }

    /// Parallel [`Self::idst_i2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idst_i2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.0.transform::<true>(input, true)
    }

    /// Parallel [`Self::dst_i2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dst_i2_in_place_parallel(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.0.in_place::<true>(data, work, false)
    }

    /// Parallel [`Self::idst_i2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idst_i2_in_place_parallel(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.0.in_place::<true>(data, work, true)
    }
}

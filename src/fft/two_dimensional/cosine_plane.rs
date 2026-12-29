//! Separable type-II cosine and sine transforms.
use super::*;

/// Computes the unscaled type-II cosine transform on both matrix axes.
///
/// For an m by n input the coefficient at `(u,v)` is the sum of
/// `x[j,k] cos(π (j+½) u/m) cos(π (k+½) v/n)` over j and k. The
/// result has the input shape. Its first entry is the sum of all samples.
/// Either dimension may be zero. See [`Dct2Plan`] for precision and errors.
///
/// ```
/// use puremp::{Float, Matrix, RoundingMode::Nearest, fft::{dct2,idct2}};
/// let x = Matrix::filled(Float::from_f64(3., 96, Nearest), 2, 4);
/// let coeffs = dct2(&x, 96)?;
/// assert_eq!(coeffs.get(0, 0).to_f64(), 24.);
/// assert!(coeffs.as_slice()[1..].iter().all(Float::is_zero));
/// assert_eq!(idct2(&coeffs, 96)?, x);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn dct2(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    Dct2Plan::new(input.rows(), input.cols(), precision)?.dct2(input)
}

/// Inverts [`dct2`] with a normalized type-III cosine transform along
/// each axis. Each pass uses the weighting and scaling of [`idct`].
pub fn idct2(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    Dct2Plan::new(input.rows(), input.cols(), precision)?.idct2(input)
}

/// Parallel [`dct2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn dct2_parallel(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    Dct2Plan::new_parallel(input.rows(), input.cols(), precision)?.dct2_parallel(input)
}

/// Parallel [`idct2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn idct2_parallel(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    Dct2Plan::new_parallel(input.rows(), input.cols(), precision)?.idct2_parallel(input)
}

/// Unscaled type-II sine transform on both matrix axes, using the
/// midpoint basis of [`dst_ii`]. Output shape and validation follow
/// [`dct2`]. Repeated calls can share a [`Dct2Plan`].
pub fn dst_ii2(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    Dct2Plan::new(input.rows(), input.cols(), precision)?.dst_ii2(input)
}

/// Inverts [`dst_ii2`] with the normalized type-III weights of [`idst_ii`]
/// along each axis.
pub fn idst_ii2(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    Dct2Plan::new(input.rows(), input.cols(), precision)?.idst_ii2(input)
}

/// Parallel [`dst_ii2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn dst_ii2_parallel(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    Dct2Plan::new_parallel(input.rows(), input.cols(), precision)?.dst_ii2_parallel(input)
}

/// Parallel [`idst_ii2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn idst_ii2_parallel(input: &Matrix<Float>, precision: u64) -> Result<Matrix<Float>> {
    Dct2Plan::new_parallel(input.rows(), input.cols(), precision)?.idst_ii2_parallel(input)
}

// Borrow the same phases and per-worker storage as the cosine transform.
struct SineLine<'a>(&'a DctPlan);

impl RealAxis for SineLine<'_> {
    fn apply_line<const PAR: bool>(
        &self,
        source: Option<&[Float]>,
        output: &mut [Float],
        scratch: &mut LineScratch,
        inverse: bool,
    ) {
        self.0.apply::<PAR, true>(source, output, scratch, inverse);
    }
}

/// Reusable type-II cosine and sine transforms for a fixed matrix shape.
///
/// Each axis uses [`DctPlan`]. Guard bits are retained between the row
/// and column transforms. A square matrix shares a single set of phases.
/// Precision, exponent and storage limits follow [`Fft2Plan`].
/// Nonfinite samples or an incorrect shape give [`Error::Domain`].
/// In-place methods validate the whole matrix before writing.
pub struct Dct2Plan(RealPlane<DctPlan>);

impl Dct2Plan {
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
            DctPlan::build_at::<PAR>(n, w, w)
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

    /// Preallocates line buffers for serial transforms. A workspace can
    /// also be reused across shapes or with [`Fft2Plan`].
    pub fn workspace(&self) -> Fft2Workspace {
        let width = self.0.row.len().max(self.0.column().len());
        let scratch = self.0.row.scratch_len().max(self.0.column().scratch_len());
        Fft2Workspace {
            workers: vec![Scratch {
                line: LineScratch {
                    fft: FftWorkspace {
                        buffer: Vec::with_capacity(scratch),
                    },
                    column: Vec::with_capacity(width),
                    samples: Vec::with_capacity(width),
                },
                real_column: Vec::with_capacity(self.0.column().len()),
            }],
        }
    }

    /// Forward transform as in [`dct2`].
    pub fn dct2(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.0.transform::<false>(input, false)
    }

    /// Normalized inverse as in [`idct2`].
    pub fn idct2(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.0.transform::<false>(input, true)
    }

    /// Forward transform using caller-owned storage.
    pub fn dct2_in_place(&self, data: &mut Matrix<Float>, work: &mut Fft2Workspace) -> Result<()> {
        self.0.in_place::<false>(data, work, false)
    }

    /// Normalized inverse using caller-owned storage.
    pub fn idct2_in_place(&self, data: &mut Matrix<Float>, work: &mut Fft2Workspace) -> Result<()> {
        self.0.in_place::<false>(data, work, true)
    }

    /// Parallel [`Self::dct2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dct2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.0.transform::<true>(input, false)
    }

    /// Parallel [`Self::idct2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idct2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.0.transform::<true>(input, true)
    }

    /// Parallel [`Self::dct2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dct2_in_place_parallel(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.0.in_place::<true>(data, work, false)
    }

    /// Parallel [`Self::idct2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idct2_in_place_parallel(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.0.in_place::<true>(data, work, true)
    }

    fn sine(&self) -> RealPlane<SineLine<'_>> {
        RealPlane {
            rows: self.rows(),
            cols: self.cols(),
            precision: self.precision(),
            row: SineLine(&self.0.row),
            column: self.0.column.as_ref().map(SineLine),
        }
    }

    /// Forward transform as in [`dst_ii2`].
    pub fn dst_ii2(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.sine().transform::<false>(input, false)
    }

    /// Normalized inverse as in [`idst_ii2`].
    pub fn idst_ii2(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.sine().transform::<false>(input, true)
    }

    /// Forward transform using caller-owned storage.
    pub fn dst_ii2_in_place(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.sine().in_place::<false>(data, work, false)
    }

    /// Normalized inverse using caller-owned storage.
    pub fn idst_ii2_in_place(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.sine().in_place::<false>(data, work, true)
    }

    /// Parallel [`Self::dst_ii2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dst_ii2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.sine().transform::<true>(input, false)
    }

    /// Parallel [`Self::idst_ii2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idst_ii2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.sine().transform::<true>(input, true)
    }

    /// Parallel [`Self::dst_ii2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dst_ii2_in_place_parallel(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.sine().in_place::<true>(data, work, false)
    }

    /// Parallel [`Self::idst_ii2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idst_ii2_in_place_parallel(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.sine().in_place::<true>(data, work, true)
    }
}

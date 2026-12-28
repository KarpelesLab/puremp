//! Separable real cosine transforms.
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

/// Reusable two-dimensional cosine transforms for a fixed matrix shape.
///
/// Each axis uses [`DctPlan`]. Guard bits are retained between the row
/// and column transforms. A square matrix shares a single set of phases.
/// Precision, exponent and storage limits follow [`Fft2Plan`].
/// Nonfinite samples or an incorrect shape give [`Error::Domain`].
/// In-place methods validate the whole matrix before writing.
pub struct Dct2Plan {
    rows: usize,
    cols: usize,
    precision: u64,
    row: DctPlan,
    column: Option<DctPlan>,
}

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
        Ok(Self {
            rows,
            cols,
            precision,
            row,
            column,
        })
    }

    /// Number of rows in the input and output.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns in the input and output.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Output precision in bits per coefficient or sample.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    fn column(&self) -> &DctPlan {
        self.column.as_ref().unwrap_or(&self.row)
    }

    /// Preallocates line buffers for serial transforms. A workspace can
    /// also be reused across shapes or with [`Fft2Plan`].
    pub fn workspace(&self) -> Fft2Workspace {
        let width = self.row.len().max(self.column().len());
        let scratch = self.row.scratch_len().max(self.column().scratch_len());
        Fft2Workspace {
            workers: vec![Scratch {
                line: LineScratch {
                    fft: FftWorkspace {
                        buffer: Vec::with_capacity(scratch),
                    },
                    column: Vec::with_capacity(width),
                    samples: Vec::with_capacity(width),
                },
                real_column: Vec::with_capacity(self.column().len()),
            }],
        }
    }

    /// Forward transform as in [`dct2`].
    pub fn dct2(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.transform::<false>(input, false)
    }

    /// Normalized inverse as in [`idct2`].
    pub fn idct2(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.transform::<false>(input, true)
    }

    /// Forward transform using caller-owned storage.
    pub fn dct2_in_place(&self, data: &mut Matrix<Float>, work: &mut Fft2Workspace) -> Result<()> {
        self.in_place::<false>(data, work, false)
    }

    /// Normalized inverse using caller-owned storage.
    pub fn idct2_in_place(&self, data: &mut Matrix<Float>, work: &mut Fft2Workspace) -> Result<()> {
        self.in_place::<false>(data, work, true)
    }

    /// Parallel [`Self::dct2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dct2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.transform::<true>(input, false)
    }

    /// Parallel [`Self::idct2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idct2_parallel(&self, input: &Matrix<Float>) -> Result<Matrix<Float>> {
        self.transform::<true>(input, true)
    }

    /// Parallel [`Self::dct2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn dct2_in_place_parallel(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.in_place::<true>(data, work, false)
    }

    /// Parallel [`Self::idct2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn idct2_in_place_parallel(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.in_place::<true>(data, work, true)
    }

    fn check(&self, input: &Matrix<Float>) -> Result<()> {
        if input.rows() != self.rows || input.cols() != self.cols {
            return Err(Error::Domain);
        }
        validate_values(input.as_slice().iter())
    }

    fn transform<const PAR: bool>(
        &self,
        input: &Matrix<Float>,
        inverse: bool,
    ) -> Result<Matrix<Float>> {
        self.check(input)?;
        let mut data = Matrix::filled(Float::zero(self.precision), self.rows, self.cols);
        self.execute::<PAR>(
            Some(input.as_slice()),
            data.as_mut_slice(),
            &mut Fft2Workspace::new(),
            inverse,
        );
        Ok(data)
    }

    fn in_place<const PAR: bool>(
        &self,
        data: &mut Matrix<Float>,
        work: &mut Fft2Workspace,
        inverse: bool,
    ) -> Result<()> {
        self.check(data)?;
        self.execute::<PAR>(None, data.as_mut_slice(), work, inverse);
        Ok(())
    }

    fn execute<const PAR: bool>(
        &self,
        source: Option<&[Float]>,
        data: &mut [Float],
        work: &mut Fft2Workspace,
        inverse: bool,
    ) {
        if data.is_empty() {
            return;
        }
        let workers = work.active::<PAR>(self.rows, self.cols);
        if self.rows == 1 || self.cols == 1 {
            let plan = if self.rows == 1 {
                &self.row
            } else {
                self.column()
            };
            plan.apply::<PAR>(source, data, &mut workers[0].line, inverse);
        } else {
            each_row(data, self.cols, workers, |i, row, s| {
                let input = source.map(|x| &x[i * self.cols..(i + 1) * self.cols]);
                self.row.apply::<false>(input, row, &mut s.line, inverse);
            });
            column_groups(
                data,
                self.cols,
                workers,
                |k| k,
                |range, strip, s| {
                    let column = &mut s.real_column;
                    column.resize(self.rows, Float::zero(self.row.precision()));
                    for j in 0..range.len() {
                        exchange(strip, j, column);
                        self.column()
                            .apply::<false>(None, column, &mut s.line, inverse);
                        exchange(strip, j, column);
                    }
                },
            );
        }
        for x in data {
            x.round_assign(self.precision, Nearest).unwrap();
        }
    }
}

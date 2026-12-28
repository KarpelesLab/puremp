//! Separable complex transforms of dense rectangular matrices.
use super::*;
use crate::Matrix;
use core::mem::swap;

/// Computes the two-dimensional Fourier transform of a complex matrix.
///
/// For an m by n input, output `(u, v)` is the sum of
/// `x[j,k] exp(−2πi (ju/m + kv/n))` over all rows j and columns k.
/// The result has the input shape with the DC bin at `(0, 0)`. Either
/// dimension can be zero. See [`Fft2Plan`] for precision and errors.
///
/// ```
/// use puremp::{Complex, Float, Matrix, RoundingMode::Nearest, fft::{fft2, ifft2}};
/// let z = |x| Complex::new(Float::from_f64(x, 96, Nearest), Float::zero(96));
/// let x = Matrix::new(2, 2, [1., 2., 3., 4.].map(z).to_vec());
/// let bins = fft2(&x, 96)?;
/// assert_eq!(bins.get(0, 0), &z(10.));
/// assert_eq!(bins.get(1, 0), &z(-4.));
/// assert_eq!(ifft2(&bins, 96)?, x);
/// # Ok::<(), puremp::Error>(())
/// ```
pub fn fft2(input: &Matrix<C>, precision: u64) -> Result<Matrix<C>> {
    Fft2Plan::new(input.rows(), input.cols(), precision)?.fft2(input)
}

/// Inverts [`fft2`], using positive exponents and dividing by the
/// total entry count once after both axis transforms.
pub fn ifft2(input: &Matrix<C>, precision: u64) -> Result<Matrix<C>> {
    Fft2Plan::new(input.rows(), input.cols(), precision)?.ifft2(input)
}

/// Parallel [`fft2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn fft2_parallel(input: &Matrix<C>, precision: u64) -> Result<Matrix<C>> {
    Fft2Plan::new_parallel(input.rows(), input.cols(), precision)?.fft2_parallel(input)
}

/// Parallel [`ifft2`] with identical rounding.
#[cfg(feature = "parallel")]
pub fn ifft2_parallel(input: &Matrix<C>, precision: u64) -> Result<Matrix<C>> {
    Fft2Plan::new_parallel(input.rows(), input.cols(), precision)?.ifft2_parallel(input)
}

#[derive(Default)]
struct Scratch {
    fft: FftWorkspace,
    column: Vec<C>,
}

/// Reusable scratch storage for [`Fft2Plan`]. Holds a column and
/// one-dimensional transform workspace for each active worker.
/// Retains its buffers across changes of shape and worker count.
#[derive(Default)]
pub struct Fft2Workspace {
    workers: Vec<Scratch>,
}

impl Fft2Workspace {
    /// Starts empty and grows on demand.
    pub const fn new() -> Self {
        Self {
            workers: Vec::new(),
        }
    }

    /// Total capacity of the retained complex buffers, in entries.
    pub fn capacity(&self) -> usize {
        self.workers
            .iter()
            .map(|s| s.fft.capacity() + s.column.capacity())
            .sum()
    }
}

/// A reusable two-dimensional Fourier transform for a fixed matrix shape.
///
/// Each axis uses the algorithm of [`FftPlan`]. A square matrix shares
/// one plan between both axes. Guard bits are retained between the row
/// and column passes. Only the final entries round to the requested
/// precision. The arithmetic cost is O(mn log(mn)) for m rows and n
/// columns. Serial scratch space is O(m + n).
///
/// Precision, exponent and finite-input requirements follow [`super::fft`].
/// An unrepresentable matrix size gives [`Error::Overflow`]. A shape
/// mismatch gives [`Error::Domain`]. The in-place methods validate the
/// entire input before changing any entries.
pub struct Fft2Plan {
    rows: usize,
    cols: usize,
    precision: u64,
    row: FftPlan,
    column: Option<FftPlan>,
}

impl Fft2Plan {
    /// Precomputes the transforms for a `rows` by `cols` matrix.
    pub fn new(rows: usize, cols: usize, precision: u64) -> Result<Self> {
        Self::build::<false>(rows, cols, precision)
    }

    /// As [`Self::new`], with parallel setup of any Bluestein kernels.
    #[cfg(feature = "parallel")]
    pub fn new_parallel(rows: usize, cols: usize, precision: u64) -> Result<Self> {
        Self::build::<true>(rows, cols, precision)
    }

    fn build<const PAR: bool>(rows: usize, cols: usize, precision: u64) -> Result<Self> {
        let size = rows.checked_mul(cols).ok_or(Error::Overflow)?;
        if size > isize::MAX as usize / core::mem::size_of::<C>() {
            return Err(Error::Overflow);
        }
        let w = working_precision(precision, size)?;
        let row = FftPlan::build_at::<PAR>(if size == 0 { 0 } else { cols }, w, w)?;
        let column = if size == 0 || rows == cols {
            None
        } else {
            Some(FftPlan::build_at::<PAR>(rows, w, w)?)
        };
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

    /// Output precision in bits per component.
    pub fn precision(&self) -> u64 {
        self.precision
    }

    fn column(&self) -> &FftPlan {
        self.column.as_ref().unwrap_or(&self.row)
    }

    fn lengths(&self) -> (usize, usize) {
        let column = if self.rows > 1 && self.cols > 1 {
            self.rows
        } else {
            0
        };
        let fft = self.row.workspace_len().max(self.column().workspace_len());
        (column, fft)
    }

    /// Temporary complex entries required for serial in-place execution.
    pub fn workspace_len(&self) -> usize {
        let (column, fft) = self.lengths();
        column + fft
    }

    /// Creates scratch space sized for one worker. Parallel execution
    /// adds scratch space for the other workers as needed.
    pub fn workspace(&self) -> Fft2Workspace {
        let (column, fft) = self.lengths();
        Fft2Workspace {
            workers: vec![Scratch {
                fft: FftWorkspace {
                    buffer: Vec::with_capacity(fft),
                },
                column: Vec::with_capacity(column),
            }],
        }
    }

    /// Forward transform as in [`fft2`].
    pub fn fft2(&self, input: &Matrix<C>) -> Result<Matrix<C>> {
        self.transform::<false>(input, false)
    }

    /// Normalized inverse as in [`ifft2`].
    pub fn ifft2(&self, input: &Matrix<C>) -> Result<Matrix<C>> {
        self.transform::<false>(input, true)
    }

    /// Forward transform using caller-owned storage.
    pub fn fft2_in_place(&self, data: &mut Matrix<C>, work: &mut Fft2Workspace) -> Result<()> {
        self.in_place::<false>(data, work, false)
    }

    /// Normalized inverse using caller-owned storage.
    pub fn ifft2_in_place(&self, data: &mut Matrix<C>, work: &mut Fft2Workspace) -> Result<()> {
        self.in_place::<false>(data, work, true)
    }

    /// Parallel [`Self::fft2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn fft2_parallel(&self, input: &Matrix<C>) -> Result<Matrix<C>> {
        self.transform::<true>(input, false)
    }

    /// Parallel [`Self::ifft2`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn ifft2_parallel(&self, input: &Matrix<C>) -> Result<Matrix<C>> {
        self.transform::<true>(input, true)
    }

    /// Parallel [`Self::fft2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn fft2_in_place_parallel(
        &self,
        data: &mut Matrix<C>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.in_place::<true>(data, work, false)
    }

    /// Parallel [`Self::ifft2_in_place`] with identical rounding.
    #[cfg(feature = "parallel")]
    pub fn ifft2_in_place_parallel(
        &self,
        data: &mut Matrix<C>,
        work: &mut Fft2Workspace,
    ) -> Result<()> {
        self.in_place::<true>(data, work, true)
    }

    fn check(&self, input: &Matrix<C>) -> Result<()> {
        if input.rows() != self.rows || input.cols() != self.cols {
            return Err(Error::Domain);
        }
        validate(input.as_slice())
    }

    fn transform<const PAR: bool>(&self, input: &Matrix<C>, inverse: bool) -> Result<Matrix<C>> {
        self.check(input)?;
        let mut data: Vec<_> = input
            .as_slice()
            .iter()
            .map(|z| self.row.prepare(z, inverse))
            .collect();
        self.execute::<PAR>(&mut data, &mut self.workspace(), inverse);
        Ok(Matrix::new(self.rows, self.cols, data))
    }

    fn in_place<const PAR: bool>(
        &self,
        input: &mut Matrix<C>,
        work: &mut Fft2Workspace,
        inverse: bool,
    ) -> Result<()> {
        self.check(input)?;
        for z in input.as_mut_slice() {
            *z = self.row.prepare(z, inverse);
        }
        self.execute::<PAR>(input.as_mut_slice(), work, inverse);
        Ok(())
    }

    fn execute<const PAR: bool>(&self, data: &mut [C], work: &mut Fft2Workspace, inverse: bool) {
        if data.is_empty() {
            return;
        }
        #[cfg(feature = "parallel")]
        let jobs = if PAR {
            crate::parallel::workers(data.len(), 256).min(self.rows.min(self.cols))
        } else {
            1
        };
        #[cfg(not(feature = "parallel"))]
        let jobs = 1;
        if work.workers.len() < jobs {
            work.workers.resize_with(jobs, Scratch::default);
        }
        let s = &mut work.workers[0];
        if self.rows == 1 || self.cols == 1 {
            let axis = if self.rows == 1 {
                &self.row
            } else {
                self.column()
            };
            axis.execute::<PAR>(data, &mut s.fft, false);
        } else if jobs == 1 {
            self.transform_rows(data, s);
            self.transform_columns(self.cols, s, |j, col| {
                for (row, x) in data.chunks_exact_mut(self.cols).zip(col) {
                    swap(&mut row[j], x);
                }
            });
        } else {
            #[cfg(feature = "parallel")]
            self.parallel(data, &mut work.workers[..jobs]);
        }

        if inverse {
            finish_inverse::<PAR>(data, self.row.working);
        }
        for z in data {
            round_output(z, self.precision);
        }
    }

    fn transform_rows(&self, data: &mut [C], work: &mut Scratch) {
        for row in data.chunks_exact_mut(self.cols) {
            self.row.execute::<false>(row, &mut work.fft, false);
        }
    }

    // Move one column at a time into contiguous storage, then scatter
    // it back with the same swaps. No matrix-sized transpose is needed.
    fn transform_columns(
        &self,
        cols: usize,
        work: &mut Scratch,
        mut exchange: impl FnMut(usize, &mut [C]),
    ) {
        work.column.resize(self.rows, zero(self.row.working));
        for j in 0..cols {
            exchange(j, &mut work.column);
            self.column()
                .execute::<false>(&mut work.column, &mut work.fft, false);
            exchange(j, &mut work.column);
        }
    }

    #[cfg(feature = "parallel")]
    fn parallel(&self, data: &mut [C], workers: &mut [Scratch]) {
        let jobs = workers.len();
        let rows = self.rows.div_ceil(jobs);
        let mut parts = data
            .chunks_mut(rows * self.cols)
            .zip(workers.iter_mut())
            .collect::<Vec<_>>();
        crate::parallel::for_each_chunk_mut(&mut parts, 1, |_, tasks| {
            let (part, work) = &mut tasks[0];
            self.transform_rows(part, work);
        });

        // Each worker owns disjoint column ranges across all rows.
        let width = self.cols.div_ceil(jobs);
        let mut strips = workers
            .iter_mut()
            .take(self.cols.div_ceil(width))
            .map(|work| (work, Vec::with_capacity(self.rows)))
            .collect::<Vec<_>>();
        for row in data.chunks_exact_mut(self.cols) {
            for (chunk, (_, strip)) in row.chunks_mut(width).zip(&mut strips) {
                strip.push(chunk);
            }
        }
        crate::parallel::for_each_chunk_mut(&mut strips, 1, |_, tasks| {
            let (work, strip) = &mut tasks[0];
            self.transform_columns(strip[0].len(), work, |j, col| {
                for (row, x) in strip.iter_mut().zip(col) {
                    swap(&mut row[j], x);
                }
            });
        });
    }
}

//! Separable transforms of dense rectangular matrices.
use super::*;
use crate::Matrix;
use core::{mem::swap, ops::Range};

mod sine_plane;
pub use sine_plane::{DstI2Plan, dst_i2, idst_i2};
#[cfg(feature = "parallel")]
pub use sine_plane::{dst_i2_parallel, idst_i2_parallel};

mod cosine_plane;
pub use cosine_plane::{Dct2Plan, dct2, dst_ii2, idct2, idst_ii2};
#[cfg(feature = "parallel")]
pub use cosine_plane::{dct2_parallel, dst_ii2_parallel, idct2_parallel, idst_ii2_parallel};

mod real_plane;
pub use real_plane::{irfft2, rfft2};
#[cfg(feature = "parallel")]
pub use real_plane::{irfft2_parallel, rfft2_parallel};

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
    line: LineScratch,
    real_column: Vec<Float>,
}

/// Reusable scratch storage for [`Fft2Plan`], [`Dct2Plan`] and [`DstI2Plan`]. Holds line buffers and
/// a one-dimensional transform workspace for each active worker.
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
    /// Excludes the separate real sample buffers counted by [`Self::real_capacity`].
    pub fn capacity(&self) -> usize {
        self.workers
            .iter()
            .map(|s| s.line.fft.capacity() + s.line.column.capacity())
            .sum()
    }

    /// Total capacity of the retained real sample buffers, in entries.
    pub fn real_capacity(&self) -> usize {
        self.workers
            .iter()
            .map(|s| s.line.samples.capacity() + s.real_column.capacity())
            .sum()
    }
}

// Use a common working precision for both axes. Empty matrices need no
// roots, even if the other dimension is very large.
fn axes<T>(
    rows: usize,
    cols: usize,
    precision: u64,
    build: impl Fn(usize, u64) -> Result<T>,
) -> Result<(T, Option<T>)> {
    let size = rows.checked_mul(cols).ok_or(Error::Overflow)?;
    if size > isize::MAX as usize / core::mem::size_of::<C>() {
        return Err(Error::Overflow);
    }
    let w = working_precision(precision, size)?;
    let row = build(if size == 0 { 0 } else { cols }, w)?;
    let column = if size == 0 || rows == cols {
        None
    } else {
        Some(build(rows, w)?)
    };
    Ok((row, column))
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
        let (row, column) = axes(rows, cols, precision, |n, w| {
            FftPlan::build_at::<PAR>(n, w, w)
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

    /// Temporary complex entries required for serial complex in-place
    /// execution. Real transforms may grow the line buffers on demand.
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
                line: LineScratch {
                    fft: FftWorkspace {
                        buffer: Vec::with_capacity(fft),
                    },
                    column: Vec::with_capacity(column),
                    samples: Vec::new(),
                },
                real_column: Vec::new(),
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
        let workers = work.active::<PAR>(self.rows, self.cols);
        if self.rows == 1 || self.cols == 1 {
            let axis = if self.rows == 1 {
                &self.row
            } else {
                self.column()
            };
            axis.execute::<PAR>(data, &mut workers[0].line.fft, false);
        } else {
            each_row(data, self.cols, workers, |_, row, s| {
                self.row.execute::<false>(row, &mut s.line.fft, false);
            });
            self.forward_columns(data, self.cols, workers);
        }
        if inverse {
            finish_inverse::<PAR>(data, self.row.working);
        }
        for z in data {
            round_output(z, self.precision);
        }
    }

    // Move one column at a time into contiguous storage, then scatter
    // it back with the same swaps. Applies to full or half spectra.
    fn forward_columns(&self, data: &mut [C], cols: usize, workers: &mut [Scratch]) {
        if self.rows == 1 {
            return;
        }
        column_groups(
            data,
            cols,
            workers,
            |k| k,
            |range, strip, s| {
                s.line.column.resize(self.rows, zero(self.row.working));
                for j in 0..range.len() {
                    exchange(strip, j, &mut s.line.column);
                    self.column()
                        .execute::<false>(&mut s.line.column, &mut s.line.fft, false);
                    exchange(strip, j, &mut s.line.column);
                }
            },
        );
    }
}

impl Fft2Workspace {
    fn active<const PAR: bool>(&mut self, rows: usize, cols: usize) -> &mut [Scratch] {
        debug_assert!(rows > 0 && cols > 0);
        #[cfg(feature = "parallel")]
        let jobs = if PAR {
            crate::parallel::workers(rows * cols, 256).min(rows.min(cols))
        } else {
            1
        };
        #[cfg(not(feature = "parallel"))]
        let jobs = 1;
        if self.workers.len() < jobs {
            self.workers.resize_with(jobs, Scratch::default);
        }
        &mut self.workers[..jobs]
    }
}

fn exchange<T>(rows: &mut [&mut [T]], j: usize, column: &mut [T]) {
    for (row, entry) in rows.iter_mut().zip(column) {
        swap(&mut row[j], entry);
    }
}

fn each_row<T: Send>(
    data: &mut [T],
    cols: usize,
    workers: &mut [Scratch],
    f: impl Fn(usize, &mut [T], &mut Scratch) + Sync,
) {
    let run = |start: usize, part: &mut [T], s: &mut Scratch| {
        for (index, row) in (start..).zip(part.chunks_exact_mut(cols)) {
            f(index, row, s);
        }
    };
    #[cfg(feature = "parallel")]
    if workers.len() > 1 {
        let rows = (data.len() / cols).div_ceil(workers.len());
        let mut parts = data
            .chunks_mut(rows * cols)
            .zip(workers)
            .collect::<Vec<_>>();
        crate::parallel::for_each_chunk_mut(&mut parts, 1, |i, tasks| {
            let (part, s) = &mut tasks[0];
            run(i * rows, part, s);
        });
        return;
    }
    run(0, data, &mut workers[0]);
}

// Split disjoint ranges of logical columns across workers. In a packed
// real inverse a logical column can occupy one or two real entries.
fn column_groups<T: Send>(
    data: &mut [T],
    cols: usize,
    workers: &mut [Scratch],
    offset: impl Fn(usize) -> usize,
    f: impl Fn(Range<usize>, &mut [&mut [T]], &mut Scratch) + Sync,
) {
    let width = offset(cols);
    #[cfg(feature = "parallel")]
    if workers.len() > 1 {
        let size = cols.div_ceil(workers.len());
        let mut strips = (0..cols)
            .step_by(size)
            .zip(workers)
            .map(|(start, s)| {
                (
                    start..(start + size).min(cols),
                    Vec::with_capacity(data.len() / width),
                    s,
                )
            })
            .collect::<Vec<_>>();
        for row in data.chunks_exact_mut(width) {
            let mut rest = row;
            for (range, strip, _) in &mut strips {
                let (chunk, tail) = rest.split_at_mut(offset(range.end) - offset(range.start));
                strip.push(chunk);
                rest = tail;
            }
        }
        crate::parallel::for_each_chunk_mut(&mut strips, 1, |_, tasks| {
            let (range, strip, s) = &mut tasks[0];
            f(range.clone(), strip, s);
        });
        return;
    }
    let mut rows = data.chunks_exact_mut(width).collect::<Vec<_>>();
    f(0..cols, &mut rows, &mut workers[0]);
}

// Sine and cosine transforms share validation, guarded axis passes,
// parallel scheduling and column storage.
trait RealAxis: Sync {
    fn apply_line<const PAR: bool>(
        &self,
        source: Option<&[Float]>,
        output: &mut [Float],
        scratch: &mut LineScratch,
        inverse: bool,
    );
}

impl RealAxis for DctPlan {
    fn apply_line<const PAR: bool>(
        &self,
        source: Option<&[Float]>,
        output: &mut [Float],
        scratch: &mut LineScratch,
        inverse: bool,
    ) {
        self.apply::<PAR, false>(source, output, scratch, inverse);
    }
}

impl RealAxis for DstIPlan {
    fn apply_line<const PAR: bool>(
        &self,
        source: Option<&[Float]>,
        output: &mut [Float],
        scratch: &mut LineScratch,
        inverse: bool,
    ) {
        self.apply::<PAR>(source, output, &mut scratch.fft, inverse);
    }
}

struct RealPlane<T> {
    rows: usize,
    cols: usize,
    precision: u64,
    row: T,
    column: Option<T>,
}

impl<T: RealAxis> RealPlane<T> {
    fn column(&self) -> &T {
        self.column.as_ref().unwrap_or(&self.row)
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
        let mut data = Matrix::zeros_with_precision(self.rows, self.cols, self.precision);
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
            plan.apply_line::<PAR>(source, data, &mut workers[0].line, inverse);
        } else {
            each_row(data, self.cols, workers, |i, row, s| {
                let input = source.map(|x| &x[i * self.cols..(i + 1) * self.cols]);
                self.row
                    .apply_line::<false>(input, row, &mut s.line, inverse);
            });
            column_groups(
                data,
                self.cols,
                workers,
                |k| k,
                |range, strip, s| {
                    let column = &mut s.real_column;
                    column.resize(self.rows, Float::zero(self.precision));
                    for j in 0..range.len() {
                        exchange(strip, j, column);
                        self.column()
                            .apply_line::<false>(None, column, &mut s.line, inverse);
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

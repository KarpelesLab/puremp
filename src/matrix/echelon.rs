//! Fraction-free elimination over the rationals, with row and column gaps.
use super::Matrix;
use crate::{Int, Rational as Q};
use alloc::{vec, vec::Vec};

struct Echelon {
    data: Matrix<Int>,
    pivots: Vec<usize>,
}

impl Echelon {
    // Clear denominators row by row in [A | B]. When B is omitted,
    // append the requested number of columns from the identity.
    fn new(a: &Matrix<Q>, extra: usize, rhs: Option<&[Q]>) -> Self {
        Self::eliminate(a, extra, rhs, None)
    }

    fn eliminate(
        a: &Matrix<Q>,
        extra: usize,
        rhs: Option<&[Q]>,
        mut row_indices: Option<&mut [usize]>,
    ) -> Self {
        let (m, n) = (a.rows, a.cols);
        let width = n.checked_add(extra).expect("augmented width overflow");
        let mut data = Vec::with_capacity(m.checked_mul(width).expect("augmented size overflow"));
        if m == 0 || width == 0 {
            return Self {
                data: Matrix::new(m, width, data),
                pivots: Vec::new(),
            };
        }
        for i in 0..m {
            let left = &a.data[i * n..(i + 1) * n];
            let right = rhs.map_or(&[][..], |b| &b[i * extra..(i + 1) * extra]);
            let row = left.iter().chain(right);
            let mut scale = Int::ONE;
            for x in row.clone().filter(|x| !x.is_integer()) {
                scale = scale.lcm(x.denominator());
            }
            if scale.is_one() {
                data.extend(row.map(|x| x.numerator().clone()));
            } else {
                data.extend(row.map(|x| {
                    if x.is_zero() {
                        return Int::ZERO;
                    }
                    x.numerator().mul(&scale.div_exact(x.denominator()))
                }));
            }
            if rhs.is_none() && extra != 0 {
                data.resize(data.len() + extra, Int::ZERO);
                data[i * width + n + i] = scale;
            }
        }

        // Each active entry is a minor bordered by the chosen rows and
        // columns. A row swap only changes which row borders the previous
        // minor, so the Bareiss division remains exact after pivoting.
        let mut pivots = Vec::with_capacity(m.min(n));
        let mut prev = Int::ONE;
        for col in 0..n {
            let k = pivots.len();
            if k == m {
                break;
            }
            let Some(pivot) = (k..m).find(|&i| !data[i * width + col].is_zero()) else {
                continue;
            };
            if pivot != k {
                if let Some(indices) = row_indices.as_deref_mut() {
                    indices.swap(k, pivot);
                }
                for j in col..width {
                    data.swap(k * width + j, pivot * width + j);
                }
            }
            pivots.push(col);
            let (top, rest) = data.split_at_mut((k + 1) * width);
            let row = &top[k * width..];
            let p = &row[col];
            for dst in rest.chunks_exact_mut(width) {
                let f = core::mem::replace(&mut dst[col], Int::ZERO);
                if f.is_zero() && *p == prev {
                    continue;
                }
                for j in col + 1..width {
                    if dst[j].is_zero() && (f.is_zero() || row[j].is_zero()) {
                        continue;
                    }
                    let mut t = p.mul(&dst[j]);
                    if !f.is_zero() && !row[j].is_zero() {
                        t.submul(&f, &row[j]);
                    }
                    dst[j] = if prev.is_one() { t } else { t.div_exact(&prev) };
                }
            }
            prev = p.clone();
        }
        Self {
            data: Matrix::new(m, width, data),
            pivots,
        }
    }

    fn free_columns(&self, n: usize) -> Vec<usize> {
        let mut pivots = self.pivots.iter().copied().peekable();
        (0..n).filter(|j| pivots.next_if_eq(j).is_none()).collect()
    }

    // Solve one column against the nonsingular pivot minor. Multiplying
    // the solution by its determinant d makes every entry an integer
    // (Cramer's rule). Normalize each output only once.
    fn coordinates(&self, col: usize) -> Vec<Q> {
        let r = self.pivots.len();
        if r == 0 {
            return Vec::new();
        }
        let d = self.data.get(r - 1, self.pivots[r - 1]);
        let mut x = vec![Int::ZERO; r];
        for (i, &pivot) in self.pivots.iter().enumerate().rev() {
            if pivot > col {
                continue;
            }
            let mut t = d.mul(self.data.get(i, col));
            for (&j, z) in self.pivots[i + 1..].iter().zip(&x[i + 1..]) {
                if !z.is_zero() && !self.data.get(i, j).is_zero() {
                    t.submul(self.data.get(i, j), z);
                }
            }
            x[i] = t.div_exact(self.data.get(i, pivot));
        }
        x.into_iter().map(|z| Q::new(z, d.clone())).collect()
    }

    fn reduced(&self, rows: usize, n: usize) -> Matrix<Q> {
        let mut r = Matrix::zeros(rows, n);
        if self.pivots.is_empty() {
            return r;
        }
        for (i, &j) in self.pivots.iter().enumerate() {
            r.set(i, j, Q::ONE);
        }
        for j in self.free_columns(n) {
            for (i, x) in self.coordinates(j).into_iter().enumerate() {
                r.set(i, j, x);
            }
        }
        r
    }

    fn kernel(&self, n: usize) -> (Matrix<Q>, Vec<usize>) {
        let free = self.free_columns(n);
        let mut basis = Matrix::zeros(n, free.len());
        for (k, &col) in free.iter().enumerate() {
            basis.set(col, k, Q::ONE);
            for (&i, x) in self.pivots.iter().zip(self.coordinates(col)) {
                basis.set(i, k, x.neg());
            }
        }
        (basis, free)
    }

    fn particular(&self, n: usize) -> Option<Matrix<Q>> {
        let extra = self.data.cols - n;
        if extra > 0
            && (self.pivots.len()..self.data.rows)
                .any(|i| (n..n + extra).any(|j| !self.data.get(i, j).is_zero()))
        {
            return None;
        }
        let mut x = Matrix::zeros(n, extra);
        for col in 0..extra {
            for (&i, z) in self.pivots.iter().zip(self.coordinates(n + col)) {
                x.set(i, col, z);
            }
        }
        Some(x)
    }
}

pub(super) const RANK_PRIME: u64 = 65521;

// Each pivot over a small prime field certifies a nonzero integer
// minor. Continue past missing pivots when a lower bound is useful.
// Multiply each row by the product of its denominators via prefix and
// suffix products, so even multiples of the prime require no inverses.
fn modular_rank<const FULL_ONLY: bool>(a: &Matrix<Q>) -> usize {
    const P: u64 = RANK_PRIME;
    fn reduce(x: &Int) -> u64 {
        let r = x.limbs().iter().rev().fold(0, |r, &w| {
            (r * ((1u128 << 64) % P as u128) as u64 + w % P) % P
        });
        if r != 0 && x.is_negative() { P - r } else { r }
    }
    let n = a.cols;
    let mut values = Vec::with_capacity(a.data.len());
    for row in a.data.chunks_exact(n) {
        let offset = values.len();
        let mut prefix = 1;
        let mut integral = true;
        for x in row {
            values.push(reduce(x.numerator()) * prefix % P);
            if !x.is_integer() {
                integral = false;
                prefix = prefix * reduce(x.denominator()) % P;
            }
        }
        if !integral {
            let mut suffix = 1;
            for (x, v) in row.iter().zip(&mut values[offset..]).rev() {
                *v = *v * suffix % P;
                if !x.is_integer() {
                    suffix = suffix * reduce(x.denominator()) % P;
                }
            }
        }
    }
    rank_mod_prime::<FULL_ONLY>(&mut values, a.rows, n)
}

// Row-major entries reduced modulo RANK_PRIME.
pub(super) fn rank_mod_prime<const FULL_ONLY: bool>(
    values: &mut [u64],
    height: usize,
    n: usize,
) -> usize {
    const P: u64 = RANK_PRIME;
    let mut r = 0;
    for col in 0..n {
        let Some(i) = (r..height).find(|&i| values[i * n + col] != 0) else {
            if FULL_ONLY && n - col - 1 < height.min(n) - r {
                return r;
            }
            continue;
        };
        if i != r {
            for j in col..n {
                values.swap(r * n + j, i * n + j);
            }
        }
        let (rows, rest) = values.split_at_mut((r + 1) * n);
        let row = &rows[r * n..];
        for dst in rest.chunks_exact_mut(n) {
            let f = dst[col];
            if f != 0 {
                for j in col + 1..n {
                    dst[j] = (row[col] * dst[j] + (P - f) * row[j]) % P;
                }
            }
        }
        r += 1;
        if r == height {
            break;
        }
    }
    r
}

pub(super) fn full_rank_minor(a: &Matrix<Q>) -> bool {
    modular_rank::<true>(a) == a.rows.min(a.cols)
}

// Repeated features or observations can account for the entire rank
// deficit. Compare canonical numerator/denominator pairs directly, so
// this upper bound needs no cross products or rational arithmetic.
fn distinct_nonzero<const COLUMNS: bool>(a: &Matrix<Q>) -> usize {
    let (n, width) = if COLUMNS {
        (a.cols, a.rows)
    } else {
        (a.rows, a.cols)
    };
    let entry = |i, j| if COLUMNS { a.get(j, i) } else { a.get(i, j) };
    let key = |i| {
        (0..width).map(move |j| {
            let x = entry(i, j);
            (x.numerator(), x.denominator())
        })
    };
    let mut indices: Vec<_> = (0..n)
        .filter(|&i| (0..width).any(|j| !entry(i, j).is_zero()))
        .collect();
    indices.sort_unstable_by(|&i, &j| key(i).cmp(key(j)));
    indices.dedup_by(|i, j| key(*i).eq(key(*j)));
    indices.len()
}

impl Matrix<Q> {
    // When each nonzero row constrains a single coordinate, record
    // one witness row per pivot column. Missing columns have sentinel
    // self.rows. For a nonsingular square matrix this gives the
    // permutation j -> i in A e_j = a_ij e_i.
    pub(crate) fn coordinate_rows(&self) -> Option<Vec<usize>> {
        let mut rows = vec![self.rows; self.cols];
        if self.cols != 0 {
            for (i, row) in self.data.chunks_exact(self.cols).enumerate() {
                let mut occupied = false;
                for (j, x) in row.iter().enumerate() {
                    if x.is_zero() {
                        continue;
                    }
                    if occupied {
                        return None;
                    }
                    rows[j] = i;
                    occupied = true;
                }
            }
        }
        Some(rows)
    }

    /// Rank over the rationals. If a nonzero minor matches an exact upper
    /// bound, return its size. Otherwise use fraction-free elimination.
    pub fn rank(&self) -> usize {
        let bound = self.rows.min(self.cols);
        if bound >= 6 {
            if let Some(pivots) = self.coordinate_rows() {
                return pivots.into_iter().filter(|&r| r != self.rows).count();
            }
            let r = modular_rank::<false>(self);
            if r == bound
                || (self.cols == bound && distinct_nonzero::<true>(self) == r)
                || (self.rows == bound && distinct_nonzero::<false>(self) == r)
            {
                return r;
            }
        }
        Echelon::new(self, 0, None).pivots.len()
    }

    /// Return the reduced row echelon form and zero-based pivot columns.
    ///
    /// ```
    /// use puremp::{Matrix, Rational as Q};
    /// let a = Matrix::new(2,3,vec![Q::ZERO,Q::ONE,Q::ONE,Q::ONE,Q::ONE,Q::ZERO]);
    /// let (r, pivots) = a.rref();
    /// assert_eq!(pivots,[0,1]);
    /// assert_eq!(r.get(0,2),&Q::MINUS_ONE);
    /// assert_eq!(a.right_kernel_basis().as_slice(),[Q::ONE,Q::MINUS_ONE,Q::ONE]);
    /// ```
    pub fn rref(&self) -> (Self, Vec<usize>) {
        if self.data.is_empty() {
            return (self.clone(), Vec::new());
        }
        let e = Echelon::new(self, 0, None);
        (e.reduced(self.rows, self.cols), e.pivots)
    }

    /// Return (C, R) with A = C R, C the first r independent columns
    /// of A and R the r nonzero rows of its reduced echelon form.
    /// Both have rank r, including r = 0. Uses one elimination.
    ///
    /// ```
    /// use puremp::{Matrix, Rational as Q};
    /// let a = Matrix::new(2, 3, [1, 2, 3, 2, 4, 6].map(Q::from).to_vec());
    /// let (c, r) = a.rank_factorization();
    /// assert_eq!((c.cols(), r.rows()), (1, 1));
    /// assert_eq!(c.mul(&r), a);
    /// ```
    pub fn rank_factorization(&self) -> (Self, Self) {
        let e = Echelon::new(self, 0, None);
        let r = e.pivots.len();
        let c = Self::from_fn(self.rows, r, |i, j| self.get(i, e.pivots[j]).clone());
        (c, e.reduced(r, self.cols))
    }

    /// Select zero-based row and column indices (I, J) for a nonsingular
    /// minor with the same rank as A. The columns are in original order,
    /// and the rows are in pivot order. The exact skeleton decomposition
    /// is `A = A[:, J] A[I, J]⁻¹ A[I, :]`. A zero matrix gives two empty lists.
    pub fn skeleton_indices(&self) -> (Vec<usize>, Vec<usize>) {
        if self.data.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut rows: Vec<_> = (0..self.rows).collect();
        let e = Echelon::eliminate(self, 0, None, Some(&mut rows));
        rows.truncate(e.pivots.len());
        (rows, e.pivots)
    }

    /// Basis of the right kernel as columns, ordered by free variable.
    /// A matrix of full column rank gives an n × 0 basis.
    pub fn right_kernel_basis(&self) -> Self {
        self.kernel_with_free_rows().0
    }

    pub(crate) fn kernel_with_free_rows(&self) -> (Self, Vec<usize>) {
        if let Some(pivots) = self.coordinate_rows() {
            let free: Vec<_> = (0..self.cols).filter(|&j| pivots[j] == self.rows).collect();
            let mut basis = Self::zeros(self.cols, free.len());
            for (j, &i) in free.iter().enumerate() {
                basis.set(i, j, Q::ONE);
            }
            return (basis, free);
        }
        Echelon::new(self, 0, None).kernel(self.cols)
    }

    // Return just the first monic relation. A long Krylov block can
    // have many further dependent columns whose relations are unused.
    #[cfg(feature = "poly")]
    pub(super) fn first_column_relation(&self) -> Option<Vec<Q>> {
        let e = Echelon::new(self, 0, None);
        let degree = e
            .pivots
            .iter()
            .enumerate()
            .take_while(|(i, j)| *i == **j)
            .count();
        if degree == self.cols {
            return None;
        }
        let mut c: Vec<_> = e
            .coordinates(degree)
            .iter()
            .take(degree)
            .map(Q::neg)
            .collect();
        c.push(Q::ONE);
        Some(c)
    }

    // During a Jordan chain calculation, retain the original column
    // labels of the image basis to lift vectors back through a power.
    pub(super) fn image_kernel_indices(&self) -> (Vec<usize>, Self) {
        let e = Echelon::new(self, 0, None);
        let kernel = e.kernel(self.cols).0;
        (e.pivots, kernel)
    }

    /// Bases of the image and right kernel as columns, in that order.
    /// Shares one elimination between [`Self::image_basis`] and
    /// [`Self::right_kernel_basis`].
    pub fn image_and_kernel(&self) -> (Self, Self) {
        let (indices, kernel) = self.image_kernel_indices();
        (self.select_columns(&indices), kernel)
    }

    pub(super) fn select_columns(&self, indices: &[usize]) -> Self {
        Self::from_fn(self.rows, indices.len(), |i, j| {
            self.get(i, indices[j]).clone()
        })
    }

    /// Basis of the image, choosing the first linearly independent columns.
    pub fn image_basis(&self) -> Self {
        let e = Echelon::new(self, 0, None);
        self.select_columns(&e.pivots)
    }

    /// Solve A X = B with multiple right-hand sides. Returns the unique
    /// solution, or `None` for incompatible shapes, an inconsistent
    /// equation or a nontrivial kernel. A may be rectangular.
    pub fn solve_columns(&self, b: &Self) -> Option<Self> {
        if self.rows != b.rows || self.rows < self.cols {
            return None;
        }
        let e = Echelon::new(self, b.cols, Some(&b.data));
        if e.pivots.len() != self.cols {
            return None;
        }
        e.particular(self.cols)
    }

    /// All solutions of A X = B. For `Some((P, K))` the solutions
    /// are P + K Z for arbitrary Z of compatible shape. The columns of
    /// K are a kernel basis. Returns `None` on a row count mismatch or
    /// an inconsistent system.
    pub fn solve_affine(&self, b: &Self) -> Option<(Self, Self)> {
        if self.rows != b.rows {
            return None;
        }
        let e = Echelon::new(self, b.cols, Some(&b.data));
        Some((e.particular(self.cols)?, e.kernel(self.cols).0))
    }

    /// Returns the inverse, or `None` if the matrix is singular. Panics if not square.
    pub fn inverse(&self) -> Option<Self> {
        assert!(self.is_square(), "inverse: matrix must be square");
        if self.rows >= 4
            && let Some(pivots) = self.coordinate_rows()
        {
            if pivots.contains(&self.rows) {
                return None;
            }
            let mut inv = Self::zeros(self.rows, self.cols);
            for (j, i) in pivots.into_iter().enumerate() {
                inv.set(j, i, self.get(i, j).recip());
            }
            return Some(inv);
        }
        let e = Echelon::new(self, self.cols, None);
        if e.pivots.len() != self.cols {
            return None;
        }
        e.particular(self.cols)
    }

    /// Solves `self · x = b`, returning `x`, or `None` if there is no unique
    /// solution. Panics if `self` is not square or `b` has the wrong length.
    pub fn solve(&self, b: &[Q]) -> Option<Vec<Q>> {
        assert!(self.is_square(), "solve: matrix must be square");
        assert_eq!(b.len(), self.rows, "solve: right-hand side length mismatch");
        let e = Echelon::new(self, 1, Some(b));
        (e.pivots.len() == self.cols).then(|| e.coordinates(self.cols))
    }
}

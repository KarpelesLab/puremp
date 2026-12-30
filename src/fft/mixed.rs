//! Cooley–Tukey stages for transforms with small prime factors.
use super::*;
use alloc::boxed::Box;
use core::mem::swap;

pub(super) struct Mixed {
    // Order of the innermost transforms, then the combining stages.
    chirp: Option<Box<Chirp>>,
    offsets: Vec<usize>,
    radices: Vec<usize>,
    pub(super) phases: Vec<C>,
}

impl Mixed {
    pub(super) fn new<const PAR: bool>(n: usize, w: u64) -> Result<Option<(Self, Vec<C>)>> {
        debug_assert!(n > 0 && !n.is_power_of_two());
        let odd = n >> n.trailing_zeros();
        let mut remaining = odd;
        let mut radices = Vec::new();
        for r in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31] {
            while remaining.is_multiple_of(r) {
                radices.push(r);
                remaining /= r;
            }
        }
        let (q, chirp, roots) = if remaining == 1 {
            let period = n / odd;
            (
                odd,
                None,
                if period <= 2 {
                    Vec::new()
                } else {
                    roots(period, w)
                },
            )
        } else {
            // Use a single kernel for the residual factor when the smaller
            // convolutions together need no more padding than a full one.
            // The permutation buffer must fit at least one convolution,
            // even for packed real transforms of half the original length.
            let q = n / remaining;
            let m = padded_length(2 * remaining - 1)?;
            let shortest = if n.is_multiple_of(2) { n / 2 } else { n };
            if m > shortest || q > padded_length(2 * n - 1)? / m {
                return Ok(None);
            }
            let roots = roots(m, w);
            let chirp = Chirp::new::<PAR>(remaining, m, w, &roots)?;
            radices.extend(core::iter::repeat_n(2, n.trailing_zeros() as usize));
            (q, Some(Box::new(chirp)), roots)
        };

        // Mixed-base digit reversal. Each inner transform takes care
        // of reversing its own bits.
        let mut offsets = Vec::with_capacity(q);
        offsets.push(0);
        let mut stride = q;
        for &r in &radices {
            stride /= r;
            let len = offsets.len();
            for j in 1..r {
                for i in 0..len {
                    offsets.push(j * stride + offsets[i]);
                }
            }
        }

        // Reuse the full-period roots for every combining stage, including
        // packed real transforms at half length. Reflect the second half
        // exactly to preserve conjugate pairs in each small DFT.
        let angle = Float::from_f64(-2., w, Nearest).div(
            &Float::from_int(&Int::from(n), w, Nearest),
            w,
            Nearest,
        );
        let (sin, cos) = angle.checked_sin_cospi(w, Nearest)?;
        let step = C::new(cos, sin);
        let mut phases = Vec::with_capacity(n);
        phases.push(one(w));
        for k in 1..n.div_ceil(2) {
            let mut root = if 4 * k == n {
                C::new(Float::zero(w), -one(w).re)
            } else {
                product(&phases[k - 1], &step)
            };
            if 3 * k == n {
                root.re = Float::from_f64(-0.5, w, Nearest);
            }
            phases.push(root);
        }
        if n.is_multiple_of(2) {
            phases.push(C::new(-one(w).re, Float::zero(w)));
        }
        for i in (1..n.div_ceil(2)).rev() {
            phases.push(phases[i].conj());
        }
        Ok(Some((
            Self {
                chirp,
                offsets,
                radices,
                phases,
            },
            roots,
        )))
    }

    pub(super) fn run<const PAR: bool>(&self, data: &mut [C], roots: &[C], scratch: &mut [C]) {
        // Packing halves the inner radix-two transforms on smooth
        // lengths. With a chirp it removes the last radix-two stage:
        // the first half of the reversed offsets are then all even.
        let packed = usize::from(self.chirp.is_some() && data.len() != self.phases.len());
        let q = self.offsets.len() >> packed;
        let mut m = data.len() / q;
        // Move the input significands into contiguous groups without
        // cloning them. Old workspace contents never become samples.
        debug_assert_eq!(scratch.len(), data.len());
        for (&offset, row) in self.offsets.iter().zip(scratch.chunks_exact_mut(m)) {
            let offset = offset >> packed;
            for (z, x) in row.iter_mut().zip(data[offset..].iter_mut().step_by(q)) {
                swap(z, x);
            }
        }
        data.swap_with_slice(scratch);

        if let Some(chirp) = &self.chirp {
            chirp.rows::<PAR>(data, roots, scratch);
        } else if m > 1 {
            let base = |part: &mut [C]| {
                for row in part.chunks_exact_mut(m) {
                    radix_two::<false>(row, roots);
                }
            };
            #[cfg(feature = "parallel")]
            if PAR && crate::parallel::workers(data.len(), 256) > 1 {
                let rows = q.div_ceil(crate::parallel::workers(data.len(), 256));
                crate::parallel::for_each_chunk_mut(data, rows * m, |_, part| base(part));
            } else {
                base(data);
            }
            #[cfg(not(feature = "parallel"))]
            base(data);
        }
        for &r in &self.radices[..self.radices.len() - packed] {
            match r {
                2 => self.stage::<2, 0, PAR>(data, m),
                3 => self.stage::<3, 3, PAR>(data, m),
                5 => self.stage::<5, 3, PAR>(data, m),
                7 => self.stage::<7, 3, PAR>(data, m),
                11 => self.stage::<11, 5, PAR>(data, m),
                13 => self.stage::<13, 6, PAR>(data, m),
                17 => self.stage::<17, 8, PAR>(data, m),
                19 => self.stage::<19, 9, PAR>(data, m),
                23 => self.stage::<23, 11, PAR>(data, m),
                29 => self.stage::<29, 14, PAR>(data, m),
                31 => self.stage::<31, 15, PAR>(data, m),
                _ => unreachable!(),
            }
            m *= r;
        }
    }

    // Each group combines R contiguous transforms of size m. For a
    // late stage with few groups, different frequency ranges of each
    // group can still be processed independently.
    fn stage<const R: usize, const PAIRS: usize, const PAR: bool>(&self, data: &mut [C], m: usize) {
        let width = m * R;
        let groups = |part: &mut [C]| {
            let mut op = Stage::<PAIRS>::new(&self.phases);
            for group in part.chunks_exact_mut(width) {
                let mut rows = group.chunks_exact_mut(m);
                let mut rows: [_; R] = core::array::from_fn(|_| rows.next().unwrap());
                op.apply(&mut rows, m, 0);
            }
        };
        #[cfg(feature = "parallel")]
        if PAR {
            let jobs = crate::parallel::workers(data.len(), 384);
            let count = data.len() / width;
            if jobs > 1 && jobs <= count {
                crate::parallel::for_each_chunk_mut(
                    data,
                    width * count.div_ceil(jobs),
                    |_, part| groups(part),
                );
                return;
            }
            if jobs > count {
                let block = m.div_ceil(jobs.div_ceil(count));
                let mut tasks = Vec::new();
                for group in data.chunks_exact_mut(width) {
                    let mut rows = group.chunks_exact_mut(m);
                    let mut strips: [_; R] =
                        core::array::from_fn(|_| rows.next().unwrap().chunks_mut(block));
                    for start in (0..m).step_by(block) {
                        let lane: [_; R] = core::array::from_fn(|j| strips[j].next().unwrap());
                        tasks.push((start, lane));
                    }
                }
                crate::parallel::for_each_chunk_mut(&mut tasks, 1, |_, task| {
                    let (start, rows) = &mut task[0];
                    Stage::<PAIRS>::new(&self.phases).apply(rows, m, *start);
                });
                return;
            }
        }
        groups(data);
    }
}

impl Chirp {
    // Reuse disjoint parts of the permutation buffer for parallel rows.
    // A worker can process multiple rows with the same padding.
    fn rows<const PAR: bool>(&self, data: &mut [C], roots: &[C], scratch: &mut [C]) {
        let w = self.phase[0].re.precision();
        let n = self.phase.len();
        let m = self.spectrum.len();
        #[cfg(feature = "parallel")]
        if PAR {
            let jobs = crate::parallel::workers(data.len(), 256).min(scratch.len() / m);
            if jobs > 1 {
                let width = (data.len() / n).div_ceil(jobs) * n;
                let mut tasks: Vec<_> = data
                    .chunks_mut(width)
                    .zip(scratch.chunks_exact_mut(m))
                    .collect();
                crate::parallel::for_each_chunk_mut(&mut tasks, 1, |_, task| {
                    let (rows, buffer) = &mut task[0];
                    for row in rows.chunks_exact_mut(n) {
                        self.run::<false>(row, roots, buffer, w);
                    }
                });
                return;
            }
        }
        for row in data.chunks_exact_mut(n) {
            self.run::<PAR>(row, roots, &mut scratch[..m], w);
        }
    }
}

// For each odd radix and pair x[j], x[R-j] use the sum with cosine and the
// difference with i sine. This produces frequencies h and R-h
// together. Each stage keeps its pair buffers for the whole group.
struct Stage<'a, const PAIRS: usize> {
    phases: &'a [C],
    op: Butterfly,
    sums: [C; PAIRS],
    diffs: [C; PAIRS],
    zero: C,
}

impl<'a, const PAIRS: usize> Stage<'a, PAIRS> {
    fn new(phases: &'a [C]) -> Self {
        let w = phases[0].re.precision();
        Self {
            phases,
            op: Butterfly::new(w),
            sums: core::array::from_fn(|_| zero(w)),
            diffs: core::array::from_fn(|_| zero(w)),
            zero: zero(w),
        }
    }

    fn apply<const R: usize>(&mut self, rows: &mut [&mut [C]; R], m: usize, start: usize) {
        let step = self.phases.len() / R;
        let stride = step / m;
        if R == 2 {
            let (left, right) = rows.split_at_mut(1);
            self.op
                .apply(left[0], right[0], &self.phases[..step], stride, start);
            return;
        }
        for i in 0..rows[0].len() {
            let mut lane = rows.each_mut().map(|row| &mut row[i]);
            let k = start + i;
            if k != 0 {
                for (j, z) in lane.iter_mut().enumerate().skip(1) {
                    self.op.product(z, &self.phases[j * k * stride]);
                    swap(*z, &mut self.op.temp);
                }
            }
            let (dc, others) = lane.split_first_mut().unwrap();
            let (left, right) = others.split_at_mut(R / 2);
            right.reverse();
            let s = &mut self.op.scratch;
            for j in 0..R / 2 {
                let (x, y) = (&left[j], &right[j]);
                s.add_into(&mut self.sums[j].re, &x.re, &y.re, Nearest)
                    .unwrap();
                s.add_into(&mut self.sums[j].im, &x.im, &y.im, Nearest)
                    .unwrap();
                s.sub_into(&mut self.diffs[j].re, &x.re, &y.re, Nearest)
                    .unwrap();
                s.sub_into(&mut self.diffs[j].im, &x.im, &y.im, Nearest)
                    .unwrap();
            }
            for (h, (a, b)) in (1..).zip(left.iter_mut().zip(right)) {
                let root = &self.phases[h * step];
                scaled_add(&mut self.op.mul, a, &self.sums[0], &root.re, dc);
                scaled_add(&mut self.op.mul, b, &self.diffs[0], &root.im, &self.zero);
                for j in 1..R / 2 {
                    let root = &self.phases[(h * (j + 1) % R) * step];
                    scaled_add(
                        &mut self.op.mul,
                        &mut self.op.temp,
                        &self.sums[j],
                        &root.re,
                        a,
                    );
                    swap(*a, &mut self.op.temp);
                    scaled_add(
                        &mut self.op.mul,
                        &mut self.op.temp,
                        &self.diffs[j],
                        &root.im,
                        b,
                    );
                    swap(*b, &mut self.op.temp);
                }
                // Multiply the sine sum by i, then form the two outputs.
                let b = &mut **b;
                swap(&mut b.re, &mut b.im);
                b.re.neg_assign();
                self.op.pair(a, b);
            }
            for z in &self.sums[..R / 2] {
                let s = &mut self.op.scratch;
                s.add_into(&mut self.op.temp.re, &dc.re, &z.re, Nearest)
                    .unwrap();
                s.add_into(&mut self.op.temp.im, &dc.im, &z.im, Nearest)
                    .unwrap();
                swap(*dc, &mut self.op.temp);
            }
        }
    }
}

fn scaled_add(s: &mut FloatScratch, out: &mut C, x: &C, scale: &Float, y: &C) {
    s.fma_into(&mut out.re, &x.re, scale, &y.re, Nearest)
        .unwrap();
    s.fma_into(&mut out.im, &x.im, scale, &y.im, Nearest)
        .unwrap();
}

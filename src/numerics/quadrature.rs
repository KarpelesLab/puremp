//! Adaptive numerical quadrature on finite intervals.
use super::{
    Estimate, Evaluation, Float, Int, Nearest,
    optimize::{check, start},
};
use crate::{Error, Result};
use alloc::{collections::BinaryHeap, vec, vec::Vec};
use core::cmp::Ordering;

struct Problem<'a> {
    lo: Float,
    hi: Float,
    reversed: bool,
    bits: u64,
    precision: u64,
    tolerance: &'a Float,
    budget: usize,
    count: usize,
}
impl<'a> Problem<'a> {
    fn new(
        a: &Float,
        b: &Float,
        p: u64,
        tol: &'a Float,
        budget: usize,
        endpoint: bool,
    ) -> Result<Self> {
        let (_, mut bits) = start(&[a.clone(), b.clone()], p, tol)?;
        if endpoint {
            // Endpoint subtraction can lose roughly twice the requested
            // bits even for an inverse square root.
            bits *= 2;
            if bits >= 1 << 30 {
                return Err(Error::ResourceLimit);
            }
        }
        let reversed = a > b;
        let (lo, hi) = if reversed { (b, a) } else { (a, b) };
        Ok(Self {
            lo: lo.round(bits, Nearest),
            hi: hi.round(bits, Nearest),
            reversed,
            bits,
            precision: p,
            tolerance: tol,
            budget,
            count: 0,
        })
    }
    fn reserve(&mut self, n: usize) -> Result<()> {
        if n > self.budget - self.count {
            return Err(Error::ResourceLimit);
        }
        self.count += n;
        Ok(())
    }
    fn finish(&self, x: &Float, estimate: &Float) -> Result<Option<Estimate<Float>>> {
        check(x)?;
        check(estimate)?;
        if estimate > self.tolerance {
            return Ok(None);
        }
        let rounded = x.checked_round(self.precision, Nearest)?;
        let rounding = (x - &rounded).abs();
        let error = estimate + &rounding;
        if error <= *self.tolerance {
            Ok(Some(Estimate {
                value: if self.reversed { -rounded } else { rounded },
                error,
                evaluations: self.count,
            }))
        } else if rounding > self.tolerance + estimate {
            Err(Error::NoConvergence)
        } else {
            Ok(None)
        }
    }
    fn zero(&self) -> Result<Estimate<Float>> {
        self.finish(&Float::zero(self.bits), &Float::zero(self.bits))?
            .ok_or(Error::NoConvergence)
    }
}

type Batch<'a> = dyn FnMut(&[Float]) -> Result<Vec<Float>> + 'a;

fn valid<T: Evaluation<Float>>(value: T) -> Result<Float> {
    let y = value.evaluate()?;
    check(&y)?;
    Ok(y)
}

macro_rules! integrators {
    ($(#[$doc:meta])* $name:ident,$parallel:ident,$algorithm:ident,$endpoint:literal)=>{
        $(#[$doc])*
        pub fn $name<T:Evaluation<Float>>(mut f:impl FnMut(&Float)->T,a:&Float,b:&Float,precision:u64,tolerance:&Float,max_evaluations:usize)->Result<Estimate<Float>>{
            let q=Problem::new(a,b,precision,tolerance,max_evaluations,$endpoint)?;
            $algorithm(q,&mut |xs|xs.iter().map(|x|valid(f(x))).collect())
        }

        #[cfg(feature="parallel")]
        #[doc=concat!("As [`",stringify!($name),"`], evaluating independent nodes concurrently.")]
        /// The callback must be deterministic. Reduction order, rounding
        /// and evaluation count on success match the serial rule. If a
        /// callback fails, the remaining samples of its batch may still run.
        pub fn $parallel<T:Evaluation<Float>>(f:impl Fn(&Float)->T+Sync,a:&Float,b:&Float,precision:u64,tolerance:&Float,max_evaluations:usize)->Result<Estimate<Float>>{
            let q=Problem::new(a,b,precision,tolerance,max_evaluations,$endpoint)?;
            // The first few tanh–sinh meshes have too few nodes to
            // amortize thread creation. Pools can split these sooner.
            let grain = if $endpoint && !crate::parallel::pooled() { 16 } else { 4 };
            $algorithm(q,&mut |xs| {
                if crate::parallel::workers(xs.len(),grain) == 1 {
                    crate::parallel::with_threads(1, || xs.iter().map(|x| valid(f(x))).collect())
                } else {
                    crate::parallel::map_indices(xs.len(),grain,|i|valid(f(&xs[i]))).into_iter().collect()
                }
            })
        }
    };
}

integrators!(
    /// Adaptive Gauss–Kronrod quadrature on finite endpoints. The embedded
    /// seven-point Gauss and fifteen-point Kronrod rules share evaluations.
    /// Bisect the panel with the largest absolute difference until the sum
    /// of the differences and final rounding fit the absolute tolerance.
    /// Nodes and weights are generated at working precision. Each initial
    /// panel needs 15 evaluations, each split 30. Endpoints are excluded.
    ///
    /// Reversed limits negate the integral. Equal limits cost no evaluations.
    /// The callback returns a Float or [`crate::Result`] containing one.
    /// Nonfinite values or invalid precision/tolerance give [`Error::Domain`].
    /// An exhausted budget gives [`Error::ResourceLimit`]. Unresolvable
    /// panels or rounding give [`Error::NoConvergence`]. The estimate can
    /// miss narrow peaks. Split the integral at known discontinuities.
    integrate_gauss_kronrod,
    integrate_gauss_kronrod_parallel,
    kronrod,
    false
);
integrators!(
    /// Double-exponential (tanh–sinh) quadrature with mesh halving. Suitable
    /// for integrable endpoint singularities such as a logarithm or inverse
    /// square root. The endpoints are never evaluated. Success requires two
    /// successive agreements and small terminal weighted samples. This error
    /// estimate is heuristic. Strong singularities may exhaust the budget.
    ///
    /// See [`integrate_gauss_kronrod`] for limits, errors and callback rules.
    integrate_tanh_sinh,
    integrate_tanh_sinh_parallel,
    tanh_sinh,
    true
);

fn integer(n: i64, w: u64) -> Float {
    Float::from_int(&Int::from(n), w, Nearest)
}

// Newton refinement of a positive squared node. The small seed integers
// only identify a root. All polynomial coefficients are rational.
fn root(coeff: &[Float], hundredths: i64, w: u64) -> Result<Float> {
    let mut y = integer(hundredths, w) / integer(100, w);
    let tol = integer(1, w).ldexp(8 - i128::from(w));
    for _ in 0..(u64::BITS - w.leading_zeros() + 6) {
        let mut value = coeff[0].clone();
        let mut deriv = Float::zero(w);
        for c in &coeff[1..] {
            deriv = deriv.checked_fma(&y, &value, w, Nearest)?;
            value = value.checked_fma(&y, c, w, Nearest)?;
        }
        let delta = value.checked_div(&deriv, w, Nearest)?;
        y = &y - &delta;
        if delta.abs() < tol {
            return Ok(y);
        }
    }
    Err(Error::NoConvergence)
}

// Integrate the cardinal polynomials in y = x² using the even moments
// of [-1,1]. Weights of opposite nodes share the result equally.
fn weights(nodes: &[Float], w: u64) -> Result<Vec<Float>> {
    let one = integer(1, w);
    let mut out = Vec::new();
    for (i, yi) in nodes.iter().enumerate() {
        let mut coeff = vec![one.clone()];
        let mut denom = one.clone();
        for (j, yj) in nodes.iter().enumerate() {
            if i == j {
                continue;
            }
            denom = denom * (yi - yj);
            coeff.push(Float::zero(w));
            for k in (1..coeff.len()).rev() {
                coeff[k] = &coeff[k - 1] - &coeff[k] * yj;
            }
            coeff[0] = -&coeff[0] * yj;
        }
        let mut total = Float::zero(w);
        for (j, c) in coeff.iter().enumerate() {
            total = total + c / integer(2 * j as i64 + 1, w);
        }
        if i == 0 {
            total = total.ldexp(1);
        }
        out.push(total.checked_div(&denom, w, Nearest)?);
    }
    Ok(out)
}
struct Rule {
    nodes: Vec<Float>,
    gauss: Vec<Float>,
    kronrod: Vec<Float>,
}
impl Rule {
    // The generated rule depends only on working precision. Retain one
    // small rule per thread. Return a separate handle so a recursive
    // integral may replace the cache during a user callback.
    #[cfg(feature = "std")]
    fn cached(w: u64) -> Result<alloc::rc::Rc<Self>> {
        use alloc::rc::Rc;
        use core::cell::RefCell;
        std::thread_local! {
            static LAST: RefCell<Option<Rc<Rule>>> = const { RefCell::new(None) };
        }
        if w <= 4096
            && let Ok(Some(rule)) = LAST.try_with(|cell| {
                cell.borrow()
                    .as_ref()
                    .filter(|r| r.nodes[0].precision() == w)
                    .cloned()
            })
        {
            return Ok(rule);
        }
        let rule = Rc::new(Self::new(w)?);
        if w <= 4096 {
            let _ = LAST.try_with(|cell| cell.replace(Some(rule.clone())));
        }
        Ok(rule)
    }
    fn new(w: u64) -> Result<Self> {
        let g = [429, -693, 315, -35].map(|n| integer(n, w));
        // K8 is monic and even with integral P7(x) K8(x) x^j = 0
        // for j=1,3,5,7. These equations give the four fractions below.
        let k = [
            (1, 1),
            (-36, 17),
            (7794, 5491),
            (-202548, 653429),
            (52932681, 4854324041),
        ]
        .map(|(n, d)| integer(n, w) / integer(d, w));
        let mut squares = vec![Float::zero(w)];
        for (i, seed) in [4, 16, 34, 55, 75, 90, 98].into_iter().enumerate() {
            squares.push(root(if i % 2 == 0 { &k } else { &g }, seed, w)?);
        }
        let gauss = weights(&squares.iter().step_by(2).cloned().collect::<Vec<_>>(), w)?;
        let kronrod = weights(&squares, w)?;
        let nodes = squares
            .iter()
            .map(|x| x.checked_sqrt(w, Nearest))
            .collect::<Result<_>>()?;
        Ok(Self {
            nodes,
            gauss,
            kronrod,
        })
    }
    fn panel(&self, lo: Float, hi: Float, eval: &mut Batch<'_>) -> Result<Panel> {
        let w = lo.precision();
        let half = (&hi - &lo).ldexp(-1);
        let mid = &lo + &half;
        let mut xs = Vec::with_capacity(15);
        xs.push(mid.clone());
        for t in self.nodes.iter().skip(1) {
            let offset = &half * t;
            let (left, right) = (&mid - &offset, &mid + &offset);
            if left <= lo || right >= hi || left >= right {
                return Err(Error::NoConvergence);
            }
            xs.extend([left, right]);
        }
        let ys = eval(&xs)?;
        let mut pairs = Vec::with_capacity(8);
        pairs.push(ys[0].clone());
        for pair in ys[1..].as_chunks::<2>().0 {
            pairs.push(pair[0].checked_add(&pair[1], w, Nearest)?);
        }
        let full = Float::checked_dot(&self.kronrod, &pairs, w, Nearest)?;
        let gauss = Float::checked_dot(
            &self.gauss,
            &pairs.into_iter().step_by(2).collect::<Vec<_>>(),
            w,
            Nearest,
        )?;
        let error = (&full - gauss).abs() * &half;
        let value = full * &half;
        check(&value)?;
        check(&error)?;
        Ok(Panel {
            lo,
            hi,
            value,
            error,
        })
    }
}
struct Panel {
    lo: Float,
    hi: Float,
    value: Float,
    error: Float,
}
impl Ord for Panel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.error
            .partial_cmp(&other.error)
            .expect("finite estimates")
    }
}
impl PartialOrd for Panel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Panel {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Panel {}

fn kronrod(mut q: Problem<'_>, eval: &mut Batch<'_>) -> Result<Estimate<Float>> {
    if q.lo == q.hi {
        return q.zero();
    }
    q.reserve(15)?;
    #[cfg(feature = "std")]
    let rule = Rule::cached(q.bits)?;
    #[cfg(not(feature = "std"))]
    let rule = Rule::new(q.bits)?;
    let first = rule.panel(q.lo.clone(), q.hi.clone(), eval)?;
    let mut sum = first.value.clone();
    let mut error = first.error.clone();
    let mut panels = BinaryHeap::from([first]);
    loop {
        if let Some(answer) = q.finish(&sum, &error)? {
            return Ok(answer);
        }
        q.reserve(30)?;
        let worst = panels.pop().unwrap();
        let mid = (&worst.lo + &worst.hi).ldexp(-1);
        let left = rule.panel(worst.lo, mid.clone(), eval)?;
        let right = rule.panel(mid, worst.hi, eval)?;
        sum = Float::checked_sum(
            &[sum, -worst.value, left.value.clone(), right.value.clone()],
            q.bits,
            Nearest,
        )?;
        error = Float::checked_sum(
            &[error, -worst.error, left.error.clone(), right.error.clone()],
            q.bits,
            Nearest,
        )?
        .abs();
        panels.extend([left, right]);
    }
}

// Store only transformed mesh factors, never interval bounds, function
// values or estimates. Mesh halving starts at h=1 on every call.
struct Level {
    exp_h: Float,
    points: Vec<(Float, Float)>,
}

#[derive(Default)]
struct Mesh {
    levels: Vec<Level>,
    points: usize,
}

fn tanh_sinh(q: Problem<'_>, eval: &mut Batch<'_>) -> Result<Estimate<Float>> {
    #[cfg(feature = "std")]
    if q.bits <= 2048 {
        use core::cell::Cell;
        std::thread_local! {
            static LAST: Cell<Option<(u64, Mesh)>> = const { Cell::new(None) };
        }
        let bits = q.bits;
        // Take the mesh out while integrating. Recursive calls and panics
        // leave the slot available. No callback runs under a cache borrow.
        let mut mesh = LAST
            .try_with(Cell::take)
            .ok()
            .flatten()
            .filter(|(w, _)| *w == bits)
            .map(|(_, m)| m)
            .unwrap_or_default();
        let answer = integrate_mesh(q, eval, Some(&mut mesh));
        let _ = LAST.try_with(|slot| slot.set(Some((bits, mesh))));
        return answer;
    }
    integrate_mesh(q, eval, None)
}

fn integrate_mesh(
    mut q: Problem<'_>,
    eval: &mut Batch<'_>,
    mut cache: Option<&mut Mesh>,
) -> Result<Estimate<Float>> {
    if q.lo == q.hi {
        return q.zero();
    }
    q.reserve(1)?;
    let w = q.bits;
    let pi = Float::checked_pi(w, Nearest)?;
    let one = integer(1, w);
    let width = &q.hi - &q.lo;
    let mid = (&q.lo + &q.hi).ldexp(-1);
    if mid <= q.lo || mid >= q.hi {
        return Err(Error::NoConvergence);
    }
    let mut sum = &eval(&[mid])?[0] * (&width * &pi).ldexp(-2);
    let mut previous = None;
    let mut previous_delta = None;
    let mut h = one.clone();
    let mut previous_step = None;
    let mut level = 0;
    loop {
        let mut mesh = cache.as_deref_mut().filter(|_| level < 32);
        let mut et = if let Some(item) = mesh.as_deref().and_then(|m| m.levels.get(level)) {
            item.exp_h.clone()
        } else {
            h.checked_exp(w, Nearest)?
        };
        // After halving, exp(2h) is exactly the previous level's exp(h).
        let step = previous_step
            .replace(et.clone())
            .unwrap_or_else(|| et.clone());
        if let Some(m) = mesh.as_deref_mut()
            && m.levels.len() == level
        {
            m.levels.push(Level {
                exp_h: et.clone(),
                points: Vec::new(),
            });
        }
        let mut nodes = Vec::new();
        let mut weights = Vec::new();
        loop {
            // qₜ=e^(-π sinh t) gives the endpoint offset without a
            // subtraction of nearly equal terms in 1 - tanh(π sinh t/2).
            let i = weights.len();
            let fresh;
            let (z, factor) =
                if let Some(point) = mesh.as_deref().and_then(|m| m.levels[level].points.get(i)) {
                    point
                } else {
                    let inv = &one / &et;
                    let z = (-&pi * (&et - &inv).ldexp(-1)).checked_exp(w, Nearest)?;
                    let factor = &pi * (&et + inv).ldexp(-1);
                    fresh = (z, factor);
                    if let Some(m) = mesh.as_deref_mut()
                        && m.points < 512
                    {
                        m.levels[level].points.push(fresh.clone());
                        m.points += 1;
                    }
                    &fresh
                };
            let divisor = &one + z;
            let delta = &width * z / &divisor;
            let (left, right) = (&q.lo + &delta, &q.hi - &delta);
            if left <= q.lo || right >= q.hi {
                break;
            }
            q.reserve(2)?;
            nodes.extend([left, right]);
            weights.push(factor * delta / divisor);
            et = et * &step;
        }
        if weights.is_empty() {
            return Err(Error::NoConvergence);
        }
        let ys = eval(&nodes)?;
        let mut tail = Float::zero(w);
        let mut fresh = Vec::with_capacity(ys.len());
        for (pair, weight) in ys.as_chunks::<2>().0.iter().zip(weights) {
            let x = pair[0].checked_mul(&weight, w, Nearest)?;
            let y = pair[1].checked_mul(&weight, w, Nearest)?;
            if fresh.len() + 2 == ys.len() {
                tail = x.abs() + y.abs();
            }
            fresh.extend([x, y]);
        }
        sum = sum + Float::checked_sum(&fresh, w, Nearest)?;
        let estimate = &h * &sum;
        check(&estimate)?;
        if let Some(last) = previous.replace(estimate.clone()) {
            let delta = (&estimate - last).abs();
            if let Some(prev) = previous_delta.replace(delta.clone()) {
                let error = if delta > prev { delta } else { prev };
                if let Some(answer) = q.finish(&estimate, &(error + tail * &h))? {
                    return Ok(answer);
                }
            }
        }
        h.checked_ldexp_assign(-1)?;
        level += 1;
    }
}

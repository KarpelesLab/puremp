//! Damped joint likelihood equations for the two-parameter families.
use super::*;

// Components of the log likelihood gradient and negative Hessian,
// scaled to dimensionless parameter increments. Scaling preserves
// definiteness at the solution.
struct Score {
    g: [Float; 2],
    h: [Float; 3],
}

impl Score {
    fn norm(&self) -> Float {
        &self.g[0] * &self.g[0] + &self.g[1] * &self.g[1]
    }
}

// Newton steps with backtracking on the score norm. A root must have
// positive observed information. Requiring a small scaled step as well
// as a small score avoids mistaking an escaping parameter for a fit.
fn solve(
    mut a: Float,
    mut b: Float,
    both_positive: bool,
    p: u64,
    w: u64,
    eval: impl Fn(&Float, &Float) -> Result<Score>,
) -> Result<(Float, Float)> {
    let one = num(1, w);
    let eps = one.checked_ldexp(-i128::from(p) - 16)?;
    let mut eq = eval(&a, &b)?;
    for _ in 0..128 {
        let [x, y, z] = &eq.h;
        let [u, v] = &eq.g;
        // Solve for a reduction in the scaled score. Its Jacobian includes
        // the derivatives of the scale factors (a,b) or (b,b) as well as
        // the observed information. The latter alone can give an uphill
        // direction for the scaled norm, especially for unequal F shapes.
        let (xx, xy) = if both_positive {
            (x - u, y.clone())
        } else {
            (x.clone(), y - u)
        };
        let zz = z - v;
        let det = &xx * &zz - &xy * y;
        if det.is_zero() {
            return Err(Error::NoConvergence);
        }
        let da = (zz * u - xy * v) / &det;
        let db = (xx * v - y * u) / &det;
        let norm = eq.norm();
        if da.abs() < eps && db.abs() < eps && norm < &eps * &eps {
            if x.is_sign_negative() || x * z <= y * y {
                return Err(Error::NoConvergence);
            }
            return Ok((a.checked_round(p, Nearest)?, b.checked_round(p, Nearest)?));
        }
        let da = da * if both_positive { &a } else { &b };
        let db = db * &b;
        let mut step = one.clone();
        let mut found = false;
        for _ in 0..32 {
            let ra = step.checked_fma(&da, &a, w, Nearest)?;
            let rb = step.checked_fma(&db, &b, w, Nearest)?;
            if (!both_positive || ra > Float::zero(1)) && rb > Float::zero(1) {
                let next = eval(&ra, &rb)?;
                if next.norm() < norm {
                    (a, b, eq) = (ra, rb, next);
                    found = true;
                    break;
                }
            }
            step = step * half(w);
        }
        if !found {
            return Err(Error::NoConvergence);
        }
    }
    Err(Error::NoConvergence)
}

fn location_scale(xs: &[Float], p: u64, cauchy: bool) -> Result<(Float, Float)> {
    let w = fit_work(xs, p)?;
    let one = num(1, w);
    let two = num(2, w);
    let a = median(xs, w)?;
    let b = if cauchy {
        let mut ordered: Vec<_> = xs.iter().collect();
        ordered.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        // A tie involving half or more of the sample places the optimum
        // at a singular boundary. For two equally frequent values the
        // maxima form a semicircle, so use the midpoint and half-range.
        let half_n = xs.len().div_ceil(2);
        if ordered.windows(half_n).any(|s| s[0] == s[half_n - 1]) {
            if xs.len().is_multiple_of(2)
                && ordered[0] == ordered[half_n - 1]
                && ordered[half_n] == ordered[xs.len() - 1]
                && ordered[half_n] != ordered[0]
            {
                let scale = ordered[half_n].sub(ordered[0], w, Nearest) * half(w);
                return Ok((
                    a.checked_round(p, Nearest)?,
                    scale.checked_round(p, Nearest)?,
                ));
            }
            return Err(Error::Domain);
        }
        let deviations: Vec<_> = xs.iter().map(|x| (x - &a).abs()).collect();
        median(&deviations, w)?
    } else {
        let (_, sd) = normal_params(xs, w)?;
        sd * num(3, w).checked_sqrt(w, Nearest)? / Float::checked_pi(w, Nearest)?
    };
    let xs: Vec<_> = xs.iter().map(|x| x.round(w, Nearest)).collect();
    solve(a, b, false, p, w, |a, b| {
        let mut g = [Float::zero(w), Float::zero(w)];
        let mut h = [Float::zero(w), Float::zero(w), Float::zero(w)];
        for x in &xs {
            let z = (x - a) / b;
            let (t, dt) = if cauchy {
                let z2 = &z * &z;
                let den = &one + &z2;
                (&two * &z / &den, &two * (&one - z2) / (&den * &den))
            } else {
                let t = (&z * half(w)).checked_tanh(w, Nearest)?;
                let dt = (&one - &t * &t) * half(w);
                (t, dt)
            };
            let zt = &z * &t;
            g[0] = &g[0] + &t;
            g[1] = &g[1] + &zt - &one;
            h[0] = &h[0] + &dt;
            h[1] = &h[1] + &t + &z * &dt;
            h[2] = &h[2] + &two * zt + &z * &z * dt - &one;
        }
        Ok(Score { g, h })
    })
}

impl Logistic {
    /// Fits location and scale to finite nonconstant data. A damped
    /// Newton iteration solves the joint likelihood equations.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        let (location, scale) = location_scale(xs, p, false)?;
        Self::new(location, scale)
    }
}

impl Cauchy {
    /// Fits location and scale from the median and median absolute
    /// deviation as initial estimates. Ties of at least half the sample
    /// give [`Error::Domain`] except for two equally frequent distinct
    /// observations, where the midpoint and half-range are selected.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        let (location, scale) = location_scale(xs, p, true)?;
        Self::new(location, scale)
    }
}

// Beta and F share a beta normalizing constant. For F let a and b be
// half the respective degrees of freedom and r = ax/(ax+b). The chain
// rule changes the score by (a−(a+b)r, b−(a+b)(1−r)) and contributes
// (a+b)r(1−r) to the scaled cross derivative of the log likelihood.
fn shape_score(a: &Float, b: &Float, w: u64, terms: [Float; 2], coupling: Float) -> Result<Score> {
    let total = a + b;
    let psi = total.checked_digamma(w, Nearest)?;
    let tri = total.checked_polygamma(1, w, Nearest)?;
    let g = [
        a * (&psi - a.checked_digamma(w, Nearest)?) + &terms[0],
        b * (&psi - b.checked_digamma(w, Nearest)?) + &terms[1],
    ];
    let h = [
        a * a * (a.checked_polygamma(1, w, Nearest)? - &tri) - &coupling,
        &coupling - a * b * &tri,
        b * b * (b.checked_polygamma(1, w, Nearest)? - &tri) - coupling,
    ];
    Ok(Score { g, h })
}

impl Beta {
    /// Estimates both shape parameters from nonconstant observations
    /// strictly between zero and one. Uses moments as the starting point.
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        let w = fit_work(xs, p)?;
        let one = num(1, w);
        if xs.iter().any(|x| x >= &one) {
            return Err(Error::Domain);
        }
        let left = average(&positive_logs(xs, w)?, w)?;
        let right = xs
            .iter()
            .map(|x| x.neg().checked_log1p(w, Nearest))
            .collect::<Result<Vec<_>>>()?;
        let right = average(&right, w)?;
        let mu = average(xs, w)?;
        let var = second(xs, false, w)?;
        if var.is_zero() {
            return Err(Error::Domain);
        }
        let total = &mu * (&one - &mu) / var - &one;
        if total.is_sign_negative() || total.is_zero() {
            return Err(Error::ResourceLimit);
        }
        let (a, b) = solve(&mu * &total, (&one - &mu) * total, true, p, w, |a, b| {
            shape_score(a, b, w, [a * &left, b * &right], Float::zero(w))
        })?;
        Self::new(a, b)
    }
}

impl FisherF {
    /// Estimates numerator and denominator degrees of freedom from
    /// positive observations. Requires an interior likelihood maximum.
    /// Near a limiting chi-square model the degrees can escape to
    /// infinity, giving [`Error::NoConvergence`].
    pub fn fit_mle(xs: &[Float], p: u64) -> Result<Self> {
        let w = fit_work(xs, p)?;
        let logs = positive_logs(xs, w)?;
        let var = second(&logs, false, w)?;
        if var.is_zero() {
            return Err(Error::Domain);
        }
        let initial = num(2, w) / var;
        let n = num(xs.len(), w);
        let (a, b) = solve(initial.clone(), initial, true, p, w, |a, b| {
            let total = a + b;
            let mut left = Float::zero(w);
            let mut right = Float::zero(w);
            let mut coupling = Float::zero(w);
            for x in xs {
                let ax = a * x;
                let den = &ax + b;
                let r = &ax / &den;
                let t = b / &den;
                left = left + a * r.checked_ln(w, Nearest)? + a - &total * &r;
                right = right + b * t.checked_ln(w, Nearest)? + b - &total * &t;
                coupling = coupling + a * &t + b * &r - &total * r * t;
            }
            shape_score(a, b, w, [left / &n, right / &n], coupling / &n)
        })?;
        Self::new(a.checked_ldexp(1)?, b.checked_ldexp(1)?)
    }
}

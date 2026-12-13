//! Continue Gauss's hypergeometric function along the real axis.
//! Taylor stepping avoids singular connection coefficients when
//! parameters or their differences happen to be integers.
use super::*;

// The parameters are finite dyadics with bounded exponents. Preserve exact
// integer differences when testing for poles or terminating transformations.
fn exact_sum(xs: &[Float]) -> Result<Float> {
    let mut low = i64::MAX;
    let mut high = i64::MIN;
    for x in xs {
        if let Some(e) = x.exponent() {
            low = low.min(e);
            high = high.max(e + x.precision() as i64);
        }
    }
    if low == i64::MAX {
        return Ok(Float::zero(1));
    }
    let w = (high - low + 2) as u64;
    if w > 1 << 24 {
        return Err(Error::ResourceLimit);
    }
    Float::checked_sum(xs, w, Nearest)
}

fn larger(a: Float, b: Float) -> Float {
    if a > b { a } else { b }
}

fn div(a: &B, b: &B) -> Result<B> {
    if b.hi.is_sign_negative() {
        a.neg().div(&b.neg())
    } else {
        a.div(b)
    }
}

// Γ(c)Γ(d) / (Γ(c−a)Γ(c−b)) with d=c−a−b>0.
fn at_one(
    c: &Float,
    ca: &Float,
    cb: &Float,
    d: &Float,
    base: u64,
    p: u64,
    m: RoundingMode,
) -> Result<Float> {
    if d.is_sign_negative() || d.is_zero() {
        return Err(Error::Domain);
    }
    if degree(ca).is_some() || degree(cb).is_some() {
        return Ok(Float::zero(p));
    }
    // An integer shift turns both gamma quotients into polynomial
    // products. Exact rational arithmetic resolves rounding ties.
    for shift in [ca, cb] {
        let n = exact_sum(&[shift.clone(), c.neg()])?;
        if let Some(k) = degree(&n)
            && k <= 4096
            && k * (shift.precision()
                + d.precision()
                + shift.exponent().unwrap_or(0).unsigned_abs()
                + d.exponent().unwrap_or(0).unsigned_abs())
                <= 1 << 22
        {
            let u = shift.to_rational().unwrap();
            let v = d.to_rational().unwrap();
            let mut r = Rational::ONE;
            for j in 0..k as i64 {
                let offset = Rational::from(j);
                r = r.mul(&u.add(&offset)).div(&v.add(&offset));
            }
            return Ok(Float::from_rational(&r, p, m));
        }
    }
    certify(base, p, m, |w| {
        let gamma = |v: &Float| B::at(|r| v.checked_gamma(w, r));
        let result = div(&gamma(c)?.mul(&gamma(d)?)?, &gamma(ca)?.mul(&gamma(cb)?)?)?;
        Ok(Some(result))
    })
}

struct Path {
    a: B,
    b: B,
    c: B,
    w: u64,
    left: u64,
}

impl Path {
    // Seed value and derivative from convergent series at ±1/2.
    fn seed(&self, t: &Float) -> Result<(B, B)> {
        let one = B::integer(1, self.w);
        let x = B::point(t);
        let y = series(
            &x,
            &[self.a.clone(), self.b.clone()],
            core::slice::from_ref(&self.c),
            self.w,
        )?;
        let derivative = series(
            &x,
            &[self.a.add(&one), self.b.add(&one)],
            &[self.c.add(&one)],
            self.w,
        )?;
        Ok((y, div(&self.a.mul(&self.b)?, &self.c)?.mul(&derivative)?))
    }

    // z(1−z)y'' + [c−(a+b+1)z]y' − ab y = 0.
    // At center t and step h let T_k = h^k y^(k)(t)/k!.
    // The differential equation gives T_(k+2) = P_k T_k + Q_k T_(k+1).
    fn step(&mut self, t: &Float, h: &Float, (mut u, dy): (B, B)) -> Result<(B, B)> {
        let w = self.w;
        let t = B::point(t);
        let h = B::point(h);
        let one = B::integer(1, w);
        let factor = div(&h, &t.mul(&one.sub(&t))?)?;
        let factor2 = factor.mul(&h)?;
        let slope = t.add(&t).sub(&one);
        let intercept = self.a.add(&self.b).add(&one).mul(&t)?.sub(&self.c);
        let mut v = dy.mul(&h)?;
        let mut y = u.add(&v);
        let mut hd = v.clone();
        for k in 0..self.left {
            let n = B::integer(k, w);
            let den1 = B::integer(k + 1, w);
            let den2 = B::integer(k + 2, w);
            let q = slope.mul(&n)?.add(&intercept).div(&den2)?;
            let size = larger(u.magnitude(), v.magnitude());
            if size <= y.magnitude().ulp() {
                // Each affine ratio is bounded from index k onward by
                // the maximum of its absolute value here and at infinity.
                let p_max = factor2
                    .magnitude()
                    .checked_mul(&ratio(Some(&self.a), &den1, &n, w)?, w, Up)?
                    .checked_mul(&ratio(Some(&self.b), &den2, &n, w)?, w, Up)?;
                let q_max = larger(q.magnitude(), slope.magnitude()).checked_mul(
                    &factor.magnitude(),
                    w,
                    Up,
                )?;
                if p_max.add(&q_max, w, Up) <= Float::from_f64(0.75, w, Nearest) {
                    // If |P|+|Q| ≤ 3/4 then each consecutive pair of
                    // omitted terms shrinks by 3/4. Summing the resulting
                    // geometric majorant gives 6M for y. Weighting terms
                    // by their indices gives 6M(k+9) for h y'.
                    let tail = size.checked_mul(&num(6, w), w, Up)?;
                    let derivative_tail = tail.checked_mul(&num(k + 9, w), w, Up)?;
                    self.left -= k + 1;
                    return Ok((y.widen(&tail), div(&hd.widen(&derivative_tail), &h)?));
                }
            }
            let p = self
                .a
                .add(&n)
                .mul(&self.b.add(&n))?
                .div(&den1.mul(&den2)?)?;
            let next = p.mul(&factor2)?.mul(&u)?.add(&q.mul(&factor)?.mul(&v)?);
            y = y.add(&next);
            hd = hd.add(&den2.mul(&next)?);
            (u, v) = (v, next);
        }
        Err(Error::NoConvergence)
    }

    fn follow(&mut self, x: &Float) -> Result<B> {
        let w = self.w;
        let negative = x.is_sign_negative();
        let mut t = Float::from_f64(if negative { -0.5 } else { 0.5 }, w, Nearest);
        let mut state = self.seed(&t)?;
        let target = x.round(w, Nearest);
        for _ in 0..2048 {
            // Stay inside the disk bounded by the nearer singularity.
            // The endpoints differ by a factor <2, so subtraction to
            // recover the actual dyadic step is exact.
            let end = if negative {
                larger(t.add(&t.checked_ldexp(-2)?, w, Up), target.clone())
            } else {
                let next = t.add(&num(1, w), w, Down).checked_ldexp(-1)?;
                if next < target { next } else { target.clone() }
            };
            let h = end.checked_sub(&t, w, Nearest)?;
            state = self.step(&t, &h, state)?;
            if end == target {
                return Ok(state.0);
            }
            t = end;
        }
        Err(Error::ResourceLimit)
    }
}

pub(super) fn gauss(
    x: &Float,
    params: [&Float; 3],
    base: u64,
    p: u64,
    m: RoundingMode,
) -> Result<Float> {
    let [a, b, c] = params;
    let one = num(1, 1);
    if x > &one {
        return Err(Error::Domain);
    }
    let ca = exact_sum(&[c.clone(), a.neg()])?;
    let cb = exact_sum(&[c.clone(), b.neg()])?;
    let d = exact_sum(&[c.clone(), a.neg(), b.neg()])?;
    if x == &one {
        return at_one(c, &ca, &cb, &d, base, p, m);
    }
    // Euler's transformation becomes a polynomial times a real power.
    if let Some(n) = [degree(&ca), degree(&cb)].into_iter().flatten().min()
        && n <= 4096
    {
        let polynomial = finite(x, &[&ca, &cb], &[c], n)?;
        if polynomial.is_zero() {
            return Ok(Float::zero(p));
        }
        let arg = exact_sum(&[one, x.neg()])?;
        if let Some(k) = degree(&d.abs().neg())
            && k <= 4096
            && k * (arg.precision() + arg.exponent().unwrap_or(0).unsigned_abs()) <= 1 << 22
        {
            let k = if d.is_sign_negative() {
                -(k as i32)
            } else {
                k as i32
            };
            let r = polynomial.mul(&arg.to_rational().unwrap().pow(k));
            return Ok(Float::from_rational(&r, p, m));
        }
        return certify(base, p, m, |w| {
            let value = B::at(|r| Ok(Float::from_rational(&polynomial, w, r)))?;
            Ok(Some(value.mul(&B::at(|r| arg.checked_pow(&d, w, r))?)?))
        });
    }
    // Avoid stepping through thousands of disks for this logarithmic case.
    if a == &one && b == &one && c == &num(2, 2) {
        return certify(base, p, m, |w| {
            let log = B::at(|r| x.neg().checked_log1p(w, r))?;
            Ok(Some(div(&log.neg(), &B::point(&x.round(w, Nearest)))?))
        });
    }
    certify(base, p, m, |w| {
        let z = |v: &Float| B::point(&v.round(w, Nearest));
        let mut path = Path {
            a: z(a),
            b: z(b),
            c: z(c),
            w,
            left: 1 << 20,
        };
        let result = if x.abs() <= Float::from_f64(0.75, w, Nearest) {
            series(&z(x), &[path.a, path.b], &[path.c], w)?
        } else {
            path.follow(x)?
        };
        Ok(Some(result))
    })
}

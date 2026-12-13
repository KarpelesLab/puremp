//! Directed ranges of special functions. Endpoints suffice on each
//! monotone domain. The positive gamma minimum needs a separate bound.
use super::{DOWN, Interval, UP, fmax};
use crate::{Error, Float, Result, RoundingMode::Nearest};

macro_rules! monotone {
    ($name:ident, $checked:ident, $decreasing:expr) => {
        #[doc=concat!("Outward-rounded range of [`Float::",stringify!($checked),"`] on a finite interval inside its domain.")]
        pub fn $checked(&self) -> Result<Self> {
            let p = self.finite_precision()?;
            let (a,b) = if $decreasing {(&self.hi,&self.lo)} else {(&self.lo,&self.hi)};
            Ok(Self::new(a.$checked(p,DOWN)?,b.$checked(p,UP)?,p))
        }
        #[doc=concat!("Panicking version of [`Self::",stringify!($checked),"`].")]
        pub fn $name(&self) -> Self {
            self.$checked().expect("interval evaluation failed")
        }
    };
}

impl Interval {
    monotone!(erfi, checked_erfi, false);
    monotone!(erf_inv, checked_erf_inv, false);
    monotone!(erfc_inv, checked_erfc_inv, true);
    monotone!(lambert_w, checked_lambert_w, false);
    monotone!(lambert_wm1, checked_lambert_wm1, true);
    monotone!(e1, checked_e1, true);
    monotone!(elliptic_k, checked_elliptic_k, false);
    monotone!(elliptic_e, checked_elliptic_e, true);

    /// Exponential integral Ei on either side of zero. Any interval
    /// containing the singularity gives [`Error::Domain`].
    pub fn checked_ei(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        if self.contains_zero() {
            return Err(Error::Domain);
        }
        let (a, b) = if self.lo.is_sign_negative() {
            (&self.hi, &self.lo)
        } else {
            (&self.lo, &self.hi)
        };
        Ok(Self::new(a.checked_ei(p, DOWN)?, b.checked_ei(p, UP)?, p))
    }

    /// Riemann zeta on 1 < x < ∞.
    pub fn checked_zeta(&self) -> Result<Self> {
        let p = self.finite_precision()?;
        if self.lo <= Float::from_f64(1., 1, Nearest) {
            return Err(Error::Domain);
        }
        Ok(Self::new(
            self.hi.checked_zeta(p, DOWN)?,
            self.lo.checked_zeta(p, UP)?,
            p,
        ))
    }

    /// Digamma on the positive real axis.
    pub fn checked_digamma(&self) -> Result<Self> {
        self.checked_polygamma(0)
    }

    /// Polygamma of order n on the positive real axis. Even orders
    /// increase and odd orders decrease, by the Hurwitz zeta series.
    pub fn checked_polygamma(&self, n: u64) -> Result<Self> {
        let p = self.finite_precision()?;
        if self.lo <= Float::zero(1) {
            return Err(Error::Domain);
        }
        let (a, b) = if n % 2 == 1 {
            (&self.hi, &self.lo)
        } else {
            (&self.lo, &self.hi)
        };
        Ok(Self::new(
            a.checked_polygamma(n, p, DOWN)?,
            b.checked_polygamma(n, p, UP)?,
            p,
        ))
    }

    /// Gamma on the positive real axis, including the interior minimum.
    pub fn checked_gamma(&self) -> Result<Self> {
        self.gamma_range(false)
    }

    /// Natural log-gamma on the positive real axis.
    pub fn checked_ln_gamma(&self) -> Result<Self> {
        self.gamma_range(true)
    }

    fn gamma_range(&self, log: bool) -> Result<Self> {
        let p = self.finite_precision()?;
        let w = p.saturating_add(32);
        let one = Float::from_f64(1., w, Nearest);
        let two = Float::from_f64(2., w, Nearest);
        let zero = Float::zero(1);
        if self.lo <= zero {
            return Err(Error::Domain);
        }
        let at = |x: &Float, m| {
            if log {
                x.checked_ln_gamma(p, m)
            } else {
                x.checked_gamma(p, m)
            }
        };
        let (lo, hi) = if self.lo == self.hi
            || self.lo >= two
            || (self.lo > one && self.lo.checked_digamma(w, DOWN)? >= zero)
        {
            (at(&self.lo, DOWN)?, at(&self.hi, UP)?)
        } else if self.hi <= one || (self.hi < two && self.hi.checked_digamma(w, UP)? <= zero) {
            (at(&self.hi, DOWN)?, at(&self.lo, UP)?)
        } else {
            // The digamma root is in (1,2). Newton iteration only picks
            // the tangent point m. Convexity gives a lower bound for the
            // global minimum of log-gamma at ANY m in [1,2], because
            // log Γ(t) >= log Γ(m) + ψ(m)(t−m) >= log Γ(m) − |ψ(m)|
            // there. Thus a stalled iteration still gives a valid range.
            let mut x = Float::from_f64(1.5, w, Nearest);
            for _ in 0..w.ilog2() + 2 {
                let step = x.checked_digamma(w, Nearest)?.checked_div(
                    &x.checked_polygamma(1, w, Nearest)?,
                    w,
                    Nearest,
                )?;
                let next = x.checked_sub(&step, w, Nearest)?;
                if next < one || next > two || next == x {
                    break;
                }
                x = next;
            }
            let slope = fmax(
                x.checked_digamma(w, DOWN)?.abs(),
                x.checked_digamma(w, UP)?.abs(),
            );
            let lower = x.checked_ln_gamma(w, DOWN)?.checked_sub(&slope, w, DOWN)?;
            (
                if log {
                    lower.checked_round(p, DOWN)?
                } else {
                    lower.checked_exp(p, DOWN)?
                },
                fmax(at(&self.lo, UP)?, at(&self.hi, UP)?),
            )
        };
        Ok(Self::new(lo, hi, p))
    }
}

//! Complex products and reductions with explicit rounding.
use super::*;
use crate::Complex;

type C = Complex<Float>;

/// Maximum component precision. A null pointer gives zero.
///
/// # Safety
/// A non-null input must be a live complex handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_complex_precision(a: *const PurempComplex) -> u64 {
    unsafe { a.as_ref() }.map_or(0, |x| x.0.re.precision().max(x.0.im.precision()))
}

operation! {
    /// Product rounded once per component.
    fn puremp_complex_mul_rounded(a: PurempComplex, b: PurempComplex; p: u64, mode: c_int) -> PurempComplex {
        complex(a.checked_mul(b, p, checked_mode(p, mode)?).ok()?)
    }
}
operation! {
    /// Quotient rounded once per component. A zero divisor gives an error.
    fn puremp_complex_div_rounded(a: PurempComplex, b: PurempComplex; p: u64, mode: c_int) -> PurempComplex {
        complex(a.checked_div(b, p, checked_mode(p, mode)?).ok()?)
    }
}
operation! {
    /// Fused a × b + c with one rounding per component.
    fn puremp_complex_fma(a: PurempComplex, b: PurempComplex, c: PurempComplex; p: u64, mode: c_int) -> PurempComplex {
        complex(a.checked_fma(b, c, p, checked_mode(p, mode)?).ok()?)
    }
}

// Borrow the operands without copying their significands. All handle
// references remain inside the call and the returned result is owned.
macro_rules! reduction {
    ($(#[$doc:meta])* fn $name:ident($($x:ident),+; $p:ident, $mode:ident) -> $out:ident $body:block) => {
        $(#[$doc])*
        ///
        /// Returns an owned handle or null on error. An empty input gives zero.
        ///
        /// # Safety
        /// Each non-null array must contain len readable pointers, each
        /// either null or a live complex handle for the duration of this call.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            $($x: *const *const PurempComplex,)+ len: usize, $p: u64, rounding: c_int
        ) -> *mut $out {
            catch_pointer(|| {
                let $mode = checked_mode($p, rounding)?;
                $(let $x = unsafe { handle_refs($x, len, |v| &v.0) }?.into_iter();)+
                let result = $body?;
                Some(Box::into_raw(Box::new($out(result))))
            })
        }
    };
}

reduction! {
    /// Complex sum with one rounding per component.
    fn puremp_complex_sum(xs; p, mode) -> PurempComplex {
        complex(C::sum_iter(xs, p, mode).ok()?)
    }
}
reduction! {
    /// Bilinear dot product, with no conjugation.
    fn puremp_complex_dot(xs, ys; p, mode) -> PurempComplex {
        complex(C::dot_pairs::<false>(xs.zip(ys), p, mode).ok()?)
    }
}
reduction! {
    /// Hermitian inner product, conjugating the first argument.
    fn puremp_complex_inner_product(xs, ys; p, mode) -> PurempComplex {
        complex(C::dot_pairs::<true>(xs.zip(ys), p, mode).ok()?)
    }
}
reduction! {
    /// Euclidean norm with one final rounding.
    fn puremp_complex_norm(xs; p, mode) -> PurempFloat {
        C::norm_iter(xs, p, mode, true).ok()
    }
}
reduction! {
    /// Squared Euclidean norm with one final rounding.
    fn puremp_complex_squared_norm(xs; p, mode) -> PurempFloat {
        C::norm_iter(xs, p, mode, false).ok()
    }
}

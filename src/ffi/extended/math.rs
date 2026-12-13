//! Scalar numerical functions with explicit precision.
use super::*;

macro_rules! rounded {
    ($name:ident, $method:ident $(, $arg:ident)*) => {
        operation! {
            #[doc=concat!("Finite-input version of [`Float::", stringify!($method), "`].")]
            fn $name(a: PurempFloat $(,$arg: PurempFloat)*; precision:u64, rounding:c_int) -> PurempFloat {
                if precision == 0 || precision >= 1<<30 || !(0..=4).contains(&rounding) { return None; }
                a.$method($($arg,)* precision, rounding_from_c(rounding)).ok()
            }
        }
    };
}

macro_rules! approximate {
    ($name:ident, $method:ident $(, $arg:ident)*) => {
        operation! {
            #[doc=concat!("Numerical approximation via [`Float::", stringify!($method), "`].")]
            fn $name(a: PurempFloat $(,$arg: PurempFloat)*; precision:u64) -> PurempFloat {
                a.$method($($arg,)* precision).ok()
            }
        }
    };
}

rounded!(puremp_float_exp2, checked_exp2);
rounded!(puremp_float_expm1, checked_expm1);
rounded!(puremp_float_log2, checked_log2);
rounded!(puremp_float_log1p, checked_log1p);
rounded!(puremp_float_sinpi, checked_sinpi);
rounded!(puremp_float_cospi, checked_cospi);
rounded!(puremp_float_asin, checked_asin);
rounded!(puremp_float_acos, checked_acos);
rounded!(puremp_float_atan, checked_atan);
rounded!(puremp_float_sinh, checked_sinh);
rounded!(puremp_float_cosh, checked_cosh);
rounded!(puremp_float_tanh, checked_tanh);
rounded!(puremp_float_asinh, checked_asinh);
rounded!(puremp_float_acosh, checked_acosh);
rounded!(puremp_float_atanh, checked_atanh);
rounded!(puremp_float_erf, checked_erf);
rounded!(puremp_float_erfc, checked_erfc);
rounded!(puremp_float_hypot, checked_hypot, b);
rounded!(puremp_float_atan2, checked_atan2, b);
rounded!(puremp_float_pow, checked_pow, b);
rounded!(puremp_float_fma, checked_fma, b, c);

approximate!(puremp_float_erf_inv, erf_inv);
approximate!(puremp_float_erfc_inv, erfc_inv);
approximate!(puremp_float_gamma_p, gamma_p, b);
approximate!(puremp_float_gamma_q, gamma_q, b);
approximate!(
    puremp_float_lower_incomplete_gamma,
    lower_incomplete_gamma,
    b
);
approximate!(
    puremp_float_upper_incomplete_gamma,
    upper_incomplete_gamma,
    b
);
approximate!(puremp_float_regularized_beta, regularized_beta, b, c);
approximate!(
    puremp_float_regularized_beta_complement,
    regularized_beta_complement,
    b,
    c
);
approximate!(puremp_float_incomplete_beta, incomplete_beta, b, c);

macro_rules! constant {
    ($name:ident,$method:ident) => {
        #[doc=concat!("Returns the constant via [`Float::",stringify!($method),"`], or null on error.")]
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(precision: u64, rounding: c_int) -> *mut PurempFloat {
            catch_pointer(|| {
                if precision == 0 || precision >= 1 << 30 || !(0..=4).contains(&rounding) {
                    return None;
                }
                Float::$method(precision, rounding_from_c(rounding))
                    .ok()
                    .map(flt_handle)
            })
        }
    };
}
rounded!(puremp_float_gamma, checked_gamma);
rounded!(puremp_float_ln_gamma, checked_ln_gamma);
rounded!(puremp_float_zeta, checked_zeta);
constant!(puremp_float_e, checked_e);
constant!(puremp_float_ln2, checked_ln2);
constant!(puremp_float_euler_gamma, checked_euler_gamma);
constant!(puremp_float_catalan, checked_catalan);

//! Integral local Weil–Deligne parameters.
use super::*;
use crate::lfunctions::WeilDeligne;

/// A local parameter with monodromy strings and scalar characters of inertia.
pub struct PurempWeilDeligne(pub(super) WeilDeligne);
aggregate::release!(puremp_weil_deligne_free, PurempWeilDeligne);

operation! {
    /// Tensor an Euler factor with the scaled dual of another.
    fn puremp_euler_factor_scaled_tensor_dual(a: PurempEulerFactor, b: PurempEulerFactor, scale: PurempInt) -> PurempEulerFactor {
        a.scaled_tensor_dual(b, scale).ok()
    }
}
operation! {
    /// Local parameter of a primitive character at p, requiring a real
    /// complementary Frobenius value.
    fn puremp_character_weil_deligne(c: PurempCharacter; p: usize) -> PurempWeilDeligne {
        c.weil_deligne(p).ok()
    }
}
operation! {
    /// Strings with the specified inertia character and kernel factor.
    fn puremp_weil_deligne_block(kernel: PurempEulerFactor, inertia: PurempCharacter; prime: usize, length: usize) -> PurempWeilDeligne {
        WeilDeligne::block(prime, kernel.clone(), length, inertia.clone()).ok()
    }
}
operation! {
    /// Strings of the specified length with trivial inertia.
    fn puremp_weil_deligne_special(kernel: PurempEulerFactor; prime: usize, length: usize) -> PurempWeilDeligne {
        WeilDeligne::special(prime, kernel.clone(), length).ok()
    }
}

/// Length-two string for split (1) or nonsplit (0) multiplicative reduction.
#[unsafe(no_mangle)]
pub extern "C" fn puremp_weil_deligne_multiplicative(
    prime: usize,
    split: c_int,
) -> *mut PurempWeilDeligne {
    catch_pointer(|| {
        if !(0..=1).contains(&split) {
            return None;
        }
        let v = WeilDeligne::multiplicative(prime, split == 1).ok()?;
        Some(Box::into_raw(Box::new(PurempWeilDeligne(v))))
    })
}

macro_rules! dimension {
    ($name:ident,$method:ident) => {
        inspect!(
            $name(v: PurempWeilDeligne) -> usize,
            usize::MAX,
            v.$method(),
            "Local field or representation invariant. SIZE_MAX on error."
        );
    };
}
dimension!(puremp_weil_deligne_prime, prime);
dimension!(puremp_weil_deligne_residue_degree, residue_degree);
dimension!(puremp_weil_deligne_dimension, dimension);
dimension!(puremp_weil_deligne_kernel_dimension, kernel_dimension);
dimension!(puremp_weil_deligne_monodromy_rank, monodromy_rank);
dimension!(
    puremp_weil_deligne_inertia_invariants_dimension,
    inertia_invariants_dimension
);
dimension!(puremp_weil_deligne_local_degree, local_degree);
dimension!(puremp_weil_deligne_swan_conductor, swan_conductor);
dimension!(puremp_weil_deligne_conductor_exponent, conductor_exponent);

inspect!(
    puremp_weil_deligne_block_count(v: PurempWeilDeligne) -> usize,
    usize::MAX,
    v.blocks().len(),
    "Number of stored blocks or SIZE_MAX on error."
);
inspect!(
    puremp_weil_deligne_block_length(v: PurempWeilDeligne, i) -> usize,
    usize::MAX,
    v.blocks().get(i)?.length(),
    "String length in block i or SIZE_MAX on error."
);
inspect!(
    puremp_weil_deligne_block_inertia_exponent(v: PurempWeilDeligne, i) -> usize,
    usize::MAX,
    v.blocks().get(i)?.inertia_exponent(),
    "Exponent of the inertia conductor of block i or SIZE_MAX on error."
);

operation! {
    /// Copy the kernel factor of block i.
    fn puremp_weil_deligne_block_kernel(v: PurempWeilDeligne; i: usize) -> PurempEulerFactor {
        Some(v.blocks().get(i)?.kernel().clone())
    }
}
operation! {
    /// Copy the primitive character of block i.
    fn puremp_weil_deligne_block_inertia(v: PurempWeilDeligne; i: usize) -> PurempCharacter {
        Some(v.blocks().get(i)?.inertia().clone())
    }
}

macro_rules! local {
    ($name:ident, $method:ident, $output:ident $(, $arg:ident:$ty:ident)* $(; $k:ident)?) => {
        operation! {
            #[doc=concat!("Returns [`WeilDeligne::", stringify!($method), "`] as a new handle.")]
            fn $name(v: PurempWeilDeligne $(, $arg:$ty)* $(; $k: usize)?) -> $output {
                v.$method($($arg,)* $($k)?).ok()
            }
        }
    };
}
local!(
    puremp_weil_deligne_residue_cardinality,
    residue_cardinality,
    PurempInt
);
local!(
    puremp_weil_deligne_euler_factor,
    euler_factor,
    PurempEulerFactor
);
local!(
    puremp_weil_deligne_kernel_factor,
    kernel_factor,
    PurempEulerFactor
);
local!(
    puremp_weil_deligne_frobenius_factor,
    frobenius_factor,
    PurempEulerFactor
);
local!(
    puremp_weil_deligne_determinant,
    determinant,
    PurempWeilDeligne
);
local!(puremp_weil_deligne_base_change, base_change, PurempWeilDeligne; degree);
local!(puremp_weil_deligne_symmetric_power, symmetric_power, PurempWeilDeligne; k);
local!(puremp_weil_deligne_exterior_power, exterior_power, PurempWeilDeligne; k);
local!(puremp_weil_deligne_twist, twist, PurempWeilDeligne, chi: PurempCharacter);
local!(puremp_weil_deligne_direct_sum, direct_sum, PurempWeilDeligne, rhs: PurempWeilDeligne);
local!(puremp_weil_deligne_tensor, tensor, PurempWeilDeligne, rhs: PurempWeilDeligne);
local!(puremp_weil_deligne_tensor_euler_factor, tensor_euler_factor, PurempEulerFactor, rhs: PurempWeilDeligne);
local!(puremp_weil_deligne_scaled_dual, scaled_dual, PurempWeilDeligne, scale: PurempInt);
local!(puremp_weil_deligne_scaled_adjoint, scaled_adjoint, PurempWeilDeligne, scale: PurempInt);
local!(puremp_weil_deligne_scaled_tensor_dual, scaled_tensor_dual, PurempWeilDeligne, rhs: PurempWeilDeligne, scale: PurempInt);

/// Conductor exponent without materializing the tensor. SIZE_MAX on error.
///
/// # Safety
/// Both handles must be null or live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn puremp_weil_deligne_tensor_conductor_exponent(
    x: *const PurempWeilDeligne,
    y: *const PurempWeilDeligne,
) -> usize {
    catch_unwind(AssertUnwindSafe(|| {
        let x = &unsafe { x.as_ref() }?.0;
        let y = &unsafe { y.as_ref() }?.0;
        x.tensor_conductor_exponent(y).ok()
    }))
    .ok()
    .flatten()
    .unwrap_or(usize::MAX)
}

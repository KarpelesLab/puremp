"""Immutable arbitrary-precision numbers backed by the puremp C ABI."""

from collections import namedtuple as _namedtuple
from contextlib import contextmanager as _contextmanager
import ctypes as _ct
from ctypes.util import find_library as _find_library
from decimal import Decimal as _PyDecimal
from enum import IntEnum as _IntEnum
from fractions import Fraction as _Fraction
import math as _math
import operator as _op
import os as _os
import weakref as _weakref
from pathlib import Path as _Path
import sys as _sys

__all__ = [
    "Int", "Rational", "Float", "Decimal", "Complex", "Interval", "Matrix", "FloatMatrix",
    "RoundingMode", "Rounding", "RefinedSolution", "CertifiedZero", "parallel_threads", "__version__",
    "RationalApproximation", "best_pi", "best_rational", "verify_machin",
]


class RoundingMode(_IntEnum):
    """Binary rounding directions. Nearest breaks ties to even."""

    NEAREST = 0
    TOWARD_ZERO = 1
    TOWARD_POSITIVE = 2
    TOWARD_NEGATIVE = 3
    AWAY_FROM_ZERO = 4


class Rounding(_IntEnum):
    """Decimal rounding directions. Down truncates and up rounds away from zero."""

    HALF_EVEN = 0
    DOWN = 1
    CEILING = 2
    FLOOR = 3
    UP = 4
    HALF_UP = 5
    HALF_DOWN = 6


_filename = {"win32": "puremp.dll", "darwin": "libpuremp.dylib"}.get(_sys.platform, "libpuremp.so")
_bundled = _Path(__file__).resolve().with_name(_filename)
_path = _os.environ.get("PUREMP_LIBRARY") or (
    str(_bundled) if _bundled.is_file() else _find_library("puremp")
)
if not _path:
    raise ImportError("Set PUREMP_LIBRARY to the full path of the puremp shared library")
try:
    _lib = _ct.CDLL(_path)
except OSError as exc:
    raise ImportError(f"Could not load puremp from {_path!r}: {exc}") from exc

_U32, _U64, _I64, _CInt = _ct.c_uint32, _ct.c_uint64, _ct.c_int64, _ct.c_int
_Text, _Raw, _Double = _ct.c_char_p, _ct.c_void_p, _ct.c_double


def _bind(name, result, *args):
    try:
        function = getattr(_lib, "puremp_" + name)
    except AttributeError as exc:
        raise ImportError(f"Rebuild the puremp shared library. Missing puremp_{name}") from exc
    function.argtypes = args
    function.restype = result
    return function


# Only the static version string may be converted to bytes automatically.
__version__ = _bind("version", _Text)().decode("ascii")
_free_string = _bind("string_free", None, _Raw)


class _API:
    def __init__(self, name, *, binary_float=False, aggregate=False):
        self.name = name
        # Distinct opaque pointer types catch handle mixups before entering C.
        ptr = self.ptr = type("_" + name + "_ptr", (_Raw,), {})
        # Libraries predating the aggregate handles can still serve scalars.
        if aggregate and not hasattr(_lib, "puremp_" + name + "_free"):
            return
        self.bind("free", None, ptr)
        if aggregate:
            return
        self.bind("cmp", _CInt, ptr, ptr)
        if binary_float:
            self.bind("to_string", _Raw, ptr, _U32)
        else:
            self.bind("from_str", ptr, _Text)
            self.bind("to_string", _Raw, ptr)
        for op in ("add", "sub", "mul"):
            self.bind(op, ptr, ptr, ptr, *((_U64, _CInt) if binary_float else ()))

    def bind(self, name, result, *args):
        setattr(self, name, _bind(self.name + "_" + name, result, *args))

    def optional(self, name, result, *args):
        if hasattr(_lib, f"puremp_{self.name}_{name}"):
            self.bind(name, result, *args)

    def require(self, name):
        operation = getattr(self, name, None)
        if operation is None:
            raise NotImplementedError(f"Rebuild the puremp library to enable {self.name}_{name}")
        return operation


_i, _r = _API("int"), _API("rat")
_f, _d = _API("float", binary_float=True), _API("decimal")
_I, _R, _F, _D = _i.ptr, _r.ptr, _f.ptr, _d.ptr
_i.bind("from_i64", _I, _I64)
_i.bind("sign", _CInt, _I)
_i.bind("neg", _I, _I)
_i.bind("pow", _I, _I, _U64)
_i.bind("modpow", _I, _I, _I, _I)
_i.bind("isqrt", _I, _I)
for _name in ("div", "rem", "gcd"):
    _i.bind(_name, _I, _I, _I)
_r.bind("new", _R, _I, _I)
_r.bind("div", _R, _R, _R)
_r.bind("from_double", _R, _Double)
_r.bind("to_double", _Double, _R)
# Existing fraction arithmetic remains usable with older shared libraries.
for _name in ("numerator", "denominator", "floor", "ceil", "trunc", "round"):
    if hasattr(_lib, "puremp_rat_" + _name):
        _r.bind(_name, _I, _R)
for _name in ("square", "recip"):
    if hasattr(_lib, "puremp_rat_" + _name):
        _r.bind(_name, _R, _R)
if hasattr(_lib, "puremp_rat_pow"):
    _r.bind("pow", _R, _R, _ct.c_int32)
_f.bind("from_double", _F, _Double, _U64)
_f.bind("from_int", _F, _I, _U64, _CInt)
_f.bind("from_rat", _F, _R, _U64, _CInt)
_f.bind("from_exact_string", _F, _Text)
_f.bind("to_exact_string", _Raw, _F)
_f.bind("to_shortest_string", _Raw, _F)
_f.bind("to_double", _Double, _F)
_f.bind("precision", _U64, _F)
_f.bind("pi", _F, _U64, _CInt)
_f.optional("pi_digits", _Raw, _U32)
_f.optional("pi_hex_digits", _Raw, _U32)
_f.optional("pi_hex_block", _Raw, _U64, _U32)
if hasattr(_lib, "puremp_float_eval"):
    _f.bind("eval", _F, _Text, _U64, _CInt)
_f.bind("div", _F, _F, _F, _U64, _CInt)
for _name in ("sqrt", "ln", "exp", "sin", "cos"):
    _f.bind(_name, _F, _F, _U64, _CInt)
# Keep the rest of the wrapper usable with libraries predating tangent.
if hasattr(_lib, "puremp_float_tan"):
    _f.bind("tan", _F, _F, _U64, _CInt)
else:
    _f.tan = None

# Optional symbols keep earlier wheels usable for existing operations.
for _names, _arity, _rounded in (
    ("coshm1 sinhc tanhc asinhc", 1, True),
    ("sigmoid softplus log_sigmoid logit", 1, True),
    ("sigmoid_derivative silu silu_derivative gelu gelu_derivative", 1, True),
    ("binary_cross_entropy_with_logits", 2, True),
    ("exprel expm1mx log1pmx cosm1 cospi_m1", 1, True),
    ("exp2m1 exp10m1 log2p1 log10p1 sinc sincpi", 1, True),
    ("log1mexp erfcx atanpi acospi asinpi tanpi dawson erfi", 1, True),
    ("logaddexp logsubexp remainder fmod atan2pi hypergeometric_0f1", 2, True),
    ("hypergeometric_1f1", 3, True),
    ("hypergeometric_2f1", 4, True),
    ("checked_round checked_sqrt checked_ln checked_exp checked_sin checked_cos checked_tan cbrt recip_sqrt log10 exp10", 1, True),
    ("checked_add checked_sub checked_mul checked_div agm", 2, True),
    ("exp2 expm1 log2 log1p sinpi cospi asin acos atan sinh cosh tanh asinh acosh atanh erf erfc gamma ln_gamma zeta", 1, True),
    ("e ln2 euler_gamma catalan", 0, True),
    ("pi_machin pi_chudnovsky tau sqrt_pi inv_pi golden_ratio apery glaisher khinchin", 0, True),
    ("si ci cin shi chi", 1, True),
    ("lambert_w lambert_wm1 ei e1 fresnel_c fresnel_s elliptic_k elliptic_e", 1, True),
    ("gamma_p_inv gamma_q_inv elliptic_pi elliptic_f incomplete_elliptic_e jacobi_sn jacobi_cn jacobi_dn", 2, True),
    ("regularized_beta_inv regularized_beta_complement_inv incomplete_elliptic_pi", 3, True),
    ("riemann_zeta digamma airy_ai airy_bi", 1, True),
    ("hypot pow midpoint sqrt_ratio", 2, True),
    ("atan2", 2, True),
    ("fma lerp", 3, True),
    ("erf_inv erfc_inv", 1, False),
    ("gamma_p gamma_q lower_incomplete_gamma upper_incomplete_gamma", 2, False),
    ("regularized_beta regularized_beta_complement incomplete_beta", 3, False),
):
    for _name in _names.split():
        if hasattr(_lib, "puremp_float_" + _name):
            _f.bind(_name, _F, *([_F] * _arity), _U64, *((_CInt,) if _rounded else ()))
        if not _rounded and hasattr(_lib, "puremp_float_" + _name + "_rounded"):
            _f.bind(_name + "_rounded", _F, *([_F] * _arity), _U64, _CInt)

_f.optional("sqrt_rational", _F, _R, _U64, _CInt)

for _name in ("bessel_j", "bessel_i", "bessel_y", "bessel_k", "struve_h", "struve_l",
              "polygamma", "polylog"):
    if hasattr(_lib, "puremp_float_" + _name):
        _f.bind(_name, _F, _F, _U64 if _name == "polygamma" else _I64, _U64, _CInt)

_d.bind("to_scientific_string", _Raw, _D)
_d.bind("div", _D, _D, _D, _U32, _CInt)
_d.bind("div_quantized", _D, _D, _D, _I64, _CInt)
_d.bind("quantize", _D, _D, _I64, _CInt)
_d.bind("sqrt", _D, _D, _U32, _CInt)
_d.bind("pow", _D, _D, _U32)


_Size = _ct.c_size_t
_best_pi = _bind("best_pi", _R, _I) if hasattr(_lib, "puremp_best_pi") else None
_best_rational = (_bind("best_rational", _R, _Text, _I, _ct.POINTER(_R), _ct.POINTER(_R))
                  if hasattr(_lib, "puremp_best_rational") else None)
_verify_machin = (_bind("verify_machin", _CInt, _ct.POINTER(_I64), _Size, _ct.POINTER(_I64), _Size)
                  if hasattr(_lib, "puremp_verify_machin") else None)
_threads = (_bind("parallel_threads", _Size)
            if hasattr(_lib, "puremp_parallel_threads") else None)


def parallel_threads():
    """Return the native thread budget including the calling thread."""
    return _threads() if _threads else 1


def _thread_args(name, threads):
    limit = _integer(threads, 8 * _ct.sizeof(_Size))
    return (name, ()) if limit == 1 else (name + "_parallel", (limit,))


_U32_ORDERS = ("rootn", "legendre", "laguerre", "hermite", "chebyshev_t", "chebyshev_u",
               "spherical_bessel_j", "spherical_bessel_y", "spherical_bessel_i", "spherical_bessel_k")
for _name in _U32_ORDERS:
    if hasattr(_lib, "puremp_float_" + _name):
        _f.bind(_name, _F, _F, _U32, _U64, _CInt)
if hasattr(_lib, "puremp_float_frexp"):
    _f.bind("frexp", _F, _F, _ct.POINTER(_I))
    _f.bind("ldexp", _F, _F, _I)
    _f.bind("remquo", _F, _F, _F, _U64, _CInt, _ct.POINTER(_ct.c_int32))
_f.optional("add_sub", _F, _F, _F, _U64, _CInt, _ct.POINTER(_F))
for _name in ("sin_cospi", "sinh_cosh", "si_ci", "shi_chi"):
    if hasattr(_lib, "puremp_float_" + _name):
        _f.bind(_name, _F, _F, _U64, _CInt, _ct.POINTER(_F))
if hasattr(_lib, "puremp_float_hypergeometric_pfq"):
    _f.bind("hypergeometric_pfq", _F, _F, _ct.POINTER(_F), _Size,
            _ct.POINTER(_F), _Size, _U64, _CInt)
for _name, _arity in (("sum", 1), ("dot", 2), ("norm", 1), ("logsumexp", 1), ("weighted_sum", 2),
                      ("mean", 1), ("mean_square", 1), ("root_mean_square", 1)):
    if hasattr(_lib, "puremp_float_" + _name):
        _f.bind(_name, _F, *([_ct.POINTER(_F)] * _arity), _Size, _U64, _CInt)
    if hasattr(_lib, "puremp_float_" + _name + "_parallel"):
        _f.bind(_name + "_parallel", _F, *([_ct.POINTER(_F)] * _arity),
                _Size, _U64, _CInt, _Size)

_f.optional("signed_logsumexp", _CInt, _ct.POINTER(_F), _ct.POINTER(_F),
            _Size, _U64, _CInt, _ct.POINTER(_F))
_f.optional("signed_logsumexp_parallel", _CInt, _ct.POINTER(_F), _ct.POINTER(_F),
            _Size, _U64, _CInt, _Size, _ct.POINTER(_F))

_c, _v, _m = (_API(name, aggregate=True) for name in ("complex", "interval", "matrix"))
_C, _V, _M = _c.ptr, _v.ptr, _m.ptr
_i.optional("euler_number", _I, _U64)
_i.optional("power_sum", _I, _I, _U64)
_i.optional("ramanujan_tau", _I, _Size)
_r.optional("bernoulli", _R, _U64)
_r.optional("bernoulli_numbers", _M, _U64)
_r.optional("riemann_zeta_at_nonpositive", _R, _U64)
for _name in ("bernoulli_polynomial", "euler_polynomial", "hurwitz_zeta_at_nonpositive"):
    _r.optional(_name, _R, _R, _U64)
for _api in (_c, _f):
    for _name in ("dirichlet_eta", "dirichlet_eta_derivative", "dirichlet_beta",
                  "dirichlet_beta_derivative", "riemann_xi", "riemann_xi_derivative",
                  "zeta_regularized", "zeta_derivative", "zeta_log_derivative",
                  "zeta_regularized_derivative"):
        _api.optional(_name, _api.ptr, _api.ptr, _U64, _CInt)
    for _suffix in ("", "_regularized", "_derivative", "_regularized_derivative"):
        _name = "hurwitz_zeta" + _suffix
        _api.optional(_name, _api.ptr, _api.ptr, _F, _U64, _CInt)
        _api.optional(_name + "_rational", _api.ptr, _api.ptr, _R, _U64, _CInt)
_f.optional("powi", _F, _F, _I64, _U64, _CInt)
_f.optional("pow_ratio", _F, _F, _I64, _U32, _U64, _CInt)
_f.optional("zeta_zero_count", _Size, _F, _Size)
_f.optional("gram_point", _F, _I64, _U64, _CInt)
for _name in ("riemann_siegel_theta", "riemann_siegel_theta_derivative",
              "hardy_z", "hardy_z_derivative"):
    _f.optional(_name, _F, _F, _U64, _CInt)
for _name in ("riemann_zeta", "digamma", "gamma_r", "gamma_c", "completed_zeta",
              "gamma_r_derivative", "gamma_c_derivative", "completed_zeta_derivative"):
    _c.optional(_name, _C, _C, _U64, _CInt)
_c.optional("polygamma", _C, _C, _U64, _U64, _CInt)
_c.optional("precision", _U64, _C)
for _name in ("mul_rounded", "div_rounded"):
    _c.optional(_name, _C, _C, _C, _U64, _CInt)
_c.optional("fma", _C, _C, _C, _C, _U64, _CInt)
_c.optional("sum", _C, _ct.POINTER(_C), _Size, _U64, _CInt)
for _name in ("dot", "inner_product"):
    _c.optional(_name, _C, _ct.POINTER(_C), _ct.POINTER(_C), _Size, _U64, _CInt)
for _name in ("norm", "squared_norm"):
    _c.optional(_name, _F, _ct.POINTER(_C), _Size, _U64, _CInt)
if hasattr(_c, "free"):
    _c.bind("new", _C, _F, _F)
    for _name in ("real", "imag", "abs"):
        _c.bind(_name, _F, _C)
    for _name in ("conj", "sqrt"):
        _c.bind(_name, _C, _C)
_interval_list = _API("interval_list", aggregate=True)
if hasattr(_v, "free"):
    _v.bind("new", _V, _F, _F, _U64)
    _v.optional("powi", _V, _V, _I64)
    _v.optional("pow_ratio", _V, _V, _I64, _U32)
    _v.optional("hardy_z", _V, _V)
    _v.optional("hardy_z_derivative", _V, _V)
    _v.optional("hardy_z_zero", _V, _V, _F, _Size, _ct.POINTER(_CInt), _ct.POINTER(_Size))
    if hasattr(_interval_list, "free"):
        _interval_list.bind("len", _Size, _interval_list.ptr)
        _interval_list.bind("get", _V, _interval_list.ptr, _Size)
        _v.optional("hardy_z_zeros", _interval_list.ptr, _V, _F, _Size)
    _v.bind("precision", _U64, _V)
    _v.bind("contains", _CInt, _V, _F)
    for _name in ("lower", "upper"):
        _v.bind(_name, _F, _V)
    for _name in ("sqrt", "ln", "exp", "sin", "cos", "tan"):
        _v.bind(_name, _V, _V)
if hasattr(_m, "free"):
    _m.bind("new", _M, _Size, _Size, _ct.POINTER(_R), _Size)
    if hasattr(_lib, "puremp_matrix_from_i64"):
        _m.bind("from_i64", _M, _Size, _Size, _ct.POINTER(_I64), _Size)
    if hasattr(_lib, "puremp_matrix_from_ints"):
        _m.bind("from_ints", _M, _Size, _Size, _ct.POINTER(_I), _Size)
    if hasattr(_lib, "puremp_matrix_get_integer"):
        _m.bind("get_integer", _I, _M, _Size, _Size)
    _m.bind("get", _R, _M, _Size, _Size)
    _m.bind("determinant", _R, _M)
    for _name in ("rows", "cols", "rank"):
        _m.bind(_name, _Size, _M)
    for _name in ("transpose", "inverse"):
        _m.bind(_name, _M, _M)
    _m.optional("rref", _M, _M, _ct.POINTER(_Size), _Size, _ct.POINTER(_Size))
    _m.optional("skeleton_indices", _Size, _M, _ct.POINTER(_Size), _ct.POINTER(_Size), _Size)
    _m.optional("rank_factorization", _M, _M, _ct.POINTER(_M))
    _m.optional("image_and_kernel", _M, _M, _ct.POINTER(_M))
    _m.optional("jordan_block_lengths", _Size, _M, _R, _ct.POINTER(_Size), _Size)
    _m.optional("jordan_chains", _M, _M, _R, _ct.POINTER(_Size), _Size, _ct.POINTER(_Size))
    _m.optional("spectral_projector", _M, _M, _R)
    _m.optional("drazin_inverse", _M, _M, _ct.POINTER(_Size))
    _m.optional("solve_sylvester", _M, _M, _M, _M)
    _m.optional("solve_stein", _M, _M, _M, _M)
    _m.optional("solve_continuous_lyapunov", _M, _M, _M)
    _m.optional("solve_discrete_lyapunov", _M, _M, _M)
    _m.optional("characteristic_polynomial", _M, _M)
    _m.optional("minimal_polynomial", _M, _M)
    _m.optional("minimal_polynomial_on", _M, _M, _M)
    _m.optional("evaluate_polynomial", _M, _M, _M)
    _m.optional("apply_polynomial", _M, _M, _M, _M)
    _m.optional("evaluate_rational_function", _M, _M, _M, _M)
    _m.optional("polynomial_jvp", _M, _M, _M, _M)
    _m.optional("polynomial_vjp", _M, _M, _M, _M)
    _m.optional("rational_function_jvp", _M, _M, _M, _M, _M)
    _m.optional("rational_function_vjp", _M, _M, _M, _M, _M)
    _m.optional("group_inverse", _M, _M)
    _m.optional("solve_affine", _M, _M, _M, _ct.POINTER(_M))
    for _name in ("image_basis", "right_kernel_basis", "pseudoinverse", "column_projector",
                  "row_projector", "leverage_scores"):
        _m.optional(_name, _M, _M)
    _m.optional("solve_columns", _M, _M, _M)
    _m.optional("least_squares", _M, _M, _M)
    _m.optional("ridge_least_squares", _M, _M, _M, _R)
    _m.optional("weighted_least_squares", _M, _M, _M, _M)
    _m.optional("weighted_ridge_least_squares", _M, _M, _M, _M, _R)
for _api in (_c, _v, _m):
    if hasattr(_api, "free"):
        for _name in ("add", "sub", "mul"):
            _api.bind(_name, _api.ptr, _api.ptr, _api.ptr)
        if _api is not _m:
            _api.bind("div", _api.ptr, _api.ptr, _api.ptr)


_qr, _svd, _eigen, _refined = (
    _API(name, aggregate=True) for name in ("qr", "svd", "eigen", "refined")
)
_fm = _API("fmatrix", aggregate=True)
_FM = _fm.ptr
_fm.optional("columns", _FM, _FM, _Size, _Size)
_f.optional("silu_and_derivative", _FM, _F, _U64, _CInt)
_f.optional("gelu_and_derivative", _FM, _F, _U64, _CInt)
_f.optional("binary_cross_entropy_with_logits_and_gradient", _FM, _F, _F, _U64, _CInt)
_f.optional("hardy_z_and_derivative", _FM, _F, _U64, _CInt)
for _name, _out in (("stieltjes", _F), ("stieltjes_constants", _FM)):
    _f.optional(_name, _out, _U64, _U64, _CInt)
    _f.optional("generalized_" + _name, _out, _F, _U64, _U64, _CInt)
    _f.optional("generalized_" + _name + "_rational", _out, _R, _U64, _U64, _CInt)
if hasattr(_fm, "free"):
    _fm.bind("new", _FM, _Size, _Size, _ct.POINTER(_F), _Size)
    _fm.bind("get", _F, _FM, _Size, _Size)
    for _name in ("rows", "cols"):
        _fm.bind(_name, _Size, _FM)
    _fm.bind("precision", _U64, _FM)
    for _name in ("add", "sub", "mul"):
        if hasattr(_lib, "puremp_fmatrix_" + _name):
            _fm.bind(_name, _FM, _FM, _FM, _U64, _CInt)
    if hasattr(_lib, "puremp_fmatrix_mul_parallel"):
        _fm.bind("mul_parallel", _FM, _FM, _FM, _U64, _CInt, _Size)
    _fm.bind("transpose", _FM, _FM)
    if hasattr(_lib, "puremp_fmatrix_exp"):
        _fm.bind("exp", _FM, _FM, _U64)
    if hasattr(_lib, "puremp_fmatrix_log"):
        _fm.bind("log", _FM, _FM, _U64, _Size)
    if hasattr(_lib, "puremp_fmatrix_sqrt"):
        _fm.bind("sqrt", _FM, _FM, _U64, _Size)
    if hasattr(_lib, "puremp_fmatrix_powi"):
        _fm.bind("powi", _FM, _FM, _I64, _U64)
    if hasattr(_lib, "puremp_fmatrix_pow"):
        _fm.bind("pow", _FM, _FM, _F, _U64, _Size)
    if hasattr(_lib, "puremp_fmatrix_solve_sylvester"):
        _fm.bind("solve_sylvester", _FM, _FM, _FM, _FM, _U64, _Size)
    if hasattr(_lib, "puremp_fmatrix_solve_refined"):
        for _factor in (_qr, _svd, _eigen, _refined):
            _factor.bind("free", None, _factor.ptr)
        _fm.bind("qr", _qr.ptr, _FM, _U64)
        _fm.bind("svd", _svd.ptr, _FM, _U64, _Size)
        _fm.bind("eigen", _eigen.ptr, _FM, _U64, _Size)
        _fm.bind("solve_refined", _refined.ptr, _FM, _FM, _U64, _Size)
        for _name in ("q", "r"):
            _qr.bind(_name, _FM, _qr.ptr)
        for _name in ("u", "singular_values", "vt"):
            _svd.bind(_name, _FM, _svd.ptr)
        _eigen.bind("value", _C, _eigen.ptr, _Size)
        _eigen.bind("vector", _C, _eigen.ptr, _Size, _Size)
        _refined.bind("solution", _FM, _refined.ptr)
        _refined.bind("residual_bound", _F, _refined.ptr)
        _refined.bind("error_bound", _F, _refined.ptr)
        _refined.bind("iterations", _Size, _refined.ptr)
    _fm.bind("cholesky", _FM, _FM, _U64)
    _fm.bind("solve", _FM, _FM, _FM, _U64)
    _fm.bind("least_squares", _FM, _FM, _FM, _U64, _Size)
    if hasattr(_lib, "puremp_fmatrix_ridge_least_squares"):
        _fm.bind("ridge_least_squares", _FM, _FM, _FM, _F, _U64, _Size)
    if hasattr(_lib, "puremp_fmatrix_singular_values"):
        _fm.bind("singular_values", _FM, _FM, _U64, _Size)
    _fm.bind("pseudoinverse", _FM, _FM, _U64, _Size)
    _fm.bind("condition_number", _F, _FM, _U64, _Size)
    for _name in ("mean", "median", "variance", "sample_variance", "std_dev", "sample_std_dev"):
        _fm.bind(_name, _F, _FM, _U64)
    _fm.optional("mean_square", _F, _FM, _U64)
    _fm.optional("root_mean_square", _F, _FM, _U64)
    _fm.bind("quantile", _F, _FM, _F, _U64)


def _text(value):
    if not isinstance(value, str):
        raise TypeError("expected a numeric string")
    data = str.encode(value, "utf-8")
    if b"\0" in data:
        raise ValueError("embedded NUL in numeric string")
    return data


def _read(address):
    if not address:
        raise ArithmeticError("puremp formatting failed")
    try:
        return _ct.string_at(address).decode("ascii")
    finally:
        _free_string(address)


def _integer(value, bits, *, signed=False, positive=False):
    value = _op.index(value)
    if positive and value < 1:
        raise ValueError("precision must be positive")
    lower, upper = (-(1 << (bits - 1)), 1 << (bits - 1)) if signed else (0, 1 << bits)
    if not lower <= value < upper:
        raise OverflowError(f"expected an integer in [{lower}, {upper})")
    return value


def _mode(value, enum):
    if not isinstance(value, enum):
        raise TypeError(f"expected a {enum.__name__} member")
    return int(value)


def _size(value):
    return _integer(value, 8 * _ct.sizeof(_Size))


def _int_text(value):
    # Avoid Python's process-wide limit on decimal conversions of large ints.
    return str(_PyDecimal(value)) if isinstance(value, int) else str(value)


class _Handle:
    __slots__ = ("__address", "__weakref__")

    @classmethod
    def _own(cls, ptr, error=ArithmeticError):
        if not ptr:
            raise error(f"puremp {cls.__name__} operation failed")
        obj = object.__new__(cls)
        object.__setattr__(obj, "_Handle__address", ptr.value)
        # Earlier atexit handlers can still use live numbers during shutdown.
        _weakref.finalize(obj, cls._api.free, ptr).atexit = False
        return obj

    @property
    def _as_parameter_(self):
        # ctypes keeps the Python arguments alive for the entire native call.
        return self._api.ptr(self.__address)

    def __setattr__(self, name, value):
        raise AttributeError("puremp values are immutable")

    def __delattr__(self, name):
        raise AttributeError("puremp values are immutable")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    @classmethod
    def _require_api(cls):
        if not hasattr(cls._api, "new"):
            raise NotImplementedError(f"Rebuild the puremp library to enable {cls.__name__}")


class _Arithmetic(_Handle):
    __slots__ = ()

    def _binary(self, operation, other, reverse=False):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        a, b = (other, self) if reverse else (self, other)
        return self._own(operation(a, b))

    def __add__(self, other):
        return self._binary(self._api.add, other)

    __radd__ = __add__

    def __sub__(self, other):
        return self._binary(self._api.sub, other)

    def __rsub__(self, other):
        return self._binary(self._api.sub, other, reverse=True)

    def __mul__(self, other):
        return self._binary(self._api.mul, other)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1


class _Number(_Arithmetic):
    __slots__ = ()

    def __reduce__(self):
        return type(self), (str(self),)

    def __str__(self):
        return _read(self._api.to_string(self))

    def __repr__(self):
        return f"{type(self).__name__}({str(self)!r})"

    def _coerce(self, other):
        if isinstance(other, (type(self), Int, int)):
            return type(self)(other)
        return NotImplemented

    def _compare(self, other, op):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        result = self._api.cmp(self, other)
        if result == -2:
            if isinstance(self, Float):
                return False  # unordered NaN
            raise ArithmeticError("puremp comparison failed")
        return op(result, 0)

    def __eq__(self, other):
        return self._compare(other, _op.eq)

    def __lt__(self, other):
        return self._compare(other, _op.lt)

    def __le__(self, other):
        return self._compare(other, _op.le)

    def __gt__(self, other):
        return self._compare(other, _op.gt)

    def __ge__(self, other):
        return self._compare(other, _op.ge)

    def __bool__(self):
        return self != 0

    def __abs__(self):
        return -self if self < 0 else self


class Int(_Number):
    """Arbitrary-precision signed integer. The / operator returns a Rational."""

    __slots__ = ()
    _api = _i

    def __new__(cls, value=0):
        if isinstance(value, cls):
            return value
        if isinstance(value, int):
            if -(1 << 63) <= value < (1 << 63):
                return cls._own(_i.from_i64(value))
            value = _int_text(value)
        return cls._own(_i.from_str(_text(value)), ValueError)

    def __int__(self):
        return int(_PyDecimal(str(self)))

    __index__ = __int__

    def __neg__(self):
        return self._own(_i.neg(self))

    def sign(self):
        """Return -1, 0 or 1 according to the sign."""
        result = _i.sign(self)
        if result == -2:
            raise ArithmeticError("puremp sign failed")
        return result

    def __bool__(self):
        return self.sign() != 0

    def __truediv__(self, other):
        if isinstance(other, (Int, int)):
            return Rational(self, other)
        return NotImplemented

    def __rtruediv__(self, other):
        if isinstance(other, (Int, int)):
            return Rational(other, self)
        return NotImplemented

    def div_trunc(self, other):
        """Integer quotient truncated toward zero, as in the C ABI."""
        return self._own(_i.div(self, Int(other)), ZeroDivisionError)

    def rem_trunc(self, other):
        """Truncated remainder with the sign of the dividend."""
        return self._own(_i.rem(self, Int(other)), ZeroDivisionError)

    def __divmod__(self, other):
        if not isinstance(other, (Int, int)):
            return NotImplemented
        other = Int(other)
        q, r = self.div_trunc(other), self.rem_trunc(other)
        if r and r.sign() != other.sign():
            return q - 1, r + other
        return q, r

    def __floordiv__(self, other):
        if not isinstance(other, (Int, int)):
            return NotImplemented
        other = Int(other)
        q = self.div_trunc(other)
        if self.sign() != other.sign() and self.rem_trunc(other):
            return q - 1
        return q

    def __mod__(self, other):
        if not isinstance(other, (Int, int)):
            return NotImplemented
        other = Int(other)
        r = self.rem_trunc(other)
        return r + other if r and r.sign() != other.sign() else r

    def __rdivmod__(self, other):
        return divmod(Int(other), self) if isinstance(other, int) else NotImplemented

    def __rfloordiv__(self, other):
        return Int(other) // self if isinstance(other, int) else NotImplemented

    def __rmod__(self, other):
        return Int(other) % self if isinstance(other, int) else NotImplemented

    def __pow__(self, exponent, modulo=None):
        if modulo is None:
            return self._own(_i.pow(self, _integer(exponent, 64)), OverflowError)
        modulus = Int(modulo)
        result = self.modpow(exponent, modulus)
        return result + modulus if modulus.sign() < 0 and result else result

    def modpow(self, exponent, modulus):
        """Modular power with a nonnegative exponent and nonnegative residue."""
        exponent, modulus = Int(exponent), Int(modulus)
        if exponent.sign() < 0:
            raise ValueError("negative modular exponent")
        if not modulus:
            raise ZeroDivisionError("zero modulus")
        return self._own(_i.modpow(self, exponent, modulus))

    def gcd(self, other):
        return self._own(_i.gcd(self, Int(other)))

    def isqrt(self):
        return self._own(_i.isqrt(self), ValueError)

    @classmethod
    def euler_number(cls, n):
        """Return the signed Euler number E_n, with E_2 = -1."""
        return cls._own(_i.require("euler_number")(_integer(n, 64)), ValueError)

    @classmethod
    def ramanujan_tau(cls, n):
        """Return the q^n coefficient of the modular discriminant for n >= 0."""
        return cls._own(_i.require("ramanujan_tau")(_size(n)), ValueError)

    def power_sum(self, k):
        """Return 1**k + ... + self**k for nonnegative integers self and k."""
        return self._own(_i.require("power_sum")(self, _integer(k, 64)), ValueError)


class Rational(_Number):
    """Exact ratio built from integers, a Fraction, a numeric string or a finite float."""

    __slots__ = ()
    _api = _r

    def __new__(cls, numerator=0, denominator=None):
        if denominator is None:
            if isinstance(numerator, cls):
                return numerator
            if isinstance(numerator, float):
                return cls._own(_r.from_double(numerator), ValueError)
            if isinstance(numerator, str):
                return cls._own(_r.from_str(_text(numerator)), ValueError)
            if isinstance(numerator, _Fraction):
                numerator, denominator = numerator.numerator, numerator.denominator
            else:
                denominator = 1
        return cls._own(_r.new(Int(numerator), Int(denominator)), ZeroDivisionError)

    def _coerce(self, other):
        if isinstance(other, _Fraction):
            return type(self)(other)
        return super()._coerce(other)

    def __float__(self):
        return _r.to_double(self)

    @staticmethod
    def _operation(name):
        op = getattr(_r, name, None)
        if op is None:
            raise NotImplementedError(f"Rebuild the puremp library to enable Rational.{name}")
        return op

    @property
    def numerator(self):
        """The signed numerator in lowest terms, as a puremp Int."""
        return Int._own(self._operation("numerator")(self))

    @property
    def denominator(self):
        """The positive denominator in lowest terms, as a puremp Int."""
        return Int._own(self._operation("denominator")(self))

    def as_integer_ratio(self):
        """Return the reduced numerator and denominator as Python integers."""
        return int(self.numerator), int(self.denominator)

    @classmethod
    def bernoulli(cls, n):
        """Return B_n in the convention B_1 = -1/2."""
        return cls._own(_r.require("bernoulli")(_integer(n, 64)), ValueError)

    @classmethod
    def bernoulli_numbers(cls, n):
        """Return the tuple (B_0, ..., B_n) in one evaluation."""
        ptr = _r.require("bernoulli_numbers")(_integer(n, 64))
        return Matrix._own(ptr, ValueError)[0]

    def bernoulli_polynomial(self, n):
        """Evaluate B_n(self) exactly."""
        return self._own(_r.require("bernoulli_polynomial")(self, _integer(n, 64)), ValueError)

    def euler_polynomial(self, n):
        """Evaluate E_n(self) exactly."""
        return self._own(_r.require("euler_polynomial")(self, _integer(n, 64)), ValueError)

    @classmethod
    def riemann_zeta_at_nonpositive(cls, n):
        """Return the exact Riemann zeta value at -n."""
        return cls._own(_r.require("riemann_zeta_at_nonpositive")(_integer(n, 64)), ValueError)

    def hurwitz_zeta_at_nonpositive(self, n):
        """Return zeta(-n, self) for a positive rational shift."""
        op = _r.require("hurwitz_zeta_at_nonpositive")
        return self._own(op(self, _integer(n, 64)), ValueError)

    def square(self):
        """Return the exact square."""
        return self._own(self._operation("square")(self))

    def reciprocal(self):
        """Return the reciprocal of a nonzero fraction."""
        return self._own(self._operation("recip")(self), ZeroDivisionError)

    def __pow__(self, exponent, modulo=None):
        if modulo is not None:
            return NotImplemented
        n = _integer(exponent, 32, signed=True)
        if n < 0 and not self:
            raise ZeroDivisionError("negative power of zero")
        return self._own(self._operation("pow")(self, n), OverflowError)

    def __floor__(self):
        return int(Int._own(self._operation("floor")(self)))

    def __ceil__(self):
        return int(Int._own(self._operation("ceil")(self)))

    def __trunc__(self):
        return int(Int._own(self._operation("trunc")(self)))

    __int__ = __trunc__

    def __round__(self, ndigits=None):
        """Round ties to even. With a decimal place count return a Rational."""
        if ndigits is None:
            return int(Int._own(self._operation("round")(self)))
        n = _integer(ndigits, 32, signed=True)
        scale = Rational(10) ** n
        scaled = self * scale
        return Rational(Int._own(self._operation("round")(scaled))) / scale

    def __truediv__(self, other):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        return self._own(_r.div(self, other), ZeroDivisionError)

    def __rtruediv__(self, other):
        other = self._coerce(other)
        return NotImplemented if other is NotImplemented else other / self


RationalApproximation = _namedtuple("RationalApproximation", "value error_lower error_upper")
RationalApproximation.__doc__ = """Closest fraction and bounds on the constant minus that fraction."""


def _denominator_bound(value):
    return value if isinstance(value, Int) else Int(_op.index(value))


def best_pi(max_denominator):
    """Return the closest Rational to pi with denominator at most max_denominator."""
    if _best_pi is None:
        raise NotImplementedError("Rebuild puremp for best_pi()")
    return Rational._own(_best_pi(_denominator_bound(max_denominator)), ValueError)


def best_rational(name, max_denominator):
    """Return a RationalApproximation to a named constant, including signed error bounds."""
    if _best_rational is None:
        raise NotImplementedError("Rebuild puremp for best_rational()")
    lo, hi = _R(), _R()
    value = _best_rational(_text(name), _denominator_bound(max_denominator),
                           _ct.byref(lo), _ct.byref(hi))
    return RationalApproximation(Rational._own(value, ValueError), Rational._own(lo), Rational._own(hi))


def verify_machin(denominators, coefficients):
    """Check a[0] pi/4 + sum(a[i+1] atan(1/n[i])) == 0 exactly, including full turns."""
    if _verify_machin is None:
        raise NotImplementedError("Rebuild puremp for verify_machin()")

    def array(seq, limit):
        values = []
        for x in seq:
            if len(values) == limit:
                raise ValueError("too many Machin terms")
            values.append(_integer(x, 64, signed=True))
        return (_I64 * len(values))(*values)

    ns = array(denominators, 4096)
    a = array(coefficients, len(ns) + 1)
    result = _verify_machin(ns, len(ns), a, len(a))
    if result < 0:
        raise ValueError("invalid Machin parameters or work limit exceeded")
    return bool(result)


def _pi_text(name, *args):
    ptr = _f.require(name)(*args)
    if not ptr:
        raise ValueError(f"Float.{name} request exceeds the work limit")
    return _read(ptr)


def _precision(value):
    # The ABI receives a uint64_t but the underlying bit count is uint32_t.
    return _integer(value, 32, positive=True)


def _binary_exponent(exact):
    if "p" not in exact:
        return 0  # special value or zero
    return int(exact.partition("p")[2].partition("@")[0])


class _ZetaFunctions:
    """Certified special functions shared by real and complex inputs."""

    __slots__ = ()

    def _special(self, name, precision, rounding, *args):
        op = self._api.require(name)
        bits = self.precision if precision is None else _precision(precision)
        return self._own(op(self, *args, bits, _mode(rounding, RoundingMode)), ValueError)

    def _hurwitz(self, name, a, precision, rounding):
        if isinstance(a, Rational):
            return self._special(name + "_rational", precision, rounding, a)
        if precision is None and isinstance(a, Float):
            precision = max(self.precision, a.precision)
        shift = Float._coerce(a)
        if shift is NotImplemented:
            raise TypeError("expected a real shift")
        return self._special(name, precision, rounding, shift)

    def riemann_zeta(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._special("riemann_zeta", precision, rounding)

    def zeta_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._special("zeta_derivative", precision, rounding)

    def zeta_log_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the correctly rounded logarithmic derivative zeta'(s)/zeta(s)."""
        return self._special("zeta_log_derivative", precision, rounding)

    def zeta_regularized(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return zeta(s) - 1/(s-1), including the finite limit at s=1."""
        return self._special("zeta_regularized", precision, rounding)

    def zeta_regularized_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Differentiate zeta(s) - 1/(s-1), including at s=1."""
        return self._special("zeta_regularized_derivative", precision, rounding)

    def hurwitz_zeta(self, a, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate zeta(s,a). A Rational shift stays exact."""
        return self._hurwitz("hurwitz_zeta", a, precision, rounding)

    def hurwitz_zeta_derivative(self, a, precision=None, rounding=RoundingMode.NEAREST):
        """Differentiate zeta(s,a) with respect to s."""
        return self._hurwitz("hurwitz_zeta_derivative", a, precision, rounding)

    def hurwitz_zeta_regularized(self, a, precision=None, rounding=RoundingMode.NEAREST):
        """Return zeta(s,a) - 1/(s-1), with value -digamma(a) at s=1."""
        return self._hurwitz("hurwitz_zeta_regularized", a, precision, rounding)

    def hurwitz_zeta_regularized_derivative(self, a, precision=None, rounding=RoundingMode.NEAREST):
        """Differentiate zeta(s,a) - 1/(s-1) with respect to s."""
        return self._hurwitz("hurwitz_zeta_regularized_derivative", a, precision, rounding)

    def dirichlet_eta(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the alternating zeta function, with value log(2) at 1."""
        return self._special("dirichlet_eta", precision, rounding)

    def dirichlet_eta_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the first derivative of Dirichlet eta, including at one."""
        return self._special("dirichlet_eta_derivative", precision, rounding)

    def dirichlet_beta(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the L-function of the quadratic character modulo 4."""
        return self._special("dirichlet_beta", precision, rounding)

    def dirichlet_beta_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the first derivative of Dirichlet beta, including at one."""
        return self._special("dirichlet_beta_derivative", precision, rounding)

    def riemann_xi(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the entire Riemann xi function, with xi(0) = xi(1) = 1/2."""
        return self._special("riemann_xi", precision, rounding)

    def riemann_xi_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the first derivative of Riemann xi, with xi'(1-s) = -xi'(s)."""
        return self._special("riemann_xi_derivative", precision, rounding)


class Float(_Number, _ZetaFunctions):
    """Binary float with explicit precision in bits. Defaults to 53 bits."""

    __slots__ = ()
    _api = _f

    def __new__(cls, value=0, precision=None, rounding=RoundingMode.NEAREST):
        mode = _mode(rounding, RoundingMode)
        if isinstance(value, cls):
            if precision is None or _precision(precision) == value.precision:
                return value
            return value.mul(Float(1, 1), precision, rounding)
        bits = 53 if precision is None else _precision(precision)
        if isinstance(value, (Int, int)):
            return cls._own(_f.from_int(Int(value), bits, mode))
        if isinstance(value, float):
            if not mode or not value or not _math.isfinite(value):
                return cls._own(_f.from_double(value, bits))
            # The binary64 entry point always rounds to nearest. Route directed
            # rounding through the exact fraction of the native float.
            value = Rational(value)
        if isinstance(value, str):
            fraction = Rational(value)
            if value.lstrip().startswith("-") and not fraction:
                return cls._own(_f.from_double(-0.0, bits))
            value = fraction
        if isinstance(value, Rational):
            return cls._own(_f.from_rat(value, bits, mode))
        raise TypeError("expected an integer, fraction, numeric string or float")

    @classmethod
    def eval(cls, expression, precision=53, rounding=RoundingMode.NEAREST):
        """Evaluate puremp arithmetic with rounding at each literal and operation."""
        if not hasattr(_f, "eval"):
            raise NotImplementedError("Rebuild the puremp library to enable Float.eval()")
        return cls._own(_f.eval(_text(expression), _precision(precision),
                                _mode(rounding, RoundingMode)), ValueError)

    @classmethod
    def pi(cls, precision=53, rounding=RoundingMode.NEAREST):
        return cls._own(_f.pi(_precision(precision), _mode(rounding, RoundingMode)))

    @classmethod
    def pi_machin(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Compute pi with Machin's arctangent formula."""
        return cls._constant("pi_machin", precision, rounding)

    @classmethod
    def pi_chudnovsky(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Compute pi with the Chudnovsky series."""
        return cls._constant("pi_chudnovsky", precision, rounding)

    @staticmethod
    def pi_digits(places):
        """Truncate pi to exactly `places` fractional decimal digits."""
        return _pi_text("pi_digits", _integer(places, 32))

    @staticmethod
    def pi_hex_digits(places):
        """Truncate pi to exactly `places` lowercase hexadecimal fractional digits."""
        return _pi_text("pi_hex_digits", _integer(places, 32))

    @staticmethod
    def pi_hex_block(offset, count):
        """Extract `count` hexadecimal fractional digits of pi, starting at zero-based offset."""
        return _pi_text("pi_hex_block", _integer(offset, 64), _integer(count, 32))

    best_pi = staticmethod(best_pi)
    best_rational = staticmethod(best_rational)
    verify_machin = staticmethod(verify_machin)

    @classmethod
    def from_exact_string(cls, text):
        """Restore a binary encoding from to_exact_string(), including precision."""
        data = _text(text)
        _precision(int(data.rpartition(b"@")[2]))
        return cls._own(_f.from_exact_string(data), ValueError)

    @property
    def precision(self):
        return _f.precision(self)

    def to_exact_string(self):
        """Return a lossless string, including the sign of zero and precision."""
        return _read(_f.to_exact_string(self))

    def to_string(self, frac_digits):
        """Format with a fixed number of decimal places, rounding halves up."""
        digits = _integer(frac_digits, 32)
        exact = self.to_exact_string()
        if abs(_binary_exponent(exact)) >= 1 << 32:
            raise OverflowError("binary exponent too large for fixed formatting")
        text = _read(_f.to_string(self, digits))
        return "-" + text if exact.startswith("-0@") else text

    def __str__(self):
        exact = self.to_exact_string()
        if exact.startswith("-0@"):
            return "-0"
        # Shortest formatting expands the exact rational and tests decimal
        # candidates. Keep extreme values compact in ordinary displays.
        if abs(_binary_exponent(exact)) > 4096 or self.precision > 4096:
            return exact
        return _read(_f.to_shortest_string(self))

    def __repr__(self):
        return f"Float.from_exact_string({self.to_exact_string()!r})"

    def __reduce__(self):
        return Float.from_exact_string, (self.to_exact_string(),)

    def __float__(self):
        return _f.to_double(self)

    def __abs__(self):
        return -self if self.to_exact_string().startswith("-") else self

    @staticmethod
    def _coerce(other):
        if isinstance(other, Float):
            return other
        if isinstance(other, (Int, int)):
            return Float(other, max(1, int(other).bit_length()))
        if isinstance(other, float):
            return Float(other, 53)
        return NotImplemented

    def _binary(self, operation, other, reverse=False):
        if not isinstance(other, (Float, Int, int, float)):
            return NotImplemented
        return self._operate(operation, other, None, RoundingMode.NEAREST, reverse)

    def _operate(self, operation, other, precision, rounding, reverse=False):
        if precision is None:
            precision = max(self.precision, other.precision) if isinstance(other, Float) else self.precision
        other = self._coerce(other)
        if other is NotImplemented:
            raise TypeError("expected a Float, integer or native float")
        a, b = (other, self) if reverse else (self, other)
        return self._own(operation(a, b, _precision(precision), _mode(rounding, RoundingMode)))

    def __truediv__(self, other):
        return self._binary(_f.div, other)

    def __rtruediv__(self, other):
        return self._binary(_f.div, other, reverse=True)

    def add(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._operate(_f.add, other, precision, rounding)

    def sub(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._operate(_f.sub, other, precision, rounding)

    def add_sub(self, other, precision=None, rounding=RoundingMode.NEAREST):
        """Return the sum and difference, rounded separately at the same precision."""
        bits = (max(self.precision, other.precision) if isinstance(other, Float)
                else self.precision) if precision is None else _precision(precision)
        other = self._coerce(other)
        if other is NotImplemented:
            raise TypeError("expected a Float, integer or native float")
        return self._pair("add_sub", bits, rounding, other)

    def mul(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._operate(_f.mul, other, precision, rounding)

    def div(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._operate(_f.div, other, precision, rounding)

    def _unary(self, operation, precision, rounding):
        bits = self.precision if precision is None else _precision(precision)
        return self._own(operation(self, bits, _mode(rounding, RoundingMode)))

    def sqrt(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._unary(_f.sqrt, precision, rounding)

    def ln(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._unary(_f.ln, precision, rounding)

    def exp(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._unary(_f.exp, precision, rounding)

    def sin(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._unary(_f.sin, precision, rounding)

    def cos(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._unary(_f.cos, precision, rounding)

    def tan(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the tangent of this angle in radians."""
        if _f.tan is None:
            raise NotImplementedError("Rebuild the puremp shared library to enable Float.tan()")
        return self._unary(_f.tan, precision, rounding)

    def _math_result(self, name, args, precision, rounding):
        operation = _f.require(name)
        bits = (_precision(precision) if precision is not None else
                max([self.precision] + [x.precision for x in args if isinstance(x, Float)]))
        values = [self._coerce(arg) for arg in args]
        if any(x is NotImplemented for x in values):
            raise TypeError("expected Float, integer or native float operands")
        modes = () if rounding is None else (_mode(rounding, RoundingMode),)
        return operation(self, *values, bits, *modes)

    def _math(self, name, args, precision, rounding):
        return self._own(self._math_result(name, args, precision, rounding), ValueError)

    def checked_round(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_round", (), precision, rounding)

    def checked_sqrt(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_sqrt", (), precision, rounding)

    def checked_ln(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_ln", (), precision, rounding)

    def checked_exp(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_exp", (), precision, rounding)

    def checked_sin(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_sin", (), precision, rounding)

    def checked_cos(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_cos", (), precision, rounding)

    def checked_tan(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_tan", (), precision, rounding)

    def cbrt(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("cbrt", (), precision, rounding)

    def recip_sqrt(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("recip_sqrt", (), precision, rounding)

    def log10(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("log10", (), precision, rounding)

    def exp10(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("exp10", (), precision, rounding)

    def checked_add(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_add", (other,), precision, rounding)

    def checked_sub(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_sub", (other,), precision, rounding)

    def checked_mul(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_mul", (other,), precision, rounding)

    def checked_div(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("checked_div", (other,), precision, rounding)

    def agm(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("agm", (other,), precision, rounding)

    def rootn(self, n, precision=None, rounding=RoundingMode.NEAREST):
        """Real nth root for a positive integer n."""
        return self._ordered("rootn", n, precision, rounding)

    @classmethod
    def _reduce(cls, name, vectors, precision, rounding, threads):
        name, args = _thread_args(name, threads)
        operation = getattr(_f, name, None)
        if operation is None:
            raise NotImplementedError(f"Rebuild the puremp library to enable Float.{name}()")
        # Hold strong references to converted inputs while C borrows the handles.
        values = [[cls._coerce(x) for x in vector] for vector in vectors]
        n = len(values[0])
        if any(len(v) != n for v in values):
            raise ValueError("reduction requires equal lengths")
        if any(x is NotImplemented for v in values for x in v):
            raise TypeError("expected Float, integer or native float operands")
        bits = (_precision(precision) if precision is not None else
                max((x.precision for v in values for x in v), default=53))
        arrays = [(_F * n)(*(x._as_parameter_ for x in v)) for v in values]
        mode = _mode(rounding, RoundingMode)
        if name in ("signed_logsumexp", "signed_logsumexp_parallel"):
            log_abs = _F()
            sign = operation(*arrays, n, bits, mode, *args, _ct.byref(log_abs))
            if sign == -2:
                raise ValueError("invalid signed log-sum-exp or work limit exceeded")
            return (cls._own(log_abs, ValueError), sign) if sign else None
        return cls._own(operation(*arrays, n, bits, mode, *args), ValueError)

    @classmethod
    def sum(cls, values, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Sum finite inputs exactly with one final rounding. Empty inputs give +0."""
        return cls._reduce("sum", (values,), precision, rounding, threads)

    @classmethod
    def dot(cls, xs, ys, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Dot product of equal length iterables with one final rounding."""
        return cls._reduce("dot", (xs, ys), precision, rounding, threads)

    def log1mexp(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("log1mexp", (), precision, rounding)

    def erfcx(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("erfcx", (), precision, rounding)

    def atanpi(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("atanpi", (), precision, rounding)

    def acospi(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("acospi", (), precision, rounding)

    def asinpi(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("asinpi", (), precision, rounding)

    def tanpi(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("tanpi", (), precision, rounding)

    def dawson(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("dawson", (), precision, rounding)

    def erfi(self, precision=None, rounding=RoundingMode.NEAREST):
        """Imaginary error function, −i erf(i x)."""
        return self._math("erfi", (), precision, rounding)

    def logsubexp(self, other, precision=None, rounding=RoundingMode.NEAREST):
        """Return ln(exp(self) - exp(other)) for finite self > other."""
        return self._math("logsubexp", (other,), precision, rounding)

    def logaddexp(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("logaddexp", (other,), precision, rounding)

    def remainder(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("remainder", (other,), precision, rounding)

    def fmod(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("fmod", (other,), precision, rounding)

    def atan2pi(self, x, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("atan2pi", (x,), precision, rounding)

    def hypergeometric_0f1(self, b, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("hypergeometric_0f1", (b,), precision, rounding)

    def hypergeometric_1f1(self, a, b, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("hypergeometric_1f1", (a, b), precision, rounding)

    def hypergeometric_2f1(self, a, b, c, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("hypergeometric_2f1", (a, b, c), precision, rounding)

    def hypergeometric_pfq(self, upper, lower, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate pFq at this value with up to 64 parameters per iterable.

        The default precision is the largest precision of the Float inputs.
        Lower parameters must avoid zero and negative integers.
        """
        if not hasattr(_f, "hypergeometric_pfq"):
            raise NotImplementedError("Rebuild puremp for Float.hypergeometric_pfq()")
        bits = self.precision if precision is None else _precision(precision)
        # Keep the owning wrappers alive until the C function returns.
        values = ([], [])
        for seq, group in zip((upper, lower), values):
            for arg in seq:
                if len(group) == 64:
                    raise ValueError("expected at most 64 upper and 64 lower parameters")
                if precision is None and isinstance(arg, Float):
                    bits = max(bits, arg.precision)
                v = self._coerce(arg)
                if v is NotImplemented:
                    raise TypeError("expected Float, integer or native float parameters")
                group.append(v)
        a, b = [(_F * len(group))(*(x._as_parameter_ for x in group)) for group in values]
        return self._own(_f.hypergeometric_pfq(self, a, len(a), b, len(b), bits,
                                               _mode(rounding, RoundingMode)), ValueError)

    def legendre(self, n, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("legendre", n, precision, rounding)

    def laguerre(self, n, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("laguerre", n, precision, rounding)

    def hermite(self, n, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("hermite", n, precision, rounding)

    def chebyshev_t(self, n, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("chebyshev_t", n, precision, rounding)

    def chebyshev_u(self, n, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("chebyshev_u", n, precision, rounding)


    @classmethod
    def weighted_sum(cls, values, weights, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Sum of products with a single rounding."""
        return cls._reduce("weighted_sum", (values, weights), precision, rounding, threads)

    @classmethod
    def norm(cls, values, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Euclidean norm with a single rounding."""
        return cls._reduce("norm", (values,), precision, rounding, threads)

    @classmethod
    def mean(cls, values, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Arithmetic mean of nonempty finite inputs with one final rounding."""
        return cls._reduce("mean", (values,), precision, rounding, threads)

    @classmethod
    def mean_square(cls, values, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Mean square of nonempty finite inputs with one final rounding."""
        return cls._reduce("mean_square", (values,), precision, rounding, threads)

    @classmethod
    def root_mean_square(cls, values, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Root mean square of nonempty finite inputs with one final rounding."""
        return cls._reduce("root_mean_square", (values,), precision, rounding, threads)

    @classmethod
    def logsumexp(cls, values, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Natural logarithm of a nonempty sum of exponentials."""
        return cls._reduce("logsumexp", (values,), precision, rounding, threads)

    @classmethod
    def signed_logsumexp(cls, values, weights, precision=None, rounding=RoundingMode.NEAREST,
                         *, threads=1):
        """Return (log(abs(S)), sign) for S = sum(w*exp(x)), or None for exact zero."""
        return cls._reduce("signed_logsumexp", (values, weights), precision, rounding, threads)

    @classmethod
    def weighted_logsumexp(cls, values, weights, precision=None, rounding=RoundingMode.NEAREST,
                           *, threads=1):
        """Log of a positive weighted sum of exponentials, allowing signed weights."""
        result = cls.signed_logsumexp(values, weights, precision, rounding, threads=threads)
        if result is None or result[1] < 0:
            raise ValueError("expected a positive weighted sum of exponentials")
        return result[0]

    def frexp(self):
        """Return a normalized fraction and a Python integer exponent."""
        if not hasattr(_f, "frexp"):
            raise NotImplementedError("Rebuild puremp for Float.frexp()")
        e = _I()
        fraction = self._own(_f.frexp(self, _ct.byref(e)), ValueError)
        return fraction, int(Int._own(e))

    def ldexp(self, shift):
        """Scale exactly by a power of two, preserving precision."""
        if not hasattr(_f, "ldexp"):
            raise NotImplementedError("Rebuild puremp for Float.ldexp()")
        return self._own(_f.ldexp(self, Int(_op.index(shift))), ValueError)

    def sin_cospi(self, precision=None, rounding=RoundingMode.NEAREST):
        """Sine and cosine of pi times the input."""
        return self._pair("sin_cospi", precision, rounding)

    def sinh_cosh(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the hyperbolic sine and cosine together."""
        return self._pair("sinh_cosh", precision, rounding)

    def _pair(self, name, precision, rounding, *args):
        if not hasattr(_f, name):
            raise NotImplementedError(f"Rebuild puremp for Float.{name}()")
        c = _F()
        bits = self.precision if precision is None else _precision(precision)
        first = getattr(_f, name)(self, *args, bits, _mode(rounding, RoundingMode), _ct.byref(c))
        return self._own(first, ValueError), self._own(c)

    def remquo(self, other, precision=None, rounding=RoundingMode.NEAREST):
        """Nearest remainder and signed low 31 quotient bits."""
        if not hasattr(_f, "remquo"):
            raise NotImplementedError("Rebuild puremp for Float.remquo()")
        bits = (max(self.precision, other.precision) if isinstance(other, Float)
                else self.precision) if precision is None else _precision(precision)
        divisor = self._coerce(other)
        if divisor is NotImplemented:
            raise TypeError("expected a Float, integer or native float")
        q = _ct.c_int32()
        r = _f.remquo(self, divisor, bits, _mode(rounding, RoundingMode), _ct.byref(q))
        return self._own(r, ValueError), q.value

    def exp2(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("exp2", (), precision, rounding)

    def expm1(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("expm1", (), precision, rounding)

    def log2(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("log2", (), precision, rounding)

    def log1p(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("log1p", (), precision, rounding)

    def exprel(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return (exp(x) - 1)/x, extended by 1 at zero."""
        return self._math("exprel", (), precision, rounding)

    def expm1mx(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return exp(x) - 1 - x, preserving the quadratic term near zero."""
        return self._math("expm1mx", (), precision, rounding)

    def log1pmx(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return ln(1 + x) - x for x > -1."""
        return self._math("log1pmx", (), precision, rounding)

    def cosm1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return cos(x) - 1 in radians."""
        return self._math("cosm1", (), precision, rounding)

    def cospi_m1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return cos(pi*x) - 1 in half turns."""
        return self._math("cospi_m1", (), precision, rounding)

    def sigmoid(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the logistic probability 1/(1 + exp(-x))."""
        return self._math("sigmoid", (), precision, rounding)

    def sigmoid_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the sigmoid derivative without rounding the probability first."""
        return self._math("sigmoid_derivative", (), precision, rounding)

    def silu(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return x times the logistic probability."""
        return self._math("silu", (), precision, rounding)

    def silu_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("silu_derivative", (), precision, rounding)

    def silu_and_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return (SiLU, slope) using a shared sigmoid evaluation."""
        return self._value_and_slope("silu_and_derivative", (), precision, rounding)

    def gelu(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return x times the standard normal CDF."""
        return self._math("gelu", (), precision, rounding)

    def gelu_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("gelu_derivative", (), precision, rounding)

    def gelu_and_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return (GELU, slope) using a shared Gaussian tail."""
        return self._value_and_slope("gelu_and_derivative", (), precision, rounding)

    def binary_cross_entropy_with_logits(self, target, precision=None, rounding=RoundingMode.NEAREST):
        """Binary loss in nats for this logit and a target probability in [0, 1]."""
        return self._math("binary_cross_entropy_with_logits", (target,), precision, rounding)

    def binary_cross_entropy_with_logits_and_gradient(self, target, precision=None,
                                                      rounding=RoundingMode.NEAREST):
        """Return (binary loss, derivative with respect to this logit)."""
        return self._value_and_slope("binary_cross_entropy_with_logits_and_gradient",
                                     (target,), precision, rounding)

    def _value_and_slope(self, name, args, precision, rounding):
        return FloatMatrix._own(self._math_result(name, args, precision, rounding), ValueError)[0]

    def softplus(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return ln(1 + exp(x))."""
        return self._math("softplus", (), precision, rounding)

    def log_sigmoid(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return ln(sigmoid(x)), preserving small negative tails."""
        return self._math("log_sigmoid", (), precision, rounding)

    def logit(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the log odds ln(x/(1 - x)) for 0 < x < 1."""
        return self._math("logit", (), precision, rounding)

    def exp2m1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return 2**x - 1."""
        return self._math("exp2m1", (), precision, rounding)

    def exp10m1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return 10**x - 1."""
        return self._math("exp10m1", (), precision, rounding)

    def log2p1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return log2(1 + x) for x > -1."""
        return self._math("log2p1", (), precision, rounding)

    def log10p1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return log10(1 + x) for x > -1."""
        return self._math("log10p1", (), precision, rounding)

    def sinc(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return sin(x)/x in radians, extended by 1 at zero."""
        return self._math("sinc", (), precision, rounding)

    def sincpi(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return sin(pi*x)/(pi*x), extended by 1 at zero."""
        return self._math("sincpi", (), precision, rounding)

    def sinpi(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("sinpi", (), precision, rounding)

    def cospi(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("cospi", (), precision, rounding)

    def asin(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("asin", (), precision, rounding)

    def acos(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("acos", (), precision, rounding)

    def atan(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("atan", (), precision, rounding)

    def coshm1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return cosh(x) - 1 without cancellation near zero."""
        return self._math("coshm1", (), precision, rounding)

    def sinhc(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return sinh(x)/x, with value 1 at zero."""
        return self._math("sinhc", (), precision, rounding)

    def tanhc(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return tanh(x)/x, with value 1 at zero."""
        return self._math("tanhc", (), precision, rounding)

    def asinhc(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return asinh(x)/x, with value 1 at zero."""
        return self._math("asinhc", (), precision, rounding)

    def sinh(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("sinh", (), precision, rounding)

    def cosh(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("cosh", (), precision, rounding)

    def tanh(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("tanh", (), precision, rounding)

    def asinh(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("asinh", (), precision, rounding)

    def acosh(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("acosh", (), precision, rounding)

    def atanh(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("atanh", (), precision, rounding)

    def erf(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("erf", (), precision, rounding)

    def erfc(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("erfc", (), precision, rounding)

    def hypot(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("hypot", (other,), precision, rounding)

    def pow(self, other, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("pow", (other,), precision, rounding)

    def powi(self, exponent, precision=None, rounding=RoundingMode.NEAREST):
        """Raise to a signed 64-bit integer power with one final rounding."""
        return self._ordered("powi", exponent, precision, rounding)

    def pow_ratio(self, numerator, denominator, precision=None, rounding=RoundingMode.NEAREST):
        """Return the real power with exact exponent numerator/denominator.

        A negative base requires an odd denominator after reduction.
        """
        return self._special("pow_ratio", precision, rounding,
                             _integer(numerator, 64, signed=True), _integer(denominator, 32))

    def atan2(self, x, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("atan2", (x,), precision, rounding)

    def lerp(self, other, weight, precision=None, rounding=RoundingMode.NEAREST):
        """Interpolate or extrapolate toward other with a single rounding."""
        return self._math("lerp", (other, weight), precision, rounding)

    def midpoint(self, other, precision=None, rounding=RoundingMode.NEAREST):
        """Average two finite numbers with a single rounding."""
        return self._math("midpoint", (other,), precision, rounding)

    def sqrt_ratio(self, divisor, precision=None, rounding=RoundingMode.NEAREST):
        """Square root of the exact quotient self / divisor."""
        return self._math("sqrt_ratio", (divisor,), precision, rounding)

    @classmethod
    def sqrt_rational(cls, value, precision=53, rounding=RoundingMode.NEAREST):
        """Round the square root directly from a Rational or an exact fraction."""
        if not hasattr(_f, "sqrt_rational"):
            raise NotImplementedError("Rebuild puremp for Float.sqrt_rational()")
        return cls._own(_f.sqrt_rational(Rational(value), _precision(precision),
                                         _mode(rounding, RoundingMode)), ValueError)

    def fma(self, multiplier, addend, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("fma", (multiplier, addend), precision, rounding)

    def gamma(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("gamma", (), precision, rounding)

    def ln_gamma(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("ln_gamma", (), precision, rounding)

    def zeta(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("zeta", (), precision, rounding)

    def gamma_p_inv(self, q, precision=None, rounding=RoundingMode.NEAREST):
        """Find x with regularized lower gamma P(self, x) = q."""
        return self._math("gamma_p_inv", (q,), precision, rounding)

    def gamma_q_inv(self, q, precision=None, rounding=RoundingMode.NEAREST):
        """Find x with regularized upper gamma Q(self, x) = q."""
        return self._math("gamma_q_inv", (q,), precision, rounding)

    def regularized_beta_inv(self, b, q, precision=None, rounding=RoundingMode.NEAREST):
        """Find x with regularized beta I_x(self, b) = q."""
        return self._math("regularized_beta_inv", (b, q), precision, rounding)

    def regularized_beta_complement_inv(self, b, q, precision=None, rounding=RoundingMode.NEAREST):
        """Invert the upper beta tail at q without subtracting q from one."""
        return self._math("regularized_beta_complement_inv", (b, q), precision, rounding)

    def lambert_w(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the principal real branch of Lambert W, for x >= -1/e."""
        return self._math("lambert_w", (), precision, rounding)

    def lambert_wm1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the lower real branch of Lambert W, for -1/e <= x < 0."""
        return self._math("lambert_wm1", (), precision, rounding)

    def ei(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the real exponential integral Ei(x) for nonzero x."""
        return self._math("ei", (), precision, rounding)

    def e1(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the exponential integral E1(x) = -Ei(-x) for x > 0."""
        return self._math("e1", (), precision, rounding)

    def si(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the sine integral Si(x)."""
        return self._math("si", (), precision, rounding)

    def ci(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the cosine integral Ci(x) for x > 0."""
        return self._math("ci", (), precision, rounding)

    def cin(self, precision=None, rounding=RoundingMode.NEAREST):
        """Integrate (1 - cos(t))/t from zero to x, including near zero."""
        return self._math("cin", (), precision, rounding)

    def shi(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the hyperbolic sine integral Shi(x)."""
        return self._math("shi", (), precision, rounding)

    def chi(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the hyperbolic cosine integral Chi(x) for x > 0."""
        return self._math("chi", (), precision, rounding)

    def si_ci(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return Si(x) and Ci(x) together for x > 0."""
        return self._pair("si_ci", precision, rounding)

    def shi_chi(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return Shi(x) and Chi(x) together for x > 0."""
        return self._pair("shi_chi", precision, rounding)

    def fresnel_c(self, precision=None, rounding=RoundingMode.NEAREST):
        """Integrate cos(pi*t**2/2) from zero to x."""
        return self._math("fresnel_c", (), precision, rounding)

    def fresnel_s(self, precision=None, rounding=RoundingMode.NEAREST):
        """Integrate sin(pi*t**2/2) from zero to x."""
        return self._math("fresnel_s", (), precision, rounding)

    def elliptic_k(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the complete first elliptic integral K(m) with m = self = k**2."""
        return self._math("elliptic_k", (), precision, rounding)

    def elliptic_e(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the complete second elliptic integral E(m) with m = self = k**2."""
        return self._math("elliptic_e", (), precision, rounding)

    def elliptic_pi(self, n, precision=None, rounding=RoundingMode.NEAREST):
        """Return the complete third elliptic integral with characteristic n < 1 and m = self."""
        return self._math("elliptic_pi", (n,), precision, rounding)

    def elliptic_f(self, phi, precision=None, rounding=RoundingMode.NEAREST):
        """Return F(phi | m) for parameter m = self and amplitude phi in radians."""
        return self._math("elliptic_f", (phi,), precision, rounding)

    def incomplete_elliptic_e(self, phi, precision=None, rounding=RoundingMode.NEAREST):
        """Return E(phi | m) for parameter m = self and amplitude phi in radians."""
        return self._math("incomplete_elliptic_e", (phi,), precision, rounding)

    def incomplete_elliptic_pi(self, n, phi, precision=None, rounding=RoundingMode.NEAREST):
        """Return the third elliptic integral at amplitude phi in radians, n < 1, m = self."""
        return self._math("incomplete_elliptic_pi", (n, phi), precision, rounding)

    def jacobi_sn(self, u, precision=None, rounding=RoundingMode.NEAREST):
        """Return Jacobi sn(u | m) with m = self in [0, 1]."""
        return self._math("jacobi_sn", (u,), precision, rounding)

    def jacobi_cn(self, u, precision=None, rounding=RoundingMode.NEAREST):
        """Return Jacobi cn(u | m) with m = self in [0, 1]."""
        return self._math("jacobi_cn", (u,), precision, rounding)

    def jacobi_dn(self, u, precision=None, rounding=RoundingMode.NEAREST):
        """Return Jacobi dn(u | m) with m = self in [0, 1]."""
        return self._math("jacobi_dn", (u,), precision, rounding)

    def riemann_siegel_theta(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the continuous Riemann-Siegel phase theta(t) with theta(0)=0."""
        return self._special("riemann_siegel_theta", precision, rounding)

    def riemann_siegel_theta_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the derivative of the continuous Riemann-Siegel phase."""
        return self._special("riemann_siegel_theta_derivative", precision, rounding)

    @classmethod
    def gram_point(cls, n, precision=53, rounding=RoundingMode.NEAREST):
        """Solve theta(t) = n*pi on the increasing branch for -1 <= n <= 3068616521."""
        op = _f.require("gram_point")
        return cls._own(op(_integer(n, 64, signed=True), _precision(precision),
                           _mode(rounding, RoundingMode)), ValueError)

    def zeta_zero_count(self, budget=1024):
        """Count nontrivial zeros with positive height through this height in [1, 65536]."""
        n = _f.require("zeta_zero_count")(self, _size(budget))
        if n == _Size(-1).value:
            raise ValueError("could not certify the zeta zero count")
        return n

    def hardy_z_and_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Evaluate Hardy Z and its derivative with one shared sum."""
        return self._value_and_slope("hardy_z_and_derivative", (), precision, rounding)

    def hardy_z(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the real Hardy function Z(t) on the critical line."""
        return self._special("hardy_z", precision, rounding)

    def hardy_z_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the derivative of Hardy Z with respect to t."""
        return self._special("hardy_z_derivative", precision, rounding)

    def digamma(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("digamma", (), precision, rounding)

    def airy_ai(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("airy_ai", (), precision, rounding)

    def airy_bi(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._math("airy_bi", (), precision, rounding)

    def _ordered(self, name, order, precision, rounding):
        operation = getattr(_f, name, None)
        if operation is None:
            raise NotImplementedError(f"Rebuild the puremp library to enable Float.{name}()")
        n = (_integer(order, 32) if name in _U32_ORDERS else
             _integer(order, 64, signed=name != "polygamma"))
        bits = self.precision if precision is None else _precision(precision)
        return self._own(operation(self, n, bits, _mode(rounding, RoundingMode)), ValueError)

    def bessel_j(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("bessel_j", order, precision, rounding)

    def bessel_i(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("bessel_i", order, precision, rounding)

    def bessel_y(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("bessel_y", order, precision, rounding)

    def bessel_k(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("bessel_k", order, precision, rounding)

    def spherical_bessel_j(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("spherical_bessel_j", order, precision, rounding)

    def spherical_bessel_y(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("spherical_bessel_y", order, precision, rounding)

    def spherical_bessel_i(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("spherical_bessel_i", order, precision, rounding)

    def spherical_bessel_k(self, order, precision=None, rounding=RoundingMode.NEAREST):
        """Modified spherical Bessel function with k₀(x) = π exp(−x)/(2x)."""
        return self._ordered("spherical_bessel_k", order, precision, rounding)

    def struve_h(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("struve_h", order, precision, rounding)

    def struve_l(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("struve_l", order, precision, rounding)

    def polygamma(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("polygamma", order, precision, rounding)

    def polylog(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._ordered("polylog", order, precision, rounding)

    @classmethod
    def _constant(cls, name, precision, rounding):
        operation = getattr(_f, name, None)
        if operation is None:
            raise NotImplementedError(f"Rebuild the puremp library to enable Float.{name}()")
        return cls._own(operation(_precision(precision), _mode(rounding, RoundingMode)))

    @classmethod
    def e(cls, precision=53, rounding=RoundingMode.NEAREST):
        return cls._constant("e", precision, rounding)

    @classmethod
    def ln2(cls, precision=53, rounding=RoundingMode.NEAREST):
        return cls._constant("ln2", precision, rounding)

    @classmethod
    def euler_gamma(cls, precision=53, rounding=RoundingMode.NEAREST):
        return cls._constant("euler_gamma", precision, rounding)

    @classmethod
    def catalan(cls, precision=53, rounding=RoundingMode.NEAREST):
        return cls._constant("catalan", precision, rounding)

    @classmethod
    def tau(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Return the full turn in radians, 2 pi."""
        return cls._constant("tau", precision, rounding)

    @classmethod
    def sqrt_pi(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Return the square root of pi."""
        return cls._constant("sqrt_pi", precision, rounding)

    @classmethod
    def inv_pi(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Return the reciprocal of pi."""
        return cls._constant("inv_pi", precision, rounding)

    @classmethod
    def golden_ratio(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Return the golden ratio (1 + sqrt(5))/2."""
        return cls._constant("golden_ratio", precision, rounding)

    @classmethod
    def apery(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Return Apéry's constant zeta(3)."""
        return cls._constant("apery", precision, rounding)

    @classmethod
    def glaisher(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Return the Glaisher–Kinkelin constant."""
        return cls._constant("glaisher", precision, rounding)

    @classmethod
    def khinchin(cls, precision=53, rounding=RoundingMode.NEAREST):
        """Return Khinchin's continued fraction constant."""
        return cls._constant("khinchin", precision, rounding)

    @staticmethod
    def _stieltjes(name, n, precision, rounding, a):
        if precision is None:
            precision = a.precision if isinstance(a, Float) else 53
        args = (_integer(n, 64), _precision(precision), _mode(rounding, RoundingMode))
        if a is None:
            return _f.require(name)(*args)
        if isinstance(a, Rational):
            return _f.require("generalized_" + name + "_rational")(a, *args)
        shift = Float._coerce(a)
        if shift is NotImplemented:
            raise TypeError("expected a real shift")
        return _f.require("generalized_" + name)(shift, *args)

    @classmethod
    def stieltjes(cls, n, precision=None, rounding=RoundingMode.NEAREST, *, a=None):
        """Return gamma_n(a), with a=1 by default and 0 <= n <= 256."""
        return cls._own(cls._stieltjes("stieltjes", n, precision, rounding, a), ValueError)

    @classmethod
    def stieltjes_constants(cls, n, precision=None, rounding=RoundingMode.NEAREST, *, a=None):
        """Return gamma_0(a) through gamma_n(a) in a single expansion."""
        ptr = cls._stieltjes("stieltjes_constants", n, precision, rounding, a)
        return FloatMatrix._own(ptr, ValueError)[0]

    def erf_inv(self, precision=None, rounding=None):
        name = "erf_inv" if rounding is None else "erf_inv_rounded"
        return self._math(name, (), precision, rounding)

    def erfc_inv(self, precision=None, rounding=None):
        name = "erfc_inv" if rounding is None else "erfc_inv_rounded"
        return self._math(name, (), precision, rounding)

    def gamma_p(self, x, precision=None, rounding=None):
        name = "gamma_p" if rounding is None else "gamma_p_rounded"
        return self._math(name, (x,), precision, rounding)

    def gamma_q(self, x, precision=None, rounding=None):
        name = "gamma_q" if rounding is None else "gamma_q_rounded"
        return self._math(name, (x,), precision, rounding)

    def lower_incomplete_gamma(self, x, precision=None, rounding=None):
        name = "lower_incomplete_gamma" if rounding is None else "lower_incomplete_gamma_rounded"
        return self._math(name, (x,), precision, rounding)

    def upper_incomplete_gamma(self, x, precision=None, rounding=None):
        name = "upper_incomplete_gamma" if rounding is None else "upper_incomplete_gamma_rounded"
        return self._math(name, (x,), precision, rounding)

    def regularized_beta(self, b, x, precision=None, rounding=None):
        name = "regularized_beta" if rounding is None else "regularized_beta_rounded"
        return self._math(name, (b, x), precision, rounding)

    def regularized_beta_complement(self, b, x, precision=None, rounding=None):
        name = "regularized_beta_complement" if rounding is None else "regularized_beta_complement_rounded"
        return self._math(name, (b, x), precision, rounding)

    def incomplete_beta(self, b, x, precision=None, rounding=None):
        name = "incomplete_beta" if rounding is None else "incomplete_beta_rounded"
        return self._math(name, (b, x), precision, rounding)

    # NumPy's object loops call these method names directly. Keep NumPy
    # optional and preserve the operand precision through each operation.
    log = ln
    arcsin = asin
    arccos = acos
    arctan = atan
    arctan2 = atan2
    arcsinh = asinh
    arccosh = acosh
    arctanh = atanh

    def __pow__(self, exponent, modulo=None):
        if modulo is not None:
            return NotImplemented
        return self.pow(exponent)


class Decimal(_Number):
    """Base-10 numbers retaining scale. Use div or div_quantized for division."""

    __slots__ = ()
    _api = _d

    def __new__(cls, value=0):
        if isinstance(value, cls):
            return value
        if isinstance(value, (int, Int)):
            value = _int_text(value)
        return cls._own(_d.from_str(_text(value)), ValueError)

    def to_scientific_string(self):
        return _read(_d.to_scientific_string(self))

    def __str__(self):
        text = self.to_scientific_string()
        if abs(int(text.partition("e")[2])) > 10000:
            return text
        return super().__str__()

    def __float__(self):
        return float(self.to_scientific_string())

    def __repr__(self):
        return f"Decimal({self.to_scientific_string()!r})"

    def __reduce__(self):
        # Plain notation loses positive exponents, including the scale of zero.
        return Decimal, (self.to_scientific_string(),)

    def __pow__(self, exponent, modulo=None):
        if modulo is not None:
            return NotImplemented
        return self._own(_d.pow(self, _integer(exponent, 32)))

    def div(self, other, digits, rounding=Rounding.HALF_EVEN):
        """Divide to the requested number of significant decimal digits."""
        other = Decimal(other)
        if not other:
            raise ZeroDivisionError("zero divisor")
        digits = _integer(digits, 32, positive=True)
        return self._own(_d.div(self, other, digits, _mode(rounding, Rounding)))

    def div_quantized(self, other, exponent, rounding=Rounding.HALF_EVEN):
        """Divide and round once to a multiple of 10**exponent."""
        other = Decimal(other)
        if not other:
            raise ZeroDivisionError("zero divisor")
        exponent = _integer(exponent, 64, signed=True)
        return self._own(_d.div_quantized(self, other, exponent, _mode(rounding, Rounding)))

    def quantize(self, exponent, rounding=Rounding.HALF_EVEN):
        """Round to a multiple of 10**exponent."""
        exponent = _integer(exponent, 64, signed=True)
        return self._own(_d.quantize(self, exponent, _mode(rounding, Rounding)))

    def sqrt(self, digits, rounding=Rounding.HALF_EVEN):
        if self < 0:
            raise ValueError("negative decimal square root")
        digits = _integer(digits, 32, positive=True)
        return self._own(_d.sqrt(self, digits, _mode(rounding, Rounding)))


def _working_precision(precision, *values):
    if precision is None:
        precision = max((v.precision for v in values if isinstance(v, Float)), default=53)
    return _integer(precision, 30, positive=True)


class _Pair(_Arithmetic):
    __slots__ = ()

    def _divide(self, other, reverse=False):
        other = self._coerce(other)
        if other is NotImplemented:
            return NotImplemented
        a, b = (other, self) if reverse else (self, other)
        if b._contains_zero():
            raise ZeroDivisionError("divisor includes zero")
        return self._own(self._api.div(a, b))

    def __truediv__(self, other):
        return self._divide(other)

    def __rtruediv__(self, other):
        return self._divide(other, reverse=True)

    def sqrt(self):
        return self._own(self._api.sqrt(self), ValueError)


class Complex(_Pair, _ZetaFunctions):
    """Finite complex number with two binary Float components."""

    __slots__ = ()
    _api = _c

    def __new__(cls, real=0, imag=None, precision=None):
        cls._require_api()
        if isinstance(real, (cls, complex)):
            if imag is not None:
                raise TypeError("cannot specify an imaginary component twice")
            if isinstance(real, cls) and precision is None:
                return real
            real, imag = real.real, real.imag
        if imag is None:
            imag = 0
        p = _working_precision(precision, real, imag)
        return cls._own(_c.new(Float(real, p), Float(imag, p)), ValueError)

    @property
    def real(self):
        return Float._own(_c.real(self))

    @property
    def imag(self):
        return Float._own(_c.imag(self))

    @property
    def precision(self):
        return _c.precision(self) if hasattr(_c, "precision") else self.real.precision

    def __reduce__(self):
        return type(self), (self.real, self.imag)

    def __repr__(self):
        return f"Complex({self.real!r}, {self.imag!r})"

    def __str__(self):
        imag = str(self.imag)
        return f"({self.real}{'' if imag.startswith('-') else '+'}{imag}j)"

    def __complex__(self):
        return complex(float(self.real), float(self.imag))

    def _coerce(self, other):
        if isinstance(other, Complex):
            return other
        if isinstance(other, Float):
            return Complex(other)
        if isinstance(other, (int, Int)):
            return Complex(other, precision=max(self.precision, int(other).bit_length()))
        if isinstance(other, (float, complex)):
            return Complex(other, precision=max(self.precision, 53))
        if isinstance(other, Rational):
            return Complex(other, precision=self.precision)
        return NotImplemented

    def __eq__(self, other):
        if isinstance(other, (Complex, complex)):
            return self.real == other.real and self.imag == other.imag
        if isinstance(other, (Float, int, Int, float)):
            return not self.imag and self.real == other
        return NotImplemented

    def _contains_zero(self):
        return not self.real and not self.imag

    def __bool__(self):
        return not self._contains_zero()

    def __abs__(self):
        return Float._own(_c.abs(self))

    def __neg__(self):
        return Complex(-self.real, -self.imag)

    def conjugate(self):
        return self._own(_c.conj(self))

    def _rounded(self, name, inputs, precision, rounding):
        op = getattr(_c, name, None)
        if op is None:
            raise NotImplementedError("Rebuild puremp for rounded complex arithmetic")
        values = [self._coerce(x) for x in inputs]
        if any(x is NotImplemented for x in values):
            raise TypeError("expected complex or real numbers")
        if name == "div_rounded" and not values[0]:
            raise ZeroDivisionError("zero complex divisor")
        bits = (_precision(precision) if precision is not None else
                max(self.precision, *(x.precision for x in values)))
        return self._own(op(self, *values, bits, _mode(rounding, RoundingMode)), ValueError)

    def mul(self, other, precision=None, rounding=RoundingMode.NEAREST):
        """Product with one rounding per component."""
        return self._rounded("mul_rounded", (other,), precision, rounding)

    def div(self, other, precision=None, rounding=RoundingMode.NEAREST):
        """Quotient with one rounding per component."""
        return self._rounded("div_rounded", (other,), precision, rounding)

    def fma(self, multiplier, addend, precision=None, rounding=RoundingMode.NEAREST):
        """Return self * multiplier + addend with one rounding per component."""
        return self._rounded("fma", (multiplier, addend), precision, rounding)

    @classmethod
    def _vector_value(cls, x):
        if isinstance(x, (int, Int)):
            return cls(x, precision=max(53, int(x).bit_length()))
        if isinstance(x, (cls, Float, complex, float)):
            return cls(x)
        raise TypeError("expected Complex, Float, integer, native float or complex operands")

    @classmethod
    def _reduce(cls, name, vectors, precision, rounding):
        op = getattr(_c, name, None)
        if op is None:
            raise NotImplementedError(f"Rebuild puremp for Complex.{name}()")

        # Keep all converted inputs alive while the C function borrows them.
        values = [[cls._vector_value(x) for x in vector] for vector in vectors]
        n = len(values[0])
        if any(len(v) != n for v in values):
            raise ValueError("complex products require equal lengths")
        bits = (_precision(precision) if precision is not None else
                max((x.precision for v in values for x in v), default=53))
        arrays = [(_C * n)(*(x._as_parameter_ for x in v)) for v in values]
        result = op(*arrays, n, bits, _mode(rounding, RoundingMode))
        owner = Float if name in ("norm", "squared_norm") else cls
        return owner._own(result, ValueError)

    @classmethod
    def sum(cls, values, precision=None, rounding=RoundingMode.NEAREST):
        """Sum with one rounding per component. The empty sum is zero."""
        return cls._reduce("sum", (values,), precision, rounding)

    @classmethod
    def dot(cls, xs, ys, precision=None, rounding=RoundingMode.NEAREST):
        """Bilinear dot product without conjugation."""
        return cls._reduce("dot", (xs, ys), precision, rounding)

    @classmethod
    def inner_product(cls, xs, ys, precision=None, rounding=RoundingMode.NEAREST):
        """Hermitian inner product, conjugating the first input."""
        return cls._reduce("inner_product", (xs, ys), precision, rounding)

    @classmethod
    def squared_norm(cls, values, precision=None, rounding=RoundingMode.NEAREST):
        """Sum of squared magnitudes with one final rounding."""
        return cls._reduce("squared_norm", (values,), precision, rounding)

    @classmethod
    def norm(cls, values, precision=None, rounding=RoundingMode.NEAREST):
        """Euclidean length with one final rounding."""
        return cls._reduce("norm", (values,), precision, rounding)

    def digamma(self, precision=None, rounding=RoundingMode.NEAREST):
        return self._special("digamma", precision, rounding)

    def polygamma(self, order, precision=None, rounding=RoundingMode.NEAREST):
        return self._special("polygamma", precision, rounding, _integer(order, 64))

    def gamma_r(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return pi**(-s/2) Gamma(s/2)."""
        return self._special("gamma_r", precision, rounding)

    def gamma_r_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the first derivative of Gamma_R(s)."""
        return self._special("gamma_r_derivative", precision, rounding)

    def gamma_c(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return 2 (2 pi)**(-s) Gamma(s)."""
        return self._special("gamma_c", precision, rounding)

    def gamma_c_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the first derivative of Gamma_C(s)."""
        return self._special("gamma_c_derivative", precision, rounding)

    def completed_zeta(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return Gamma_R(s) zeta(s), with poles at s=0 and s=1."""
        return self._special("completed_zeta", precision, rounding)

    def completed_zeta_derivative(self, precision=None, rounding=RoundingMode.NEAREST):
        """Return the first derivative of Gamma_R(s) zeta(s)."""
        return self._special("completed_zeta_derivative", precision, rounding)


def _ordered(lo, hi):
    # Check before rounding, since two reversed values may round to the same
    # representable number. For a Float endpoint compare the exact other value
    # on its binary grid in the direction that cannot admit a reversed pair.
    if isinstance(lo, float):
        lo = Float(lo)
    if isinstance(hi, float):
        hi = Float(hi)
    if isinstance(lo, Float):
        if isinstance(hi, Float):
            return lo <= hi
        return lo <= Float(hi, lo.precision, RoundingMode.TOWARD_NEGATIVE)
    if isinstance(hi, Float):
        return Float(lo, hi.precision, RoundingMode.TOWARD_POSITIVE) <= hi
    return Rational(lo) <= Rational(hi)


CertifiedZero = _namedtuple("CertifiedZero", "enclosure unique evaluations")
CertifiedZero.__doc__ = """A root bracket, proof of uniqueness within it and evaluation count."""


class Interval(_Pair):
    """Nonempty real interval with outward-rounded Float endpoints."""

    __slots__ = ()
    _api = _v

    def __new__(cls, lower, upper=None, precision=None):
        cls._require_api()
        if isinstance(lower, cls):
            if upper is not None:
                raise TypeError("cannot supply another upper bound for an interval")
            if precision is None:
                return lower
            lower, upper = lower.lower, lower.upper
        p = _working_precision(precision, lower, upper)
        if upper is None:
            upper = lower
        elif not _ordered(lower, upper):
            raise ValueError("interval endpoints must be ordered")
        lo = Float(lower, p, RoundingMode.TOWARD_NEGATIVE)
        hi = Float(upper, p, RoundingMode.TOWARD_POSITIVE)
        return cls._own(_v.new(lo, hi, p), ValueError)

    @property
    def lower(self):
        return Float._own(_v.lower(self))

    @property
    def upper(self):
        return Float._own(_v.upper(self))

    @property
    def precision(self):
        return _v.precision(self)

    def __reduce__(self):
        return type(self), (self.lower, self.upper, self.precision)

    def __str__(self):
        return f"[{self.lower}, {self.upper}]"

    def __repr__(self):
        return f"Interval({self.lower!r}, {self.upper!r}, precision={self.precision})"

    def _coerce(self, other):
        if isinstance(other, Interval):
            return other
        if isinstance(other, Float):
            return Interval(other)
        if isinstance(other, (Int, int, Rational, float)):
            return Interval(other, precision=self.precision)
        return NotImplemented

    def __eq__(self, other):
        if not isinstance(other, Interval):
            return NotImplemented
        return self.lower == other.lower and self.upper == other.upper

    def _contains_float(self, value):
        result = _v.contains(self, value)
        if result < 0:
            raise ArithmeticError("puremp containment check failed")
        return bool(result)

    def contains(self, value):
        """Check membership, or full containment of another interval."""
        if isinstance(value, Interval):
            return self._contains_float(value.lower) and self._contains_float(value.upper)
        if isinstance(value, Float):
            return self._contains_float(value)
        # A nonrepresentable value lies in this closed interval exactly when
        # both neighboring representable values do.
        p = self.precision
        return self._contains_float(Float(value, p, RoundingMode.TOWARD_NEGATIVE)) and (
            self._contains_float(Float(value, p, RoundingMode.TOWARD_POSITIVE))
        )

    __contains__ = contains

    def _contains_zero(self):
        return self._contains_float(Float(0, 1))

    def exp(self):
        return self._own(_v.exp(self))

    def ln(self):
        return self._own(_v.ln(self), ValueError)

    def sin(self):
        return self._own(_v.sin(self))

    def cos(self):
        return self._own(_v.cos(self))

    def tan(self):
        return self._own(_v.tan(self), ValueError)

    def powi(self, exponent):
        """Enclose an integer power. Negative exponents require an interval excluding zero."""
        op = _v.require("powi")
        return self._own(op(self, _integer(exponent, 64, signed=True)), ValueError)

    def pow_ratio(self, numerator, denominator):
        """Enclose a real rational power over the entire interval."""
        op = _v.require("pow_ratio")
        return self._own(op(self, _integer(numerator, 64, signed=True),
                            _integer(denominator, 32)), ValueError)

    def hardy_z(self):
        """Enclose Hardy Z throughout this interval within [-65536, 65536]."""
        return self._own(_v.require("hardy_z")(self), ValueError)

    def hardy_z_derivative(self):
        """Enclose the derivative of Hardy Z throughout this interval."""
        return self._own(_v.require("hardy_z_derivative")(self), ValueError)

    def hardy_z_zero(self, tolerance, budget=96):
        """Refine a sign-changing interval to a CertifiedZero of Hardy Z.

        The tolerance is an absolute width. The unique flag concerns the
        returned enclosure only. The budget includes derivative evaluations.
        """
        return self._hardy_zero(_v.require("hardy_z_zero"), tolerance, budget)

    def _hardy_zero(self, op, tolerance, budget, *args):
        if not isinstance(tolerance, Float):
            tolerance = Float(tolerance, self.precision, RoundingMode.TOWARD_NEGATIVE)
        unique, evaluations = _CInt(), _Size()
        ptr = op(*args, self, tolerance, _size(budget), _ct.byref(unique), _ct.byref(evaluations))
        return CertifiedZero(self._own(ptr, ValueError), bool(unique.value), evaluations.value)

    def hardy_z_zeros(self, tolerance, budget=1024):
        """Return all Hardy Z zeros as a tuple of disjoint intervals in order.

        Each interval certifies one simple zero with width at most tolerance.
        The budget covers all Z and derivative evaluations. A failed search
        raises ValueError without returning partial results.
        """
        return self._hardy_zeros(_v.require("hardy_z_zeros"), tolerance, budget)

    def _hardy_zeros(self, op, tolerance, budget, *args):
        if not isinstance(tolerance, Float):
            tolerance = Float(tolerance, self.precision, RoundingMode.TOWARD_NEGATIVE)
        roots = op(*args, self, tolerance, _size(budget))
        if not roots:
            raise ValueError("Hardy Z zero isolation failed")
        try:
            return tuple(self._own(_interval_list.get(roots, i))
                         for i in range(_interval_list.len(roots)))
        finally:
            _interval_list.free(roots)


class _MatrixBase(_Handle):
    __slots__ = ()

    @classmethod
    def _build(cls, rows, convert):
        if isinstance(rows, (str, bytes)):
            raise TypeError("expected a sequence of matrix rows")
        values = []
        cols = None
        count = 0
        for row in rows:
            if isinstance(row, (str, bytes)):
                raise TypeError("expected a sequence of entries in each row")
            row = tuple(row)
            if cols is None:
                cols = len(row)
            elif len(row) != cols:
                raise ValueError("matrix rows must have the same length")
            values.extend(convert(x) for x in row)
            count += 1
        # Keep the owners in values alive while C copies every value.
        pointers = (cls._scalar._api.ptr * len(values))(*(q._as_parameter_ for q in values))
        pointers._owners = values
        return cls._own(cls._api.new(count, cols or 0, pointers, len(values)), ValueError)

    def _dimension(self, operation):
        result = operation(self)
        if result == _Size(-1).value:
            raise ArithmeticError("puremp matrix operation failed")
        return result

    @property
    def rows(self):
        return self._dimension(self._api.rows)

    @property
    def cols(self):
        return self._dimension(self._api.cols)

    @property
    def shape(self):
        return self.rows, self.cols

    def __len__(self):
        return self.rows

    @staticmethod
    def _index(index, size):
        index = _op.index(index)
        if index < 0:
            index += size
        if not 0 <= index < size:
            raise IndexError("matrix index out of range")
        return index

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("expected a row and a column")
            i, j = key
            i = self._index(i, self.rows)
            j = self._index(j, self.cols)
            return self._scalar._own(self._api.get(self, i, j))
        i = self._index(key, self.rows)
        return tuple(self._scalar._own(self._api.get(self, i, j)) for j in range(self.cols))

    def __reduce__(self):
        if not self.rows and self.cols:
            return type(self).transpose, (self.transpose(),)
        return type(self), (tuple(self),)

    def __repr__(self):
        if not self.rows and self.cols:
            return f"{self.transpose()!r}.transpose()"
        return f"{type(self).__name__}({list(self)!r})"

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return NotImplemented
        return self.shape == other.shape and all(a == b for a, b in zip(self, other))

    def transpose(self):
        return self._own(self._api.transpose(self))

    T = property(transpose)

    @classmethod
    def from_numpy(cls, array, **options):
        """Copy a two-dimensional array without routing integers through float."""
        import numpy as np

        array = np.asarray(array)
        if array.ndim != 2:
            raise ValueError("expected a two-dimensional array")
        if array.dtype.kind not in "biufO" or (array.dtype.kind == "f" and array.itemsize > 8):
            raise TypeError("expected integer, binary16/32/64 or object entries")
        if not array.shape[0]:
            cls._require_api()
            return cls._own(cls._api.new(0, array.shape[1], None, 0), ValueError)
        return cls(array.tolist(), **options)

    def to_numpy(self, dtype=None):
        """Copy to an object array by default. Numeric dtypes can lose precision."""
        import numpy as np

        return np.array(list(self), dtype=object if dtype is None else dtype).reshape(self.shape)

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("puremp matrices require a copy")
        return self.to_numpy(dtype)


class Matrix(_MatrixBase):
    """Immutable rectangular matrix of exact Rational entries."""

    __slots__ = ()
    _api = _m
    _scalar = Rational

    def __new__(cls, rows):
        cls._require_api()
        if isinstance(rows, cls):
            return rows
        if isinstance(rows, (str, bytes)) or not hasattr(_m, "from_i64"):
            return cls._build(rows, Rational)

        # Retain each row once so a generator can switch to the general
        # rational builder without dropping any entries. ctypes silently
        # wraps out-of-range integers, so check every value before packing.
        pending = iter(rows)
        saved = []
        small = True
        for row in pending:
            if isinstance(row, (str, bytes)):
                raise TypeError("expected a sequence of entries in each row")
            row = tuple(row)
            if saved and len(row) != len(saved[0]):
                raise ValueError("matrix rows must have the same length")
            for x in row:
                if type(x) is int:
                    if not -(1 << 63) <= x < (1 << 63):
                        small = False
                elif isinstance(x, Int):
                    small = False
                else:
                    from itertools import chain
                    return cls._build(chain(saved, (row,), pending), Rational)
            saved.append(row)

        nrows = len(saved)
        ncols = len(saved[0]) if saved else 0
        count = nrows * ncols
        entries = (x for row in saved for x in row)
        if small:
            data = (_I64 * count)(*entries)
            return cls._own(_m.from_i64(nrows, ncols, data, count), ValueError)
        if not hasattr(_m, "from_ints"):
            return cls._build(saved, Rational)
        owners = [Int(x) for x in entries]
        data = (_I * count)(*(x._as_parameter_ for x in owners))
        data._owners = owners
        return cls._own(_m.from_ints(nrows, ncols, data, count), ValueError)

    def integer(self, row, col):
        """Copy an integral entry as an Int. Raise ValueError for a fraction."""
        if not hasattr(_m, "get_integer"):
            # Older libraries print an integer without a denominator.
            return Int(str(self[row, col]))
        # The native getter checks both dimensions. Only fetch the shape
        # to normalize negative indices or distinguish an index error.
        i, j = _op.index(row), _op.index(col)
        if i < 0 or j < 0:
            i = self._index(i, self.rows)
            j = self._index(j, self.cols)
        if max(i, j) > _Size(-1).value:
            raise IndexError("matrix index out of range")
        result = _m.get_integer(self, i, j)
        if not result:
            if i >= self.rows or j >= self.cols:
                raise IndexError("matrix index out of range")
            raise ValueError("matrix entry is not integral")
        return Int._own(result)

    def _binary(self, operation, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self._own(operation(self, other), ValueError)

    def __add__(self, other):
        return self._binary(_m.add, other)

    def __sub__(self, other):
        return self._binary(_m.sub, other)

    def __matmul__(self, other):
        return self._binary(_m.mul, other)

    def rank(self):
        return self._dimension(_m.rank)

    def determinant(self):
        return Rational._own(_m.determinant(self), ValueError)

    def inverse(self):
        return self._own(_m.inverse(self), ValueError)

    def rref(self):
        """Return the reduced row echelon form and zero-based pivot columns."""
        capacity = min(self.shape)
        indices = (_Size * capacity)()
        rank = _Size()
        ptr = _m.require("rref")(self, indices, capacity, _ct.byref(rank))
        return self._own(ptr, ValueError), tuple(indices[:rank.value])

    def skeleton_indices(self):
        """Select a nonsingular maximal minor, returning row and column indices."""
        capacity = min(self.shape)
        rows, cols = (_Size * capacity)(), (_Size * capacity)()
        rank = _m.require("skeleton_indices")(self, rows, cols, capacity)
        if rank > capacity:
            raise ValueError("could not select a maximal minor")
        return tuple(rows[:rank]), tuple(cols[:rank])

    def _pair(self, name, *args):
        second = _M()
        first = _m.require(name)(self, *args, _ct.byref(second))
        return self._own(first, ValueError), self._own(second, ValueError)

    def rank_factorization(self):
        """Return independent columns C and their coordinates R with C @ R == self."""
        return self._pair("rank_factorization")

    def image_and_kernel(self):
        """Bases of the image and kernel from one elimination."""
        return self._pair("image_and_kernel")

    def jordan_block_lengths(self, eigenvalue=0):
        """Ascending block lengths at a given rational eigenvalue."""
        n = min(self.shape)
        lengths = (_Size * n)()
        count = _m.require("jordan_block_lengths")(self, Rational(eigenvalue), lengths, n)
        if count > n:
            raise ValueError("expected a square matrix")
        return tuple(lengths[:count])

    def jordan_chains(self, eigenvalue=0):
        """Generalized eigenvectors as columns and their chain lengths."""
        n = min(self.shape)
        lengths, count = (_Size * n)(), _Size()
        ptr = _m.require("jordan_chains")(self, Rational(eigenvalue), lengths, n, _ct.byref(count))
        return self._own(ptr, ValueError), tuple(lengths[:count.value])

    def spectral_projector(self, eigenvalue=0):
        """Project onto a full generalized eigenspace along the other components."""
        return self._own(_m.require("spectral_projector")(self, Rational(eigenvalue)), ValueError)

    def drazin_inverse(self):
        """Return the Drazin inverse and its index."""
        index = _Size()
        ptr = _m.require("drazin_inverse")(self, _ct.byref(index))
        return self._own(ptr, ValueError), index.value

    def solve_sylvester(self, b, c):
        """Solve A X + X B = C. Require a unique solution."""
        return self._own(_m.require("solve_sylvester")(self, Matrix(b), Matrix(c)), ValueError)

    def solve_stein(self, b, c):
        """Solve X − A X B = C. Require a unique solution."""
        return self._own(_m.require("solve_stein")(self, Matrix(b), Matrix(c)), ValueError)

    def solve_continuous_lyapunov(self, q):
        """Solve A X + X Aᵀ + Q = 0. Require a unique solution."""
        return self._own(_m.require("solve_continuous_lyapunov")(self, Matrix(q)), ValueError)

    def solve_discrete_lyapunov(self, q):
        """Solve X = A X Aᵀ + Q. Require a unique solution."""
        return self._own(_m.require("solve_discrete_lyapunov")(self, Matrix(q)), ValueError)

    def characteristic_polynomial(self):
        """Coefficients of det(x I − A) for a nonempty square matrix. Coefficients start at degree zero."""
        column = self._own(_m.require("characteristic_polynomial")(self), ValueError)
        return tuple(x for x, in column)

    def minimal_polynomial(self):
        """Monic polynomial of least degree annihilating A. Coefficients start at degree zero."""
        column = self._own(_m.require("minimal_polynomial")(self), ValueError)
        return tuple(x for x, in column)

    def minimal_polynomial_on(self, rhs):
        """Shortest common recurrence of B, AB, A²B, … . Coefficients start at degree zero."""
        column = self._own(_m.require("minimal_polynomial_on")(self, self._rhs(rhs)), ValueError)
        return tuple(x for x, in column)

    def evaluate_polynomial(self, p):
        """Evaluate p(A), with constants acting as scalar matrices."""
        return self._own(_m.require("evaluate_polynomial")(self, self._rhs(p)), ValueError)

    def apply_polynomial(self, p, rhs):
        """Apply p(A) to B without forming p(A)."""
        return self._own(_m.require("apply_polynomial")(self, self._rhs(p), self._rhs(rhs)), ValueError)

    def evaluate_rational_function(self, p, q):
        """Solve q(A) X = p(A). A singular q(A) is an error."""
        operation = _m.require("evaluate_rational_function")
        return self._own(operation(self, self._rhs(p), self._rhs(q)), ValueError)

    def polynomial_jvp(self, p, direction):
        """Directional derivative of p(A) in direction E."""
        return self._own(_m.require("polynomial_jvp")(self, self._rhs(p), self._rhs(direction)), ValueError)

    def polynomial_vjp(self, p, upstream):
        """Frobenius adjoint of the derivative of p(A) applied to G."""
        return self._own(_m.require("polynomial_vjp")(self, self._rhs(p), self._rhs(upstream)), ValueError)

    def rational_function_jvp(self, p, q, direction):
        """Directional derivative of p(A) / q(A) in direction E."""
        operation = _m.require("rational_function_jvp")
        return self._own(operation(self, self._rhs(p), self._rhs(q), self._rhs(direction)), ValueError)

    def rational_function_vjp(self, p, q, upstream):
        """Frobenius adjoint of the derivative of p(A) / q(A) applied to G."""
        operation = _m.require("rational_function_vjp")
        return self._own(operation(self, self._rhs(p), self._rhs(q), self._rhs(upstream)), ValueError)

    def group_inverse(self):
        """Drazin inverse for index zero or one, otherwise raise ValueError."""
        return self._own(_m.require("group_inverse")(self), ValueError)

    def image_basis(self):
        """The first linearly independent columns, in their original order."""
        return self._own(_m.require("image_basis")(self), ValueError)

    def right_kernel_basis(self):
        """Columns spanning the right kernel in free-variable order."""
        return self._own(_m.require("right_kernel_basis")(self), ValueError)

    @staticmethod
    def _rhs(values):
        if isinstance(values, Matrix):
            return values
        if isinstance(values, (str, bytes)):
            raise TypeError("expected a matrix or a sequence of entries")
        # A flat empty sequence still represents one observation column.
        return Matrix([values]).T

    def solve_columns(self, rhs):
        """Solve A X = B. Inconsistent or nonunique systems raise ValueError."""
        return self._own(_m.require("solve_columns")(self, self._rhs(rhs)), ValueError)

    def solve_affine(self, rhs):
        """Return P, K giving all solutions P + K @ Z. Inconsistency raises ValueError."""
        return self._pair("solve_affine", self._rhs(rhs))

    def pseudoinverse(self):
        """Exact Moore–Penrose inverse for any rank."""
        return self._own(_m.require("pseudoinverse")(self), ValueError)

    def column_projector(self):
        """Orthogonal projection onto the column space."""
        return self._own(_m.require("column_projector")(self), ValueError)

    def row_projector(self):
        """Orthogonal projection onto the row space."""
        return self._own(_m.require("row_projector")(self), ValueError)

    def leverage_scores(self):
        """Return a tuple of diagonal entries of the column projector."""
        h = self._own(_m.require("leverage_scores")(self), ValueError)
        return tuple(x for x, in h)

    def least_squares(self, rhs, *, weights=None):
        """Minimum-norm fit to one sequence or a matrix of observation columns.

        Nonnegative weights multiply squared residuals. Zero drops a row.
        """
        rhs = self._rhs(rhs)
        if weights is None:
            result = _m.require("least_squares")(self, rhs)
        else:
            result = _m.require("weighted_least_squares")(self, rhs, self._rhs(weights))
        return self._own(result, ValueError)

    def ridge_least_squares(self, rhs, lambda_, *, weights=None):
        """Penalize the squared norm of each column of coefficients by lambda_².

        A zero penalty gives least_squares. The penalty and optional
        observation weights must be nonnegative.
        """
        rhs = self._rhs(rhs)
        penalty = Rational(lambda_)
        if weights is None:
            result = _m.require("ridge_least_squares")(self, rhs, penalty)
        else:
            operation = _m.require("weighted_ridge_least_squares")
            result = operation(self, rhs, self._rhs(weights), penalty)
        return self._own(result, ValueError)


RefinedSolution = _namedtuple(
    "RefinedSolution", "solution residual_bound error_bound iterations"
)
RefinedSolution.__doc__ = """Column solution with verified infinity-norm bounds and iteration count."""


@_contextmanager
def _decomposition(api, name, *args):
    """Release each temporary result after copying its independent parts."""
    if not hasattr(_fm, name):
        raise NotImplementedError(f"Rebuild puremp for FloatMatrix.{name}()")
    result = getattr(_fm, name)(*args)
    if not result:
        raise ValueError(f"FloatMatrix.{name}() failed")
    try:
        yield result
    finally:
        api.free(result)


class FloatMatrix(_MatrixBase):
    """Dense finite binary floats, retaining entry precision by default."""

    __slots__ = ()
    _api = _fm
    _scalar = Float

    def __new__(cls, rows, precision=None):
        cls._require_api()
        if isinstance(rows, cls) and precision is None:
            return rows
        if precision is not None:
            precision = _precision(precision)
        return cls._build(rows, lambda x: Float(x, precision))

    @property
    def precision(self):
        """Largest entry precision in bits, or zero for an empty matrix."""
        return _fm.precision(self)

    def _bits(self, precision):
        return (self.precision or 53) if precision is None else _precision(precision)

    def columns(self, first, count):
        """Copy count consecutive columns beginning at the zero-based index first."""
        return self._own(_fm.require("columns")(self, _size(first), _size(count)), ValueError)

    def _binary(self, name, other, precision, rounding, threads=1):
        name, args = _thread_args(name, threads)
        if not isinstance(other, FloatMatrix):
            raise TypeError("expected a FloatMatrix")
        if not hasattr(_fm, name):
            raise NotImplementedError("Rebuild puremp for floating matrix arithmetic")
        bits = ((max(self.precision, other.precision) or 53) if precision is None
                else _precision(precision))
        operation = getattr(_fm, name)
        return self._own(operation(self, other, bits, _mode(rounding, RoundingMode), *args), ValueError)

    def add(self, other, precision=None, rounding=RoundingMode.NEAREST):
        """Add matrices with one rounding per entry."""
        return self._binary("add", other, precision, rounding)

    def sub(self, other, precision=None, rounding=RoundingMode.NEAREST):
        """Subtract matrices with one rounding per entry."""
        return self._binary("sub", other, precision, rounding)

    def matmul(self, other, precision=None, rounding=RoundingMode.NEAREST, *, threads=1):
        """Multiply matrices with one rounding per exact dot product."""
        return self._binary("mul", other, precision, rounding, threads)

    def __add__(self, other):
        return self.add(other) if isinstance(other, FloatMatrix) else NotImplemented

    def __sub__(self, other):
        return self.sub(other) if isinstance(other, FloatMatrix) else NotImplemented

    def __matmul__(self, other):
        return self.matmul(other) if isinstance(other, FloatMatrix) else NotImplemented

    def _rhs(self, rhs, precision, *, multiple=False, parameter=None):
        if precision is None:
            bits = max(self.precision,
                       rhs.precision if isinstance(rhs, FloatMatrix) else 0,
                       parameter.precision if isinstance(parameter, Float) else 0) or 53
        else:
            bits = _precision(precision)
        if not isinstance(rhs, FloatMatrix):
            rhs = FloatMatrix(([x] for x in rhs), precision=bits)
            if not rhs.rows:
                # A flat empty sequence represents one empty column.
                rhs = FloatMatrix([[]]).T
        if rhs.rows != self.rows or (not multiple and rhs.cols != 1):
            raise ValueError("expected a right-hand side with one entry per row")
        return rhs, bits

    @staticmethod
    def _sweeps(count):
        return _integer(count, 8 * _ct.sizeof(_Size))

    def solve(self, rhs, precision=None):
        """Solve a square system by pivoted LU and return a column matrix."""
        rhs, bits = self._rhs(rhs, precision)
        return self._own(_fm.solve(self, rhs, bits), ValueError)

    def solve_refined(self, rhs, precision=None, max_iterations=4):
        """Solve with verified infinity-norm bounds for the stored binary inputs."""
        rhs, bits = self._rhs(rhs, precision)
        with _decomposition(_refined, "solve_refined", self, rhs, bits,
                            self._sweeps(max_iterations)) as result:
            return RefinedSolution(
                self._own(_refined.solution(result)),
                Float._own(_refined.residual_bound(result)),
                Float._own(_refined.error_bound(result)),
                _refined.iterations(result),
            )

    def qr(self, precision=None):
        """Return the thin QR factors (Q, R) of this real matrix."""
        with _decomposition(_qr, "qr", self, self._bits(precision)) as result:
            return self._own(_qr.q(result)), self._own(_qr.r(result))

    def svd(self, precision=None, max_sweeps=64):
        """Return thin (U, singular_values, Vt) with values in descending order."""
        with _decomposition(_svd, "svd", self, self._bits(precision),
                            self._sweeps(max_sweeps)) as result:
            s = self._own(_svd.singular_values(result))
            return (self._own(_svd.u(result)), tuple(x for x, in s), self._own(_svd.vt(result)))

    def singular_values(self, precision=None, max_sweeps=64):
        """Return a descending tuple of singular values without computing vectors."""
        if not hasattr(_fm, "singular_values"):
            raise NotImplementedError("Rebuild puremp for FloatMatrix.singular_values()")
        s = self._own(_fm.singular_values(self, self._bits(precision),
                                          self._sweeps(max_sweeps)), ValueError)
        return tuple(x for x, in s)

    def eigen(self, precision=None, max_steps=256):
        """Return (values, vectors) of Complex entries. Column j belongs to values[j]."""
        with _decomposition(_eigen, "eigen", self, self._bits(precision),
                            self._sweeps(max_steps)) as result:
            indices = range(self.rows)
            values = tuple(Complex._own(_eigen.value(result, j)) for j in indices)
            vectors = tuple(tuple(Complex._own(_eigen.vector(result, i, j)) for j in indices)
                            for i in indices)
            return values, vectors

    def least_squares(self, rhs, precision=None, max_sweeps=64):
        """Fit a sequence or all columns of a FloatMatrix with one minimum-norm SVD solve."""
        rhs, bits = self._rhs(rhs, precision, multiple=True)
        return self._own(_fm.least_squares(self, rhs, bits, self._sweeps(max_sweeps)), ValueError)

    def ridge_least_squares(self, rhs, lambda_, precision=None, max_sweeps=64):
        """Minimize ‖Ax − b‖² + λ² ‖x‖² per column of rhs with one SVD.

        lambda_ must be finite and nonnegative. Zero gives least_squares.
        Supply a flat sequence for one column or a FloatMatrix for several.
        """
        if not hasattr(_fm, "ridge_least_squares"):
            raise NotImplementedError("Rebuild puremp for FloatMatrix.ridge_least_squares()")
        rhs, bits = self._rhs(rhs, precision, multiple=True, parameter=lambda_)
        if not isinstance(lambda_, Float):
            lambda_ = Float(lambda_, bits)
        return self._own(_fm.ridge_least_squares(self, rhs, lambda_, bits,
                                                self._sweeps(max_sweeps)), ValueError)

    def exp(self, precision=None):
        """Matrix exponential of a square matrix."""
        if not hasattr(_fm, "exp"):
            raise NotImplementedError("Rebuild the puremp library to enable FloatMatrix.exp()")
        return self._own(_fm.exp(self, self._bits(precision)), ValueError)

    def log(self, precision=None, max_steps=256):
        """Principal real matrix logarithm with bounded QR and square root steps."""
        if not hasattr(_fm, "log"):
            raise NotImplementedError("Rebuild the puremp library to enable FloatMatrix.log()")
        return self._own(_fm.log(self, self._bits(precision), self._sweeps(max_steps)), ValueError)

    def sqrt(self, precision=None, max_steps=256):
        """Principal real matrix square root with a QR step limit."""
        if not hasattr(_fm, "sqrt"):
            raise NotImplementedError("Rebuild the puremp library to enable FloatMatrix.sqrt()")
        return self._own(_fm.sqrt(self, self._bits(precision), self._sweeps(max_steps)), ValueError)

    def powi(self, exponent, precision=None):
        """Integer matrix power. Negative exponents require an invertible matrix."""
        if not hasattr(_fm, "powi"):
            raise NotImplementedError("Rebuild the puremp library to enable FloatMatrix.powi()")
        n = _integer(exponent, 64, signed=True)
        return self._own(_fm.powi(self, n, self._bits(precision)), ValueError)

    def pow(self, exponent, precision=None, max_steps=256):
        """Matrix power. Nonintegral exponents use the principal real branch."""
        steps = self._sweeps(max_steps)
        if isinstance(exponent, (int, Int)) or hasattr(exponent, "__index__"):
            return self.powi(exponent, precision)
        if not hasattr(_fm, "pow"):
            raise NotImplementedError("Rebuild the puremp library to enable FloatMatrix.pow()")
        bits = self._bits(precision)
        if isinstance(exponent, Float):
            if precision is None:
                bits = max(bits, exponent.precision)
        else:
            exponent = Float(exponent, bits)
        return self._own(_fm.pow(self, exponent, bits, steps), ValueError)

    def __pow__(self, exponent, modulo=None):
        if modulo is not None:
            return NotImplemented
        return self.pow(exponent)

    def solve_sylvester(self, b, c, precision=None, max_steps=256):
        """Solve self @ X + X @ b = c. Both arguments must be FloatMatrix objects."""
        if not hasattr(_fm, "solve_sylvester"):
            raise NotImplementedError("Rebuild the puremp library to enable solve_sylvester()")
        if not isinstance(b, FloatMatrix) or not isinstance(c, FloatMatrix):
            raise TypeError("expected two FloatMatrix arguments")
        bits = (max(self.precision, b.precision, c.precision) or 53
                if precision is None else _precision(precision))
        return self._own(_fm.solve_sylvester(self, b, c, bits, self._sweeps(max_steps)), ValueError)

    def cholesky(self, precision=None):
        """Lower factor for a symmetric positive definite matrix."""
        return self._own(_fm.cholesky(self, self._bits(precision)), ValueError)

    def pseudoinverse(self, precision=None, max_sweeps=64):
        return self._own(_fm.pseudoinverse(self, self._bits(precision),
                                           self._sweeps(max_sweeps)), ValueError)

    def condition_number(self, precision=None, max_sweeps=64):
        return Float._own(_fm.condition_number(self, self._bits(precision),
                                               self._sweeps(max_sweeps)), ValueError)

    def mean(self, precision=None):
        return Float._own(_fm.mean(self, self._bits(precision)), ValueError)

    def mean_square(self, precision=None):
        """Mean square of all entries with one final rounding."""
        if not hasattr(_fm, "mean_square"):
            raise NotImplementedError("Rebuild the puremp library to enable FloatMatrix.mean_square()")
        return Float._own(_fm.mean_square(self, self._bits(precision)), ValueError)

    def root_mean_square(self, precision=None):
        """Root mean square of all entries with one final rounding."""
        if not hasattr(_fm, "root_mean_square"):
            raise NotImplementedError("Rebuild the puremp library to enable FloatMatrix.root_mean_square()")
        return Float._own(_fm.root_mean_square(self, self._bits(precision)), ValueError)

    def median(self, precision=None):
        return Float._own(_fm.median(self, self._bits(precision)), ValueError)

    def quantile(self, q, precision=None):
        bits = self._bits(precision)
        if not isinstance(q, Float):
            q = Float(q, bits)
        return Float._own(_fm.quantile(self, q, bits), ValueError)

    def quantiles(self, probabilities, precision=None, *, method="linear",
                  rounding=RoundingMode.NEAREST):
        """Return quantiles of all entries, preserving the probability matrix shape.

        A flat iterable of probabilities produces a column.
        """
        from .stats import _quantile_matrix
        return _quantile_matrix(self, probabilities, self._bits(precision), method, rounding)

    def rank_data(self, precision=None, *, method="average"):
        """Rank all entries in row-major order, retaining the matrix shape."""
        from .stats import _rank_matrix
        return _rank_matrix(self, self._bits(precision), method)

    def variance(self, precision=None, *, sample=False):
        operation = _fm.sample_variance if sample else _fm.variance
        return Float._own(operation(self, self._bits(precision)), ValueError)

    def std_dev(self, precision=None, *, sample=False):
        operation = _fm.sample_std_dev if sample else _fm.std_dev
        return Float._own(operation(self, self._bits(precision)), ValueError)


from . import lfunctions
from .lfunctions import (
    CharacterFamily, PowerFreePlan, QuadraticIdealPlan, SturmSequence,
    DirichletCharacter, DirichletSeries, EulerFactor, EulerRatio, EulerProductPlan, MertensPlan, QuadraticZeta,
    WeilDeligne, WeilDeligneBlock, InertiaGroup, MatrixWeilDeligne, RamificationPiece, ZeroTable, WeilComparison,
    MangoldtPlan, MangoldtRecovery, RootOfUnity, MangoldtCoefficient, von_mangoldt,
    ComplexInterval, CriticalPeriods, EisensteinSeries, HeckeEigenforms, HeckeEmbeddings, HeckePeriodRelations,
    LevelOneCuspForm, ManinRelations, ModularFormBasis, PeriodicDirichletSeries, QExpansion,
)

__all__ += lfunctions.__all__

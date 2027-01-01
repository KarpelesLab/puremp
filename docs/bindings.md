# C, Python and WebAssembly

The C and Python interfaces use the Rust library built with `ffi`.
The [JavaScript package](../wasm/README.md) builds a separate WebAssembly
module. Run the build commands below from the repository root.

## Quick start (C)

The [C header](../include/puremp.h) declares the API and ownership rules.
Save the example as `myprog.c`. On Linux, build and link the static library
with the following commands.

```sh
cargo rustc --lib --release --features ffi --crate-type staticlib
cc myprog.c -I include target/release/libpuremp.a -lpthread -ldl -lm -o myprog
./myprog
```

To build a shared library, run
`cargo rustc --lib --release --features ffi --crate-type cdylib`.

```c
#include "puremp.h"
#include <stdio.h>

int main(void) {
    PurempInt *two = puremp_int_from_i64(2);
    PurempInt *big = puremp_int_pow(two, 100);
    char *s = puremp_int_to_string(big);
    puremp_int_free(big);
    puremp_int_free(two);
    if (!s) return 1;
    printf("2^100 = %s\n", s);
    puremp_string_free(s);
    return 0;
}
```

Each result string is a separate allocation. Release it with
`puremp_string_free` even if you have already freed its input. A failed
constructor or arithmetic operation that returns a pointer gives `NULL`.
The free functions accept `NULL`.

`PurempComplex`, `PurempInterval`, `PurempMatrix` and `PurempFMatrix` copy their inputs.
`PurempMatrix` uses exact rationals. Its [matrix polynomial](exact_linear_algebra.md#matrix-polynomials-and-recurrences)
functions take and return coefficients in single columns with the
constant term first. The [matrix equation solvers](exact_linear_algebra.md#sylvester-stein-and-lyapunov-equations)
return `NULL` unless the solution is unique. `PurempFMatrix` works with binary
floats and provides numerical solvers and descriptive statistics.
Accessors return owned handles that remain valid after the original is freed.
See the [C examples](../tests/ffi_smoke.c) for cleanup and error handling.

For a sum and difference together, `puremp_float_add_sub` returns the
sum and writes the second handle on success. Release both results.

For a [complex product or quotient](../tests/ffi_complex.c) with explicit
precision and rounding, use `puremp_complex_mul_rounded` or
`puremp_complex_div_rounded`. Each component rounds once, including
in `puremp_complex_fma`. The vector functions borrow arrays of handles.
`puremp_complex_dot` multiplies the inputs as supplied.
`puremp_complex_inner_product` conjugates its first input.

Use `puremp_float_mean`, `puremp_float_mean_square` or
`puremp_float_root_mean_square` on a nonempty array of finite handles.
Each accepts an explicit rounding mode and rounds once. The `_parallel`
variants also take a worker count.

For [quantiles and rank statistics](stats.md#quantiles), pass a
`PurempFMatrix` as the sample. The functions read its entries in
row-major order. `puremp_fmatrix_quantiles` takes a probability matrix
and returns a new matrix of the same shape. Both the rank rule and
the final rounding mode are explicit.

`puremp_empirical_new` retains a sorted copy for repeated queries.
`puremp_fmatrix_kendall_counts` retains the five pair counts. Release
these handles with `puremp_empirical_free` and `puremp_kendall_free`.
Values returned from either handle remain usable after release.
The [order statistics example](../tests/ffi_order.c) covers lifetimes,
ties and invalid inputs.

For [Fourier transforms](../tests/ffi_fourier.c), construct one
`PurempFftPlan` per signal length and precision. Real signals use a
`PurempFMatrix` row or column. Complex signals and spectra use a
`PurempCVector`. An inverse real transform uses the original length
stored in the plan. Each result owns its entries and can outlive the
plan. Call `puremp_fft_plan_free`, `puremp_cvector_free` and
`puremp_fmatrix_free` on their respective handles.

## Quick start (Python)

The [Python bindings](../python/README.md) use Python 3.10 or later.
[Platform wheels](https://github.com/KarpelesLab/puremp/actions/workflows/wheels.yml)
include the shared library. From a checkout with Cargo installed, build and
install a wheel in your current Python environment with

```sh
python3 -m pip install ./python
```

```python
from puremp import Decimal, Float, Interval, Matrix, Rational

assert str(Decimal("12451").div_quantized(10000, -2)) == "1.25"
third = Float(Rational(1, 3), precision=160)
assert third.to_string(8) == "0.33333333"
assert 1 in Interval(1, 2).sin()
assert Matrix([[1, 2], [3, 4]]).determinant() == -2
```

Python's [`FloatMatrix`](../python/README.md) supports `+`, `-` and `@` with one
rounding per entry. Use `qr`, `svd` or `eigen` to obtain factors or complex
eigenpairs. `solve_refined` returns a solution with residual and forward
error bounds. For spectral diagnostics use `singular_values`. Fit several columns
at once with `least_squares` or `ridge_least_squares`. Other methods
include `solve`, `cholesky`, `pseudoinverse`,
`condition_number`, `exp`, `log`, `sqrt`, `powi`, `pow` and `solve_sylvester`.
For exact solutions use `Matrix`. It also provides
[polynomial and rational matrix functions](exact_linear_algebra.md#differentiating-matrix-functions)
with forward and reverse derivatives. See the [machine learning guide](../python/MACHINE_LEARNING.md)
for softmax losses, signed sums and attention plans.
Both Python matrix types support `from_numpy`
and `to_numpy`. The default object arrays preserve arbitrary precision.
The optional [NumPy module](../python/NUMPY.md) provides array conversion
and elementwise functions, reductions and batched matrix multiplication.
The [Fourier module](../python/FFT.md) supports real and complex FFTs,
sine and cosine transforms, periodic signals and linear products.
The [scalar solvers](../python/NUMERICS.md) work with Python callbacks.
See [distribution fitting](../python/README.md#fitting-distributions) for Python likelihood estimates.

## JavaScript and WebAssembly

The [WebAssembly package](../wasm/README.md) builds Node and browser modules
with TypeScript declarations. Construct large integers and rationals from
strings to avoid rounding through a JavaScript number. The standalone
workspace keeps wasm-bindgen out of the Rust library's dependencies.
Use `FloatVector` to round a sum, dot product, Euclidean norm, arithmetic
mean, mean square or root mean square once.
`FloatMatrix` supports arithmetic, decompositions and linear solves.
`RationalMatrix` has [exact methods](exact_linear_algebra.md) for
recurrences, matrix functions and two-sided equations. The optional
L-function package also supports [verified zero tables](explicit_formula.md)
and [coefficient recovery](coefficient_recovery.md).
`Distribution` and `DiscreteDistribution` expose direct and logarithmic tails.
Both support likelihood fits, as does `Multinomial`. Pass synchronous
JavaScript callbacks to `integrate` and `solveIVP` for scalar problems.
The bindings accept all five rounding directions.

[Documentation index](README.md)

# Level-one Hecke traces and eigenforms

For a nonempty cusp space of dimension d, the normalized eigenforms
are indexed by the roots of the characteristic polynomial χ of T₂.
For a chosen root α, the coefficient at qⁿ is Nₙ(α)/D(α) with
D = χ′. Every polynomial row lists coefficients in ascending order.
The row for χ has d+1 entries. Each numerator and D have d entries
with trailing zeros included. N₀ is zero and N₁ = D.

The Fourier table starts with N₀. The coordinate matrix has one row
per cusp basis vector in order of increasing vanishing at infinity.
Both use the same denominator D. Isolated Fourier numerators and
rational cusp form coefficients accept any machine-sized nonnegative
index whose prime divisors are all at most 65,536.

## Python

```python
from puremp import HeckeEigenforms, ModularFormBasis

b = ModularFormBasis(24, 2)
assert tuple(b.cusp_hecke_traces(3)) == (2, 1080, 339480)
assert b.cusp_hecke_power_traces(2, 2) == (2, 1080, 42103872)
assert b.cusp_hecke_product_trace(2, 2) == 42103872
assert b.cusp_trace_form().coefficient(3) == 339480

forms = b.cusp_eigenforms()
assert forms.polynomial() == (-20468736, -1080, 1)
assert forms.denominator() == (-1080, 2)
assert forms.coefficient_numerators().shape == (3, 2)
assert forms.coordinate_numerators()[1] == (41689152, -312)
assert forms.coefficient_numerator(3) == (-2176311456, 339480)
assert HeckeEigenforms(12, 1).coefficient_numerator(6) == (-6048,)
```

For weight 24 the formula gives the two conjugate values of
a₃ = 195660 − 48α. A one-dimensional space such as weight 12
has D = 1. Use `b.cusp_hecke_traces(N)` for a `DirichletSeries`
of the first N traces, where 0 ≤ N ≤ 65,536.

## C

The C functions return owned handles. Each result remains valid
after the source handle is freed. A null result signals failure.

```c
#include "puremp.h"
#include <assert.h>

int main(void) {
    PurempModularFormBasis *b = puremp_modular_form_basis_new(24, 2);
    assert(b);
    PurempHeckeEigenforms *forms = puremp_modular_form_basis_cusp_eigenforms(b);
    puremp_modular_form_basis_free(b);
    assert(forms);
    PurempMatrix *n3 = puremp_hecke_eigenforms_coefficient_numerator(forms, 3);
    PurempMatrix *den = puremp_hecke_eigenforms_denominator(forms);
    puremp_hecke_eigenforms_free(forms);
    assert(n3 && den);
    assert(puremp_matrix_rows(n3) == 1 && puremp_matrix_cols(n3) == 2);
    PurempInt *linear = puremp_matrix_get_integer(n3, 0, 1);
    PurempInt *expected = puremp_int_from_i64(339480);
    assert(linear && expected && puremp_int_cmp(linear, expected) == 0);
    puremp_int_free(expected);
    puremp_int_free(linear);
    puremp_matrix_free(n3);
    puremp_matrix_free(den);
    return 0;
}
```

Use `puremp_modular_form_basis_cusp_trace_form` to recover the sum of
the normalized eigenforms. Its nth Fourier coefficient is Tr(Tₙ).
For consecutive traces through any N from 0 to 65,536, use
`puremp_modular_form_basis_cusp_hecke_traces(b, N)`. The result is an
owned `PurempDirichletSeries`, released with `puremp_dirichlet_series_free`.
The product trace accepts both indices independently from 1 to
65,536. The power trace table starts with the dimension at j = 0.

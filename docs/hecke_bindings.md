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

For [certified real coefficients](hecke_embeddings.md), build a plan
at 1 through 4096 bits. The plan owns the exact table and orders the
embeddings by increasing exact T₂ eigenvalue, starting at index zero.
Each coefficient interval gives the two directed roundings. All 250
nonempty spaces through weight 512 fit the root table. Unresolved rounding after
4096 extra bits returns an error.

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

plan = forms.real_embeddings(96)
assert plan.eigenvalue(0) < plan.eigenvalue(1)
x, y = plan.conjugates(3)
assert x > y and x == plan.coefficient(0, 3)
assert y in plan.coefficient_interval(1, 3)
assert 339480 in sum(plan.coefficient_interval(i, 3) for i in range(2))
```

For weight 24 the formula gives the two conjugate values of
a₃ = 195660 − 48α. A one-dimensional space such as weight 12
has D = 1. Use `b.cusp_hecke_traces(N)` for a `DirichletSeries`
of the first N traces, where 0 ≤ N ≤ 65,536.
The plan's `eigenvalue`, `coefficient` and `conjugates` methods accept
an optional `rounding` argument, defaulting to `RoundingMode.NEAREST`.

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
    PurempHeckeEmbeddings *plan = puremp_hecke_eigenforms_real_embeddings(forms, 96);
    puremp_hecke_eigenforms_free(forms);
    assert(n3 && den && plan);
    assert(puremp_matrix_rows(n3) == 1 && puremp_matrix_cols(n3) == 2);
    PurempInt *linear = puremp_matrix_get_integer(n3, 0, 1);
    PurempInt *expected = puremp_int_from_i64(339480);
    assert(linear && expected && puremp_int_cmp(linear, expected) == 0);
    puremp_int_free(expected);
    puremp_int_free(linear);
    puremp_matrix_free(n3);
    puremp_matrix_free(den);
    PurempFMatrix *a3 = puremp_hecke_embeddings_conjugates(plan, 3, 0);
    PurempInterval *range = puremp_hecke_embeddings_coefficient_interval(plan, 1, 3);
    puremp_hecke_embeddings_free(plan);
    assert(a3 && range && puremp_fmatrix_cols(a3) == 2);
    PurempFloat *low = puremp_interval_lower(range);
    PurempFloat *high = puremp_interval_upper(range);
    PurempFloat *x = puremp_fmatrix_get(a3, 0, 1);
    assert(low && high && x);
    assert(puremp_float_cmp(low, x) <= 0 && puremp_float_cmp(x, high) <= 0);
    puremp_float_free(low);
    puremp_float_free(high);
    puremp_float_free(x);
    puremp_fmatrix_free(a3);
    puremp_interval_free(range);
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

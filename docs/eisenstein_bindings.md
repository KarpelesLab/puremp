# Eisenstein series with two real characters

Let χ₁ and χ₂ be primitive real Dirichlet characters. For 1 ≤ k ≤ 512
require χ₁(−1)χ₂(−1) = (−1)ᵏ. The level is the product of the conductors.

The coefficient at qⁿ for n > 0 is ∑_{d|n} χ₁(n/d) χ₂(d) d^(k−1).
The constant is L(1−k,χ₂)/2 for trivial χ₁. When k = 1 and χ₂ is
trivial the constant is L(0,χ₁)/2. Otherwise it vanishes. At level one,
weight two gives the quasimodular series −E₂/24.

Use the positive coefficient table through N ≤ 2²⁰ or the full
q-expansion through N ≤ 65,536. The tables allow 2²² limbs each.
Nonzero constants require the other conductor times k² to be at most
2²⁵. Positive coefficients and Euler factors remain available even
when this bound prevents a full q-expansion. An isolated index can
have at most one prime factor above 65,536, counted with multiplicity.

## C

The C constructor takes both borrowed character handles followed by the
weight. Each returned pointer is independently owned. A null result
indicates failure.

```c
#include <assert.h>
#include "puremp.h"

int main(void) {
    PurempCharacter *one = puremp_character_principal(1);
    PurempCharacter *beta = puremp_character_quadratic(-4);
    PurempEisensteinSeries *f = puremp_eisenstein_series_new(one, beta, 1);
    puremp_character_free(one);
    puremp_character_free(beta);
    assert(f && puremp_eisenstein_series_level(f) == 4);
    PurempDirichletSeries *a = puremp_eisenstein_series_coefficients(f, 100);
    puremp_eisenstein_series_free(f);
    PurempInt *a5 = puremp_dirichlet_series_coefficient(a, 5);
    PurempInt *two = puremp_int_from_i64(2);
    assert(a5 && two && puremp_int_cmp(a5, two) == 0);
    puremp_int_free(two);
    puremp_int_free(a5);
    puremp_dirichlet_series_free(a);
    return 0;
}
```

## Python

Here the identity 4E₁(1,χ₋₄) = θ² counts ordered pairs of integers
whose squares add to n. At n = 5 the eight solutions consist of all
signs and both orders of 1 and 2.

```python
from puremp import DirichletCharacter, EisensteinSeries, QExpansion, Rational

one = DirichletCharacter.principal(1)
beta = DirichletCharacter.quadratic(-4)
f = EisensteinSeries(1, one, beta)
assert f.level == 4
assert f.constant_term() == Rational(1, 4)
assert f.coefficient(5) == 2
assert f.q_expansion(100).scale(4) == QExpansion.theta_series(2, 100)
assert tuple(f.coefficients(5)) == (1, 1, 0, 1, 2)
assert f.euler_factor(3).polynomial() == (1, 0, -1)
```

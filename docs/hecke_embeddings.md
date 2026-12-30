
## Choosing a real embedding

For the level-one cusp space of dimension d, the exact
[`HeckeEigenforms`] table represents each normalized Fourier coefficient
as Nₙ(α) / χ′(α), where χ is the characteristic polynomial of T₂.
The plan numbers the d distinct real roots α from 0 through d−1 in
increasing order. This order is fixed before rounding and applies to
every Fourier coefficient. It need not sort a coefficient other than a₂.

At weight 24 the eigenvalues are 540 ± 12√144169 and each a₃ equals
195660 − 48α. The two a₃ values are therefore in decreasing order.

```rust
use puremp::{RoundingMode::Nearest, lfunctions::ModularFormBasis};

let family = ModularFormBasis::new(24, 2)?.cusp_eigenforms()?;
let plan = family.real_embeddings(96)?;
let a2 = plan.checked_conjugates(2, Nearest)?;
let a3 = plan.checked_conjugates(3, Nearest)?;
assert!(a2[0] < a2[1]);
assert!(a3[0] > a3[1]);
assert_eq!(a2[0], plan.checked_eigenvalue(0, Nearest)?);
assert_eq!(a3[1], plan.checked_coefficient(1, 3, Nearest)?);
# Ok::<(), puremp::Error>(())
```

The plan owns a copy of the exact table. A query past its stored order
computes the numerator at that index using the same prime-factor limit
as `HeckeEigenforms::coefficient_numerator`. For all embeddings at one
index, `checked_conjugates` shares that computation. With the `interval`
feature, `coefficient_interval(index, n)` returns the two directed
roundings as a closed interval.

## Certification and limits

Set s = k/2 + 1 and change variables to X = 2ˢ Y before constructing
the [`SturmSequence`]. Deligne's bound puts every Y root inside (−1,1).
This change of scale shortens the initial root search. The plan checks
that the number of distinct real roots is exactly d. The downward
rounding of a root and its immediate successor enclose that root.
The plan caches enclosures of α and 1/χ′(α) after verifying that the
enclosure of χ′(α) excludes zero.

Horner evaluation with directed rounding encloses each Nₙ(α).
A result is accepted only when both enclosing endpoints round to the
same value and sign. Otherwise the plan refines the selected root.
When Nₙ is an integer multiple of χ′, direct integer rounding also
resolves exact midpoint ties. This includes all coefficients of Δ.

Output precision ranges from 1 through 4096 bits. For h the largest
coefficient bit length of χ(2ˢ Y), require h ≤ 16,384 and
d³(h+16) ≤ 2²⁷ before allocating the Sturm chain. Among the supported
weights this admits dimensions through 29. The exact tables remain
available for larger spaces. Attempts use 96, 256, 1024 and 4096
extra bits. Exceeding a storage bound or failing to certify a rounding
within this budget gives `Error::ResourceLimit`. Zero precision or an
embedding index outside the plan gives `Error::Domain`.

# High-precision calculations for machine learning

Use the `float` feature for the vector operations in this guide. The inputs
are finite binary numbers. The checked methods round each output independently
to the requested precision in one of five rounding modes. They return an error
if they cannot certify the result. Losses and entropies use natural logarithms.

## Categorical probabilities and gradients

Suppose the correct class has a logit of 1000 and the only other class has
a logit of zero. The first probability rounds to one at 53 bits. Computing
the gradient by subtracting one from this rounded result loses the entire
target gradient. The combined loss and gradient retain it.

```rust
use puremp::{Float, RoundingMode::Nearest};

let xs = [Float::from_f64(1000., 53, Nearest), Float::zero(53)];
let p = Float::checked_softmax(&xs, 53, Nearest)?;
let (loss, grad) = Float::checked_softmax_cross_entropy_with_gradient(
    &xs, 0, 53, Nearest)?;
assert_eq!(p[0], Float::from_f64(1., 53, Nearest));
assert!(loss > Float::zero(53));
assert!(grad[0] < Float::zero(53));
assert_eq!(grad[0], grad[1].neg());
# Ok::<(), puremp::Error>(())
```

For a nonempty vector x, choose an index j of a maximum and form
wᵢ = exp(xᵢ − xⱼ). Keep the term wⱼ = 1 separate from the sum r of the
remaining weights. The loss at j is log1p(r) and its derivative with
respect to xⱼ is −r/(1+r). The log of the normalizer never needs the
large common offset. Each pass encloses the result with directed bounds.
An ambiguous rounding triggers more working precision.

| `Float` method | Result for logits x |
| --- | --- |
| `checked_softmax` | Probabilities pᵢ = wᵢ/(1+r) |
| `checked_log_softmax` | Log probabilities xᵢ − xⱼ − log1p(r) |
| `checked_softmax_cross_entropy` | Loss −log pₖ for zero-based class k |
| `checked_softmax_cross_entropy_with_gradient` | Loss and gradient p − eₖ |
| `checked_softmax_entropy` | Shannon entropy −Σ pᵢ log pᵢ |
| `checked_softmax_kl_divergence` | D(p ∥ q) where q is the softmax of a second logit vector |
| `checked_softmax_jvp` | pᵢ (vᵢ − Σ pⱼvⱼ) for a direction v |
| `checked_log_softmax_jvp` | vᵢ − Σ pⱼvⱼ |

The softmax Jacobian is symmetric. Its Jacobian-vector product (JVP)
therefore also gives the reverse-mode gradient for an upstream vector
v and the Hessian-vector product of the categorical cross-entropy.
Both products use linear storage. No dense Jacobian is formed.

All classes are active. To omit a class, remove its logit and the
corresponding direction entry before calling these functions. Invalid
indices, mismatched lengths and nonfinite inputs give `Error::Domain`.
A sum of independently rounded probabilities can differ from one.

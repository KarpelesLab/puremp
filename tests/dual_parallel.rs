//! Deterministic dual seeds under serial and parallel execution.
#![cfg(feature = "parallel")]
use puremp::{Dual, Error, Int, dual::*};
fn objective<T: puremp::Ring>(z: &[Dual<T>]) -> Dual<T> {
    z[0].pow(3) + z[3].clone() * z[4].clone() + z[6].pow(2)
}
#[test]
fn parallel_derivatives_match_every_seed() {
    let x = (1..=7).map(Int::from).collect::<Vec<_>>();
    for n in [1, 2, 4] {
        puremp::parallel::with_threads(n, || {
            assert_eq!(gradient_parallel(objective, &x), gradient(objective, &x));
            assert_eq!(
                hessian_vector_product_parallel(objective, &x, &x),
                hessian_vector_product(objective, &x, &x)
            );
            assert_eq!(
                hessian_vector_product_parallel(objective, &x, &[]),
                Err(Error::Domain)
            );
            #[cfg(feature = "matrix")]
            {
                assert_eq!(hessian_parallel(objective, &x), hessian(objective, &x));
                let f = |x: &[Dual<Int>]| vec![objective(x), x[4].clone() * x[0].clone()];
                assert_eq!(jacobian_parallel(f, &x), jacobian(f, &x));
                assert_eq!(
                    jacobian_parallel(
                        |u| if u[0].derivative == Int::ONE {
                            vec![]
                        } else {
                            u.to_vec()
                        },
                        &x
                    ),
                    Err(Error::Domain)
                );
                let constant = |_: &[Dual<Int>]| vec![Dual::constant(Int::ONE)];
                assert_eq!(jacobian_parallel(constant, &[]), jacobian(constant, &[]));
            }
        });
    }
}

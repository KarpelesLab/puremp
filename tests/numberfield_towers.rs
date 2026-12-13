//! Exact relative invariants for nontrivial extensions.
#![cfg(feature = "numberfield")]

use puremp::{NumberField, Poly, Rational};

fn radical(degree: usize) -> NumberField {
    let mut c = vec![Rational::ZERO; degree + 1];
    c[0] = (-2).into();
    c[degree] = Rational::ONE;
    NumberField::new(Poly::new(c)).unwrap()
}

#[test]
fn towers_preserve_absolute_norm_and_trace() {
    let l = radical(6);
    let theta = l.generator();
    let a = theta.pow(2);
    let map = a.generated_subfield();
    assert_eq!(map.relative_degree(), 2);
    assert_eq!(map.source().degree(), 3);
    assert_eq!(map.generator_image(), &a);
    let generator = map.source().generator();
    assert_eq!(map.embed(&generator), Some(a));
    assert_eq!(map.relative_norm(&theta), Some(generator.neg()));
    assert_eq!(map.relative_trace(&theta), Some(map.source().zero()));
    let x = theta.add(&theta.pow(4)).add(&l.one());
    assert_eq!(map.relative_norm(&x).unwrap().norm(), x.norm());
    assert_eq!(map.relative_trace(&x).unwrap().trace(), x.trace());
    let cp = map.relative_char_poly(&x).unwrap();
    let value = cp
        .coeffs()
        .iter()
        .rev()
        .fold(l.zero(), |s, c| s.mul(&x).add(&map.embed(c).unwrap()));
    assert!(value.is_zero());
    let coords = map.coordinates(&x).unwrap();
    assert_eq!(
        coords,
        vec![
            generator.pow(2).add(&map.source().one()),
            map.source().one()
        ]
    );
    assert_eq!(map.preimage(&x), None);
    assert_eq!(
        map.preimage(&map.embed(&generator).unwrap()),
        Some(generator)
    );
}

#[test]
fn checks_field_compatibility_and_trivial_towers() {
    let k = radical(2);
    let l = radical(4);
    let x = l.generator();
    assert!(k.embedding(&x).is_none());
    assert!(l.embedding(&k.generator()).is_none());
    let sigma = k.embedding(&x.pow(2).neg()).unwrap();
    assert_eq!(sigma.preimage(&x.pow(2)), Some(k.generator().neg()));
    assert_eq!(sigma.relative_trace(&k.one()), None);
    assert_eq!(sigma.embed(&l.one()), None);
    let identity = x.generated_subfield();
    assert_eq!(identity.relative_degree(), 1);
    assert_eq!(identity.relative_norm(&x), Some(x.clone()));
    assert_eq!(l.zero().norm(), Rational::ZERO);
    assert_eq!(l.zero().trace(), Rational::ZERO);
    assert_eq!(
        l.zero().min_poly(),
        Poly::new(vec![Rational::ZERO, Rational::ONE])
    );
    let scalars = l.zero().generated_subfield();
    assert_eq!(scalars.relative_degree(), 4);
    assert_eq!(scalars.relative_trace(&l.one()).unwrap().trace(), 4.into());
}

#[test]
fn exact_composita_distinguish_shared_subfields() {
    let k = radical(2);
    let l = radical(3);
    let pairs = k.composita(&l, 1).unwrap();
    assert_eq!(pairs.len(), 1);
    let (a, b) = &pairs[0];
    assert_eq!(a.target().degree(), 6);
    assert_eq!(a.generator_image().pow(2), b.generator_image().pow(3));
    assert_eq!(
        a.generator_image().add(b.generator_image()),
        b.target().generator()
    );

    // α+β is not primitive for two copies of the same quadratic.
    assert_eq!(
        k.composita(&k, 1).unwrap_err(),
        puremp::Error::NoConvergence
    );
    let pairs = k.composita(&k, 2).unwrap();
    assert_eq!(pairs.len(), 2);
    assert!(pairs.iter().all(|(a, b)| a.target().degree() == 2
        && a.generator_image().pow(2) == b.generator_image().pow(2)));
    assert!(
        pairs
            .iter()
            .any(|(a, b)| a.generator_image() == b.generator_image())
    );
    assert!(
        pairs
            .iter()
            .any(|(a, b)| a.generator_image().neg() == *b.generator_image())
    );

    let q = NumberField::new(Poly::new(vec![Rational::ZERO, Rational::ONE])).unwrap();
    let pair = q.composita(&k, 1).unwrap().pop().unwrap();
    assert!(pair.0.generator_image().is_zero());
    assert_eq!(pair.1.target().degree(), 2);
}

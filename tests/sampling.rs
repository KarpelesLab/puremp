//! Random sampling, grid endpoints and moment checks.
#![cfg(feature = "stats")]
use puremp::{
    Error, Exponential, Float, Normal, RandomSource, RoundingMode::Nearest, SeedRng, Uniform,
};

struct Fill(u8);
impl RandomSource for Fill {
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        dest.fill(self.0);
    }
}
fn f(x: f64) -> Float {
    Float::from_f64(x, 96, Nearest)
}

#[test]
fn grid_and_endpoints() {
    assert_eq!(Float::random_unit(0, &mut Fill(0)), Err(Error::Domain));
    for p in [1, 53, 64, 65, 257] {
        let lo = Float::random_unit(p, &mut Fill(0)).unwrap();
        let hi = Float::random_unit(p, &mut Fill(255)).unwrap();
        assert!(lo.is_zero());
        assert_eq!(hi, f(1.).round(p, Nearest).next_down());
        assert_eq!(hi.precision(), p);
    }
    for byte in [0, 255] {
        let mut rng = Fill(byte);
        let u = Uniform::new(f(-2.), f(3.))
            .unwrap()
            .sample(130, &mut rng)
            .unwrap();
        assert!(u >= f(-2.) && u <= f(3.));
        let e = Exponential::new(f(1.))
            .unwrap()
            .sample(130, &mut rng)
            .unwrap();
        assert!(e > f(0.) && e.is_finite());
        let (x, y) = Normal::standard(130)
            .unwrap()
            .sample_pair(130, &mut rng)
            .unwrap();
        assert!(x.is_finite() && y.is_finite());
        assert_eq!(x.precision(), 130);
    }
}

#[test]
fn reproducibility_and_moments() {
    let mut rng = SeedRng::new(237);
    let d = Normal::new(f(3.), f(2.)).unwrap();
    assert_eq!(
        d.sample(120, &mut rng),
        d.sample_pair(120, &mut SeedRng::new(237)).map(|v| v.0)
    );
    let mut sum = 0.;
    let mut squared = 0.;
    for _ in 0..1024 {
        let (x, y) = d.sample_pair(80, &mut rng).unwrap();
        for t in [x, y] {
            let delta = t.to_f64() - 3.;
            sum += delta;
            squared += delta * delta;
        }
    }
    assert!((sum / 2048.).abs() < 0.18);
    assert!((squared / 2048. - 4.).abs() < 0.5);
}

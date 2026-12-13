#![no_main]

use libfuzzer_sys::fuzz_target;
use puremp::{
    Complex, Decimal, Dyadic, Error, Float, Int, Interval, Limits, Matrix, ModInt, Nat, Rational,
    Wire,
};

const LIMITS: Limits = Limits::new(4096, 4096, 512);

fn check<T: Wire>(bytes: &[u8], tag: &[u8]) {
    let Ok(value) = T::from_wire_bytes_with_limits(bytes, &LIMITS) else {
        return;
    };
    // Compare representations, including signed zeros, NaNs and decimal scale.
    assert!(bytes.starts_with(b"PM\x01"));
    assert!(bytes[3..].starts_with(tag));
    let mut encoded = value.to_wire_bytes();
    assert_eq!(encoded, bytes);
    let short = Limits::new(bytes.len() - 1, 4096, 512);
    assert!(matches!(
        T::from_wire_bytes_with_limits(bytes, &short),
        Err(Error::ResourceLimit)
    ));
    // Mutate every component of a type descriptor, including nested matrix
    // element tags. The complete original payload must no longer be accepted.
    for i in 3..3 + tag.len() {
        encoded[i] = 0xff;
        assert!(matches!(
            T::from_wire_bytes_with_limits(&encoded, &LIMITS),
            Err(Error::Parse)
        ));
        encoded[i] = bytes[i];
    }
    encoded.push(0);
    assert!(T::from_wire_bytes_with_limits(&encoded, &LIMITS).is_err());
}

fuzz_target!(|bytes: &[u8]| {
    // Try unsolicited messages directly and inject a valid descriptor into
    // arbitrary payloads, so finding the four-byte prefix is never required.
    let (&choice, payload) = bytes.split_first().unwrap_or((&0, &[]));
    let mut framed = b"PM\x01".to_vec();
    macro_rules! probe {
        ($ty:ty, $($tag:literal),+) => {{
            let tag = &[$($tag),+];
            check::<$ty>(bytes, tag);
            framed.extend_from_slice(tag);
            framed.extend_from_slice(&payload[..payload.len().min(4096 - framed.len())]);
            check::<$ty>(&framed, tag);
        }};
    }
    // A raw versioned input selects its own decoder when the type is known.
    let kind = match bytes {
        [b'P', b'M', 1, t @ 1..=8, ..] => *t,
        [b'P', b'M', 1, 16, ..] => 9,
        [b'P', b'M', 1, 17, 2, ..] => 10,
        [b'P', b'M', 1, 17, 5, ..] => 11,
        [b'P', b'M', 1, 17, ..] => 12,
        _ => choice % 12 + 1,
    };
    match kind {
        1 => probe!(Nat, 1),
        2 => probe!(Int, 2),
        3 => probe!(Rational, 3),
        4 => probe!(Decimal, 4),
        5 => probe!(Float, 5),
        6 => probe!(ModInt, 6),
        7 => probe!(Dyadic, 7),
        8 => probe!(Interval, 8),
        9 => probe!(Complex<Float>, 16, 5),
        10 => probe!(Matrix<Int>, 17, 2),
        11 => probe!(Matrix<Float>, 17, 5),
        _ => probe!(Matrix<Complex<Int>>, 17, 16, 2),
    }
    // Exercise valid nonempty matrices independently of the decoder accepting
    // random bytes. Two other valid type descriptors must reject the message.
    let items: Vec<_> = bytes.iter().take(16).map(|&b| Int::from(b as i8)).collect();
    let m = Matrix::new(1, items.len(), items);
    let encoded = m.to_wire_bytes();
    assert_eq!(
        Matrix::<Int>::from_wire_bytes_with_limits(&encoded, &LIMITS).unwrap(),
        m
    );
    assert!(Matrix::<Nat>::from_wire_bytes_with_limits(&encoded, &LIMITS).is_err());
    assert!(Int::from_wire_bytes_with_limits(&encoded, &LIMITS).is_err());
});

//! Character families and exact twisted moments.
use super::*;
use crate::lfunctions::CharacterFamily;

/// Opaque family of Dirichlet characters.
pub struct PurempCharacterFamily(CharacterFamily);
constructor!(
    puremp_character_family_all(modulus: usize) -> PurempCharacterFamily,
    CharacterFamily::all
);
constructor!(
    puremp_character_family_primitive(modulus: usize) -> PurempCharacterFamily,
    CharacterFamily::primitive
);
constructor!(
    puremp_character_family_of_conductor(modulus: usize, conductor: usize) -> PurempCharacterFamily,
    CharacterFamily::of_conductor
);
aggregate::release!(puremp_character_family_free, PurempCharacterFamily);

inspect!(
    puremp_character_family_modulus(f: PurempCharacterFamily) -> usize,
    0,
    f.modulus(),
    "Modulus, or zero on error."
);
inspect!(
    puremp_character_family_conductor(f: PurempCharacterFamily) -> usize,
    usize::MAX,
    f.conductor().unwrap_or(0),
    "Conductor restriction, zero if unrestricted or SIZE_MAX on error."
);
inspect!(
    puremp_character_family_count(f: PurempCharacterFamily) -> usize,
    usize::MAX,
    f.count(),
    "Number of characters, or SIZE_MAX on error."
);
inspect!(
    puremp_character_family_orthogonality(f: PurempCharacterFamily, a, b) -> i32,
    i32::MIN,
    f.orthogonality(a, b),
    "Sum of χ(a) conjugate(χ(b)) over the family, or INT32_MIN on error."
);

operation! {
    /// One row containing the numbers of even and odd characters.
    fn puremp_character_family_counts_by_parity(f: PurempCharacterFamily) -> PurempMatrix {
        integer_row(f.counts_by_parity().into_iter().map(Int::from))
    }
}
operation! {
    /// One row with the even and odd orthogonality sums.
    fn puremp_character_family_orthogonality_by_parity(f: PurempCharacterFamily; a: usize, b: usize) -> PurempMatrix {
        integer_row(f.orthogonality_by_parity(a,b).into_iter().map(Int::from))
    }
}
operation! {
    /// Unnormalized second moment of the twists of the series through n.
    fn puremp_character_family_twisted_second_moment(f: PurempCharacterFamily, s: PurempDirichletSeries; n: usize) -> PurempInt {
        f.twisted_second_moment(s,n).ok()
    }
}
operation! {
    /// One row containing the even and odd second moments.
    fn puremp_character_family_twisted_second_moment_by_parity(f: PurempCharacterFamily, s: PurempDirichletSeries; n: usize) -> PurempMatrix {
        integer_row(f.twisted_second_moment_by_parity(s,n).ok()?.into_iter())
    }
}

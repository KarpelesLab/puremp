/* Local invariants, ramified tensors and signed monodromy strings. */
#include "puremp.h"
#include <assert.h>
#include <stdint.h>

typedef PurempWeilDeligne WD;

static void dimension(WD *v, size_t n) {
    assert(v && puremp_weil_deligne_dimension(v) == n);
    puremp_weil_deligne_free(v);
}

static void degree(PurempEulerFactor *f, size_t n) {
    assert(f && puremp_euler_factor_degree(f) == n);
    puremp_euler_factor_free(f);
}

static double rational(PurempRat *x) {
    assert(x);
    double v = puremp_rat_to_double(x);
    puremp_rat_free(x);
    return v;
}

static void finite_inertia(void) {
    typedef PurempMatrixWeilDeligne V;
    size_t table[36], phi[6], depths[] = {0, 1, 1, 0, 0, 0};
    for (size_t i = 0; i < 6; ++i) {
        phi[i] = i;
        for (size_t j = 0; j < 6; ++j) {
            size_t k = i < 3 ? j % 3 : 3 - j % 3;
            table[i * 6 + j] = (i + k) % 3 + 3 * ((i / 3 + j / 3) % 2);
        }
    }
    PurempInertiaGroup *large = puremp_inertia_group_tame(3, 256);
    assert(puremp_inertia_group_order(large) == 256);
    assert(puremp_inertia_group_frobenius(large, 1) == 171);
    puremp_inertia_group_free(large);
    assert(!puremp_inertia_group_new(3, 6, table, phi, NULL));
    assert(!puremp_inertia_group_new(3, 6, NULL, phi, depths));
    PurempInertiaGroup *g = puremp_inertia_group_new(3, 6, table, phi, depths);
    assert(g && puremp_inertia_group_generator_count(g) == 2);
    assert(puremp_inertia_group_generator(g, 0) == 1 && puremp_inertia_group_generator(g, 1) == 3);
    assert(puremp_inertia_group_product(g, 3, 1) == 5 && puremp_inertia_group_depth(g, 2) == 1);
    assert(puremp_inertia_group_frobenius(g, 6) == SIZE_MAX);
    PurempMatrix *f = puremp_matrix_from_i64(2, 2, (int64_t[]){2, 0, 0, 2}, 4);
    PurempMatrix *n = puremp_matrix_from_i64(2, 2, (int64_t[]){0, 0, 0, 0}, 4);
    PurempMatrix *r = puremp_matrix_from_i64(2, 2, (int64_t[]){0, -1, 1, -1}, 4);
    PurempMatrix *s = puremp_matrix_from_i64(2, 2, (int64_t[]){1, -1, 0, -1}, 4);
    const PurempMatrix *generators[] = {r, s};
    assert(!puremp_matrix_weil_deligne_new(g, f, n, NULL, 2));
    assert(!puremp_matrix_weil_deligne_new(g, f, n, generators, 1));
    V *v = puremp_matrix_weil_deligne_new(g, f, n, generators, 2);
    puremp_matrix_free(f);
    puremp_matrix_free(n);
    puremp_matrix_free(r);
    puremp_matrix_free(s);
    puremp_inertia_group_free(g);
    assert(puremp_matrix_weil_deligne_fixed_dimension(v, 1) == 0);
    assert(rational(puremp_matrix_weil_deligne_conductor_exponent(v)) == 3);
    assert(rational(puremp_matrix_weil_deligne_swan_conductor(v)) == 1);
    V *w = puremp_matrix_weil_deligne_tensor(v, v);
    V *d = puremp_matrix_weil_deligne_dual(v);
    assert(w && d && !puremp_matrix_weil_deligne_inertia(v, 6));
    g = puremp_matrix_weil_deligne_group(v);
    puremp_matrix_weil_deligne_free(v);
    assert(puremp_inertia_group_lower_order(g, 1) == 3);
    PurempRat *u = puremp_rat_from_double(0.5);
    assert(puremp_inertia_group_upper_order(g, u) == 3);
    assert(puremp_inertia_group_upper_order(g, NULL) == SIZE_MAX);
    assert(rational(puremp_inertia_group_lower_index(g, u)) == 1);
    assert(rational(puremp_inertia_group_upper_index(g, u)) == 0.25);
    puremp_rat_free(u);
    PurempMatrix *profile = puremp_matrix_weil_deligne_break_profile(w);
    assert(rational(puremp_matrix_get(profile, 2, 0)) == 0.5);
    assert(rational(puremp_matrix_get(profile, 2, 1)) == 2);
    puremp_matrix_free(profile);
    PurempRamificationPieces *pieces = puremp_matrix_weil_deligne_break_decomposition(w);
    assert(puremp_ramification_pieces_len(pieces) == 3);
    assert(!puremp_ramification_pieces_parameter(pieces, 3));
    assert(rational(puremp_ramification_pieces_upper(pieces, 0)) == -1);
    V *wild = puremp_ramification_pieces_parameter(pieces, 2);
    PurempMatrix *b = puremp_ramification_pieces_basis(pieces, 2);
    PurempMatrix *c = puremp_ramification_pieces_coordinates(pieces, 2);
    puremp_ramification_pieces_free(pieces);
    assert(puremp_matrix_weil_deligne_dimension(wild) == 2);
    assert(puremp_matrix_rows(b) == 4 && puremp_matrix_rows(c) == 2);
    puremp_matrix_free(b);
    puremp_matrix_free(c);
    puremp_matrix_weil_deligne_free(wild);
    assert(!puremp_matrix_weil_deligne_pullback(w, g, NULL, 6));
    puremp_inertia_group_free(g);
    degree(puremp_matrix_weil_deligne_euler_factor(w), 1);
    PurempMatrix *a = puremp_matrix_weil_deligne_euler_denominator(w);
    PurempMonodromyPrimitives *mp = puremp_matrix_weil_deligne_monodromy_primitives(w);
    assert(puremp_monodromy_primitives_len(mp) == 1);
    assert(puremp_monodromy_primitives_length(mp, 0) == 1);
    assert(puremp_monodromy_primitives_length(mp, 1) == SIZE_MAX);
    assert(!puremp_monodromy_primitives_parameter(mp, 1));
    V *piece = puremp_monodromy_primitives_parameter(mp, 0);
    puremp_monodromy_primitives_free(mp);
    puremp_matrix_weil_deligne_free(w);
    assert(puremp_matrix_weil_deligne_dimension(piece) == 4);
    puremp_matrix_weil_deligne_free(piece);
    puremp_matrix_weil_deligne_free(d);
    assert(rational(puremp_matrix_get(a, 0, 1)) == -4);
    puremp_matrix_free(a);
}

static void matrix_monodromy(void) {
    typedef PurempMatrixWeilDeligne V;
    PurempInertiaGroup *g = puremp_inertia_group_tame(3, 1);
    assert(puremp_inertia_group_prime(g) == 3 && puremp_inertia_group_order(g) == 1);
    PurempMatrix *f = puremp_matrix_from_i64(2, 2, (int64_t[]){1, 0, 0, 3}, 4);
    PurempMatrix *n = puremp_matrix_from_i64(2, 2, (int64_t[]){0, 1, 0, 0}, 4);
    V *v = puremp_matrix_weil_deligne_new(g, f, n, NULL, 0);
    puremp_inertia_group_free(g);
    puremp_matrix_free(f);
    puremp_matrix_free(n);
    assert(puremp_matrix_weil_deligne_prime(v) == 3);
    assert(puremp_matrix_weil_deligne_local_degree(v) == 1);
    assert(puremp_matrix_weil_deligne_monodromy_rank(v) == 1);
    V *large = puremp_matrix_weil_deligne_symmetric_power(v, 63);
    assert(large && puremp_matrix_weil_deligne_dimension(large) == 64);
    assert(puremp_matrix_weil_deligne_monodromy_rank(large) == 63);
    assert(puremp_matrix_weil_deligne_local_degree(large) == 1);
    assert(!puremp_matrix_weil_deligne_symmetric_power(v, 256));
    puremp_matrix_weil_deligne_free(large);
    V *t = puremp_matrix_weil_deligne_base_change(v, 2);
    assert(puremp_matrix_weil_deligne_residue_degree(t) == 2);
    assert(!puremp_matrix_weil_deligne_direct_sum(t, v));
    V *a = puremp_matrix_weil_deligne_exterior_power(v, 2);
    V *b = puremp_matrix_weil_deligne_symmetric_power(v, 2);
    V *s = puremp_matrix_weil_deligne_direct_sum(a, b);
    V *det = puremp_matrix_weil_deligne_determinant(v);
    PurempRat *half = puremp_rat_from_double(0.5);
    V *twist = puremp_matrix_weil_deligne_unramified_twist(det, half);
    puremp_rat_free(half);
    PurempMatrix *full = puremp_matrix_weil_deligne_frobenius_denominator(twist);
    PurempMatrix *invariants = puremp_matrix_weil_deligne_inertia_basis(s);
    PurempMatrix *local = puremp_matrix_weil_deligne_local_basis(s);
    PurempMatrix *lf = puremp_matrix_weil_deligne_local_frobenius(a);
    f = puremp_matrix_weil_deligne_frobenius(t);
    n = puremp_matrix_weil_deligne_monodromy(s);
    PurempMonodromyPrimitives *p = puremp_matrix_weil_deligne_monodromy_primitives(s);
    V *handles[] = {v, t, a, b, s, det, twist};
    for (size_t i = 0; i < sizeof handles / sizeof *handles; ++i) {
        assert(handles[i]);
        puremp_matrix_weil_deligne_free(handles[i]);
    }
    assert(puremp_monodromy_primitives_len(p) == 2);
    assert(puremp_monodromy_primitives_length(p, 0) == 1);
    assert(puremp_monodromy_primitives_length(p, 1) == 3);
    puremp_monodromy_primitives_free(p);
    assert(puremp_matrix_cols(invariants) == 4 && puremp_matrix_cols(local) == 2);
    assert(rational(puremp_matrix_get(lf, 0, 0)) == 3);
    assert(rational(puremp_matrix_get(f, 1, 1)) == 9);
    assert(puremp_matrix_rank(n) == 2);
    assert(rational(puremp_matrix_get(full, 0, 1)) == -1.5);
    puremp_matrix_free(f);
    puremp_matrix_free(n);
    puremp_matrix_free(lf);
    puremp_matrix_free(invariants);
    puremp_matrix_free(local);
    puremp_matrix_free(full);
}

static void canonical_actions(void) {
    PurempInertiaGroup *g = puremp_inertia_group_cyclotomic(2, 3);
    assert(g && puremp_inertia_group_order(g) == 4);
    typedef PurempMatrixWeilDeligne V;
    size_t h[] = {0, 2};
    V *reg = puremp_inertia_group_regular(g);
    V *perm = puremp_inertia_group_permutation(g, h, 2);
    V *aug = puremp_inertia_group_augmentation(g, h, 2);
    assert(!puremp_inertia_group_permutation(g, NULL, 1));
    assert(!puremp_inertia_group_augmentation(g, h, SIZE_MAX));
    puremp_inertia_group_free(g);
    assert(rational(puremp_matrix_weil_deligne_conductor_exponent(reg)) == 8);
    assert(puremp_matrix_weil_deligne_dimension(perm) == 2);
    assert(puremp_matrix_weil_deligne_dimension(aug) == 1);
    puremp_matrix_weil_deligne_free(reg);
    puremp_matrix_weil_deligne_free(perm);
    puremp_matrix_weil_deligne_free(aug);
    V *sp = puremp_matrix_weil_deligne_special(3, 8);
    assert(puremp_matrix_weil_deligne_monodromy_rank(sp) == 7);
    puremp_matrix_weil_deligne_free(sp);
    PurempCharacter *chi = puremp_character_from_exponents(5, 4,
        (size_t[]){SIZE_MAX, 0, 1, 3, 2});
    PurempQuadraticZeta *z = puremp_quadratic_zeta_new(-4);
    V *orbit = puremp_character_matrix_weil_deligne(chi, 2);
    V *field = puremp_quadratic_zeta_matrix_weil_deligne(z, 2);
    V *line = puremp_matrix_weil_deligne_quadratic(2, -2);
    puremp_character_free(chi);
    puremp_quadratic_zeta_free(z);
    assert(puremp_matrix_weil_deligne_dimension(orbit) == 2);
    assert(puremp_matrix_weil_deligne_local_degree(field) == 1);
    assert(rational(puremp_matrix_weil_deligne_conductor_exponent(line)) == 3);
    assert(!puremp_matrix_weil_deligne_quadratic(5, 0));
    puremp_matrix_weil_deligne_free(orbit);
    puremp_matrix_weil_deligne_free(field);
    puremp_matrix_weil_deligne_free(line);
}

int main(void) {
    matrix_monodromy();
    canonical_actions();
    finite_inertia();
    WD *m = puremp_weil_deligne_multiplicative(2, 1);
    assert(m && !puremp_weil_deligne_multiplicative(2, 2));
    assert(!puremp_weil_deligne_multiplicative(4, 0));
    assert(puremp_weil_deligne_prime(m) == 2 && puremp_weil_deligne_residue_degree(m) == 1);
    assert(puremp_weil_deligne_dimension(NULL) == SIZE_MAX);
    PurempInt *q = puremp_weil_deligne_residue_cardinality(m);
    PurempInt *two = puremp_int_from_i64(2);
    assert(puremp_int_cmp(q, two) == 0);
    puremp_int_free(two);
    PurempCharacter *c = puremp_character_quadratic(8);
    WD *t = puremp_character_weil_deligne(c, 2);
    PurempEulerFactor *one = puremp_weil_deligne_kernel_factor(m);
    degree(puremp_euler_factor_scaled_tensor_dual(one, one, q), 1);
    dimension(puremp_weil_deligne_special(one, 2, 3), 3);
    WD *a = puremp_weil_deligne_block(one, c, 2, 2);
    assert(a && !puremp_weil_deligne_block(one, c, 5, 2));
    assert(!puremp_weil_deligne_special(one, 2, 0));
    puremp_euler_factor_free(one);
    assert(puremp_weil_deligne_block_count(a) == 1);
    assert(puremp_weil_deligne_block_length(a, 0) == 2);
    assert(puremp_weil_deligne_block_inertia_exponent(a, 0) == 3);
    assert(puremp_weil_deligne_block_length(a, 1) == SIZE_MAX);
    assert(!puremp_weil_deligne_block_kernel(a, 1));
    assert(!puremp_weil_deligne_block_inertia(NULL, 0));
    assert(puremp_weil_deligne_kernel_dimension(a) == 1);
    assert(puremp_weil_deligne_monodromy_rank(a) == 1);
    assert(puremp_weil_deligne_inertia_invariants_dimension(a) == 0);
    assert(puremp_weil_deligne_local_degree(a) == 0);
    assert(puremp_weil_deligne_swan_conductor(a) == 4);
    assert(puremp_weil_deligne_conductor_exponent(a) == 6);
    degree(puremp_weil_deligne_euler_factor(a), 0);
    degree(puremp_weil_deligne_frobenius_factor(a), 2);
    degree(puremp_weil_deligne_tensor_euler_factor(a, t), 1);
    assert(puremp_weil_deligne_tensor_conductor_exponent(a, t) == 1);
    assert(puremp_weil_deligne_tensor_conductor_exponent(a, NULL) == SIZE_MAX);
    dimension(puremp_weil_deligne_twist(a, c), 2);
    dimension(puremp_weil_deligne_direct_sum(a, t), 3);
    dimension(puremp_weil_deligne_tensor(a, t), 2);
    dimension(puremp_weil_deligne_base_change(a, 3), 2);
    dimension(puremp_weil_deligne_determinant(a), 1);
    dimension(puremp_weil_deligne_symmetric_power(a, 3), 4);
    dimension(puremp_weil_deligne_exterior_power(a, 3), 0);
    dimension(puremp_weil_deligne_scaled_dual(a, q), 2);
    dimension(puremp_weil_deligne_scaled_adjoint(a, q), 3);
    dimension(puremp_weil_deligne_scaled_tensor_dual(a, a, q), 4);
    assert(!puremp_weil_deligne_symmetric_power(a, SIZE_MAX));
    PurempCharacter *copy = puremp_weil_deligne_block_inertia(a, 0);
    PurempEulerFactor *kernel = puremp_weil_deligne_block_kernel(a, 0);
    puremp_character_free(c);
    puremp_int_free(q);
    puremp_weil_deligne_free(a);
    puremp_weil_deligne_free(t);
    puremp_weil_deligne_free(m);
    assert(puremp_character_conductor(copy) == 8);
    puremp_character_free(copy);
    degree(kernel, 1);
    PurempQuadraticZeta *k = puremp_quadratic_zeta_new(8);
    dimension(puremp_quadratic_zeta_weil_deligne(k, 2), 2);
    puremp_quadratic_zeta_free(k);
    return 0;
}

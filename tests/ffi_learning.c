/* Verify row layout, error handling and independent ownership. */
#include "puremp.h"
#include <assert.h>
#include <stdint.h>

static double value(PurempFloat *x) {
    assert(x);
    double y = puremp_float_to_double(x);
    puremp_float_free(x);
    return y;
}

static void check(PurempFMatrix *m, size_t rows, size_t cols, const double *expected) {
    assert(m && puremp_fmatrix_rows(m) == rows && puremp_fmatrix_cols(m) == cols);
    for (size_t i = 0; i < rows * cols; ++i) {
        assert(value(puremp_fmatrix_get(m, i / cols, i % cols)) == expected[i]);
    }
    puremp_fmatrix_free(m);
}

static void scalar(const PurempFloat *z, const PurempFloat *u) {
    assert(value(puremp_float_logsubexp(u, z, 53, 0)) == 0.5413248546129181);
    assert(!puremp_float_logsubexp(z, u, 53, 0));
    assert(value(puremp_float_sigmoid_derivative(z, 53, 0)) == .25);
    double s[] = {value(puremp_float_silu(u, 53, 0)), value(puremp_float_silu_derivative(u, 53, 0))};
    double g[] = {value(puremp_float_gelu(u, 53, 0)), value(puremp_float_gelu_derivative(u, 53, 0))};
    assert(s[0] == 0.7310585786300049 && g[0] == 0.8413447460685429);
    check(puremp_float_silu_and_derivative(u, 53, 0), 1, 2, s);
    check(puremp_float_gelu_and_derivative(u, 53, 0), 1, 2, g);
    double b[] = {value(puremp_float_binary_cross_entropy_with_logits(z, u, 53, 0)), -.5};
    assert(b[0] == 0.6931471805599453);
    check(puremp_float_binary_cross_entropy_with_logits_and_gradient(z, u, 53, 0), 1, 2, b);
    assert(!puremp_float_silu_and_derivative(NULL, 53, 0));
    assert(!puremp_float_binary_cross_entropy_with_logits_and_gradient(z, NULL, 53, 0));
    assert(!puremp_float_gelu(u, 0, 0));
}

static void categorical(const PurempFMatrix *x, const PurempFMatrix *v) {
    const double h = 0.6931471805599453;
    const size_t labels[] = {0, 1};
    check(puremp_fmatrix_softmax(x, 53, 0), 2, 2, (double[]){.5, .5, .5, .5});
    check(puremp_fmatrix_log_softmax(x, 53, 0), 2, 2, (double[]){-h, -h, -h, -h});
    check(puremp_fmatrix_softmax_jvp(x, v, 53, 0), 2, 2, (double[]){.25, -.25, -.25, .25});
    check(puremp_fmatrix_log_softmax_jvp(x, v, 53, 0), 2, 2, (double[]){.5, -.5, -.5, .5});
    check(puremp_fmatrix_log_softmax_vjp(x, v, 53, 0), 2, 2, (double[]){.5, -.5, -.5, .5});
    check(puremp_fmatrix_softmax_entropy(x, 53, 0), 2, 1, (double[]){h, h});
    check(puremp_fmatrix_softmax_entropy_with_gradient(x, 53, 0), 2, 3,
          (double[]){h, 0, 0, h, 0, 0});
    check(puremp_fmatrix_softmax_kl_divergence_with_gradients(x, v, 53, 0), 2, 5,
          (double[]){0.12011450695827752, -.25, .25, 0.23105857863000487, -0.23105857863000487,
                     0.12011450695827752, .25, -.25, -0.23105857863000487, 0.23105857863000487});
    check(puremp_fmatrix_softmax_jensen_shannon_divergence(x, x, 53, 0), 2, 1, (double[]){0, 0});
    check(puremp_fmatrix_softmax_jensen_shannon_divergence_with_gradients(x, x, 53, 0), 2, 5, (double[10]){0});
    check(puremp_fmatrix_softmax_squared_hellinger_distance(x, x, 53, 0), 2, 1, (double[]){0, 0});
    check(puremp_fmatrix_softmax_squared_hellinger_distance_with_gradients(x, x, 53, 0), 2, 5, (double[10]){0});
    check(puremp_fmatrix_softmax_bhattacharyya_distance(x, x, 53, 0), 2, 1, (double[]){0, 0});
    check(puremp_fmatrix_softmax_bhattacharyya_distance_with_gradients(x, x, 53, 0), 2, 5, (double[10]){0});
    check(puremp_fmatrix_softmax_bhattacharyya_coefficient(x, x, 53, 0), 2, 1, (double[]){1, 1});
    check(puremp_fmatrix_softmax_bhattacharyya_coefficient_with_gradients(x, x, 53, 0), 2, 5,
          (double[10]){1, 0, 0, 0, 0, 1, 0, 0, 0, 0});
    check(puremp_fmatrix_softmax_triangular_discrimination(x, x, 53, 0), 2, 1, (double[]){0, 0});
    check(puremp_fmatrix_softmax_triangular_discrimination_with_gradients(x, x, 53, 0), 2, 5,
          (double[10]){0});
    check(puremp_fmatrix_softmax_total_variation_distance(x, x, 53, 0), 2, 1, (double[]){0, 0});
    check(puremp_fmatrix_softmax_total_variation_distance_with_gradients(x, x, 53, 0), 2, 5,
          (double[10]){0});
    assert(!puremp_fmatrix_softmax_kl_divergence_with_gradients(x, NULL, 53, 0));
    check(puremp_fmatrix_softmax_kl_divergence(x, x, 53, 0), 2, 1, (double[]){0, 0});
    check(puremp_fmatrix_softmax_kl_divergence_with_gradients(v, v, 53, 0),
          2, 5, (double[10]){0});
    check(puremp_fmatrix_softmax_cross_entropy(x, labels, 2, 53, 0), 2, 1, (double[]){h, h});
    check(puremp_fmatrix_softmax_cross_entropy_with_gradient(x, labels, 2, 53, 0),
          2, 3, (double[]){h, -.5, .5, h, .5, -.5});
    check(puremp_fmatrix_softmax_weighted_cross_entropy(x, v, 53, 0), 2, 1, (double[]){h, h});
    check(puremp_fmatrix_softmax_weighted_cross_entropy_with_gradient(x, v, 53, 0),
          2, 3, (double[]){h, -.5, .5, h, .5, -.5});
    check(puremp_fmatrix_sparsemax(x, 53, 0), 2, 2, (double[]){.5, .5, .5, .5});
    check(puremp_fmatrix_sparsemax_jvp(x, v, 53, 0), 2, 2, (double[]){.5, -.5, -.5, .5});
    assert(!puremp_fmatrix_sparsemax_jvp(v, v, 53, 0));
    check(puremp_fmatrix_sparsemax_directional_derivative(v, v, 53, 0),
          2, 2, (double[]){0, 0, 0, 0});
    check(puremp_fmatrix_sparsemax_loss(x, labels, 2, 53, 0), 2, 1, (double[]){.25, .25});
    check(puremp_fmatrix_sparsemax_loss_with_gradient(x, labels, 2, 53, 0),
          2, 3, (double[]){.25, -.5, .5, .25, .5, -.5});
    check(puremp_fmatrix_entmax15(x, 53, 0), 2, 2, (double[]){.5, .5, .5, .5});
    const double a = .3535533905932738, b = .39052429175126996;
    check(puremp_fmatrix_entmax15_jvp(x, v, 53, 0), 2, 2, (double[]){a, -a, -a, a});
    check(puremp_fmatrix_entmax15_loss(x, labels, 2, 53, 0), 2, 1, (double[]){b, b});
    check(puremp_fmatrix_entmax15_loss_with_gradient(x, labels, 2, 53, 0),
          2, 3, (double[]){b, -.5, .5, b, .5, -.5});
    assert(!puremp_fmatrix_entmax15_loss(x, NULL, 2, 53, 0));
    assert(!puremp_fmatrix_softmax_weighted_cross_entropy(v, x, 53, 0));
    assert(!puremp_fmatrix_softmax_cross_entropy(x, NULL, 2, 53, 0));
    assert(!puremp_fmatrix_softmax_cross_entropy(x, labels, 1, 53, 0));
    assert(!puremp_fmatrix_softmax_cross_entropy_with_gradient(x, (size_t[]){0, 2}, 2, 53, 0));
    assert(!puremp_fmatrix_softmax_jvp(x, NULL, 53, 0));
    assert(!puremp_fmatrix_log_softmax(x, 53, 5));
}

static void norms(const PurempFMatrix *x, const PurempFMatrix *v, const PurempFloat *z) {
    double zeroes[10] = {0};
    double t = 1.4142135623730951;
    check(puremp_fmatrix_layer_norm(v, z, 53, 0), 2, 2, (double[]){1, -1, -1, 1});
    check(puremp_fmatrix_rms_norm(v, z, 53, 0), 2, 2, (double[]){t, 0, 0, t});
    check(puremp_fmatrix_l2_normalize(v, 53, 0), 2, 2, (double[]){1, 0, 0, 1});
    check(puremp_fmatrix_layer_norm_jvp(v, v, z, 53, 0), 2, 2, zeroes);
    check(puremp_fmatrix_rms_norm_jvp(v, v, z, 53, 0), 2, 2, zeroes);
    check(puremp_fmatrix_l2_normalize_jvp(v, v, 53, 0), 2, 2, zeroes);
    check(puremp_fmatrix_cosine_similarity(v, v, 53, 0), 2, 1, (double[]){1, 1});
    check(puremp_fmatrix_cosine_similarity_with_gradients(v, v, 53, 0),
          2, 5, (double[]){1, 0, 0, 0, 0, 1, 0, 0, 0, 0});
    assert(!puremp_fmatrix_layer_norm(x, z, 53, 0));
    assert(!puremp_fmatrix_rms_norm(v, NULL, 53, 0));
}

static void attention(PurempFMatrix *x, PurempFMatrix *v) {
    const uint8_t mask[] = {0, 1, 1, 0};
    check(puremp_fmatrix_attention_weights(x, v, NULL, 0, SIZE_MAX, 53, 0),
          2, 2, (double[]){.5, .5, .5, .5});
    check(puremp_fmatrix_attention_weights(x, v, NULL, 0, 0, 53, 0),
          2, 2, (double[]){1, 0, .5, .5});
    assert(!puremp_fmatrix_attention_weights(x, v, mask, 4, 0, 53, 0));
    assert(!puremp_fmatrix_attention_weights(x, v, mask, 3, SIZE_MAX, 53, 0));
    assert(!puremp_fmatrix_attention_weights(x, v, NULL, 4, SIZE_MAX, 53, 0));
    assert(!puremp_fmatrix_attention_weights(x, v, (uint8_t[]){0, 2, 1, 0}, 4, SIZE_MAX, 53, 0));
    assert(!puremp_fmatrix_scaled_dot_product_attention(x, v, v, (uint8_t[]){0, 0, 1, 1},
                                                       4, SIZE_MAX, 53, 0, 1));
    assert(!puremp_fmatrix_scaled_dot_product_attention(x, v, NULL, NULL, 0, SIZE_MAX, 53, 0, 1));
    check(puremp_fmatrix_scaled_dot_product_attention_jvp(x, v, v, v, v, v, mask, 4, SIZE_MAX, 53, 0),
          2, 2, (double[]){0, 1, 1, 0});
    assert(!puremp_fmatrix_scaled_dot_product_attention_jvp(x, v, v, v, v, NULL, mask, 4, SIZE_MAX, 53, 0));
    PurempFMatrix *dk = x, *dv = v;
    assert(!puremp_fmatrix_scaled_dot_product_attention_vjp(x, v, v, v, mask, 3, SIZE_MAX, 53, 0, &dk, &dv));
    assert(!puremp_fmatrix_scaled_dot_product_attention_vjp(x, v, v, v, NULL, 0, 0, 53, 0, NULL, &dv));
    assert(dk == x && dv == v);
    PurempFMatrix *dq = puremp_fmatrix_scaled_dot_product_attention_vjp(x, v, v, v, mask, 4, SIZE_MAX, 53, 0, &dk, &dv);
    check(dq, 2, 2, (double[]){0, 0, 0, 0});
    check(dk, 2, 2, (double[]){0, 0, 0, 0});
    check(dv, 2, 2, (double[]){0, 1, 1, 0});
    PurempFMatrix *y = puremp_fmatrix_scaled_dot_product_attention(x, v, v, mask, 4, SIZE_MAX, 53, 0, 0);
    assert(!puremp_attention_plan_new(NULL, v));
    PurempAttentionPlan *plan = puremp_attention_plan_new(v, v);
    check(puremp_attention_plan_weights_parallel(plan, x, mask, 4, SIZE_MAX, 53, 0, 0),
          2, 2, (double[]){0, 1, 1, 0});
    check(puremp_attention_plan_jvp(plan, x, v, v, v, mask, 4, SIZE_MAX, 53, 0, 0),
          2, 2, (double[]){0, 1, 1, 0});
    check(puremp_attention_plan_jvp_window(plan, x, v, v, v, 0, 1, 53, 0, 1),
          2, 2, (double[]){1, 0, 0, 1});
    assert(!puremp_attention_plan_jvp(plan, x, v, v, NULL, mask, 4, SIZE_MAX, 53, 0, 0));
    dk = x;
    dv = v;
    assert(!puremp_attention_plan_vjp(plan, x, v, mask, 3, SIZE_MAX, 53, 0, 0, &dk, &dv));
    assert(!puremp_attention_plan_vjp(plan, x, v, mask, 4, SIZE_MAX, 53, 0, 0, &dk, &dk));
    assert(!puremp_attention_plan_vjp_window(plan, x, v, 0, 0, 53, 0, 1, &dk, &dv));
    assert(!puremp_attention_plan_vjp_window(plan, x, v, 0, 1, 53, 0, 1, NULL, &dv));
    assert(dk == x && dv == v);
    check(puremp_attention_plan_vjp(plan, x, v, mask, 4, SIZE_MAX, 53, 0, 1, &dk, &dv),
          2, 2, (double[]){0, 0, 0, 0});
    check(dk, 2, 2, (double[]){0, 0, 0, 0});
    check(dv, 2, 2, (double[]){0, 1, 1, 0});
    check(puremp_attention_plan_vjp_window(plan, x, v, 0, 1, 53, 0, 0, &dk, &dv),
          2, 2, (double[]){0, 0, 0, 0});
    check(dk, 2, 2, (double[]){0, 0, 0, 0});
    check(dv, 2, 2, (double[]){1, 0, 0, 1});
    puremp_fmatrix_free(v);
    assert(plan && !puremp_attention_plan_apply_window(plan, x, 0, 0, 53, 0));
    assert(!puremp_attention_plan_weights(plan, x, mask, 3, SIZE_MAX, 53, 0));
    check(puremp_attention_plan_weights(plan, x, NULL, 0, 0, 53, 0),
          2, 2, (double[]){1, 0, .5, .5});
    check(puremp_attention_plan_apply(plan, x, mask, 4, SIZE_MAX, 53, 0, 0),
          2, 2, (double[]){0, 1, 1, 0});
    check(puremp_attention_plan_apply_window_parallel(plan, x, 0, 1, 53, 0, 0),
          2, 2, (double[]){1, 0, 0, 1});
    check(puremp_attention_plan_weights_window(plan, x, 0, 1, 53, 0, 1),
          2, 1, (double[]){1, 1});
    check(puremp_attention_plan_weights_window(plan, x, 0, 2, 53, 0, 0),
          2, 2, (double[]){1, 0, .5, .5});
    assert(!puremp_attention_plan_weights_window(plan, x, 0, 0, 53, 0, 0));
    PurempFMatrix *window = puremp_attention_plan_apply_window(plan, x, 0, 1, 53, 0);
    assert(!puremp_attention_plan_extended(plan, x, NULL));
    assert(!puremp_attention_plan_slice(plan, 0, 0));
    assert(!puremp_attention_plan_slice(plan, 1, 2));
    PurempAttentionPlan *longer = puremp_attention_plan_extended(plan, x, x);
    assert(longer && !puremp_attention_plan_apply_window(plan, x, 2, 1, 53, 0));
    puremp_attention_plan_free(plan);
    PurempAttentionPlan *last = puremp_attention_plan_slice(longer, 2, 2);
    puremp_attention_plan_free(longer);
    check(puremp_attention_plan_apply_window(last, x, 0, 1, 53, 0),
          2, 2, (double[]){1, 1, 0, 0});
    puremp_attention_plan_free(last);
    puremp_fmatrix_free(x);
    check(window, 2, 2, (double[]){1, 0, 0, 1});
    check(y, 2, 2, (double[]){0, 1, 1, 0});
}

int main(void) {
    PurempFloat *z = puremp_float_from_double(0, 80);
    PurempFloat *u = puremp_float_from_double(1, 80);
    scalar(z, u);
    PurempFMatrix *x = puremp_fmatrix_new(2, 2, (const PurempFloat *[]){u, u, z, z}, 4);
    PurempFMatrix *v = puremp_fmatrix_new(2, 2, (const PurempFloat *[]){u, z, z, u}, 4);
    PurempFMatrix *empty = puremp_fmatrix_new(2, 0, NULL, 0);
    assert(empty && !puremp_fmatrix_softmax(empty, 53, 0));
    assert(!puremp_fmatrix_cosine_similarity(v, empty, 53, 0));
    puremp_fmatrix_free(empty);
    check(puremp_fmatrix_columns(v, 1, 1), 2, 1, (double[]){0, 1});
    check(puremp_fmatrix_columns(v, 2, 0), 2, 0, NULL);
    assert(!puremp_fmatrix_columns(v, 1, SIZE_MAX));
    assert(!puremp_fmatrix_columns(v, 1, 2));
    categorical(x, v);
    norms(x, v, z);
    puremp_float_free(z);
    puremp_float_free(u);
    attention(x, v);
    return 0;
}

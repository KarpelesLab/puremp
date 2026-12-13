#include <assert.h>
#include <math.h>
#include "puremp.h"

static PurempFloat *square(const PurempFloat *t, const PurempFloat *y, void *data) {
    assert(t && !y);
    ++*(size_t *)data;
    return puremp_float_mul(t, t, 100, 0);
}

static PurempFloat *stop(const PurempFloat *t, const PurempFloat *y, void *data) {
    assert(t && y);
    ++*(size_t *)data;
    return NULL;
}

static PurempFMatrix *constant(const PurempFloat *t, const PurempFMatrix *y, void *data) {
    assert(t && y);
    return puremp_fmatrix_clone(data);
}

int main(void) {
    size_t count = 0;
    PurempFloat *a = puremp_float_from_double(0, 80);
    PurempFloat *b = puremp_float_from_double(1, 80);
    PurempFloat *tol = puremp_float_from_double(1e-15, 80);
    PurempEstimate *r = puremp_solve_scalar(PUREMP_INTEGRATE, square, NULL,
                                           &count, a, b, NULL, 80, tol, 1024);
    assert(r && count && count == puremp_estimate_evaluations(r));
    PurempFloat *value = puremp_estimate_value(r), *err = puremp_estimate_error(r);
    puremp_estimate_free(r);
    assert(puremp_float_to_double(value) == 1.0 / 3.0);
    assert(fabs(puremp_float_to_double(err)) <= 1e-15);
    puremp_float_free(value);
    puremp_float_free(err);
    count = 0;
    assert(!puremp_solve_scalar(PUREMP_DOPRI5, stop, NULL, &count, a, b, b, 80, tol, 1024));
    assert(count == 1);
    assert(!puremp_solve_scalar(PUREMP_BDF2, stop, NULL, &count, a, b, b, 80, tol, 1024));
    assert(count == 1);
    assert(!puremp_estimate_evaluations(NULL));
    puremp_estimate_free(NULL);
    const PurempFloat *entries[] = {a, b};
    PurempFMatrix *column = puremp_fmatrix_new(2, 1, entries, 2);
    PurempFMatrix *row = puremp_fmatrix_new(1, 2, entries, 2);
    assert(row && column);
    PurempSystemEstimate *solution = puremp_solve_system(
        PUREMP_DOPRI5, constant, NULL, column, a, b, column, 80, tol, 1024);
    assert(solution && puremp_system_estimate_evaluations(solution));
    PurempFMatrix *state = puremp_system_estimate_value(solution);
    err = puremp_system_estimate_error(solution);
    puremp_system_estimate_free(solution);
    value = puremp_fmatrix_get(state, 1, 0);
    assert(value && puremp_float_to_double(value) == 2);
    assert(err && fabs(puremp_float_to_double(err)) <= 1e-15);
    assert(!puremp_solve_system(PUREMP_DOPRI5, constant, NULL, row, a, b, column, 80, tol, 1024));
    assert(!puremp_solve_system(PUREMP_BDF2, constant, NULL, row, a, b, column, 80, tol, 1024));
    puremp_system_estimate_free(NULL);
    puremp_float_free(value);
    puremp_float_free(err);
    puremp_fmatrix_free(state);
    puremp_fmatrix_free(column);
    puremp_fmatrix_free(row);
    puremp_float_free(a);
    puremp_float_free(b);
    puremp_float_free(tol);
}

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
    puremp_float_free(a);
    puremp_float_free(b);
    puremp_float_free(tol);
}

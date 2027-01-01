/* Bit patterns and quantized linear layers. */
#include "puremp.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static double value(PurempFloat *x) {
    assert(x);
    double y = puremp_float_to_double(x);
    puremp_float_free(x);
    return y;
}

static void formats(const PurempFloat *one) {
    uint64_t bits = 999;
    assert(!puremp_float_encode(one, 9, 0, 0, &bits));
    assert(!puremp_float_encode(one, PUREMP_BINARY16, -1, 0, &bits));
    assert(!puremp_float_encode(one, PUREMP_BINARY16, 0, 2, &bits));
    assert(!puremp_float_encode(NULL, PUREMP_E2M1, 0, 0, &bits));
    assert(!puremp_float_encode(one, PUREMP_E2M1, 0, 0, NULL));
    assert(bits == 999);
    const uint64_t codes[] = {UINT64_C(0x3ff0000000000000), 0x3f800000, 0x3c00, 0x3f80,
                              0x3c, 0x38, 0x0c, 0x08, 0x02};
    for (int fmt = PUREMP_BINARY64; fmt <= PUREMP_E2M1; ++fmt) {
        assert(puremp_float_encode(one, fmt, 0, PUREMP_OVERFLOW_NATIVE, &bits));
        assert(bits == codes[fmt] && value(puremp_float_decode(fmt, bits)) == 1);
        assert(value(puremp_float_quantize(one, fmt, 3, PUREMP_OVERFLOW_SATURATE)) == 1);
    }
    assert(!puremp_float_decode(PUREMP_E2M1, 16));
    assert(!puremp_float_decode(-1, 0));
    assert(signbit(value(puremp_float_decode(PUREMP_E4M3FN, 0x80))));
    PurempFloat *large = puremp_float_from_double(500, 113);
    assert(isnan(value(puremp_float_quantize(large, PUREMP_E4M3FN, 0, PUREMP_OVERFLOW_NATIVE))));
    assert(value(puremp_float_quantize(large, PUREMP_E4M3FN, 0, PUREMP_OVERFLOW_SATURATE)) == 448);
    assert(!puremp_float_quantize(large, PUREMP_E2M1, 0, PUREMP_OVERFLOW_NATIVE));
    puremp_float_free(large);
}

static void planes(void) {
    uint8_t codes[70], actual[70], packed[53], scales[4] = {127, 0, 254, 3};
    for (size_t i = 0; i < 70; ++i) codes[i] = (uint8_t)(i % 64);
    PurempMxMatrix *x = puremp_mxmatrix_from_planes(PUREMP_E3M2, 2, 35, PUREMP_MX_BYTES,
                                                   codes, 70, scales, 4);
    assert(x && puremp_mxmatrix_blocks_per_row(x) == 2);
    assert(puremp_mxmatrix_element_byte_len(x, PUREMP_MX_PACKED) == 53);
    assert(puremp_mxmatrix_element_byte_len(x, 9) == SIZE_MAX);
    actual[0] = 99;
    assert(!puremp_mxmatrix_write_elements(x, 9, actual, 70));
    assert(!puremp_mxmatrix_write_elements(x, PUREMP_MX_PACKED, actual, 52));
    assert(!puremp_mxmatrix_write_elements(x, PUREMP_MX_PACKED, NULL, 53));
    assert(!puremp_mxmatrix_write_scales(x, actual, 1) && actual[0] == 99);
    assert(puremp_mxmatrix_write_elements(x, PUREMP_MX_PACKED, packed, 53));
    assert(packed[0] == 0x40 && packed[1] == 0x20 && packed[2] == 0x0c);
    puremp_mxmatrix_free(x);
    x = puremp_mxmatrix_from_planes(PUREMP_E3M2, 2, 35, PUREMP_MX_PACKED, packed, 53, scales, 4);
    assert(x && puremp_mxmatrix_write_scales(x, actual, 4) && memcmp(actual, scales, 4) == 0);
    PurempFMatrix *v = puremp_mxmatrix_decode(x);
    puremp_mxmatrix_free(x);
    assert(!puremp_mxmatrix_quantize(v, PUREMP_E3M2, scales, 4, 0));
    x = puremp_mxmatrix_quantize_padded(v, PUREMP_E3M2, scales, 4, 0);
    puremp_fmatrix_free(v);
    assert(puremp_mxmatrix_write_elements(x, PUREMP_MX_BYTES, actual, 70));
    assert(memcmp(actual, codes, 70) == 0);
    puremp_mxmatrix_free(x);
    x = puremp_mxmatrix_from_planes(PUREMP_E2M1, 0, 3, PUREMP_MX_PACKED, NULL, 0, NULL, 0);
    assert(x && puremp_mxmatrix_write_scales(x, NULL, 0));
    assert(puremp_mxmatrix_write_elements(x, PUREMP_MX_PACKED, NULL, 0));
    puremp_mxmatrix_free(x);
}

int main(void) {
    planes();
    PurempFloat *one = puremp_float_from_double(1, 80);
    formats(one);
    const PurempFloat *xs[64];
    for (size_t i = 0; i < 64; ++i)
        xs[i] = one;
    PurempFMatrix *m = puremp_fmatrix_new(2, 32, xs, 64);
    puremp_float_free(one);

    PurempMxMatrix *x = puremp_mxmatrix_quantize(m, PUREMP_E2M1, NULL, 0, 0);
    const uint8_t scales[] = {127, 127};
    PurempMxMatrix *w = puremp_mxmatrix_quantize(m, PUREMP_E4M3FN, scales, 2, 0);
    assert(!puremp_mxmatrix_quantize(m, PUREMP_E4M3FN, scales, 1, 0));
    assert(!puremp_mxmatrix_quantize(m, PUREMP_E4M3FN, NULL, 2, 0));
    assert(!puremp_mxmatrix_quantize(m, PUREMP_E4M3FN, (uint8_t[]){127, 255}, 2, 0));
    puremp_fmatrix_free(m);
    assert(puremp_mxmatrix_rows(x) == 2 && puremp_mxmatrix_cols(x) == 32);
    assert(puremp_mxmatrix_format(x) == PUREMP_E2M1 && puremp_mxmatrix_byte_len(x) == 34);
    assert(puremp_mxmatrix_format(NULL) == -1 && puremp_mxmatrix_byte_len(NULL) == SIZE_MAX);

    uint8_t data[34];
    memset(data, 75, sizeof(data));
    assert(!puremp_mxmatrix_to_bytes(x, data, 33) && data[0] == 75);
    assert(!puremp_mxmatrix_to_bytes(x, NULL, 34));
    assert(puremp_mxmatrix_to_bytes(x, data, sizeof(data)));
    assert(data[0] == 125 && data[1] == 0x66 && data[17] == 125);
    puremp_mxmatrix_free(x);
    x = puremp_mxmatrix_from_bytes(PUREMP_E2M1, 2, 32, data, sizeof(data));
    assert(x && !puremp_mxmatrix_from_bytes(PUREMP_E2M1, 2, 32, NULL, sizeof(data)));
    data[0] = 255;
    assert(!puremp_mxmatrix_from_bytes(PUREMP_E2M1, 2, 32, data, sizeof(data)));
    PurempFMatrix *y = puremp_mxmatrix_matmul_transposed(x, w, 80, 0, 0);
    assert(!puremp_mxmatrix_matmul_transposed(x, w, 80, 8, 1));
    PurempFMatrix *z = puremp_mxmatrix_decode(w);
    puremp_mxmatrix_free(x);
    puremp_mxmatrix_free(w);
    assert(value(puremp_fmatrix_get(y, 1, 0)) == 32);
    assert(value(puremp_fmatrix_get(z, 0, 31)) == 1);
    puremp_fmatrix_free(z);
    puremp_fmatrix_free(y);
    puremp_mxmatrix_free(NULL);
    return 0;
}

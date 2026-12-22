// Linux OpenMP parallel bridge directly linked against llama.cpp's ggml.h (-lggml-base -lggml-cpu)
// Bit-for-bit identical dequantization to stock llama.cpp across all IQ/K-quant/Q4_0/Q8_0/F32 types.
#include "ggml.h"
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>

static inline uint16_t fp32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16);
}

extern "C" {

int dequant_ggml_2d(
    int ggml_type_int,
    const uint8_t* src,
    float* dst,
    int64_t rows,
    int64_t cols,
    float scale
) {
    const enum ggml_type type = static_cast<enum ggml_type>(ggml_type_int);
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, static_cast<size_t>(rows * cols) * sizeof(float));
        if (scale != 1.0f) {
            int64_t n = rows * cols;
            #pragma omp parallel for schedule(static)
            for (int64_t i = 0; i < n; ++i) dst[i] *= scale;
        }
        return 0;
    }

    const struct ggml_type_traits* tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) return -2;
    const int64_t bs = ggml_blck_size(type);
    const size_t ts = ggml_type_size(type);
    if (bs <= 0 || cols % bs != 0) return -4;

    const int64_t row_bytes = (cols / bs) * static_cast<int64_t>(ts);
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* srow = src + r * row_bytes;
        float* drow = dst + r * cols;
        tr->to_float(srow, drow, cols);
        if (scale != 1.0f) {
            for (int64_t c = 0; c < cols; ++c) drow[c] *= scale;
        }
    }
    return 0;
}

int dequant_ggml_2d_bf16(
    int ggml_type_int,
    const uint8_t* src,
    uint16_t* dst_bf16,
    int64_t rows,
    int64_t cols,
    float scale
) {
    const enum ggml_type type = static_cast<enum ggml_type>(ggml_type_int);
    if (type == GGML_TYPE_F32) {
        const float* fsrc = reinterpret_cast<const float*>(src);
        int64_t n = rows * cols;
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) dst_bf16[i] = fp32_to_bf16_rne(fsrc[i] * scale);
        return 0;
    }

    const struct ggml_type_traits* tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) return -2;
    const int64_t bs = ggml_blck_size(type);
    const size_t ts = ggml_type_size(type);
    if (bs <= 0 || cols % bs != 0) return -4;

    const int64_t row_bytes = (cols / bs) * static_cast<int64_t>(ts);
    #pragma omp parallel
    {
        std::vector<float> tmp(static_cast<size_t>(cols));
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* srow = src + r * row_bytes;
            tr->to_float(srow, tmp.data(), cols);
            uint16_t* drow = dst_bf16 + r * cols;
            if (scale != 1.0f) {
                for (int64_t c = 0; c < cols; ++c) drow[c] = fp32_to_bf16_rne(tmp[c] * scale);
            } else {
                for (int64_t c = 0; c < cols; ++c) drow[c] = fp32_to_bf16_rne(tmp[c]);
            }
        }
    }
    return 0;
}

} // extern "C"

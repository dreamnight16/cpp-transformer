#pragma once

#include "ct/tensor.h"

#include <vector>

namespace ct {

// Matrix multiplication for 2D tensors and for 3D tensors sharing a batch
// dimension: [M, K] x [K, N] -> [M, N], [B, M, K] x [B, K, N] -> [B, M, N].
// Both operands may be non-contiguous views.
Tensor matmul(const Tensor& a, const Tensor& b);

// Runtime matmul kernel selection. supported() is true only when this build
// contains the AVX2 kernel and the CPU/OS supports AVX2+FMA. kernel_name()
// returns "avx2" or "scalar" for the kernel selected by this process, after
// applying CT_DISABLE_AVX2 (see docs/numerics.md).
bool matmul_avx2_supported();
const char* matmul_kernel_name();

// Compile-time BLAS availability and a diagnostic predicate for the exact
// layout accepted by the CBLAS branch: contiguous, zero-offset 2D/3D tensors
// whose row-major strides are expressible by cblas_sgemm. When false, matmul
// uses the AVX2/scalar blocking path.
bool matmul_blas_supported();
bool matmul_blas_eligible(const Tensor& a, const Tensor& b);

// Elementwise add. Dimensions are right-aligned and size-1 axes broadcast
// against the other operand, as in NumPy and PyTorch.
Tensor add(const Tensor& a, const Tensor& b);

Tensor gelu(const Tensor& x);

// Softmax over one axis. The output is contiguous and has the input shape.
Tensor softmax(const Tensor& x, int64_t axis = -1);

// Layer normalization over the last axis with biased variance. x has shape
// [..., D]; weight and bias are contiguous [D] tensors.
Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps = 1e-5f);

// y[..., o] = sum_i x[..., i] * weight[o, i] + bias[o]
Tensor linear(const Tensor& x, const Tensor& weight, const Tensor& bias);

// Mean cross entropy for logits [N, V] and integer targets [N].
float cross_entropy(const Tensor& logits, const std::vector<int64_t>& targets);

}  // namespace ct

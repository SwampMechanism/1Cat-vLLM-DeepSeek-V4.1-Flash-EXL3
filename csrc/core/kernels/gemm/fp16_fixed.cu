// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Explicit FP32-output TN plans. No heuristic, shared algorithm cache,
// allocation, stream change or fallback into the ordinary GEMM dispatcher.
#include "onecat/ops_gemm.h"
#include "runtime/internal.hpp"

namespace {
constexpr int kM = 256;
constexpr int kN = 384;
constexpr int kK = 5120;

bool aligned(const void* p) {
  return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}
}  // namespace

extern "C" OnecatStatus onecat_gemm_fp16_fixed(OnecatSession sess,
                                                const OnecatGemmFp16Desc* d,
                                                int32_t split_k,
                                                int32_t check_only,
                                                OnecatStream stream) {
  using namespace onecat::detail;
  if (!sess || !d || !stream || stream != onecat_session_compute_stream(sess) ||
      d->m != kM || d->n != kN || d->k != kK || !d->out_fp32 ||
      !d->accumulate_fp32 || d->bias || d->alpha != 1.0f || d->beta != 0.0f ||
      !aligned(d->a) || !aligned(d->b) || !aligned(d->c) || split_k < 1 ||
      split_k > 5 || (check_only != 0 && check_only != 1)) {
    set_last_error("onecat_gemm_fp16_fixed: invalid projection, plan or stream");
    return ONECAT_ERR_INVALID_ARG;
  }
  ScopedDevice guard(unwrap_stream_device(stream));
  // Even cudaErrorNotSupported is a hard CUDA error, not an Lt plan miss.
  const cudaError_t err = guard.err == cudaSuccess ? cudaPeekAtLastError() : guard.err;
  if (err != cudaSuccess) {
    const auto status = check_cuda(err, "onecat_gemm_fp16_fixed: device");
    return status == ONECAT_ERR_UNSUPPORTED ? ONECAT_ERR_CUDA : status;
  }
  const auto lt = unwrap_cublaslt(sess);
  size_t bytes = 0;
  void* ws = unwrap_cublas_ws(sess, &bytes);
  if (!lt || !ws || bytes < static_cast<size_t>(split_k) * kM * kN * sizeof(float)) {
    set_last_error("onecat_gemm_fp16_fixed: missing handle or workspace");
    return ONECAT_ERR_UNSUPPORTED;
  }

  // Stack descriptors, including C and D in FP32. Column-major W^T X
  // produces the row-major [M,N] output without moving or padding rows.
  cublasLtMatmulDescOpaque_t op{};
  cublasLtMatrixLayoutOpaque_t w{}, x{}, y{};
  ONECAT_CUBLAS_CHECK(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t trans = CUBLAS_OP_T;
  ONECAT_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
      &op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
  ONECAT_CUBLAS_CHECK(cublasLtMatrixLayoutInit(&w, CUDA_R_16F, kK, kN, kK));
  ONECAT_CUBLAS_CHECK(cublasLtMatrixLayoutInit(&x, CUDA_R_16F, kK, kM, kK));
  ONECAT_CUBLAS_CHECK(cublasLtMatrixLayoutInit(&y, CUDA_R_32F, kN, kM, kN));

  cublasLtMatmulAlgo_t algo{};
  ONECAT_CUBLAS_CHECK(cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                              CUDA_R_16F, CUDA_R_16F, CUDA_R_32F,
                                              CUDA_R_32F, 21, &algo));
  const uint32_t tile = CUBLASLT_MATMUL_TILE_64x64;
  const uint32_t reduction = split_k == 1 ? CUBLASLT_REDUCTION_SCHEME_NONE
                                          : CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
  ONECAT_CUBLAS_CHECK(cublasLtMatmulAlgoConfigSetAttribute(
      &algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)));
  ONECAT_CUBLAS_CHECK(cublasLtMatmulAlgoConfigSetAttribute(
      &algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k, sizeof(split_k)));
  ONECAT_CUBLAS_CHECK(cublasLtMatmulAlgoConfigSetAttribute(
      &algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &reduction, sizeof(reduction)));
  if (check_only) {
    cublasLtMatmulHeuristicResult_t result{};
    ONECAT_CUBLAS_CHECK(cublasLtMatmulAlgoCheck(lt, &op, &w, &x, &y, &y, &algo, &result));
    ONECAT_CUBLAS_CHECK(result.state);
    if (result.workspaceSize > bytes) {
      set_last_error("onecat_gemm_fp16_fixed: insufficient workspace");
      return ONECAT_ERR_UNSUPPORTED;
    }
    return ONECAT_OK;
  }
  ONECAT_CUBLAS_CHECK(cublasLtMatmul(lt, &op, &d->alpha, d->b, &w, d->a, &x,
                                     &d->beta, d->c, &y, d->c, &y, &algo, ws,
                                     bytes, unwrap_stream(stream)));
  return check_cuda(cudaPeekAtLastError(), "onecat_gemm_fp16_fixed");
}

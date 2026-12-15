#ifndef MATMUL_KERNELS_SHARED_UTILS_CUH
#define MATMUL_KERNELS_SHARED_UTILS_CUH

#include <cuda.h>
#include <cuda_fp16.h>

#include <stdio.h>
#include <stdlib.h>

__device__ inline uint64_t shared_mem_descriptor(half *ptr) {
  // Convert the generic CUDA pointer to its shared-memory address representation.
  // Omit the low 4 bits.
  uint32_t addr_offset = __cvta_generic_to_shared(ptr) >> 4;

  uint64_t descriptor = 0;
  descriptor |= addr_offset & 0x3fff;
  descriptor |= (uint64_t)(16 >> 4) << 16;
  descriptor |= (uint64_t)(1024 >> 4) << 32;
  descriptor |= 1llu << 62;

  return descriptor;
}

inline CUtensorMap make_tmap(const half *addr, cuuint64_t globalM,
                             cuuint64_t globalN, cuuint32_t tileM,
                             cuuint32_t tileN) {
  CUtensorMap TMap{};

  const cuuint64_t globalDim[2] = {globalN, globalM};
  const cuuint64_t globalStrides[1] = {globalN * sizeof(half)};
  const cuuint32_t boxDim[2] = {tileN, tileM};
  const cuuint32_t elementStrides[2] = {1, 1};

  const CUresult tmap_result = cuTensorMapEncodeTiled(
      &TMap,
      CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
      2,
      const_cast<half *>(addr),
      globalDim,
      globalStrides,
      boxDim,
      elementStrides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      // For FP16, a 64-element contiguous tile row is 128 bytes.
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  if (tmap_result != CUDA_SUCCESS) {
    const char *error_string = nullptr;
    cuGetErrorString(tmap_result, &error_string);
    fprintf(stderr, "cuTensorMapEncodeTiled failed: %s (%d)\n",
            error_string != nullptr ? error_string : "unknown error",
            static_cast<int>(tmap_result));
    exit(EXIT_FAILURE);
  }

  return TMap;
}

#endif

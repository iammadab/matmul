#ifndef MATMUL_KERNELS_SHARED_UTILS_CUH
#define MATMUL_KERNELS_SHARED_UTILS_CUH

#include <cuda.h>
#include <cuda_fp16.h>

#include <stdio.h>
#include <stdlib.h>

// TODO: refactor this function once better understanding of LBO and SBO has been 
// achieved 
//
// Build a WGMMA shared-memory descriptor for an FP16 tile. `ptr` is already
// offset to the WGMMA K-slice being consumed.
// These kernels use K-major tiles with 128-byte shared-memory swizzling.
__device__ inline uint64_t shared_mem_descriptor(half *ptr, int tile_k) {
  constexpr int ELEMENT_BYTES = sizeof(half);
  constexpr int SWIZZLE_BYTES = 128;

  // FP16 elements are viewed in 16-byte (8-element) units. For K-major
  // tiles, the leading offset is one such unit and the stride offset advances
  // across eight M/N rows, each containing tile_k contiguous K elements.
  const uint32_t leading_byte_offset = 16;
  const uint32_t stride_byte_offset =
      8 * tile_k * ELEMENT_BYTES;

  // WGMMA stores these offsets in 16-byte units (the low four bits are
  // implicit), so encode each byte offset by shifting right four bits.
  const uint32_t shared_address = __cvta_generic_to_shared(ptr);
  const uint64_t start_address = (shared_address >> 4) & 0x3fff;
  const uint64_t leading_offset = (leading_byte_offset >> 4) & 0x3fff;
  const uint64_t stride_offset = (stride_byte_offset >> 4) & 0x3fff;

  // The base offset identifies where the 128-byte swizzle pattern starts
  // within its 1024-byte repeating region.
  const uint64_t base_offset =
      (shared_address / SWIZZLE_BYTES) & 0x7;

  // Assemble the documented WGMMA descriptor fields:
  //   [13:0]  shared-memory start address, in 16-byte units
  //   [29:16] leading-dimension byte offset, in 16-byte units
  //   [45:32] stride-dimension byte offset, in 16-byte units
  //   [51:49] 128-byte swizzle base offset
  //   [63:62] 128-byte swizzle mode (encoding 1)
  uint64_t descriptor = start_address;
  descriptor |= leading_offset << 16;
  descriptor |= stride_offset << 32;
  descriptor |= base_offset << 49;
  descriptor |= 1ull << 62;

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
    fprintf(stderr,
            "cuTensorMapEncodeTiled failed for global [%llu, %llu], "
            "tile [%u, %u]: %s (%d)\n",
            static_cast<unsigned long long>(globalM),
            static_cast<unsigned long long>(globalN), tileM, tileN,
            error_string != nullptr ? error_string : "unknown error",
            static_cast<int>(tmap_result));
    exit(EXIT_FAILURE);
  }

  return TMap;
}

#endif

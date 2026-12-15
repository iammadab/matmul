#ifndef MATMUL_KERNELS_SHARED_UTILS_CUH
#define MATMUL_KERNELS_SHARED_UTILS_CUH

#include <cuda.h>
#include <cuda_fp16.h>

#include <stdio.h>
#include <stdlib.h>

// TODO: refactor this function once better understanding of LBO and SBO has been 
// achieved 
//
// Build a WGMMA shared-memory descriptor for the FP16 row-major tiles used by
// these kernels. `ptr` is already offset to the WGMMA K-slice being consumed.
// Pass the TMA tile's K and N dimensions and whether this is operand A or B.
__device__ inline uint64_t shared_mem_descriptor(half *ptr, int tile_k,
                                                 int tile_n, bool operand_a) {
  constexpr int ELEMENT_BYTES = sizeof(half);
  constexpr int SWIZZLE_BYTES = 128;

  // With 128-byte swizzling, FP16 is viewed in 16-byte (8-element) units.
  // The leading offset is one such unit. The stride offset moves between
  // groups of eight rows in the major dimension: M rows for K-major A, and
  // N rows for N-major B. Each row spans tile_k or tile_n FP16 elements.
  const uint32_t leading_byte_offset = 16;
  const uint32_t major_row_width = operand_a ? tile_k : tile_n;
  const uint32_t stride_byte_offset =
      8 * major_row_width * ELEMENT_BYTES;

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
    fprintf(stderr, "cuTensorMapEncodeTiled failed: %s (%d)\n",
            error_string != nullptr ? error_string : "unknown error",
            static_cast<int>(tmap_result));
    exit(EXIT_FAILURE);
  }

  return TMap;
}

#endif

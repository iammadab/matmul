# FP16 matmul on H100

A CUDA matmul worklog, from a first Tensor Core kernel at **298 TFLOP/s** to async TMA stores at **760 TFLOP/s** on a 4096 × 4096 × 4096 workload.

## Run on Modal

From the repository root, install the Modal CLI and authenticate:

```sh
python -m pip install modal
modal setup
```

```sh
modal run modal_run.py benchmark cublas
modal run modal_run.py benchmark kernel9
```

Available targets are `cublas` and `kernel2` through `kernel10`. Modal builds with CUDA 12.8.1 and runs on an H100. Custom kernels compare their output against cuBLAS before timing. Each benchmark averages 10 launches after 3 warmups and saves a timestamped result in `benchmarks/`.

To profile a target with Nsight Compute, install `ncu-ui` locally and add it to your `PATH`. The runner captures a report on Modal, saves it in `benchmarks/`, and opens it locally:

```sh
modal run modal_run.py profile kernel9
```

## Worklog

Throughput and percentages below come from the linked PR milestones unless noted. The cuBLAS baseline varied between runs.

### Kernel 2: First Tensor Core kernel

I started with one warpgroup per 64 × 64 output tile. TMA loaded the input tiles into shared memory, and WGMMA did the matrix multiply. [`kernel2`](kernels/kernel2.cu) reached **297.79 TFLOP/s**, or 39% of cuBLAS ([PR #1](https://github.com/iammadab/matmul/pull/1)).

### Kernel 3: Larger tiles

I made K contiguous in both inputs and increased the tile per warpgroup to 128 × 128. With the new layout, kernel2 measured 282 TFLOP/s; the larger tile brought [`kernel3`](kernels/kernel3.cu) to **349 TFLOP/s** (46.5% of cuBLAS, [PR #2](https://github.com/iammadab/matmul/pull/2)).

### Kernel 4: Overlap loads and compute

I split TMA loads and WGMMA compute into producer and consumer roles so they could run concurrently. Loop unrolling gave the biggest improvement in this step. [`kernel4`](kernels/kernel4.cu) reached **498 TFLOP/s** (66.5% of cuBLAS, [PR #3](https://github.com/iammadab/matmul/pull/3)).

### Kernel 5: Two consumer warpgroups

I grew the output tile to 128 × 256 by using two consumer warpgroups that reuse the same A tile. [`kernel5`](kernels/kernel5.cu) reached **about 551 TFLOP/s** (74% of cuBLAS, [PR #4](https://github.com/iammadab/matmul/pull/4)).

### Kernel 6: Pack output stores

I packed pairs of output values into single stores and removed per-tile bounds checks. Those epilogue changes brought [`kernel6`](kernels/kernel6.cu) to **about 649 TFLOP/s** (85% of cuBLAS, [PR #5](https://github.com/iammadab/matmul/pull/5)).

### Kernel 7: Persistent thread blocks

I let each thread block handle multiple output tiles so it could load the next tile while storing the current one. I also scheduled nearby tiles together for L2 reuse and simplified barrier phase tracking. [`kernel7`](kernels/kernel7.cu) reached **90.45% of cuBLAS** ([PR #6](https://github.com/iammadab/matmul/pull/6)).

### Kernel 8: Column-major output and wider WGMMA

I switched the output to column-major for better-coalesced stores and widened the WGMMA instruction to `m64n256k16`. Together, those changes brought [`kernel8`](kernels/kernel8.cu) to **about 719 TFLOP/s** (96% of cuBLAS, [PR #7](https://github.com/iammadab/matmul/pull/7)).

### Kernel 9: Async TMA stores

I staged each consumer's output in shared memory and used async TMA stores so writeback could overlap with computation on the next tile. [`kernel9`](kernels/kernel9.cu) reached **about 759 TFLOP/s** (101% of cuBLAS, [PR #9](https://github.com/iammadab/matmul/pull/9)).

### Where I stopped

Async stores were the last optimization kept. Write-through stores and skipping the explicit accumulator reset were slower in separate tests. `kernel10` was used to try Hilbert tile scheduling; its measured gain was within run-to-run variation, so the experiment was reverted and `kernel10` is back to the `kernel9` implementation.

### Final comparison

Across three Modal H100 runs per target at 4096 × 4096 × 4096, kernel9's median was **759.86 TFLOP/s (0.180874 ms)** versus **750.19 TFLOP/s (0.183206 ms)** for cuBLAS. That's a **1.3% lead at the median** for this shape. The fastest cuBLAS run reached 770.33 TFLOP/s, so kernel9 did not win every run.

Inspired by Pranjal Shankhdhar's [Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog).

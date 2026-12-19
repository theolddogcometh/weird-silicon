# 03-lop3-net

**Neural networks compiled directly into NVIDIA SM86 `LOP3.LUT` GPU machine instructions - `0 bytes` of weight VRAM, `0` weight `LDG` loads, `0` register spills, `114.2 KiB` L1 I-cache resident, `7.76B-8.73B samples/sec`.**

[![Repo](https://img.shields.io/badge/repo-weird--silicon-38bdf8?style=flat-square)](../README.md)
[![Weight VRAM](https://img.shields.io/badge/weight%20VRAM-0%20bytes-4ade80?style=flat-square)](#cuobjdump--sass-hardware-proof)
[![Throughput](https://img.shields.io/badge/peak-8.73B%20samples%2Fs-a78bfa?style=flat-square)](#rtx-3090-throughput--co-execution-benchmarks)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square)](../LICENSE)

---

## Credit & Prior Art

This project builds directly on the differentiable logic gate network paradigm introduced by **Petersen et al. (NeurIPS 2022), "Deep Differentiable Logic Gate Networks" (`difflogic`)**. Where `difflogic` learns soft relaxations over the 16 2-input boolean functions, **LOP3-NET** maps directly onto NVIDIA's native 3-input hardware lookup opcode (`lop3.b32` / `LOP3.LUT`):

- Each neuron learns an 8-parameter trilinear `LUT-3` relaxation over all 256 3-input boolean truth tables (`m = 4a + 2b + c`, matching NVIDIA PTX `T_a = 0xF0`, `T_b = 0xCC`, `T_c = 0xAA`).
- At compile time, every learned gate snaps deterministically to an 8-bit immediate `imm8 = sum(I[theta_m > 0] * 2^m)` baked straight into the `LOP3.LUT` SASS instruction encoding.
- 32 independent samples are packed into every `uint32_t` register via SWAR bit-slicing, and both per-class popcount and 10-class `argmax` execute completely bit-sliced in registers using `LOP3.LUT` carry-save adders (`0x96` sum, `0xE8` carry), comparators (`0xB2`), and MUXes (`0xCA`).
- A warp-tiled input layout `(num_warps, N_in, 32)` plus branch-boundary scheduling fences eliminates register spills (`518/538` -> **`0/0`**) and keeps the entire compiled kernel strictly below the RTX 3090 **128 KiB L1 Instruction Cache** ceiling.

---

## `cuobjdump -sass` Hardware Proof

Compiled with `nvcc -O3 -arch=sm_86 --ptxas-options=-v` (verbatim excerpts in [`sass/`](sass/)):

| Kernel (`sm_86`) | Total SASS Insts | Code Size (`128 KiB` I-Cache) | `LOP3.LUT` Count (%) | Input `LDG` | Weight `LDG` | `STL`/`LDL` Spills | User `cmem`/`gmem`/Stack |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lop3_fashion_mnist_infer_fast` | `7,312` | **`114.2 KiB`** (`89.3%`) | **`6,493`** (`88.8%`) | `778` | **`0`** | **`0 / 0`** | `0 B / 0 B / 0 B` |
| `lop3_fashion_mnist_infer_u8` | `7,784` | **`121.6 KiB`** (`95.0%`) | **`6,637`** (`85.3%`) | `778` | **`0`** | **`0 / 0`** | `0 B / 0 B / 0 B` |
| `lop3_mnist_infer_fast` | `6,432` | **`100.5 KiB`** (`78.5%`) | **`5,732`** (`89.1%`) | `665` | **`0`** | **`0 / 0`** | `0 B / 0 B / 0 B` |
| `lop3_mnist_infer_u8` | `6,904` | **`107.9 KiB`** (`84.3%`) | **`5,876`** (`85.1%`) | `665` | **`0`** | **`0 / 0`** | `0 B / 0 B / 0 B` |

Excerpt from [`sass/lop3_fashion_mnist_sass_lop3_excerpt.txt`](sass/lop3_fashion_mnist_sass_lop3_excerpt.txt):

```sass
/*00a0*/  LEA R72, P0, R5, c[0x0][0x160], 0x2 ;            /* input buffer base pointer   */
/*00c0*/  LDG.E.CONSTANT R54, [R72.64+0xbf80] ;            /* coalesced input bitplane    */
/*0970*/  LOP3.LUT R107, R57, R74, R8, 0x50, !PT ;         /* learned imm8 = 0x50         */
/*0980*/  LOP3.LUT R127, R54, R115, R9, 0x5d, !PT ;        /* learned imm8 = 0x5d         */
/*0990*/  LOP3.LUT R129, R115, R80, R74, 0xbb, !PT ;       /* learned imm8 = 0xbb         */
/*09a0*/  LOP3.LUT R118, R63, R60, R80, 0x23, !PT ;        /* learned imm8 = 0x23         */
```

**Bit-exactness vs discrete PyTorch:** **`100,000 / 100,000`** class votes (`100.0000%`) and **`10,000 / 10,000`** predictions match identically on both Fashion-MNIST (`84.67%` soft -> `84.63%` discrete/GPU, `+0.04%` gap) and MNIST (`93.53%` soft -> `93.30%` discrete/GPU, `+0.23%` gap).

---

## RTX 3090 Throughput & Co-Execution Benchmarks

Measured via `cudaEvent` on NVIDIA RTX 3090 (SM86) against a pure C++ `cublasGemmEx` (`CUBLAS_COMPUTE_16F`) FP16 Tensor Core MLP, PyTorch FP16 eager, `torch.compile`, and PyTorch INT8 Tensor Core (`_int_mm`):

### Peak (`B = 262,144`) & Cold-DRAM Streaming (`B = 65,536`, `>300 MB` Ring Buffer, Zero L2 Reuse)

| Comparison | LOP3-NET Peak | C++ cuBLAS FP16 Peak | Peak Speedup | LOP3-NET Cold DRAM | C++ cuBLAS Cold DRAM | Cold-DRAM Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **Fashion-MNIST vs `(64, 32)`** (`102.8 KiB`) | `7,758 M/s` (`33.8 us`) | `301.5 M/s` | **`25.73x`** | **`3,205 M/s`** (`20.45 us`) | `219.3 M/s` | **`14.61x`** |
| **Fashion-MNIST vs `(128, 64)`** (`213.6 KiB`) | `7,686 M/s` (`34.1 us`) | `208.6 M/s` | **`36.85x`** | **`2,996 M/s`** (`21.87 us`) | `175.1 M/s` | **`17.11x`** |
| **Fashion-MNIST vs `(512, 256)`** (`1,046.5 KiB`) | `7,679 M/s` (`34.1 us`) | `64.1 M/s` | **`119.84x`** | **`3,098 M/s`** (`21.15 us`) | `61.1 M/s` | **`50.67x`** |
| **MNIST vs `(128, 64)`** (`213.6 KiB`) | **`8,728 M/s`** (`30.0 us`) | `209.0 M/s` | **`41.76x`** | **`3,402 M/s`** (`19.26 us`) | `171.5 M/s` | **`19.84x`** |

### Live `nvidia-smi dmon` & 256 MB Concurrent LLM Decode Co-Execution Duel

- **Sustained `B = 4,096` `dmon` memory bandwidth:** LOP3-NET = **`0.0%` DRAM BW** (`SM = 100%`) vs `26.7%-34.7%` DRAM BW for C++ cuBLAS FP16 MLPs.
- **256 MB LLM KV/weight decode stream (`867-880 GB/s` solo) + concurrent sidecar classifier on the same GPU:**
  - **LLM + LOP3-NET (`4.10M` imgs @ `101 M/s`):** retains **`98.8%-100.3%`** of solo LLM decode bandwidth (zero contention).
  - **LLM + FP16 MLP `(64, 32)` (`2.05M` imgs):** drops LLM bandwidth to **`83.2%`** (`-16.8%` stall).
  - **LLM + FP16 MLP `(512, 256)` (`2.05M` imgs):** drops LLM bandwidth to **`62.4%`** (`-37.6%` stall).

---

## Honest Accuracy Tradeoff & Disclosures

| Model | Params / Gates | Weight VRAM | Fashion-MNIST Test Acc | MNIST Test Acc |
|---|---:|---:|---:|---:|
| **LOP3-NET (`<= 128 KiB` I-cache)** | `3,840` / `3,392` gates | **`0 bytes`** | **`84.63%`** | **`93.30%`** |
| FP16 MLP `(64, 32)` | `52,650` | `102.8 KiB` | `87.47%` | `97.24%` |
| FP16 MLP `(128, 64)` | `109,386` | `213.6 KiB` | `88.33%` | `97.98%` |
| FP16 MLP `(512, 256)` | `535,818` | `1,046.5 KiB` | `89.96%` | `98.34%` |

- **Capacity ceiling:** Staying strictly inside a single `128 KiB` L1 I-cache (`<= 8,192` SASS instructions, `0 B` weight VRAM) caps the circuit at `~3,840` sparse boolean gates, giving a `2.84%-5.33%` accuracy gap vs dense FP16 MLPs on Fashion-MNIST (`3.94%-4.68%` on MNIST). Fixed-wire boolean circuits are also not shift- or flip-invariant. LOP3-NET is built for ultra-fast, zero-VRAM, zero-DRAM-contention sidecar classifiers, routers, and filters rather than replacing dense vision backbones.
- **Nsight Compute (`ncu`) disclosure:** Non-root `ncu` hardware counter profiling returned `ERR_NVGPUCTRPERM` (`RmProfilingAdminOnly=1`; see [`metrics/ncu_probe_output.txt`](metrics/ncu_probe_output.txt)). Hardware proof therefore rests on four independent non-privileged measurements: static `cuobjdump -sass` census, `nvcc --ptxas-options=-v` memory/spill logs, live `nvidia-smi dmon`, and `>300 MB` cold-DRAM / 256 MB co-execution `cudaEvent` benchmarks.

## Tesla M10 (SM50)

This fork keeps one `lop3.b32` per gate and compiles it for compute capability 5.0. A Tesla M10 is Maxwell (GM107, 640 CUDA cores, 8 GB). CUDA 12.0 `nvcc -arch=sm_50` accepts `lop3.b32`. `ptxas` lowers a plain integer expansion of the same truth table into many `LOP3.LUT`s, so the emitter uses the opcode directly.

The Fashion-MNIST net below is the script default: 3,840 gates, two thermometer cuts (`0.12`, `0.55`, `in_dim = 1568`), 16 branches, `k = 60`, `width = 60`, `depth = 4`, `votes = 6`. It was trained for 40 epochs on the M10 CPUs in 110 seconds. Discrete test accuracy is **84.59%** (soft **84.87%**). The original SM86 checkpoint, trained with three cuts (`in_dim = 2352`), is **84.63%** discrete.

`nvcc -O3 -arch=sm_50 --ptxas-options=-v` on `lop3_fashion_mnist_infer_fast`:

| | This M10 build | Original SM86 `infer_fast` |
|---|---:|---:|
| SASS instructions | `7,386` | `7,312` |
| `LOP3.LUT` | `6,220` | `6,493` |
| Other logic ops | `221` `LOP.AND`, `50` `LOP.XOR` | — |
| Input loads | `743` `LDG.E.CI` | `778` `LDG.E.CONSTANT` |
| Weight loads | `0` | `0` |
| Spills | `16 B` store / `16 B` load (`4` `STL`, `4` `LDL`) | `0 / 0` |
| Registers | `255` | `255` |

`6,220 + 221 + 50 = 6,491` logic ops, against `6,493` `LOP3.LUT`s in the original kernel. The four spill pairs are the gap. Weight VRAM stays `0` bytes.

Bit-exactness on this checkpoint: **`10,000 / 10,000`** Fashion-MNIST predictions match the discrete PyTorch net. One chip, `cudaEvent`, 3 warmup launches and 10 timed launches:

| Batch | `infer_fast` | `infer_u8` |
|---|---:|---:|
| `4,096` | `87 M/s` (`0.047 ms`) | `83 M/s` |
| `65,536` | `309 M/s` (`0.212 ms`) | `295 M/s` |
| `262,144` | `351 M/s` (`0.747 ms`) | `333 M/s` |

A Tesla M10 card is four of those chips. With the model server unloaded, the same verifier ran on all four at once (`CUDA_VISIBLE_DEVICES` 0 through 3). Each chip again matched **`10,000 / 10,000`**. `infer_fast` at `B = 262,144`:

| GPU | `4,096` | `65,536` | `262,144` |
|---|---:|---:|---:|
| 0 | `86.7 M/s` | `308.1 M/s` | `348.9 M/s` |
| 1 | `87.6 M/s` | `309.1 M/s` | `349.2 M/s` |
| 2 | `85.5 M/s` | `307.0 M/s` | `348.0 M/s` |
| 3 | `85.9 M/s` | `307.4 M/s` | `348.5 M/s` |
| **Card** | **`345.6 M/s`** | **`1.232 B/s`** | **`1.395 B/s`** |

`infer_u8` on the whole card at `B = 262,144` is **`1.338 B/s`**. The four chips stay within about 1% of each other.

### Measured via `cudaEvent` on the whole card

Same comparison rows as the 3090 table, at `B = 262,144`, all four GPUs at once, model server unloaded. LOP3-NET is `infer_fast`. The MLP is the same `784 -> H1 -> H2 -> 10` net. Maxwell rejects `CUBLAS_COMPUTE_16F`, so the GEMM keeps FP16 weights and accumulates in FP32.

| Comparison | LOP3-NET card | cuBLAS FP32 card | Speedup |
|---|---:|---:|---:|
| **Fashion-MNIST vs `(64, 32)`** (`102.8 KiB`) | `1,395 M/s` | `32.5 M/s` | **`42.9x`** |
| **Fashion-MNIST vs `(128, 64)`** (`213.6 KiB`) | `1,395 M/s` | `17.0 M/s` | **`82.3x`** |
| **Fashion-MNIST vs `(512, 256)`** (`1,046.5 KiB`) | `1,395 M/s` | `3.63 M/s` | **`385x`** |

The 3090 row for `(64, 32)` is `7,758 M/s` against a `301.5 M/s` FP16 tensor-core MLP (`25.73x`). This row is the same two jobs on the M10 card: `1,395 M/s` against a `32.5 M/s` FP32 MLP (`42.9x`). Per chip at that batch the MLP `(64, 32)` times were `31.2 ms`, `33.5 ms`, `31.0 ms`, and `33.4 ms`.

```bash
# Train on CPU. Skip nvcc here if the trainer and the M10 are different machines.
python3 train.py --dataset fashion_mnist --out-dir runs/fashion_mnist_m10 --skip-mlp --skip-compile --epochs 40

# Pack the test set and write the kernel. --limit 10000 is the full test split.
python3 m10_export.py --checkpoint runs/fashion_mnist_m10/lop3_model.pt --out-dir runs/fashion_mnist_m10/m10lop --limit 10000

nvcc -O3 -arch=sm_50 --ptxas-options=-v m10_verify.cu runs/fashion_mnist_m10/m10lop/lop3_fashion_mnist.cu -o runs/fashion_mnist_m10/m10lop/verify
./runs/fashion_mnist_m10/m10lop/verify runs/fashion_mnist_m10/m10lop
```

`compile_lop3_net(..., arch="sm_50")` is the default. Pass `--arch sm_86` to `train.py` for the original 3090 path.

## Build & Reproduce (CUDA SM86+)

```bash
# Build the C++ cuBLAS FP16 + coalesced SMEM bit-packer harness
nvcc -O3 -arch=sm_86 -shared -Xcompiler -fPIC benchmark_cpp.cu -lcublas -o libbenchmark_cpp.so

# Train Fashion-MNIST LOP3-NET + compile to SM86 SASS + verify 100% bit-exactness
python3 train.py --dataset fashion_mnist --out-dir runs/fashion_mnist_final

# Run batch scaling, >300 MB cold-DRAM ring buffer, dmon, and 256 MB LLM co-execution duel
python3 benchmark_and_profile.py --run-dir runs/fashion_mnist_final --baseline mlp_medium
```

## Files

- [`lop3_net/layers.py`](lop3_net/layers.py) - 8-parameter trilinear `LUT3Layer`, `MultiBranchLOP3Net`, SWAR bit-packer
- [`lop3_net/compiler.py`](lop3_net/compiler.py) - PyTorch -> CUDA/PTX `lop3.b32` compiler, default `sm_50`, bit-sliced CSA/argmax generator, `cuobjdump -sass` auditor
- [`train.py`](train.py), [`benchmark_cpp.cu`](benchmark_cpp.cu), [`benchmark_and_profile.py`](benchmark_and_profile.py) - training, C++ cuBLAS baseline, cold-DRAM & co-execution suite
- [`m10_export.py`](m10_export.py), [`m10_verify.cu`](m10_verify.cu) - write the kernel plus a packed test set, then check all 10,000 predictions and time large batches on an M10
- [`m10_mlp_bench.cu`](m10_mlp_bench.cu) - same MLP shapes as the 3090 table, FP16 weights, FP32 cuBLAS accumulate, for `sm_50`
- [`sass/`](sass/) & [`metrics/`](metrics/) - verbatim SM86 `cuobjdump -sass` excerpts and raw benchmark JSONs

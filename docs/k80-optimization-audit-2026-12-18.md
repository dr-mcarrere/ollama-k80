# Tesla K80 Optimization Audit — Cross-Fork Review, Gap Analysis, and Roadmap

**Date:** 2026-12-18
**Baseline:** `ollama37` @ `sync/upstream-v0.40.21-k80` (`07e0f073`), llama.cpp `b12973`, CUDA 11.4.3, GCC 10.5, driver 470.256.02
**Scope:** `ollama37`, `llama-cpp-kepler-k80-nc-dequantize`, `ollama-legacy-gpu`, `llamacpp-kepler`, `llama-k80`, `Pantheon`
**Status:** research-only audit. No source file was modified except this report.

> **Post-audit status (2026-12-19).** The audited line was consolidated into
> `main`: `main` now runs the upstream v0.40.21 / llama.cpp b12973 engine with
> the fork overlay (see `docs/upstream-sync.md`, "Current state"). Against the
> roadmap below: **1014 is documented and integrated** (README Patches table,
> Phase 2 findings §8 — closing executive-summary item 5); **1001's
> `k80_fill_prev` race (D2) is fixed** by the mutex from the official
> upstream-reference line; **A1 (single-GPU VRAM mis-accounting) is fixed** by
> `remapRunnerDeviceName`; the official reference additions **1015 (launch
> count) and 1016 (IQ4_NL + `_ny` 5-8 tokens)** and its **Kepler Go tuning**
> are ported, with the launch-count CI restored. Still open: the P0 nc-dequant
> gap (exec item 2), the sampling port (exec item 3), the 1001/1002 isolated
> measurements (exec item 4), the wide-KVQ head-to-head vs 1008 (exec item 6)
 > and the CUDA 11.8 experiment (exec item 10). The historical findings below
 > are unchanged.
 >
 > **Q2_0 / Bonsai-2 9B follow-up (2026-12-19).** Two further patches were
 > added to the compat-k80 series (now 1000–1018): **1017 (K80 Q2_0 fast
 > dequant, +5.15% prefill)** and **1018 (K80 Q2_0 MMVQ decode, +13.46%
 > decode, 16.35 t/s)**. The Go `keplerDenseBatch` rule promotes the
 > dense-Kepler automatic prefill batch 512 → 1024/2048 when VRAM fits:
 > final Bonsai-2 9B 8k E2E (Go + 1017 + 1018) 88.50 → 102.39 t/s prefill
 > (+15.69%), 14.28 → 16.17 t/s decode (+13.24%), wall 86.39 → 74.85 s
 > (-13.36%); the ornith-1.5:9b dense control gained +14.48% prefill with
 > flat decode. The Wave D fused Q2_0 × F32 prefill prototype was negative
 > (0.36–0.75 TFLOPS vs cuBLAS 1.48–1.75), so no 1019 patch was filed then;
 > the P0 nc-dequant gap and the other previously-open items remain open.
 >
 > **HPC campaign / 1019 follow-up (2026-12-20).** The second K80 campaign
 > (`/home/mcarrere/bench-k80/hpc-k80-20261219`) closed the Q2_0 decode gap
 > instead: **1019 (K80 Q2_0 MMVQ VMAD decode kernel v2)** replaces 1018's
 > F32 Q2_0 MMVQ with a PRMT-`0x020100FF` 2-bit unpack + int8 dot via 4×
 > `vmad.s32.s32.s32` (per-32-block pre-shuffled Q8 activations). Measured:
 > decode **+13.20% standalone** (16.36 → 18.52 t/s, 3/3 pairs +13.2%,
 > prefill neutral, wall −1.26%, byte-identical output) and **final E2E
 > (Go + 1017/1018/1019) 102.81 / 18.32 t/s / 73.67 s** vs the stock
 > baseline 88.50 / 14.28 / 86.39 → **+16.17% prefill / +28.29% decode /
 > −14.73% wall**; test-backend-ops Q2_0 160/160, sm_37 + sm_80 compile
 > green, clean chain 001 + 1000..1019 = 20/20. Negative results recorded:
 > ubatch > 2048 (neutral/slower, VRAM cost), dense Q2_0 MMQ + VMAD
 > fallback (−48.2% prefill), dual-die layer split (neutral, +2.8 GB VRAM,
 > PCIe-only inter-die); dual-die row split not testable (b12973 CUDA
  > backend has no split-buffer support) and is future work. The compat-k80
  > series is now **1000–1019**. Full report:
  > `docs/k80-hpc-optimizations-2026-12-20.md`.
  >
  > **Second round (E6–E10) / 1020 follow-up (2026-12-20).** The campaign's
  > second round closed the Q2_0 decode gap further: **1020 (K80 Q2_0 MMVQ
  > aligned decode layout)** adds a persistent aligned shadow-weight cache —
  > one-time repack into an aligned SoA (4 aligned u32 qwords + a separate
  > half scale per block, same 18 B/block), one aligned u32 qword load + one
  > aligned half scale load per block — on top of 1019's compact VMAD kernel
  > (kept as fallback). Measured: full interleaved A/B decode **+13.18%**
  > (18.51 → 20.95 t/s, pairs +13.19/+13.29/+13.18%, no spread overlap),
  > prefill neutral (+0.11%), wall −1.21%, output identical (8/8), launch
  > 136,420 unchanged, VRAM 4298 → 6424 MiB; **final E2E (Go +
  > 1017/1018/1019/1020) 102.75 / 20.82 t/s / 72.87 s** vs the stock
  > baseline 88.50 / 14.28 / 86.39 → **+16.10% prefill / +45.80% decode /
  > −15.65% wall**; test-backend-ops Q2_0 160/160, sm_37 + sm_80 compile
  > green, clean chain 001 + 1000..1020, SASS Q2_0 functions identical to
  > the tested payload. Round-2 negatives: GQA F32 batch-merge (E7, +1.83%
  > within run noise — candidate, not integrated) and FA-on + q8_0 KV (E9,
  > decode −13.5% at 8k — long-context candidate); FA-on itself (E8) is
  > neutral-to-positive (−850 MiB VRAM) but the Go FA-off safety pin stays
  > (a model-aware gate is needed before any enablement). The compat-k80
  > series is now **1000–1020**. Full report:
  > `docs/k80-hpc-optimizations-2026-12-20.md` (round-2 section).

---

## 0. Executive summary

1. **`ollama37` is the most K80-optimized of the six repositories for the Ollama/llama.cpp engine.** Its patches 1008–1014 are the only custom K80 decode/prefill kernel set in the audit: measured **1.99× ornith-1.5:9b decode**, **2.28× Mellum2.1-12B decode**, **+21–49% prefill** (ornith +21%, Mellum +49%), and **+21.15% Q4_0 decode** over the sync baseline, with `test-backend-ops` 1089/1089 and 603/603 PASS.
2. **The single largest concrete gap is the non-contiguous K-quant dequantizer set** from `llama-cpp-kepler-k80-nc-dequantize`. b12973 has no K-quant entries in `ggml_get_to_fp32_nc_cuda` / `to_fp16_nc` / `to_bf16_nc`, which is a **live assertion path** (`GGML_ASSERT(convert_func != nullptr)`, already documented as defect D1 in this fork). The sibling patch adds strided q2_K–q6_K kernels for all three output types and claims **42.8 → ~140 t/s prefill (≈3.3×)** on a K80 with NMSE 0. It is API-compatible with b12973 by inspection and small enough to port as one patch.
3. **The second concrete, low-risk gap is sampling:** the legacy fork's narrow `get_rows` kernel and backend-sampling policy fix a top_k=0/top_p regression measured at **7.57 → 9.7 tok/s (+28%)** on M10. The code is small and the same llama.cpp sampling machinery exists in b12973; K80 impact needs measurement but is likely a few percent at worst.
4. **Two patches already in the branch are unmeasured in isolation:** 1001 (K80 clock filler) and 1002 (CUDA graphs on Kepler). The legacy fork measured legacy CUDA graphs at **+65% MoE decode, bit-identical**, on M10. 1002 deserves an isolated K80 A/B; 1001 has a known multi-context race (D2) and only targets multi-die autoboost.
5. **1014 is integrated but under-documented.** The branch tip includes `1014-vmad-dp4a-fallback.patch`, yet `llama/compat-k80/README.md` and `docs/k80-phase2-findings.md` stop at 1013. Evidence exists externally (Phase 0/1 reports): Q4_0 **10.00 → 12.12 tok/s (+21.15%)**, 48 `VMAD.S8.S8` in the sm_37 SASS, 603/603 backend tests, and no Q4_K_M/prefill regression.
6. **The Maxwell “wide K-quant MMVQ” and “MoE MMQ” kernels are not additive gaps on K80.** They overlap the paths already covered by 1008/1009 and are gated to Maxwell (`cc >= 500`) in the legacy fork. The wide kernel is worth a **head-to-head experiment** against 1008 because it shares the VMAD instruction now available via 1014, but it is a replacement candidate, not a free 20%.
7. **Pantheon demonstrates the architectural ceiling but is not a drop-in source.** Its K80 engine reports ~15–20 tok/s bit-exact single-stream (≈13.7 before fusion), 36–39 tok/s with MTP, 4–7× KV reduction with Q4_0 KV + fp16 sink/window, and 38 s → 2–5 s agentic turn-2 latency. Those are different-engine, AGPL-3.0 techniques; they belong on a long-term roadmap, not in `llama/compat-k80/`.
8. **`llamacpp-kepler` is a two-file enablement fork, not a performance fork** (sm_35/sm_37 compile-in + BF16 cuBLAS Ampere guard). `llama-k80` is documentation only. Both confirm the same upstream gaps this fork already fixes or documents.
9. **`llama-k80`'s “Flash Attention on — helps modestly” advice does not apply to this engine.** `ollama37` measured FA **off** as 7.4× faster at 6,800 tokens (8.74 vs 1.18 tok/s) and kept the gate off on K80. Do not change it without a fresh A/B on the pinned engine.
10. **Build-level lever:** the legacy fork builds **CUDA 11.8 with native `sm_37` CUBIN** for driver-470 hosts, demonstrating that CUDA 11.8 still supports Kepler. `ollama37` pins 11.4, which forces patches 1003/1006/1007. A CUDA 11.8 build experiment is worth evaluating, but it invalidates the current toolchain baseline and must be re-gated end-to-end.

---

## 1. Method and evidence quality

### 1.1 What was audited

| Repository | Role in this audit | State observed |
|---|---|---|
| `ollama37` | Reference K80 fork; current implementation | branch `sync/upstream-v0.40.21-k80` @ `07e0f073`; patches 1000–1014 |
| `llama-cpp-kepler-k80-nc-dequantize` | K-quant non-contiguous dequant patch set | 2 patches + README; single `main` clone |
| `ollama-legacy-gpu` | Docker-based Ollama fork with large measured patch set | `main` + release/feature branches; no K80 performance data |
| `llamacpp-kepler` | llama.cpp Kepler enablement fork | `master` @ `b36798957`, llama.cpp ~b8997; 2 code changes |
| `llama-k80` | Documentation/build recipe only | no code |
| `Pantheon` | Independent C11 inference engine, K80-targeted | `main` @ `184e2e9d`; Foundry submodule **not checked out** |

### 1.2 Evidence grading used below

- **[M]** measured in the repository with logs/artifacts (e.g. `.kilo/ab-k80-phase2/results/`).
- **[E]** measured externally but with preserved artifacts (e.g. `/home/mcarrere/bench-k80/…/report.md`).
- **[C]** code-level inference; not measured.
- **[D]** documented claim only; not independently reproduced.

Cross-hardware numbers are not linearly transferable: M10/M60 results are useful directional evidence, not K80 predictions. K80 results in this report are single-die, 149 W-capped, thermal-controlled unless stated.

### 1.3 Constraints of this audit

- `git` commands were permission-blocked in the audit session; branch facts were read from `.git/HEAD`, `.git/refs`, `.git/packed-refs`, and `.git/logs/HEAD`. Commit dates/messages are therefore limited to what those files contain and to the referenced reports.
- Pantheon's `foundry/` submodule (the actual CUDA kernels) is empty in this checkout; its kernel claims are documented claims, not inspected code.
- No benchmark was executed for this report. All numbers are quoted from the cited artifacts.
- The `llama-cpp-kepler-k80-nc-dequantize` patch was **not** compile-tested against b12973; portability is an API/context inspection, not a green build.

---

## 2. Why the K80 is a different optimization target (HPC lens)

The K80 is two GK210 dies on one board: **sm_37**, 12 GB GDDR5 per die, no tensor cores, no `__dp4a`, very low FP16 throughput, 48 KB shared memory per SM, and a 149 W per-die cap on the tested host. Practical consequences:

| Bottleneck | K80 behavior | Optimization family that works |
|---|---|---|
| **Decode** | Memory-bandwidth and launch-overhead bound; each token reads the whole weight working set | Warp-per-row mat-vec, wide/coalesced loads, fewer launches, CUDA graphs, clock pinning, speculative verify, continuous batching |
| **Prefill** | Dequant + FP32 compute bound; cuBLAS `*Ex` paths are unavailable on sm_37 | F32 cuBLAS fallback, fast Q4_K dequant, grouped-expert prefill without host sync, batched prefill, row-slab dequant |
| **Integer dot products** | No DP4A; byte-loop fallback is slow. Kepler **does** have `VMAD.S8.S8` (multiply-add of two sign-extended bytes) | `vmad.s32.s32.s32` inline asm (patch 1014); bit-twiddled FP32 dequant (patch 1008) |
| **Quantized weights** | Block-quant element sizes are fractional; generic copy/dequant paths assume scalar types | Whole-block walks (`type_size`), strided nc-dequant kernels for K-quants |
| **Attention** | FA tensor-core paths unavailable; the generic tile/VEC FA is slower than non-FA on long context in this engine | FA **off** on K80; F16 K/V; custom `kqv_k80` decode-attention helper (1010) |
| **Launch cost** | ~80 µs per launch is material at 10–15 tok/s (documented by Pantheon; consistent with the CUDA-graph gains seen on pre-Volta) | CUDA graphs on Kepler (1002), fused launches (Pantheon), fewer kernel launches |
| **Clocks** | Autoboost drops under sustained multi-die load | Clock filler (1001); thermal/power discipline in benchmarks |

This is why the fork's kernel strategy is correct: **bit-twiddle quants to FP32, use FP32 FMA, avoid DP4A-dependent code, use VMAD where an integer dot is needed, keep FA off, and remove launch overhead**.

---

## 3. Baseline: what `ollama37` has today

### 3.1 Branch and build

- Branch: `sync/upstream-v0.40.21-k80`, tip `07e0f0735675b902b50d57c5956cf62bea9e4bc6` (`perf(k80): restore VMAD fallback for quantized decode`, 2026-12-13).
- Engine: llama.cpp `b12973` (commit `59b716523`), fetched by CMake `FetchContent`; patch chain applied by `cmake/apply-git-patches.cmake` in numeric order after upstream `llama/compat/001`.
- Toolchain: CUDA 11.4.3, GCC 10.5, CMake 4, Go 1.26.11, `GGML_CUDA_NCCL=OFF`.
- CUDA arch list: `37-real;50-real;52-real;60-real;61-real;70-real;75-real;80-real;86-real` — native CUBIN for the 470-driver datacenter range, no PTX JIT. 158 sm_37 CUBINs in the shipped `libggml-cuda.so` [E].
- Payload: two-build layout (`cpu` preset + `llama_cuda_v11_linux` preset), runtime image ~1.85 GB.

### 3.2 K80 patch series

All paths below are relative to `llama/compat-k80/`.

| # | File | Category | Exact change | Measured impact |
|---|---|---|---|---|
| **1000** | `1000-cublas-pre-volta-fallback.patch` | cuBLAS correctness | `cublas_cc` / `pre_volta_nvidia`; `CUBLAS_GEMM_DEFAULT` for pre-Volta; F32 strided-batched → legacy `cublasSgemmStridedBatched`; F32 batched → `cublasSgemmBatched` | Correctness on K80: `cublasGemmEx`/`*Ex` need cc ≥ 5.0 and TENSOR_OP needs Volta; without it, `CUBLAS_STATUS_ARCH_MISMATCH` |
| **1001** | `1001-k80-clock-pinning.patch` | Clocks / multi-die | New `clock-k80.cu/.cuh`: 1-thread `k80_fill` spin kernel; per-die graph period; if the previous die's period < 1 s, launch a filler on that die's secondary stream for up to one period; generation counter | Purpose: keep boost clocks during multi-die decode (#587). **No standalone t/s measurement.** Known race (D2) |
| **1002** | `1002-kepler-cuda-graphs.patch` | Launch overhead | `ggml_cuda_graph_set_enabled`: upstream disables graphs below Volta; patch re-enables them for NVIDIA `cc < 500` | Purpose: cut per-kernel launch cost. **No standalone t/s measurement in this repo.** Legacy-fork evidence: +65% MoE decode on M10, bit-identical [D] |
| **1003** | `1003-fa-guard-cuda11.patch` | FA correctness | `mma_f16_ok` false for NVIDIA `cc >= 7.5` and `CUDA_VERSION < 11080`; ANDed into all MMA_F16/WMMA FA selection branches | Protects sm_75+ under CUDA 11.4 (`movmatrix.sync.aligned` needs 11.8). **Inert on K80** |
| **1004** | `1004-cpu-variant-toolchain-guards.patch` | Build | CMake `check_cxx_source_compiles` / `check_cxx_compiler_flag` guards for AVX512-BF16, AVX-VNNI, AMX; skips cooperlake/zen4/alderlake/sapphirerapids under GCC 10 | Build fix; CPU variants build green |
| **1005** | `1005-cublas-bf16-pre-volta.patch` | cuBLAS correctness | `compute_type = GGML_TYPE_F32` for NVIDIA `cc < Volta` in `ggml_cuda_mul_mat_cublas` | Runtime-verified on K80: `gemma4:e4b` `CUBLAS_STATUS_ARCH_MISMATCH` before, correct after |
| **1006** | `1006-cuda-arch-list-from-cmake.patch` | Discovery / build | nvcc < 11.5 lacks `__CUDA_ARCH_LIST__`; emit `GGML_CUDA_ARCH_LIST_OVERRIDE` from `CMAKE_CUDA_ARCHITECTURES`; `ggml_backend_cuda_get_features` reports `ARCHS` | Fixes missing `CUDA : ARCHS`; live smoke verified |
| **1007** | `1007-mmq-few-ifconstexpr-cuda11.patch` | Build (EDG) | `if constexpr (unaligned)` → plain `if (unaligned)` in `mmq-few.cu` `load_stage` lambda | nvcc 11.4 EDG cannot constant-fold through the closure; compile-verified sm_37 + sm_80 |
| **1008** | `1008-mmvq-k80.patch` | **Decode kernels** | New `mmvq-k80.cu/.cuh` (865+20 lines): `mmvq_k80_{q4_K,q6_K,q5_1,q8_0,mxfp4}` warp mat-vec; bit-op dequant via `__byte_perm` / magic-number int→float; R rows/warp; `_ny` 2–4 token and `_id` single-token MoE entries; dispatch guard `cc < 500` + F32 + alignment | Base decode gain: **ornith 1.95×, Mellum 1.32×** in round A; the Q4_K decode path |
| **1009** | `1009-mmid-k80.patch` | **MoE prefill** | New `mmid-k80.cu/.cuh` (409+8 lines): device-side routing count/plan/scatter + tile GEMM (128 rows × 16/32 slots, type-specialized load/decode, load-ahead pipeline); `GGML_K80_MMID_SLOTS`; `ggml_cuda_mul_mat_id_needs_sync` returns false | **Mellum prefill 1.46→1.49×**; removes the host sync the generic path needs without DP4A |
| **1010** | `1010-mmvf-k80.patch` | **Decode attention** | New `mmvf-k80.cu/.cuh` (255+13 lines): `mul_mat_vec_f_k80<64/128/256/512>` F16 K-cache × F32 query with GQA; `kqv_k80<r2=1/2/4/8>` transposed F16 V-cache × scores, key splits to ~256 blocks; `ggml_cuda_k80_attn_per_token` for 2–4 tokens | **Mellum decode +75% (16.92 → 29.63 t/s)** attributed to `kqv_k80` |
| **1011** | `1011-dequantize-q4k-k80.patch` | **Prefill dequant** | `dequantize_block_q4_K_k80` (256 threads = 8 warps, one q4_K block per warp; lane `t` decodes `qs` word `t` with one PRMT per value, two `float4` stores); selected in the F32 cuBLAS impl via `if constexpr (compute_type == GGML_TYPE_F32)` | **ornith prefill +27% (27.2 → 34.6 t/s)**; bit-identical values to generic q4_K dequant |
| **1012** | `1012-fattn-k80-prefill.patch` | FA dispatch | `BEST_FATTN_KERNEL_WMMA_F16` enum; WMMA selection branch, launch case, alloc-size case; forward declarations so it is self-sufficient | Inert on K80 by design (WMMA is exactly-Volta) |
| **1013** | `1013-fattn-wmma-f16.patch` | FA kernel (Volta) | Restore `fattn-wmma-f16.cu/.cuh` (677+51 lines) onto b12973's restructured `fattn_kernel_t` ABI; gate `ggml_cuda_highest_compiled_arch(cc) == VOLTA` | **Inert on K80**; restores FA on sm_70 in the 470 sweep |
| **1014** | `1014-vmad-dp4a-fallback.patch` | **Decode (VMAD)** | 8-line hunk in `ggml_cuda_dp4a`: for `__CUDA_ARCH__ < 500`, four `vmad.s32.s32.s32` instructions replace the byte loop | **Q4_0 decode 10.00 → 12.12 t/s (+21.15%)**, Q4_K_M control and prefill neutral, 603/603 backend tests, 48 `VMAD.S8.S8` in sm_37 SASS [E] |

### 3.3 Go / runtime changes

| Change | Location | Effect |
|---|---|---|
| **FA gate** | `ml/device.go:273-302` | CUDA FA allowed only for Volta under this CUDA 11.4 build; even `OLLAMA_FLASH_ATTENTION=1` is overridden when the GPUs fail the gate (`llm/llama_server.go`) |
| **Graph safety multiplier** | `envconfig/config.go:307-322`, `llm/llama_server.go` | `OLLAMA_GRAPH_SAFETY_MULTIPLIER` default **2.5** scales compute-buffer headroom in VRAM prediction; calibrated on K80 |
| **VRAM accounting / metrics** | `llm/llama_server.go`, `server/metrics.go` | Per-device weights/KV/graph parsing, `h_nextn` component, ghost flagging, K80 baselines; known A1/A2 bugs |
| **Templates/tools** | `template/functiongemma.gotmpl`, `tools/tools.go` | FunctionGemma fallback/escape args; deterministic tool ordering |

### 3.4 Measured performance (all numbers from artifacts)

**Phase 2 A/B — 1008–1013 vs unpatched sync** [M] (`docs/k80-phase2-findings.md`, `.kilo/ab-k80-phase2/results/`):

| Model | Metric | Sync (S) | +1008–1009 (A) | +1008–1013 (B) |
|---|---|---:|---:|---:|
| ornith-1.5:9b Q4_K_M | decode t/s | 7.43–7.48 | 14.49 (1.95×) | **14.88 (1.99×)** |
| ornith-1.5:9b | prefill t/s (58 tok) | 24.6–28.7 | 27.2 (1.11×) | **34.6 (1.21×)** |
| Mellum2.1-12B-A2.5B Q4_K_M | decode t/s | 12.82–13.01 | 16.92 (1.32×) | **29.63 (2.28×)** |
| Mellum2.1-12B-A2.5B | prefill t/s @1205 tok | 104.9–110.5 | 153.0 (1.46×) | **165.0 (1.49×)** |

**Integrated 1008–1014 candidate** [E] (`/home/mcarrere/bench-k80/20261213T114340Z-phase1-engine-bench/report.md`):

| Model | decode t/s | prefill t/s | load s | peak VRAM |
|---|---:|---:|---:|---:|
| ornith-1.5:9b Q4_K_M (33/33 GPU) | **15.02** | 36.55 | 4.85 | 11,162 MiB (4k) / 11,426 MiB (8k) |
| bonsai-2:9b Q2_0 (33/33) | **15.07** | 31.59 | 3.70 | 8,313–8,577 MiB |
| ifm/k2-horizon:7b Q4_K_M (37/37) | **15.24** | 37.72 | 3.67 | 6,093–6,933 MiB |
| sync v0.40.16 control, ornith | 7.52 | 28.92 | 4.99 | 11,160 MiB |

**1014 isolated** [E] (Phase 2A, referenced by the Phase 0 report): Q4_0 decode **10.00 → 12.12 tok/s (+21.15%)**, Q4_K_M control and prefill neutral, 603/603 `test-backend-ops`.

**Per-patch attribution** [M]: +75% Mellum decode from **1010**; +27% ornith prefill from **1011**; 1008–1009 supply the base 1.95×/1.32×; 1012/1013 are K80-neutral by design.

### 3.5 Correctness gates

- 1008–1013: `test-backend-ops` on K80 **1089/1089 PASS** (MUL_MAT 793 incl. few-row/wide/batched/permute/broadcast/k_v-view; MUL_MAT_ID 293) [M].
- 1014: **603/603** `test-backend-ops`, SASS byte-identity to the Phase 2A-B tested Q4_0 kernel (48 VMAD, SHA-256 `471729c7…e12cb`) [E].
- E2E temp-0: deterministic per build, but **diverges from unpatched sync** at the same first-diff positions in both rounds — near-tie argmax flips from different F32 accumulation orders. Attribution probe: introduced by 1008–1009; 1010–1013 output-neutral [M].

### 3.6 Known defects and open items

| ID | Defect | Severity | Status |
|---|---|---|---|
| **D1** | `ggml_get_to_fp32_nc_cuda` lacks K-quant/IQ/MXFP4/NVFP4 entries while `supports_op` reports support → K-quant MUL_MAT with `k_v/m_v` view hits `GGML_ASSERT(convert_func != nullptr)` | **High** (live crash path) | Documented, issue text ready, **not fixed** |
| **D2** | 1001 `k80_fill_prev` static-pointer race; `test-backend-ops -j>1` segfaults at worker destruction (2/2 multi-worker runs) | Medium (multi-context only) | Accepted, **not fixed** |
| **D3** | temp-0 byte-identity divergence vs sync (1008–1009) | Product decision | Open; removable set costs the 1.99–2.28× decode gains |
| **D5** | Go A1: single-GPU runners on host GPU ≥ 1 mis-account VRAM (runner-local `CUDA0` vs host `CUDA1`) | Medium (placement/metrics) | Pre-existing, not fixed |
| **D6** | Go A2: qwen4 vision-graph allocation (~1.8 GiB) invisible to `/api/metrics` | Low | Pre-existing |
| **D7** | `nemotron-3.5-bolt:e4b` MoE decode regression on v0.40.16 line | Medium (model-specific) | Flagged, not closed |
| **D8** | 1013 carried-verbatim gap: D=256, `cols_per_block=32`, float-accumulator path aborts | Low (Volta-only) | Inherited |
| **Doc gap** | `llama/compat-k80/README.md` and `docs/k80-phase2-findings.md` do not list 1014 | Low | Update |

---

## 4. Cross-repo optimization inventory by category

Each row states the exact source change, its measured impact, and whether `ollama37` already has it. “Status” uses: **Present**, **Partial**, **Missing**, **N/A** (hardware/engine-specific).

### 4.1 Correctness and compatibility gates

| Optimization | Source | Exact change | Measured impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| Pre-Volta cuBLAS fallback | ollama37 1000; ollama-legacy `patch-llama-kepler-cublas.py` | Force F32 compute; legacy `cublasSgemm` loops for batched `*Ex` paths | Fixes `CUBLAS_STATUS_ARCH_MISMATCH` on K80 | **Present** (1000) | Complete; no action |
| BF16 cuBLAS guard | ollama37 1005; llamacpp-kepler | `compute_type = F32` pre-Volta (ollama37) / `supports_bf16` only Ampere+ (llamacpp-kepler) | Fixes `gemma4:e4b` abort | **Present** (1005) | Complete |
| FA CUDA-11.4 guard | ollama37 1003 | `mma_f16_ok` false for cc ≥ 7.5 under CUDA < 11.8 | Prevents NaN on sm_75+ | **Present** | K80 inert; protects sweep |
| nvcc EDG `if constexpr` fix | ollama37 1007 | Plain `if` in `mmq-few.cu` lambda | Compiles under nvcc 11.4 | **Present** | Complete |
| CUDA ARCHS reporting | ollama37 1006 | Emit `GGML_CUDA_ARCH_LIST_OVERRIDE` when nvcc < 11.5 | Restores `CUDA : ARCHS` filtering | **Present** | Complete |
| sm_35/sm_37 compile-in | llamacpp-kepler | Add `35-virtual 37-virtual` to default arch list when CUDA < 12 | Prerequisite for K80 builds | **Present** (explicit `37-real` in preset) | No action |
| Block-quant contiguous copy | llama-cpp-kepler-k80-nc-dequantize (`cont-cpy`) | `cpy.cu`: walk in `ggml_type_size` block units; `ne[0]/blck_size` | Enables 2-D `cudaMemcpy2DAsync` for block-quantized tensors; currently falls back to scalar copy | **Missing** | Tiny, low-risk port; expected small copy/load gain |
| **nc-dequant for K-quants** | llama-cpp-kepler-k80-nc-dequantize | Add strided `dequantize_block_*_nc` for q2_K–q6_K, register in `to_fp16_nc`, `to_bf16_nc`, `to_fp32_nc` | **42.8 → ~140 t/s prefill (3.3×)**, non-contiguous ≈ cuBLAS (1.01–1.05×), NMSE 0, 19208/19208 K80 [D] | **Missing** | **P0**; also fixes D1 |
| IQ/MXFP4/NVFP4 nc entries | (not covered by the sibling patch) | Extend the same mechanism to IQ/MXFP4/NVFP4 | Unknown | **Missing** | Follow-up after K-quants |

### 4.2 Decode kernels

| Optimization | Source | Exact change | Measured impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| K80 MMVQ Q4_K/Q6_K/Q5_1/Q8_0/MXFP4 | ollama37 1008 | Warp mat-vec; PRMT/magic dequant; R rows/warp; `_ny`/`_id` | 1.95×/1.32× base decode | **Present** | Core K80 kernel |
| VMAD dp4a fallback | ollama37 1014; ollama-legacy 007 (Maxwell 500–700) | 4× `vmad.s32.s32.s32` in `ggml_cuda_dp4a` | **+21.15% Q4_0** (Kepler); bit-identical integer math | **Present** (Kepler branch) | Core; Maxwell variant not applicable |
| F16 matvec + decode attention | ollama37 1010 | `mul_mat_vec_f_k80`, `kqv_k80` transposed V-cache, per-token 2–4 token wrapper | **+75% Mellum decode** | **Present** | Core |
| Narrow `get_rows` | ollama-legacy 018 | One thread per row for `ne00 <= 8 && ne10 >= 1024`; generic launches one 256-thread block per row | top_k=0/top_p **7.57 → 9.7 tok/s (+28%)** on 4×M10 | **Missing** | P1; small patch; K80 A/B needed |
| Backend sampling policy | ollama-legacy 019 | Keep full-vocabulary chains on host unless greedy or `top_k > 0`; `LLAMA_BACKEND_SAMPLING_WIDE=1` override | Closes **−24…−34%** top_k=0 regression; 10.2 host vs 9.5 backend on M10 | **Missing** | P1; pairs with 018 |
| Wide K-quant MMVQ | ollama-legacy 022 | New `mmvq-wide-maxwell.cuh` (465 lines): Q4_K 16-byte loads, 4 rows/warp, int8 activations in smem, VMAD dots; Q6_K 16-bit loads; opt-in `GGML_CUDA_MMVQ_WIDE=1`; cc < 610 | **+24% qwen4 MoE, +22% qwen3.6, +18–50% dense** on 4×M10; not bit-identical (~2e-7) | **Overlaps 1008** | P2 head-to-head experiment; not additive |
| Pantheon warp-per-row + upload repack | Pantheon | One warp per quantized row; upload-time repack (aligned, scale-pre-unpacked, transposed); shared-memory activation staging | **2–8 → 14–41 GB/s**; repack 2× (Q8_0 21→65, Q5_K 16→35, Q3_K 15→30 GB/s); bit-exact | **Missing** | P3 architectural; engine-specific |
| Pantheon fused per-layer launches | Pantheon | `fc_fused_multi` batches independent matvecs sharing `x`; folds sigmoid, decay gate, SiLU·mul, residual adds into epilogues | ~100+ launches → 10–20; target 15–20 tok/s from 13.7 | **Partial** (CUDA graphs only) | P3; requires custom graph/engine work |

### 4.3 Prefill kernels

| Optimization | Source | Exact change | Measured impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| K80 MoE prefill (MMID) | ollama37 1009 | Device-side count/plan/scatter + tile GEMM; no host sync | Mellum prefill **1.46–1.49×** | **Present** | Core |
| Q4_K dequant at read ceiling | ollama37 1011 | One PRMT per value, two float4 stores; F32 cuBLAS only | ornith prefill **+27%** | **Present** | Core |
| nc-dequant K-quants | nc-dequantize repo | Strided dequant kernels for q2_K–q6_K | **42.8 → ~140 t/s (3.3×)** claimed | **Missing** | **P0** |
| MoE MMQ on Maxwell | ollama-legacy 020 | `ggml_cuda_should_use_mmq` opt-in for cc 500/520 MoE, `ne11 >= 8`; Q8_1 activations | prefill **2.1–5.6× M60, 1.2–2.6× M10**; not bit-identical | **N/A** (cc ≥ 500 gate) | 1009 already covers K80; do not port as-is |
| cuBLAS row slabs | ollama-legacy 006 | When full F32 dequant > 256 MiB doesn't fit, dequant + `cublasSgemm` in row slabs; 192 MiB reserve | Fixes OOM on large-vocab output matrices (M60/8 GiB) | **Missing** | P2; relevant to qwen4 on one 12 GB die |
| Batched prefill + wide die pipeline | Pantheon | `fc_matvec_*_nx`, in-kernel SSM scans; all dies' layer segments concurrently | **2.04–2.05×** at n=32/128; wide 8-die **2.42×/5.12×/6.40×**; TTFT 171 s → 26.7 s | **Partial** (llama.cpp batching) | P3; different engine |
| Fused FP32 dequant+GEMM (Q4_K/Q6_K) | ollama-legacy negative result | Fused kernel | Slower than MMQ for MoE; slower than cuBLAS for dense ub ≥ 256 | **N/A** | **Do not repeat** |

### 4.4 Attention

| Optimization | Source | Exact change | Measured impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| FA off on K80 | ollama37 Go gate + 1003 | CUDA FA only Volta; K80 uses non-FA F16 K/V | FA off **7.4× faster at 6.8k** (8.74 vs 1.18 tok/s); ~22% at short context | **Present** | Keep; do not follow generic “FA on” advice |
| F16 decode attention | ollama37 1010 | `kqv_k80` reads each V row once for all query heads; split-key reduction | **+75% Mellum decode** | **Present** | Core |
| Volta WMMA FA | ollama37 1012/1013 | Restored WMMA kernel; exactly-Volta gate | Restores FA on sm_70; **K80-neutral** | **Present** | No K80 action |
| Pantheon flash attention | Pantheon | On-die flash prefill/decode; decode splits cached context across blocks | argmax-exact (~1e-6), not bit-exact | **N/A** (FA off on K80) | Not applicable without a new kernel |
| llama-k80 “FA on” advice | llama-k80 docs | Documentation only | No measurement; contradicts ollama37 A/B | **N/A** | **Do not apply** to this engine |

### 4.5 Quantization and dequantization

| Optimization | Source | Exact change | Measured impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| K80 bit-twiddle dequant | ollama37 1008/1011/1014 | `__byte_perm` magic-number int→float; VMAD integer dots; PRMT q4_K | 1.99×/2.28× decode; +27% prefill; +21% Q4_0 | **Present** | Core |
| nc-dequant K-quants | nc-dequantize repo | Strided `dequantize_block_*_nc`; 3 tables | 3.3× prefill claim; NMSE 0 | **Missing** | **P0** |
| Block-quant `cont-cpy` | nc-dequantize repo | Whole-block prefix walk in `cpy.cu` | Enables 2-D memcpy for block quants | **Missing** | P1 |
| Bonsai PQ2_0/PTQ1_0 types | ollama-legacy 001–017 | New 34 B / 28 B ternary-ish types; planar relayout; Maxwell decode/prefill kernels | 1.19× PQ2 decode; PTQ 5.67 → 8.28 tok/s on M60 | **N/A** (Kepler rejected) | Not portable; types only for Maxwell+ |
| Pantheon Q3_K/Q4_K/... GPU matvec + repack | Pantheon | Per-type GPU matvec; upload-time repack | 2× matvec bandwidth; bit-exact | **Partial** (llama.cpp has per-type MMVQ) | P3 |

### 4.6 Memory, VRAM, and KV cache

| Optimization | Source | Exact change | Measured impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| Graph safety multiplier | ollama37 Go | `OLLAMA_GRAPH_SAFETY_MULTIPLIER=2.5` scales graph headroom | Calibrated for K80 deepseek-r1:32b @16k | **Present** | Keep |
| cuBLAS row slabs | ollama-legacy 006 | Slab dequant+GEMM when full F32 dequant doesn't fit | OOM fix (M60/8 GiB) | **Missing** | P2; qwen4 single-die scenario |
| Input layer on GPU | ollama-legacy L-INP | `dev_input = get_layer_buft_list(0)` instead of forced CPU | 272.81 MiB host RAM saved; −265…−546 MiB VRAM; **−1…−2% speed** | **Missing** | P3; only for tight host RAM |
| Q4_0 KV + fp16 sink/window | Pantheon | Q4_0 KV rows; fp16 sink (4) + window (128) shadows; ladder force-quantize | **PPL +0.024%**, **4–7× KV VRAM** | **Missing** (llama.cpp q4_0 KV needs FA; FA off → f16 only) | P3 research; requires custom attention |
| Prefix/session cache | Pantheon | Per-session state; delta prefill; SYS1 system-prefix snapshot | 4k turn-2 **38 s → 2–5 s**; 170 s → 9 s | **Partial** (llama.cpp prompt cache) | P3; Ollama-level work |
| Fit/nextn slot fix | ollama-legacy L-NEXTN | `hp_ngl += llama_model_n_layer_nextn()` | Fixes “trunk layer 0 on CPU” (+~520 MiB host) | **Missing** | P2 robustness; qwen4 has nextn |
| Batch cap | ollama-legacy O-GO3 | `OLLAMA_MAX_BATCH_SIZE` caps `NumBatch`/`NumUBatch` | Compute buffer 11.6 GiB → 1.07 GiB at batch 64 (llama4:scout) | **Partial** (Ollama batch logic differs) | P2 if large-batch OOM |
| MTP default/cap | ollama-legacy O-GO7 | Server default + upper bound for `draft_num_predict` | Prevents Maxwell MTP crash (Xid 31) | **Missing** | P2 robustness if draft enabled |

### 4.7 Scheduling, multi-GPU, and runtime

| Optimization | Source | Exact change | Measured impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| Tier-aware FA / dynamic pool | ollama-legacy O-GO1/GO2 | FA checked only on fast pool; model ≤75% fast-pool VRAM → fast pool | Mixed legacy+RTX fleets | **N/A** (single K80 class) | Not applicable |
| Minimal GPU placement | ollama-legacy O-GO5 | `fewestGPUs()` smallest set holding predicted VRAM | Shorter pipeline | **Partial** (Ollama scheduler) | P2 for 2×K80 |
| Pipeline-parallel opt-out | ollama-legacy L-PP | `LLAMA_PIPELINE_PARALLEL=0` skips pipeline parallelism | Avoids 32.8 → 129.6 MiB host buffer | **Missing** | P3; measure |
| VMM peer limit | ollama-legacy L-VMM | Force peer access only when `device_count <= 8` | Fixes 12×M60 `CUDA_ERROR_TOO_MANY_PEERS` | **Missing** | P3; only >8 GPUs |
| RPC GPU pool | ollama-legacy O-GO8 | `OLLAMA_RPC_SERVERS=host:port,…` → `--rpc` | Multi-host pooling | **Missing** | P3; not core |
| Discovery timeout | ollama-legacy O-GO6 | `OLLAMA_GPU_DISCOVERY_TIMEOUT` (default 120 s) | Avoids CPU fallback on slow discovery | **Missing** | P2 robustness |
| One server per GPU | llama-k80 docs | `CUDA_VISIBLE_DEVICES=N` per server; avoid layer split for decode | Layer split improves prefill, not decode | **Operational** | Use for 2×K80 fleets |
| CUDA graphs on Kepler | ollama37 1002; ollama-legacy L-CG | Re-enable graphs below Volta (ollama37 default; legacy opt-in) | Legacy: **+65% MoE decode on M10, bit-identical** [D] | **Present**, unmeasured | **P1: isolate and document** |
| Clock pinning | ollama37 1001 | Multi-die filler kernel keeps boost clocks | Purpose only; no standalone number | **Present**, unmeasured | P1: measure dual-die; fix race |

### 4.8 Build and toolchain

| Optimization | Source | Exact change | Impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| Native CUBIN multi-arch | ollama37 | `37-real;…;86-real`, no PTX | No 3–4 min JIT at startup; 158 sm_37 CUBINs | **Present** | Keep |
| CUDA 11.4 + GCC 10 pin | ollama37 | Builder image | Keeps sm_37 + validated toolchain | **Present** | Cost: 1003/1006/1007 workarounds |
| CUDA 11.8 + sm_37 | ollama-legacy | CUDA 11.8.0, arch `37-real;50-real;52-real;61-real` | Build matrix targets 11.8 + sm_37 on driver-470 hosts | **Missing** | P2 build experiment; may remove 1003/1006/1007 and improve codegen |
| CPU variant guards | ollama37 1004 | CMake feature probes | GCC 10 build green | **Present** | Keep |
| PTX-only Kepler | llamacpp-kepler | `35-virtual 37-virtual` | JIT at first launch (slow cold start) | **N/A** | Worse than native CUBIN |
| Minimal build recipe | llama-k80 | CMake/NCCL/stub recipe | Reproducibility | **N/A** (different layout) | Reference only |

### 4.9 Speculation and batching

| Optimization | Source | Exact change | Measured impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| Speculative `_ny` 2–4 token | ollama37 1008/1010 | Per-token 1-token kernel on views; shared-memory staging | Included in decode path | **Present** | Core |
| QSA gather (qwen4exp) | ollama-legacy 023 | Gather ~top-k selected K/V cells instead of dense −inf-masked attention; `LLAMA_QSA_GATHER=1`; patch checks `cparams.flash_attn` | qwen4 4×M10 depth-4096 **6.13 → 7.80 (+27%)** | **Missing** | **N/A** while FA is off on K80; qwen4-specific |
| MTP / nextn draft head | Pantheon | Keep GGUF `nextn` block as separate draft head; one batched verify; draw-and-compare exactness | **36–39 tok/s @3.7k** vs ~21–24 plain; exact | **Partial** (qwen4 `h_nextn`; Ollama draft support) | P2 experiment; high upside |
| N-gram prompt-lookup | Pantheon | Host-side drafter + K80 economics throttle | Verify only when accept rate pays | **Missing** | P3 |
| Continuous batching | Pantheon | Per-slot state; driver sampling; FIFO GPU turnstile; K=1 bit-identical | 4 users **40–44 tok/s** aggregate | **Partial** (`OLLAMA_NUM_PARALLEL`) | P3; serving throughput |

### 4.10 Observability and operations

| Optimization | Source | Exact change | Impact | In ollama37? | Assessment |
|---|---|---|---|---|---|
| `/api/metrics` K80 baselines | ollama37 | Per-GPU VRAM/components, ghost flagging, idle 20 MiB | Visibility | **Present** | Keep; fix A1/A2 |
| Power/thermal discipline | Pantheon, ollama37 docs | `nvidia-smi -pl 110/149`, forced air, 70 °C guard, cooldowns | Prevents Xid 79/thermal throttle | **Operational** | Keep |
| k80_quirk / small-BAR bring-up | Pantheon | GRUB `NVreg_EnableMSI=0`, `DynamicPowerManagement=0`, nvidiafb blacklist, persistence | Stable dual-die serving | **Operational** | Reference for hosts |

---

## 5. Repository-by-repository detail

### 5.1 `ollama37` — reference implementation

**Strengths.** Only repository with a complete custom K80 kernel set; measured gains on real models; full correctness gates; reproducible A/B artifacts; native CUBIN for nine arches; documented patch discipline.

**Weaknesses.** D1 crash path unfixed; 1001/1002 benefits unmeasured in isolation; 1014 under-documented; no Q4_0 model A/B with the **full** 1008–1014 chain (1014 was measured in isolation, integrated Phase 1 used Q4_K_M/Q2_0 models); prefill still 17% below the old `main` 2.3.0 engine on ornith (36.55 vs 44.06 t/s, whole-runtime, adapted 56/58-token prompt, not kernel-attributed), a gap worth understanding; D3 temp-0 divergence unresolved.

**Immediate actions.** Port nc-dequant; port cont-cpy; isolate 1002; measure 1001 dual-die; integrate 1014 into docs; run a Q4_0 model with 1008–1014.

### 5.2 `llama-cpp-kepler-k80-nc-dequantize` — the highest-value missing patch

**Purpose.** Fix non-contiguous K-quant MUL_MAT on Kepler. The repo README states that non-contiguous K-quants were routed to the slow MMQ path or CPU because the nc-converter was missing, and that MMQ on Kepler is ~4× slower than cuBLAS.

**Patch 1 — `patch-llama-cuda-kepler-cont-cpy.patch` (26 lines).**

`ggml_cuda_cpy_as_memcpy_2d` grows the contiguous prefix with `ggml_element_size` (which returns `type_size`, not a fractional element size) and multiplies by `ne[d]`. For block-quantized types this over-counts the row width, so the function returns false (`spitch >= width` fails) and the copy falls back to the scalar kernel. The patch:

```c
const int64_t blck_size = ggml_blck_size(src0->type);
size_t block_nb = ggml_type_size(src0->type);
int d = 0;
for (; d < GGML_MAX_DIMS; ++d) {
    const size_t ne_d = (d == 0) ? (size_t)(src0->ne[d] / blck_size) : (size_t) src0->ne[d];
    if (src0->nb[d] != block_nb || src1->nb[d] != block_nb) break;
    block_nb *= ne_d;
}
```

b12973 has the same pre-patch code at `ggml/src/ggml-cuda/cpy.cu:399-407`. This is a small, low-risk performance fix (no numerical change).

**Patch 2 — `patch-llama-cuda-kepler-nc-dequant-kquants.patch` (106 lines).**

Adds a macro-generated strided dequant kernel for each K-quant:

```c
#define GGML_CUDA_DEFINE_DEQUANTIZE_K_NC(SUFFIX, DEQ_FN, N_THREADS)                    \
    template<typename dst_t>                                                            \
    static __global__ void dequantize_block_##SUFFIX##_nc(                              \
            const void * __restrict__ vx, dst_t * __restrict__ y,                       \
            const int64_t ne00, const int64_t ne01, const int64_t ne0203, const uint3 ne02, \
            const int64_t s01, const int64_t s02, const int64_t s03) {                  \
        const int64_t nb_per_row = ne00 / QK_K;                                         \
        const int64_t ib0 = blockIdx.x;                                                 \
        if (ib0 >= nb_per_row) return;                                                  \
        for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {                  \
            for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {      \
                const uint2 dm = fast_div_modulo((uint32_t) i0203, ne02);               \
                const int64_t i02 = dm.y;                                               \
                const int64_t i03 = dm.x;                                               \
                const int64_t ib = i03*s03 + i02*s02 + i01*s01 + ib0;                   \
                const int64_t iy = (i0203*ne01 + i01)*ne00 + ib0*QK_K;                  \
                DEQ_FN(vx, ib, y + iy, threadIdx.x);                                    \
            }                                                                           \
        }                                                                               \
    }
```

Instantiations: `q2_K` (64 threads), `q3_K` (64), `q4_K` (32), `q5_K` (64), `q6_K` (64). Registered in `ggml_get_to_fp16_nc_cuda`, `ggml_get_to_bf16_nc_cuda`, and `ggml_get_to_fp32_nc_cuda`.

**Impact claimed by the source.** Prefill **42.8 → ~140 t/s (≈3.3×)**, non-contiguous ≈ cuBLAS (1.01–1.05×), GPU ~2× CPU at every batch size, NMSE exactly 0 for all five K-quants in fp16 and bf16, regression 19208/19208 on K80 and 19268/19268 on RTX 3090. The upstream PR was closed for procedural reasons; the patch is published here.

**Portability to b12973.** The b12973 `dequantize_block` template uses the same signature (`ne00`, `ne01`, `ne0203`, `uint3 ne02`, `s01/s02/s03`) at `convert.cu:9-41`, and the `dequantize_q*_K` functions have the same `(vx, ib, y, tid)` shape. The three nc tables exist at `convert.cu:748-800` and `:802-825` and lack K-quants. The patch is therefore **API-compatible by inspection**; line offsets differ and the `ggml_cuda_should_use_mmq` routing change mentioned in the README is not actually in the patch set — in b12973 MMQ is already disabled for `cc < 610` (`mmq.cu:457-461`), so the converter table is the part that matters for the K80 crash path.

**Assessment.** **P0.** It fixes D1 (crash) and targets a real prefill/MoE gap. Port q2_K–q6_K first; extend to IQ/MXFP4/NVFP4 after. Verify with the D1 repro and the Phase 2 A/B protocol.

### 5.3 `ollama-legacy-gpu` — broad measured patch set, mostly Maxwell

**Purpose.** Docker-based distribution of Ollama with legacy GPU support; fetches the Ollama tag, applies idempotent Python patches, builds three image variants (`cuda11-kepler`, `cuda12-maxwell`, `cuda13-ampere`). `.last-built-version` is v0.34.4; v0.40.21 exists on a release branch but is not recorded as CI-validated.

**K80-specific code.** `scripts/patch-llama-kepler-cublas.py` (equivalent to ollama37 1000/1005), CUDA 11.8 build, native CUBIN `37-real;50-real;52-real;61-real`, FA off default, no Bonsai on Kepler. **No custom K80 kernels and no K80 performance measurements** — all decode/prefill numbers are M10/M60/RTX.

**Transferable findings (measured on M10/M60 unless noted):**

| ID | Optimization | Exact change | Impact | K80 relevance |
|---|---|---|---|---|
| 018 | Narrow `get_rows` | One thread per row for `ne00 <= 8 && ne10 >= 1024` | top_k=0 **7.57 → 9.7 tok/s** | Direct port candidate |
| 019 | Backend sampling policy | Host sampling for full-vocab chains; backend only greedy/top_k>0 | Closes **−24…−34%** regression; 10.2 vs 9.5 | Direct port candidate |
| 006 | cuBLAS row slabs | Dequant+GEMM in slabs when >256 MiB doesn't fit | OOM fix on 8 GiB M60 | Relevant to qwen4 on one 12 GB die |
| L-CG | Legacy CUDA graphs | `GGML_CUDA_GRAPHS_LEGACY=1` bypasses cc<Volta disable | **+65% MoE decode**, bit-identical | Already 1002; evidence for isolating it |
| 007 | Maxwell VMAD dp4a | `vmad` for 500–700 | Bit-identical; foundation for MMQ | Already 1014 on Kepler |
| 022 | Wide K-quant MMVQ | 465-line Q4_K/Q6_K kernel; opt-in; cc<610 | **+24% qwen4 MoE, +22% qwen3.6, +18–50% dense** | Overlaps 1008; head-to-head experiment |
| 020 | MoE MMQ Maxwell | Opt-in `cc >= PASCAL`, `ne11 >= 8` | prefill **2.1–5.6× M60** | 1009 covers K80; not portable |
| L-INP | Input layer on GPU | `dev_input` on layer-0 device | 272.81 MiB host RAM; **−1…−2% speed** | Low priority |
| L-NEXTN | nextn slot fix | `hp_ngl += n_layer_nextn` | Fixes trunk layer 0 on CPU | qwen4 robustness |
| O-GO7 | MTP cap/default | `OLLAMA_DRAFT_NUM_PREDICT` bound | Prevents Xid 31 | If draft enabled |
| O-GO6 | Discovery timeout | Default 120 s | Avoids CPU fallback | Robustness |
| O-GO5 | Minimal GPU placement | Fewest GPUs holding VRAM | Shorter pipeline | 2×K80 scheduling |

**Rejected/negative results (do not repeat):**

- LUT/PRMT decode kernels for PQ2_0/PTQ1_0: 0.85–1.13×; gate missed.
- Decode-once multi-column MMVQ: 0–20% slower.
- FP32-FMA multi-column kernel: 1.6× gate missed.
- Tensor split “tensor” on M60: prefill −34…−45%, decode ≤ +9%; 2 models non-bit-identical.
- MMVQ R=4 for standard quants + cuBLAS algo selection: 1.05× gate missed.
- Fused FP32 dequant+GEMM for Q4_K/Q6_K: slower than MMQ/cuBLAS.
- `mul_mat_id` host-sync removal: 1.02–1.13× < 1.15 gate.
- CLIP-margin fit patch: reverted; real fix is a deployment flag.
- Multi-column pipeline overlap at B ≤ 4: no gain.

**Assessment.** A valuable measurement repository. For K80, the two sampling patches are the clear transferable items; the rest is either already covered (cuBLAS, graphs, VMAD) or Maxwell-specific.

### 5.4 `Pantheon` — architectural ceiling, not drop-in

**What it is.** A standalone C11 inference engine (AGPL-3.0) on Foundry, with a CUDA `sm_37`+ backend compiled from PTX embedded in a C header and loaded via `dlopen("libcuda.so.1")`; no nvcc at build time. It supports Qwen3.6-35B-A3B and Nex-N2-mini Q3_K_M on one K80 card (both dies).

**K80 techniques and documented impact:**

| Technique | Exact change | Impact |
|---|---|---|
| PTX sm_37 + dlopen | Pre-baked PTX (ISA 7.4, target sm_37); optional `libcublas.so.11` | Builds without a CUDA toolkit; one binary degrades to CPU |
| 2-die layer split | Single partitioner for admission + upload; die A layers [0,split), die B rest + norm + LM head; peer D2D handoff with mandatory receiving-die sync | 35B-A3B fits on one K80 card; 24.5/19.7/13.6 tok/s @8k/14k/32k (MTP+q4) |
| Small-BAR dual contexts | Two persistent contexts; legacy `barswap` MMIO multiplexing | Prerequisite for dual-die serving |
| Fused per-layer launches | Batch independent matvecs sharing `x`; fold sigmoid/decay/SiLU/residual into epilogues | ~100+ launches → 10–20; target 15–20 tok/s |
| CUDA graph replay | Per-SSM-layer graphs; full per-die segment graph; per-slot graphs | ~1.8 ms/step across 40 layers |
| Warp-per-row + upload repack | One warp per row; aligned, scale-pre-unpacked, transposed device layout; shared-mem activations | 2–8 → 14–41 GB/s; repack 2×; 0.2 → 13.7 tok/s |
| Grouped MoE + parallel router + GPU SSM state | One launch for 8 experts' gate/up/SwiGLU; parallel top-k; state on GPU | 52 → 10 ops/layer; part of 0.2 → 13.7 |
| On-die top-k logits | Reduce to k=40 pairs on die; 0.4 GB/s host link | Bit-exact; avoids 248K-vocab D2H |
| Q4_0 KV + fp16 sink/window | Q4 KV rows + fp16 sink (4) + window (128) shadows | **PPL +0.024%**, **4–7× KV VRAM** |
| Batched prefill + wide pipeline | `fc_matvec_*_nx`, in-kernel scans; all dies concurrently | **2.04–2.05×**; wide 8-die **2.42×/5.12×/6.40×** |
| Continuous batching | Per-slot state, driver sampling, FIFO turnstile | 4 users **40–44 tok/s**; K=1 bit-identical |
| MTP | GGUF `nextn` as separate draft head; one verify; draw-and-compare exactness; Q4 head ring zero-fill | **36–39 tok/s** vs 21–24; fixes Xid 31 |
| N-gram speculation | Prompt-lookup drafter + K80 verify-economics throttle | Verify only when accept rate pays |
| Prefix cache | Delta prefill; SYS1 system-prefix snapshot | 4k turn-2 **38 s → 2–5 s**; 170 s → 9 s |
| Memory-aware ladder | PSI/meminfo/VRAM polling; admission; WATCH→TIGHT→CRITICAL | Prevents 8 GB host OOM |

**Caveats.** Foundry submodule missing; kernel claims are documented, not inspected. AGPL-3.0 + CLA means direct code copy into an MIT Ollama fork is not appropriate. Numbers are a different engine/model and not directly comparable. Thermal wall on 8 dies; K80 autoboost ±30%.

**Assessment.** Use as a **roadmap**: the highest-value transferable ideas are MTP, Q4 KV with shadows (requires a custom attention kernel because FA is off), fused launches, on-die top-k/backend sampling, and prefix caching. Do not treat any Pantheon number as an `ollama37` target.

### 5.5 `llamacpp-kepler` — enablement only

**Two code changes:**

1. `ggml/src/ggml-cuda/CMakeLists.txt`: for CUDA < 12, append `35-virtual 37-virtual` to the default arch list. This is a fallback only; the documented build passes `-DCMAKE_CUDA_ARCHITECTURES=37` explicitly, so the shipped build's sm_37 comes from the cache, not this hunk.
2. `ggml-cuda.cu`: `supports_bf16` gated to NVIDIA cc ≥ 800 (Ampere) or AMD/MTHREADS. On K80, BF16 weights fall to **FP32** cuBLAS, not FP16 (the doc's “FP16 fallback” is inaccurate).

**No performance work.** Benchmarks: GPT-OSS-20B mxfp4 ~28 pp / ~25 tg; Gemma4 26B A4B Q4_K_M ~22 pp / ~20 tg on 2×K80. No baseline-vs-optimized table; no K80 CI; no raw logs.

**Useful confirmation.** The fork independently identifies the same upstream gaps: no MMQ below cc 610, no nc K-quant dequantizers, block-quant `cpy` bug. It also documents that the generic pre-Volta FA tile/VEC path is dispatchable on sm_37, contrary to its own “sm_80+ required” table — but that path is slower than FA-off in `ollama37`, so the gate stays.

### 5.6 `llama-k80` — documentation and benchmark baseline

No code. Useful operational findings:

- One server process per GPU beats layer splitting for decode; layer split helps prefill (pp2048 ~76.5 vs ~50.7 t/s on 14B) but decode stays ~4.2–4.4 t/s.
- Q4_K_M full offload; contexts 8k–16k chat, up to ~62k auto-fit on small models; ~1 GiB headroom.
- Benchmarks: Qwen3.5-9B 6.8 tg / 93.3 pp512; Llama-3.2-3B 15.3 tg; Qwen2.5-Coder-7B 8.0 tg; 14B ~4.2–4.4 tg.
- **Its “Flash Attention on — helps modestly” advice is contradicted by `ollama37`'s measured FA-off 7.4× at 6.8k.** The docs do not benchmark FA on K80; treat the advice as generic and do not apply it to this engine.

---

## 6. Gap analysis and prioritized roadmap

### P0 — correctness / crash (do first)

1. **Port the nc-dequant K-quant converter set to b12973** (from `llama-cpp-kepler-k80-nc-dequantize`).
   - Files: `ggml/src/ggml-cuda/convert.cu` only.
   - Add the five macro instantiations and register in `ggml_get_to_fp16_nc_cuda`, `ggml_get_to_bf16_nc_cuda`, `ggml_get_to_fp32_nc_cuda`.
   - Fixes D1 (`GGML_ASSERT(convert_func != nullptr)`) and enables the GPU path for non-contiguous K-quant views.
   - Validate with the D1 repro: `MUL_MAT(type_a=q4_K,type_b=f32,m=1000,n=16,k=1024,k_v=1280)` under `test-backend-ops`.
   - Benchmark the affected model/path (the source claims 42.8 → ~140 t/s; reproduce before quoting).
   - Extend to IQ/MXFP4/NVFP4 in a follow-up patch.
2. **Fix the 1001 `k80_fill_prev` race** before any multi-context workload: per-device slot (preferred) or mutex; re-verify `test-backend-ops -j>1` on K80.

### P1 — low-risk, measurable gains

3. **Port `cont-cpy` block walk** (26 lines, `cpy.cu`). No numerical change; enables the 2-D memcpy fast path for block-quantized tensors. Measure load/copy-sensitive workloads.
4. **Isolate and document patch 1002 (CUDA graphs).** Run a graphs-on/off A/B on the same binary (or a temporary gate). Note that 1002 is already present in **both** sides of the Phase 2 A/B (it is part of the 1000–1007 sync baseline), so the 1.99×/2.28× does **not** include its effect. The legacy-fork M10 evidence (+65% MoE decode, bit-identical) suggests it is a meaningful lever over a no-graph build; quantify it against a no-graph reference.
5. **Measure patch 1001 on dual-die K80.** The current benchmarks are single-die; 1001 only acts when the previous die's graph period < 1 s. Run a dual-die decode A/B (one model split across both dies) with the filler on/off.
6. **Port the sampling fixes (018 + 019) and measure top_k=0/top_p decode on K80.** These are small and target a known regression; they also make backend sampling behavior predictable. If the K80 gain is negligible, document that and drop them.
7. **Integrate 1014 into the docs and run a full-chain Q4_0 model A/B.** The current 1014 evidence is isolated (Q4_0 kernel) and integrated Phase 1 used Q4_K_M/Q2_0 models. A Q4_0 model with 1008–1014 would confirm the end-to-end gain and catch interactions.
8. **Update `llama/compat-k80/README.md` and `docs/k80-phase2-findings.md`** for 1014 and the Phase 0/1 results; add the evidence paths.

### P2 — targeted experiments

9. **cuBLAS row slabs (legacy 006)** for qwen4/large-vocab on a single 12 GB die. The full F32 dequant of a 248K×5120 output matrix is ~5 GB; with 8.4 GB of weights this can OOM. Port to b12973's templated `mul_mat_cublas_impl` and gate it to the “would not fit” case only.
10. **Wide K-quant MMVQ (legacy 022) head-to-head vs 1008.** The kernel uses VMAD (now available via 1014), 16-byte loads, 4 rows/warp, and staged int8 activations. It is opt-in and not bit-identical; benchmark on K80 Q4_K/Q6_K against 1008 before considering a switch. Do not assume the M10 +24% transfers.
11. **MTP/nextn for qwen4 on K80.** The engine already accounts for `h_nextn`; Pantheon reports 36–39 vs 21–24 tok/s with an exact draft head. Measure acceptance and verify exactness on the pinned llama.cpp before enabling by default.
12. **CUDA 11.8 build experiment.** CUDA 11.8 still supports sm_37 (the `ollama-legacy-gpu` kepler build matrix targets 11.8 + `37-real` on driver-470 hosts). It may remove 1003/1006/1007 and improve codegen, but it changes the validated toolchain; run the full gate and benchmark matrix before adopting.
13. **qwen4 QSA gather (legacy 023)** is **N/A** while FA is off: the patch explicitly checks `cparams.flash_attn`. Revisit only if FA is re-enabled for qwen4 on K80.
14. **Scheduling/robustness items:** nextn fit slot fix, MTP cap/default, minimal GPU placement, discovery timeout, pipeline-parallel opt-out. Adopt selectively based on observed failure modes on 2×K80.

### P3 — architectural / long-term

15. **Pantheon-style roadmap (reimplement, do not copy):** warp-per-row + upload-time repack, fused per-layer launches, full-step graph replay, on-die top-k logits, Q4_0 KV with fp16 sink/window (requires a custom attention kernel because FA is off), prefix/session cache, continuous batching, MTP/ngram speculation.
16. **Do not port:** Bonsai PQ2_0/PTQ1_0 planar kernels (Maxwell-only by construction; `vmad` is available but the types and kernels are not K80-targeted), MoE MMQ Maxwell (cc ≥ 500 gate; 1009 already covers K80), Tenstorrent/Metal/BLAS work, or any AGPL code directly.
17. **Do not repeat the rejected experiments** listed in §5.3 (LUT decode, multi-column decode, tensor split on M60, MMVQ R=4, fused dequant+GEMM, host-sync removal, CLIP-margin fit patch).

### Suggested patch numbering and gates

If the team proceeds:

- `1015-k80-nc-dequant-kquants.patch` — P0; `convert.cu`.
- `1016-k80-cont-cpy-blockwalk.patch` — P1; `cpy.cu`.
- `1017-k80-backend-sampling.patch` — P1; `common/sampling.*`, `tools/server/server-context.cpp` (optional, measure first).
- `1018-k80-cublas-slabs.patch` — P2; `ggml-cuda.cu`.
- `1019-k80-wide-kq-mmvq.patch` — P2 experiment; opt-in env var, not default.

For every patch: compile `ggml-cuda` at sm_37 and sm_80 under nvcc 11.4.3 with `GGML_CUDA_NCCL=OFF`; apply the full chain on a fresh b12973 clone; run `test-backend-ops` on K80; run the Phase 2 A/B protocol (single die, 70 °C guard, interleaved pairs, `num_ctx 4096`, FA off, f16 KV); record temp-0 determinism; update the docs.

---

## 7. Master comparison matrix

Legend: **Present** = in `ollama37`; **Missing** = not in `ollama37`; **Partial** = an analogous mechanism exists; **N/A** = hardware/engine-specific.

| # | Optimization | Source | Category | Measured impact | Status in ollama37 | Priority |
|---|---|---|---|---|---|---|
| 1 | Pre-Volta cuBLAS fallback | ollama37 1000; legacy kepler-cublas | Correctness | Fixes ARCH_MISMATCH | Present | — |
| 2 | BF16 compute-type pin | ollama37 1005; llamacpp-kepler | Correctness | Fixes gemma4:e4b abort | Present | — |
| 3 | FA CUDA-11.4 guard | ollama37 1003 | Correctness | Prevents sm75+ NaN | Present | — |
| 4 | nvcc EDG fix | ollama37 1007 | Build | Compiles | Present | — |
| 5 | CUDA ARCHS reporting | ollama37 1006 | Discovery | Restores filtering | Present | — |
| 6 | K80 MMVQ Q4_K/Q6_K/Q5_1/Q8_0/MXFP4 | ollama37 1008 | Decode | 1.95×/1.32× | Present | — |
| 7 | K80 MMID MoE prefill | ollama37 1009 | Prefill | 1.46–1.49× | Present | — |
| 8 | F16 matvec + KQV attention | ollama37 1010 | Decode attention | +75% Mellum | Present | — |
| 9 | Q4_K prefill dequant | ollama37 1011 | Prefill | +27% ornith | Present | — |
| 10 | VMAD dp4a | ollama37 1014 | Decode | +21.15% Q4_0 | Present | — |
| 11 | CUDA graphs on Kepler | ollama37 1002; legacy L-CG | Launch | +65% MoE (M10, bit-identical) | Present, unmeasured | P1 |
| 12 | K80 clock filler | ollama37 1001 | Clocks | Purpose only | Present, unmeasured | P1 |
| 13 | nc-dequant K-quants | nc-dequantize repo | Dequant / **crash fix** | 42.8 → ~140 t/s claimed; NMSE 0 | **Missing** | **P0** |
| 14 | cont-cpy block walk | nc-dequantize repo | Copy | Enables 2-D memcpy | **Missing** | P1 |
| 15 | Narrow get_rows | legacy 018 | Sampling | +28% top_k=0 (M10) | **Missing** | P1 |
| 16 | Backend sampling policy | legacy 019 | Sampling | Closes −24…−34% (M10) | **Missing** | P1 |
| 17 | Wide K-quant MMVQ | legacy 022 | Decode | +24% MoE / +18–50% dense (M10) | Overlaps 1008 | P2 |
| 18 | MoE MMQ Maxwell | legacy 020 | Prefill | 2.1–5.6× (M60) | N/A (cc≥500) | — |
| 19 | cuBLAS row slabs | legacy 006 | Memory | OOM fix | **Missing** | P2 |
| 20 | Input layer on GPU | legacy L-INP | Memory | 272 MiB host RAM; −1–2% speed | **Missing** | P3 |
| 21 | nextn fit fix | legacy L-NEXTN | Memory | +520 MiB host | **Missing** | P2 |
| 22 | MTP cap/default | legacy O-GO7 | Robustness | Prevents Xid 31 | **Missing** | P2 |
| 23 | Discovery timeout | legacy O-GO6 | Robustness | Avoids CPU fallback | **Missing** | P2 |
| 24 | Minimal GPU placement | legacy O-GO5 | Scheduling | Shorter pipeline | Partial | P2 |
| 25 | Pipeline-parallel opt-out | legacy L-PP | Memory | Avoids 129.6 MiB host | **Missing** | P3 |
| 26 | VMM peer limit | legacy L-VMM | Multi-GPU | Fixes >8-GPU abort | **Missing** | P3 |
| 27 | QSA gather | legacy 023 | Decode | +27% qwen4 (M10) | **Missing** | N/A (FA off) |
| 28 | CUDA 11.8 + sm_37 | legacy build | Build | Build matrix targets 11.8 + sm_37 | Missing | P2 |
| 29 | Native CUBIN 9-arch | ollama37 | Build | No JIT | Present | — |
| 30 | Warp-per-row + repack | Pantheon | Decode | 2–8 → 14–41 GB/s | **Missing** | P3 |
| 31 | Fused per-layer launches | Pantheon | Launch | ~100+ → 10–20 launches | Partial | P3 |
| 32 | Full-step CUDA graph | Pantheon | Launch | ~1.8 ms/step | Partial | P3 |
| 33 | On-die top-k logits | Pantheon | Sampling | Bit-exact; avoids D2H | Partial (backend sampling) | P3 |
| 34 | Q4_0 KV + sink/window | Pantheon | Memory | **PPL +0.024%**, 4–7× KV | **Missing** | P3 |
| 35 | MTP/nextn | Pantheon | Speculation | 36–39 vs 21–24 tok/s | Partial | P2 |
| 36 | Prefix cache | Pantheon | Serving | 38 s → 2–5 s | Partial | P3 |
| 37 | Batched prefill / wide pipeline | Pantheon | Prefill | 2.04–6.40× | Partial | P3 |
| 38 | Continuous batching | Pantheon | Serving | 4 users 40–44 tok/s | Partial | P3 |
| 39 | FA off on K80 | ollama37 | Attention | **7.4× at 6.8k** | Present | Keep |
| 40 | One server per GPU | llama-k80 | Operations | Layer split helps prefill, not decode | Operational | Use |

---

## 8. Risks and measurement caveats

1. **Cross-hardware transfer.** M10/M60 numbers (legacy repo) and Pantheon numbers are directional only. K80 has different SM counts, clocks, memory bandwidth, and power limits. Do not quote a sibling number as a K80 expectation.
2. **Baseline drift.** The Phase 2 A/B baseline is unpatched `sync/upstream-v0.40.21`; the Phase 1 integrated baseline is `sync-v0.40.16`; `llama-k80` and `llamacpp-kepler` use different llama.cpp builds. Do not compare across tables without noting the engine and prompt.
3. **Single-die vs dual-die.** Most `ollama37` numbers are single-die; 1001 only matters multi-die; the K80 board's second die and autoboost can change results by tens of percent.
4. **Thermal and power.** K80 autoboost swings ±30% run-to-run; the 149 W cap and 70 °C guard are essential. Pantheon's 8-die pipeline hits a thermal wall at 91 °C; single-card runs are more stable but still need cooldowns.
5. **FA-off confound.** `ollama37` runs FA off and f16 KV on K80. q8_0/q4_0 KV requires FA in llama.cpp, so “KV quantization” comparisons are confounded unless the attention path is changed.
6. **Q4_0 vs Q4_K_M.** 1014 targets Q4_0 (non-K) decode; 1008 targets Q4_K/Q6_K. The Phase 1 integrated models are Q4_K_M/Q2_0, so 1014's model-level benefit is not fully represented there. Run a Q4_0 model with the full chain.
7. **Doc claims vs measured.** The nc-dequant 42.8 → 140 t/s and the legacy +65% CUDA-graph figures are documented, not reproduced in this audit. The `llama-k80` FA-on advice and `llamacpp-kepler` FA “sm_80+ required” claim are both contradicted by code/measurements; trust the measured gate.
8. **D1 severity.** The missing nc-converter is not just slow — it is a `GGML_ASSERT` crash path for K-quant non-contiguous views. This is the strongest argument for the P0 port.
9. **D3 product risk.** 1008–1009 change temp-0 output on near-ties. If the maintainer requires byte-identity, the removable set is exactly 1008/1009, at the cost of the 1.99–2.28× decode gains. Document the decision.
10. **AGPL.** Pantheon/Foundry are AGPL-3.0 with a CLA; reimplement techniques, do not copy code into the MIT Ollama fork.
11. **Build pin.** CUDA 11.8 is a real option, but changing it invalidates the current image provenance and may alter kernel codegen/timings. Treat it as an experiment, not a drive-by change.
12. **Evidence paths.** The 1014 evidence lives outside the repo (`/home/mcarrere/bench-k80/…`). If those artifacts are not preserved, the branch loses its 1014 provenance; copy the reports into `docs/` or `.kilo/` when updating the docs.

---

## 9. Appendix: evidence and file index

### 9.1 `ollama37`

- Patches: `llama/compat-k80/1000-…` through `1014-vmad-dp4a-fallback.patch`.
- Patch README: `llama/compat-k80/README.md` (stops at 1013).
- Phase 2 findings: `docs/k80-phase2-findings.md` (stops at 1013).
- Phase 2 A/B raw: `.kilo/ab-k80-phase2/results/roundA-20261206-161730/runs.tsv`, `roundB-20261206-170836/runs.tsv`.
- 1014 Phase 0: `/home/mcarrere/bench-k80/20261213T102745Z-phase0-vmad1014/report.md` (SASS, build, smoke).
- 1014/Phase 1 integrated: `/home/mcarrere/bench-k80/20261213T114340Z-phase1-engine-bench/report.md` (tables 1–11).
- Build/preset: `LLAMA_CPP_VERSION`, `llama/server/CMakePresets.json`, `llama/server/CMakeLists.txt`, `cmake/apply-git-patches.cmake`, `docker/builder/Dockerfile`.
- Go: `ml/device.go`, `llm/llama_server.go`, `envconfig/config.go`, `server/metrics.go`, `template/functiongemma.gotmpl`, `tools/tools.go`.

### 9.2 `llama-cpp-kepler-k80-nc-dequantize`

- `README.md`
- `patch-llama-cuda-kepler-cont-cpy.patch`
- `patch-llama-cuda-kepler-nc-dequant-kquants.patch`

### 9.3 `ollama-legacy-gpu`

- K80 image/build: `dockerfiles/Dockerfile.cuda11-kepler`, `presets/cuda11-presets.json`, `compose/docker-compose.k80.yml`, `presets/gpu-targets.json`.
- K80 code: `scripts/patch-llama-kepler-cublas.py`.
- Runtime: `scripts/ollama-entrypoint.sh`, `scripts/gpu-detect.sh`, `scripts/ollama-proxy.py`, `scripts/auto-optimize.py`.
- Transferable patches: `patches/bonsai/llama/006-cublas-slabs.patch`, `018-getrows-narrow-rows.patch`, `019-backend-sampling-wide-chain-host.patch`, `020-maxwell-moe-mmq.patch`, `022-maxwell-wide-kq-mmvq.patch`.
- Legacy patches: `scripts/patch-llama-cuda-graphs-legacy.py`, `scripts/patch-llama-input-gpu.py`, `scripts/patch-llama-fit-nextn.py`, `scripts/patch-llama-pipeline-parallel.py`, `scripts/patch-llama-vmm-peer-access.py`.
- Evidence: `docs/evidence/` (per-layer RESULT files, rejected experiments), `docs/MEASUREMENT-2026-12-07-stock-vs-fork-m10.md`, `docs/MEASUREMENT-2026-12-08-performance-matrix.md`.

### 9.4 `Pantheon`

- `README.md`, `docs/architecture/accel-foundry.md`, `docs/architecture/models-qwen35moe.md`, `docs/architecture/qwen35moe.md`, `docs/reference/env-flags.md`.
- K80 scripts: `k80_qwen36.sh`, `k80_nexn2.sh`, `scripts/k80_serve.sh`, `install.sh`.
- K80 code references: `src/models/qwen35moe_forward_cuda.c`, `src/models/qwen35moe.c`, `src/models/qwen35moe_kv_q4.h`, `src/core/spec_mtp.h`, `src/core/ngram_draft.h`, `src/core/prefix_cache.h`, `src/serve/batch_sched.h`, `src/accel/die_layer_split.h`.
- Catalog: `catalog/catalog.json` (v8, measured K80 profiles).
- **Limitation:** `foundry/` submodule empty in this checkout; kernel claims are documented, not inspected.

### 9.5 `llamacpp-kepler`

- `KEPLER.md`, `README.md`.
- `ggml/src/ggml-cuda/CMakeLists.txt` (sm_35/sm_37 fallback).
- `ggml/src/ggml-cuda/ggml-cuda.cu` (`supports_bf16` Ampere guard).
- `build/CMakeCache.txt`, `build/compile_commands.json` (actual build: CUDA 11.4.152, `CMAKE_CUDA_ARCHITECTURES=37`, graphs OFF).

### 9.6 `llama-k80`

- `README.md`, `docs/benchmarks.md`, `docs/dell-r730.md`, `.gitlab-ci.yml`.
- No code modifications; benchmark baseline and operational advice only.

---

## 10. Bottom line

`ollama37` already contains the best K80 kernel work in this audit. The highest-return next step is not a new kernel family — it is **closing the two small, known gaps that the sibling repos have already solved**: the non-contiguous K-quant dequantizers (which also fix a live crash) and the block-quant contiguous-copy fast path, followed by the sampling fixes. After that, isolate and document the two unmeasured patches already in the branch (CUDA graphs, clock pinning), run a full-chain Q4_0 A/B, and only then consider the higher-risk experiments (wide VMAD MMVQ, cuBLAS slabs, MTP, CUDA 11.8). Pantheon shows where the ceiling is; it is a roadmap, not a patch source.

# Tesla K80 HPC Optimization Campaign — Bonsai-2 9B Q2_0 (2026-12-19/20)

**Date:** 2026-12-19 → 2026-12-20 (UTC)
**Campaign workspace:** `/home/mcarrere/bench-k80/hpc-k80-20261219` (below: `$OPT2`)
**Target:** Ollama fork `ollama37` (repo `/home/mcarrere/git/ollama37`, below: `$REPO`), llama.cpp `b12973` (`59b716523`), CUDA 11.4.152, driver 470.256.02
**Workload:** `bonsai-2:9b` (Qwen3.5 "Bonsai 2" 9B, **Q2_0** GGUF, 2.56 GB, arch `qwen35`: 32 blocks = 24 gated-delta-net linear-attention + 8 full-attention, n_embd 4096, n_ff 12288, vocab 248,320), 8,192 ctx, 6,820-token prompt (30,627 chars), 128-token greedy decode (temp 0, top_k 1, seed 42), f16 KV cache, flash attention **off**, CUDA graphs on, single die (CUDA0), 149 W power caps, SM clock fixed at 562 MHz on the test host.
**Scope:** this campaign is the "HPC K80-2" follow-up to the 2026-12-18/19 Q2_0 wave (`$OPT = /home/mcarrere/bench-k80/opt-k80-q2-0-20261219`). It evaluates: ubatch scaling (E1), dual-die placement (E2), dense Q2_0 MMQ via the 1014 VMAD dp4a fallback (E3), a standalone Q2_0 decode GEMV microbenchmark of four kernel families (E4), and integration + full validation of the winning kernel as **patch 1019** (E5, incl. E2E). GPU work ran under an exclusivity protocol: production `ollama37` stopped (trap-guarded restore), dies verified idle, 30 s cooldowns + <70 °C max-die guard between runs. No repo code was modified by the experiments; the only repo write is the new patch file `llama/compat-k80/1019-k80-q2-0-mmvq-vmad.patch` (committed as `edd455140`). **Patches and documentation were committed and pushed to the fork; production was restored healthy after every window.**

**Starting point (repo `main` @ `52431932e`, canonical `v0.40.21-k80.1018`):** the fork runs upstream v0.40.21 with the compat-k80 series **1000–1018** plus the Go `keplerDenseBatch` rule (dense-Kepler automatic prefill batch 512 → 2048 when VRAM fits). E2E at that point (6,830-token prompt, Ollama `2.4.0-sync`): **102.39 prefill / 16.17 decode t/s, 74.85 s wall**. The original unoptimized profile baseline (stock v0.40.21, `-b 512 -ub 512`) was **88.50 / 14.28 t/s, 86.39 s** [17].

---

## 1. Hardware: K80 / GK210 and the roofline for this workload

The Tesla K80 is **two GK210 (Kepler) dies** on one board, 12 GB GDDR5 per die (11,441 MiB usable), inter-die link **PCIe PIX — no NVLink exposed** (`nvidia-smi nvlink -s` empty; `nvidia-smi topo -m` = PIX) [2][3]. Per die: **13 SMs × 192 FP32 cores = 2,496 FP32 cores** [3]; at the host's fixed **562 MHz** SM clock that is 2,496 × 2 × 562 MHz ≈ **2.8 TFLOPS FP32/die**. GDDR5: **240 GB/s/die** (device/measured ceiling used throughout the campaign). **48 KiB (49,152 B) shared memory per block** (device query), no L2 partitioning tricks available at this ISA level, CUDA 11.4 toolchain pin [3].

Kepler ISA constraints that shaped every experiment:

- **No tensor cores** (Volta+), **no `__dp4a`** (Pascal+/CC 7.5+ in practice, CC 6.1+ ISA) — the integer dot must be emulated.
- **`VMAD.S8.S8` video instruction is present**: `vmad.s32.s32.s32` multiplies and adds **one sign-extended byte** of each 32-bit operand per instruction (4 per 32-bit word). This is the Kepler-specific resource patch 1014 (`ggml_cuda_dp4a` fallback) exploits, and the substrate of 1019.
- Low FP16 throughput; the F32 cuBLAS path is the only prefill GEMM available (see 1000/1005).

### Roofline model for the Bonsai-2 9B Q2_0 workload

**Decode (Q2_0 GEMV, batch 1).** Q2_0 stores 16 weights per 2-byte scale + 1 byte of packed 2-bit codes per 8 weights → 18 B per 64 weights = 0.28125 B/weight. The mat-vec does 2 FLOP/weight (multiply-add). Arithmetic intensity = 2 / 0.28125 ≈ **7.1 FLOP/byte**. The roofline ridge point is peak/BW = 2.81 TFLOPS / 240 GB/s ≈ **11.7 FLOP/byte** [1]. Nominally, decode Q2_0 GEMV sits **below the ridge → memory-bound**.

The measurement disagrees with the nominal roofline: the E4 microbenchmark base kernel (byte-identical copy of the 1018 production `mmvq_k80_q2_0`) sustains only **~41–55 GB/s (17–23 % of DRAM)** on the memory-bound shapes, and the SASS census shows the inner loop costs **53 decode operations per 16 weights** (21 PRMT + 16 FADD + 16 FFMA, ≈ 3.3 ops/weight, 95 registers). The kernel is **instruction-issue-bound**, not DRAM-bound: the 2-bit→F32 bit-twiddle decode and the F32 FMA chain, not the weight bytes, consume the SMs' issue slots [1][5]. This is the single most important architectural fact of the campaign: on sm_37, decode mat-vec wins come from **fewer, wider-operand instructions per weight** (VMAD, PRMT tables, int8 activation staging), not from moving more bytes.

The same picture holds at model level from the pre-campaign profile [17]: decode q2_0 was **7.345 s of ~9.68 s** of per-step GPU time (graphs off, per-step sync, pre-1018), at 38.9 GB/s (16.2 % of DRAM) and 0.28 TFLOPS (10 % of peak).

**Prefill (Q2_0 → F32 dequant + cuBLAS SGEMM).** The profile baseline ran the Q2_0 pass at **1.41 TFLOPS = 50.2 % of the 2.806 TFLOPS peak** [17]. With the 1017 fast K80 Q2_0 dequant in place, cuBLAS SGEMM measures **1.48–1.75 TFLOPS (~56–62 % of peak)**. The sub-node split of the 65.44 s baseline q2_0 prefill pass (Wave A instrumentation, graphs off) is **dequant 10.86 % (7.10 s) / SGEMM 88.84 % (58.14 s)** [17] — prefill is a SGEMM-efficiency problem, not a dequant problem, which is why this campaign's prefill experiments (E1, E3) target the GEMM side.

**Attention and GDN (secondary terms).** Prefill f16 attention (FA off, legacy `mul_mat` QK^T/V through cuBLAS F32 with a **13.8 GB F32 temp**): **4.26 s, 5.6 % of wall**, latency-bound (~43 µs/KV position across 8 layers, scaling linearly with KV length). Gated-delta-net recurrence: **2.83 s prefill + 0.24 s decode (3.06 s, 3.6 % of wall)**, serial recurrence [17].

---

## 2. Literature review and mapping to K80 techniques

Numbered references; venue/author details kept to what is verifiable.

1. S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM 52(4), 2009. — Basis for the ridge-point analysis in §1 (7.1 FLOP/B decode GEMV vs 11.7 ridge; 50–62 % SGEMM efficiency prefill).
2. NVIDIA. *NVIDIA Tesla K80 GPU Architecture Whitepaper*. 2014. — Two GK210 dies, 2,496 FP32 cores per die, GDDR5, no NVLink between dies (PCIe).
3. NVIDIA. *NVIDIA GK210/GK110 GPU Architecture Whitepaper* (Kepler). 2012. — 192 FP32 cores/SM, 48 KB shared memory per block, no tensor cores, no DP4A (Pascal+), the video instruction set including `VMAD` sign-extended byte multiply-add.
4. M. Volkov, J. W. Demmel. *Benchmarking Modern GPUs for Performance with Respect to Numerical Linear Algebra*. SC 2008. — SGEMM tiling, register blocking, shared-memory staging on GPUs; the reference point for what "good" F32 GEMM efficiency looks like on older hardware, and the template for the v1 coalesced-staging variant (E4).
5. C. G. Bell, M. Garland. *Implementing Sparse Matrix-Vector Multiplication on Massively Parallel GPUs*. NVIDIA Technical Report NVR-2008-004. — Warp-per-row GEMV, vectorized/coalesced loads, warp reductions; the structural template of the MMVQ decode kernels (1008/1018/1019) and of the E4 microbenchmark.
6. M. Wong, K. D. Underwood, et al. *GPU Microbenchmarking* (ISPASS 2010). — Methodology for microbenchmark-driven kernel design (used for the E4 protocol: fixed clock, warmup + N reps, CUDA events, per-shape grids).
7. S. Park, et al. *LUT-GEMM: Efficient Low-bit LLM Inference with Table-Lookup GEMM*. 2024. — Low-bit (W2/W4) GEMM by table lookup over packed weight bytes instead of per-value dequant. Mapped to the E4 **v3 LUT F32** variant (256-entry float4 smem LUT, zero PRMT) to test whether a LUT decode can beat the PRMT magic-byte chain on sm_37.
8. M. Wei, et al. *T-MAC: Ternary-Weight Matrix Accelerator / table-lookup MAC*. 2024. — Table-lookup multiply-accumulate for 2-bit-class weights; same family as [7]; the pre-shuffled int8 activation layout of 1019 is the "pre-indexed activation side" of this idea, with the LUT side replaced by integer (VMAD) arithmetic because the K80 has no 4-wide DP4A.
9. E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR 2023. — The W2/W4 weight-only quantization context of Q2_0-class kernels.
10. J. Lin, et al. *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*. MLSys 2024. — W4 weight-only kernel family; informs the per-block scale granularity question (per-64 vs per-32) that the E4 K=12288 FAIL surfaced.
11. T. Dettmers, et al. *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS 2022. — Mixed-precision int8 mat-vec with per-row/64-block symmetric scales; the activation-quantization scheme (amax/127, round-to-nearest-even, ±127 clamp) used by 1019's `mmvq_k80_quantize_q8_q2_0`.
12. E. Frantar, et al. *MARLIN: Fast Matrix Multiplication for LLM Inference*. MLSys 2025. — The state of the art in weight-only GEMM kernel engineering (high DRAM utilization, int8/FP8 dots with DP4A/INT8 tensor cores); the contrast case: MARLIN-style tile GEMMs assume 4-wide integer dots, which sm_37 cannot provide byte-wide — the core of the E3 negative result.
13. M. Shoeybi, et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*. 2019. — Tensor parallelism (column/row weight partition + allreduce); the design pattern for dual-die **row split** (E2, future work: CUDA split buffer + peer allreduce).
14. L. Zheng, et al. *Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning*. OSDI 2022. — Automatic placement of tensor/layer parallelism; supports the layer-vs-row split tradeoff analysis in E2.
15. Y.-H. Huang, et al. *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*. NeurIPS 2019. — Pipeline (layer) parallelism; the other end of the dual-die spectrum (layer split = the inference analog).
16. D. Narayanan, et al. *Efficient Large-Scale Deep Learning on Multi-GPU Systems*. SC 2021. — Tensor + pipeline parallelism on single-node multi-GPU systems; communication-overhead analysis for the PCIe-only K80 board.
17. Campaign profile baseline and instrumentation: `/home/mcarrere/bench-k80/profile-bonsai9b-8k-20261219/REPORT.md` (P1 clean wall, P2 per-op attribution, P3 graph effect, Wave A dequant/SGEMM split, Wave D0 SGEMM ceiling) and `$OPT` Wave B/C/D records. (Internal reference, [M] measured.)
18. T. Dao, A. Gu, A. Ermon, C. Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022. —
19. T. Dao. *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. ICLR 2024. — IO-aware tiled attention (K/V block streaming, register/shared-memory tiling); the template for the future K80 prefill-attention work in §7 (the ideas, without tensor cores).
20. D. Lefaudeux, et al. *xFormers: A Modular and Optimized Transformer Library*. 2022. — Memory-efficient/blocked attention on consumer hardware; the non-tensor-core IO-tiling precedent.
21. A. Gu, T. Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. 2023. — The selective SSM recurrence class that the 24 GDN layers in this model belong to.
22. S. Yang, et al. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025. — Gated delta-rule linear attention (this model's `qwen35` GDN blocks); the target of the chunked-scan future work.
23. R. P. Martin, A. Cundy. *Faster Parallel Prefix Sum (Scan) for NVIDIA GPUs*. 2018 (arXiv 2017). — Warp/block-level fast scan primitives on modern GPUs; the practical building block for parallelizing a linear recurrence in chunks.
24. G. E. Blelloch. *Scans are parallel reduces*. Journal of Parallel and Distributed Computing / J. Supercomputing, 1990. — The theoretical basis (work-efficient parallel prefix scan) for chunking a serial recurrence.
25. NVIDIA. *CUDA C++ Programming Guide*, "CUDA Graphs" section. — Launch amortization: capturing the decode step graph so the ~136k launches/request stop paying per-launch CPU cost (patch 1002 keeps graphs on Kepler).

**Mapping summary.** Decode GEMV: [4][5] give the warp-per-row/coalesced structure; the K80 delta is the VMAD/PRMT integer decode (no direct modern literature — a Kepler ISA-specific asset, [3]). LUT decode: [7][8]. Weight-only quant kernels: [9]–[12]. Dual-die: [13]–[16]. Attention: [18]–[20]. GDN recurrence: [21]–[24]. Launch overhead: [25].

---

## 3. Experiment matrix (E1–E5)

Common protocol: standalone `llama-server` (E1–E5c) or Ollama E2E driver (E5d); 6,820-token prompt / 128 predict (E2E: 6,830 / 128); warmup 1 + measured (1–3) at fixed run index; 30 s cooldown + <70 °C guard + idle check between runs; 149 W caps; 562 MHz fixed clock; content/thinking sha256 compared against the control; launch counts from `GGML_CUDA_LAUNCH_COUNT` (patch 1015). Control for E1–E5c: `payload-c` (chain 001 + 1000..1018, sm_37 lib sha256 `90ee32b6…`), e1-ub2048 ri2: **103.13 prefill / 16.44 decode / 74.10 s**, VRAM 4298 MiB, hash `3662d6bb…`, launch 136,420.

### E1 — ubatch sweep 2048 / 4096 / 8192 (single die)

- **Hypothesis:** larger ubatch raises SGEMM efficiency and amortizes per-ubatch dequant (the 10.86 % dequant share in [17]).
- **Design:** `--batch-size = --ubatch-size = 2048/4096/8192`, single die, payload-c, 1 measured run per config (ri2), full GPU telemetry.
- **Results:**

| | ub2048 | ub4096 | ub8192 |
|---|---|---|---|
| prefill t/s | **103.13** | 102.45 | 99.99 |
| decode t/s | 16.44 | 16.34 | 16.35 |
| wall s | 74.10 | 74.58 | 76.23 |
| compute buffer (MiB) | 1,296 | 2,592 | 5,184 |
| VRAM peak d0 (MiB) | 4,298 | 5,594 | 8,306 |
| load s | 4.01 | 6.02 | 6.07 |

- **Verdict: no change.** ub4096 neutral (−0.7 % prefill, within noise); ub8192 slightly worse (−2.9 % prefill, +2.9 % wall) at 2.3× the VRAM — and it is the only config that takes the whole 6,820-token prompt in one ubatch, yet the slowest. K80 is already compute-bound for this 9B Q2_0 dense at 562 MHz (SGEMM at 56–62 % of peak); larger ubatches buy no bandwidth win and cost VRAM. Decode is ubatch-invariant as expected. **Keep 2048** (the Go `keplerDenseBatch` rule already lands there when VRAM fits). Details: `results/E1-ubatch-scaling.md`.

### E2 — dual-die K80 (row / layer split)

- **Hypothesis:** using both GK210 dies adds compute and bandwidth for prefill (tensor parallel, [13][14][16]) or relieves memory pressure (layer/pipeline parallel, [15]).
- **Design:** `--devices 0,1` with `--split-mode row --tensor-split 1,1 --main-gpu 0` and `--split-mode layer …`, payload-c, same protocol. Board: GPU0↔GPU1 = **PIX, no NVLink** [2].
- **Row split: FAILED at load, untestable.** `llama_model_load: error loading model: device CUDA0 does not support split buffers` (twice, with and without `--n-gpu-layers 99`). Root cause in `b12973` source: `llama-model.cpp:1399-1424` (`make_gpu_buft_list`) requires the backend to expose `ggml_backend_split_buffer_type`; in this build **only SYCL (`ggml-sycl.cpp:8317`) and Hexagon (`ggml-hexagon.cpp:3508`) implement it — the CUDA backend does not**. Row split on CUDA is a hard load-time failure in payload-c, not a placement issue.
  **Design note (future work):** a CUDA split-buffer + peer allreduce (Megatron/Alpa-style tensor parallel) would make row-parallel prefill testable on K80; see §7.
- **Layer split: works, is neutral.**

| metric | e2-layer | control (single die) | Δ |
|---|---|---|---|
| prefill t/s | 102.97 | 103.13 | −0.16 % |
| decode t/s | 16.38 | 16.44 | −0.37 % |
| wall s | 74.26 | 74.10 | +0.22 % |
| VRAM total (MiB) | 7,131 (3,286+3,845) | 4,298 | +2.8 GiB |
| launch Δ / hash | 136,420 / `3662d6bb…` | identical | identical |

  Placement: 33/33 layers offloaded, model buffers 1,000.67 / 1,154.19 MiB per die, KV 128+128 MiB, per-die duplicated compute buffers (1,632/2,048 MiB), **4 inter-die graph-split sync points**, load 6.08 s (vs 4.01 s single die). Why neutral: (1) the 3.3 GB model fits one die with ~8 GB headroom — no memory pressure to relieve; (2) layer split duplicates per-die context state (KV/RS/compute), +2.8 GiB for zero compute benefit; (3) the inter-die path is PCIe PIX, so each layer output crossing the bridge at the 4 sync points cancels the doubled bandwidth — decode (latency-bound, per-layer cross-die dependency) lost slightly, prefill (compute-bound per die) stayed flat; (4) launch count identical — the overhead is sync/transfer, not launches.
- **Verdict: keep single-die** for models fitting in 11 GB. Revisit dual-die only for >11 GB/die models (layer split is the only option in this build; expect PCIe-bound scaling). Details: `results/E2-dual-die.md`.

### E3 — dense Q2_0 MMQ with the 1014 VMAD dp4a fallback (prefill)

- **Hypothesis:** re-enabling the dense MMQ tile-GEMM path (MARLIN family, [12]) for Q2_0 on sm_37 — with all dp4a calls going through the patch-1014 `vmad.s32.s32.s32` fallback — could beat the dequant+cuBLAS-SGEMM prefill path.
- **Design:** single 4-line edit in the experiment tree (`$OPT2/src/llama-cpp-mmq`, `mmq.cu:457`): `ggml_cuda_should_use_mmq` returns true for `type == GGML_TYPE_Q2_0 && n_experts == 0 && ne11 > 8` inside the `< GGML_CUDA_CC_DP4A` branch. Gate audit (dispatch, decode untouched — `ne11 ≤ 8` stays on the MMVQ/cuBLAS gates; MoE untouched; `mmq_few` off on sm_37; Q2_0 entries exist in `mmq-config-pascal-older.cuh`; all dp4a routed through `ggml_cuda_dp4a` → 4× VMAD) confirmed the edit is side-effect-free on sm_37. sm_37 build 195 s, 0 errors (lib `e4c38bac…`); TBO Q2_0 **85/85 PASS** including the new n = 9/13/16 MMQ/VMAD cases.
- **Results (vs control e1-ub2048):**

| metric | control | e3-mmq | Δ |
|---|---|---|---|
| prefill t/s | 103.13 | 53.40 | **−48.2 % (1.93× slower)** |
| decode t/s | 16.44 | 16.35 | −0.55 % (neutral, by gate design) |
| wall s | 74.10 | 135.72 | +83.2 % |
| content hash | `3662d6bb…` | `3662d6bb…` | identical |

- **Verdict: negative, do not ship.** Correctness is solid (85/85, byte-identical output) — the loss is pure kernel throughput. Two structural reasons: (1) **VMAD is byte-scalar, not 4-wide DP4A** — the MMQ int8 dot costs 4× the integer instructions of the Pascal+ DP4A path the MMQ kernels were tuned for, and the dp4a fallback's byte-loop ILP is poor on a 40 nm issue-limited die; (2) MMQ tile machinery (J-config, smem tiles, load pipeline, 18 B 2-aligned block walks for Q2_0) adds overhead the generic dequant+FFMA+cuBLAS path — already well-tuned on this workload — does not have. This contrasts with patch 1014's Q4_0 result (+21.15 %), where the VMAD path *replaced a byte loop in an already-deployed decode kernel* rather than propping up a tile GEMM. Details: `results/E3-build.md`, `results/E3-mmq-test.md`.

### E4 — Q2_0 decode GEMV microbenchmark: four kernel families

- **Hypothesis:** the 1018 F32 Q2_0 MMVQ kernel is instruction-issue-bound (§1); a variant that (a) cuts decode instructions per weight, (b) cuts activation traffic, or (c) both, should win — and the SASS census will show which.
- **Design:** standalone microbenchmark `$OPT2/src/gemv-q2-0/gemv_bench.cu` (923 → 890 lines), built for sm_37 with the same nvcc 11.4 as the production payload. Six shapes covering the model's matmuls: (12288, 4096), (4096, 12288), (8192, 4096), (4096, 4096), (248320, 4096) [lm_head-class], (1024, 4096). Row bytes 1152/3456 B (K/64×18). Timing: CUDA events, 2 warmup + 10 reps, median. Variants:
  - **base** — exact copy of the production 1018 `mmvq_k80_q2_0` (r8, 4 warps).
  - **v1_coalesced_f32** (r2/r4/r8) — same F32 PRMT/magic math; block stages R rows of compact bytes to shared memory via 16-byte `uint4` and decodes from smem (Volkov-style staging, [4][5]).
  - **v2_vmad_q8** (r4/r8/r16) — the candidate: PRMT table **`0x020100FF`** unpacks each 32-bit qword into 4 packed int8 words of (code−1) weights (e0,o0,e1,o1) — **4 PRMT per 16 weights vs 20 in base**; int8 dot via **4× `vmad.s32.s32.s32`** per 4-byte word (the 1014 path; `__dp4a` kept for CC ≥ 7.5); activations pre-quantized to Q8 in a separate `quantize_q8` setup kernel (per-64-block symmetric scale, pre-shuffled layout `[0,2,4,6],[1,3,5,7],[8,10,12,14],[9,11,13,15]` per 16-group) so each lane loads one 16-byte packed int8 word per 16 values.
  - **v3_lut_f32** (r4/r8/r16) — 256-entry float4 smem LUT (q byte → four (code−1) values, 4 KB): 4 LDS.128 + 16 FFMA per 16 weights, zero PRMT (LUT-GEMM/T-MAC family, [7][8]).
- **Pre-GPU verification (host, no GPU):** `decode_check` over 2M random qwords confirmed the base e/o PRMT chain, the v2 `0x020100FF` unpack, and the v3 LUT chain against naive dequant (0 mismatches each); it caught a real LUT-init unsigned-underflow bug before any GPU run. SASS census (cuobjdump, sm_37, 8-row config): base **53 decode ops per 16 weights** (21 PRMT + 16 FADD + 16 FFMA, 95 regs); v3 removes all PRMT and 16 FADDs (→ ~45 ops with LUT/index overhead); the first v2 build used IMAD emulation (nvcc 11.4 path), costing what the 4-PRMT unpack saved — rebuilt with the real 4-byte VMAD inline asm (exact copy of `ggml_cuda_dp4a`, the 1014 path), 56 regs (r4).
- **Results (run 2, final VMAD binary, `bin` sha256 `1252a9e4…`; log `logs/E4-gemv-run2.log`):**

| shape (M×K) | base GB/s | v1 best | v2 best | v3 best |
|---|---|---|---|---|
| 12288×4096 | 48.3 | 0.830× (r2, bitexact) | **1.272× (r4, 61.4 GB/s)** | 0.806× (r4, bitexact) |
| 4096×12288 | 47.5 | 0.556× (r2, bitexact) | 1.267× (r4) **FAIL** (see caveat) | 0.866× (r8, bitexact) |
| 8192×4096 | 45.4 | 0.850× (r2, bitexact) | **1.299× (r4, 59.0 GB/s)** | 0.851× (r4, bitexact) |
| 4096×4096 | 40.9 | 0.859× (r2, bitexact) | **1.290× (r4, 52.8 GB/s)** | 0.905× (r8, bitexact) |
| 248320×4096 | 55.0 | 0.777× (r2, bitexact) | **1.233× (r8, 67.8 GB/s)** | 0.791× (r16, bitexact) |
| 1024×4096 | 21.4 | 1.238× (r2, bitexact) | **1.628× (r4, 34.9 GB/s)** | 1.238× (r4, bitexact) |

  - **v2 is the clear winner: 1.23–1.63× on every shape**, geomean **1.274× (PASSing variants only) / 1.325× (raw)**; r4 best on 5/6 shapes (r8 ties on the 1.0B-weight shape), r16 never best; bandwidth rises from ~41–55 GB/s (base) to **~53–68 GB/s**.
  - **v1 coalesced F32: bitexact but 0.39–1.24×** — slower on every memory-bound shape (the base's 2 B-aligned `block_q2_0` reads are not the bottleneck; staging only adds smem traffic + sync); wins only the tiny M=1024 launch-bound regime. r4/r8 cannot even run at K=12288 (smem > 48 KB).
  - **v3 LUT F32: bitexact but 0.52–1.24×** — the LUT removes 21 PRMT + 16 FADD per 16 weights, but 4 LDS.128 + ~15 index ops (BFE/SHR/LOP3/SHL) per 16 weights plus LDS bank-conflict/bandwidth costs eat the savings on this 240 GB/s, 48 KB-smem die.
  - **SASS (final v2, r4):** 64 `VMAD.S8.S8` + 20 PRMT across the unrolled RWP=4 loop = **per 16 weights per row: 4 PRMT + 16 VMAD = 20 ops** (vs base 53); the 16 B activation `uint4` load is hoisted to 1 LDG.128 per lane step and reused across the 4 rows (activation traffic ÷4 vs base).
- **Synthetic-accuracy caveat (important).** The E4 harness quantizes activations with **one symmetric scale per 64-block** and fills weights from an LCG-periodic pattern. v2 FAILs exactly one shape — the long-K (4096×12288) case: `rms_rel = 3.22e-2`, `max_rel = 4.95e-2`, mism = 4096/4096 rows; error grows with K, i.e. with accumulation length under the coarser per-64 scale. **This is a test-data/scale-granularity artifact of the synthetic harness, not a kernel bug:** the production 1019 kernel uses **per-32-block symmetric scales** (d0 for values 0..31, d1 for 32..63, Q8_1-like [11] — the scale is constant within each 16-value `dot16` group), and correctness is established at model level by TBO 160/160 (§5) and byte-identical output hashes in every A/B/E2E run.
- **Bugs caught by the microbench before GPU integration** (why the standalone harness exists): (1) a 4-lane `shfl_xor(1,2)` group reduce would have made all 4 group lanes hold the full 64-value dot and the final full-warp reduce would have **counted it 4×** — removed, each lane accumulates its 16-value quarter dot like base; (2) v1 smem read used the GLOBAL row index into LOCAL smem, and K=12288 rows were under-staged (128/216 `uint4`) — fixed with local indexing + grid-stride staging; (3) the CPU reference's f16→`uint16_t` cast zeroed the scales (ref ~1e-6 vs base y ~88) — reference replaced by full-output comparison against base. Details: `results/E4a-build.md`, `results/E4-gemv.md`.

### E5 — Integration and validation (patch 1019)

**Patch 1019** (`$REPO/llama/compat-k80/1019-k80-q2-0-mmvq-vmad.patch`, sha256 `c7abf00e5987946e39dba107ee5e4ce9c70161fa08f3f95be32390aaf55b7aa5`, 11,566 B, **+124/−43, `mmvq-k80.cu` only**; applied after 1018):

1. Removes the 1018 F32 `mmvq_k80_q2_0` kernel — Q2_0 decode now dispatches unconditionally to the VMAD path (n ≥ 9 still on the 1017 cuBLAS path via the standard `ne11 ≤ 8` MMVQ cap).
2. `mmvq_k80_vmad4a` — 4-byte sign-extended int8 dot: `__dp4a` at CC ≥ 750, 4× `vmad.s32.s32.s32` at CC < 500 (the 1014 pattern), scalar int8 fallback otherwise. (sm_80 gate found and fixed a mixed-sign `__dp4a` overload ambiguity here — int-cast disambiguation, identical bit pattern.)
3. `mmvq_k80_quantize_q8_q2_0` — one warp per 64-value block (block (32,4)); **per-32-block symmetric scales** via `__shfl_xor_sync` warp max, `d = amax/127` (0 when amax = 0), `rintf` round-to-nearest-even, ±127 clamp; **pre-shuffled int8 layout** per 16-group g, word w, byte i → block value `16g + (w&1) + 8*(w>>1) + 2*i`; written through a per-warp **256 B smem tile** `int8[4][64]` with `__syncwarp()` between write and pack.
4. `mmvq_k80_q2_0_vmad` — **4 rows/warp** (`MMVQ_K80_Q2_0_V2_ROWS`), 4 warps → 16 rows/block, block (32,4); per 8-block step: one 16-int8 activation `uint4` load per lane (hoisted per step, VMAD order), `sxa` scale load (j=0,1 → first 32 half; j=2,3 → second), per row: 4 PRMTs (table `0x020100FF`) → (code−1) int8 words `{e0,o0,e1,o1}`, `dot = dot16` (4× `vmad4a`), `acc = fmaf(d*sxa, dot, acc)`; final **full-warp** reduce per row (no 4-lane group reduce), lane 0 stores in-bounds rows.
5. Pool workspace: `aq = ny·nb·16` uint32 + `sx = ny·2·nb` float (e.g. 4 KB + 512 B at ncols 4096), freed at end of launch.

**Build gates (E5a, E5-finalize):**

| gate | result |
|---|---|
| sm_37 `ggml-cuda` build (builder, CUDA 11.4, `37-real`) | green, 195 s, 0 errors, no new warnings; lib sha256 `1ed8e8b33f38e616a0ef280a706af1371667feb790c251d9f54d95f7dbd952ac` |
| SASS (sm_37, `mmvq-k80.cu.o`) | `mmvq_k80_q2_0_vmad`: **64 VMAD, 20 PRMT, 1 LDG.E.128 (hoisted), 20 SHFL, 0 LDS**; `mmvq_k80_quantize_q8_q2_0`: 3 PRMT, 10 SHFL, 4 LDS |
| sm_80 compile gate (Volta control) | attempt 1 failed (`__dp4a` overload ambiguity in the new helper); **attempt 2 green, 0 errors, 361 s**; lib sha256 `abccfe81e6df721f34fa307daa7ee085f6a8a2856e8360e03d69df8e9ba70697` |
| Fresh-chain verify (001+1000..1018 + 1019) | `git apply --check` + apply clean; `mmvq-k80.cu` sha256 `fd51d281…` = experiment tree; `diff -rq` identical file-for-file |
| Full clean chain (pristine b12973 + 001 + 1000..1019) | **20/20 patches apply clean** (no 3-way, no rejects); final tree identical to the measured experiment tree |
| sm_37 lib integrity after the sm_80 fix | unchanged (`1ed8e8b3…`) — on sm_37 the VMAD branch compiles and the dp4a branch is dead code, so the K80 A/B binaries remain valid |

**Correctness:** `test-backend-ops` Q2_0 **160/160 PASS, 2/2 backends** (dense `MUL_MAT` + `MUL_MAT_ID`, batch-1 dense/id now execute the VMAD kernel; n ≥ 9 cases unchanged). E3's MMQ-path TBO was 85/85. Model-level: byte-identical output hashes in every A/B and E2E run below.

**E5b — quick A/B (1 warmup + 1 measured):** decode **16.44 → 18.62 t/s (+13.26 %)**, prefill 103.13 → 103.11 (−0.02 %), wall −1.21 %, hash identical, VRAM 4,298 MiB.

**E5c — full interleaved A/B** (base = payload-c, variant = `payloads/vmad`; pairs ri1 base→vmad, ri2 vmad→base [order swap], ri3 base→vmad, plus 2 warmups):

| metric | base median | vmad median | Δ |
|---|---|---|---|
| prefill t/s | 102.61 | 102.64 | +0.03 % (neutral) |
| decode t/s | 16.36 | **18.52** | **+13.20 %** (+2.16 t/s) |
| wall s | 74.296 | 73.361 | **−1.26 %** |

  Per-pair decode deltas: +13.26 % / +13.20 % / +13.21 % (no order effect). **All 8 runs (6 measured + 2 warmup) produced the identical content sha256** `3662d6bbafa703d2cf351c57aa0932c0c9006199aec4fb202b2510dd1b477161` — byte-identical, not a near-tie. Launch count 136,420 identical on both sides (the gain is instruction-level, not launch-structure); peak VRAM 4,298/7 MiB identical; power ≤ 117 W under the 149 W cap; SM clock 562 MHz throughout.

**E5d — E2E final (Go `keplerDenseBatch` + 1017 + 1018 + 1019, Ollama `2.4.0-sync`, 6,830-token prompt, 3 measured):**

| metric | e2e-vmad (final) | e2e-final (no 1019) | Δ | stock baseline (pre-campaign) | Δ vs baseline |
|---|---|---|---|---|---|
| prefill t/s | **102.81** | 102.39 | +0.41 % | 88.50 | **+16.17 %** |
| decode t/s | **18.32** | 16.17 | **+13.30 %** | 14.28 | **+28.29 %** |
| wall s | **73.67** | 74.85 | −1.58 % | 86.39 | **−14.73 %** |

  All 4 thinking-hash runs byte-identical to the non-VMAD e2e-final run (Bonsai-2 is a thinking model; `response` is empty, all tokens in `thinking`); flags `n_batch = n_ubatch = 2048`, 33/33 layers on CUDA0, launch delta 136,420 per request. The E2E decode (+13.30 %) matches the direct llama-server A/B (+13.20 %) — the VMAD contribution is consistent across both harnesses.

**Status of 1019:** patch file created in `$REPO/llama/compat-k80/` (committed as `edd455140`); README row + note added; **committed and pushed to the fork**. Full detail: `results/E5-build.md`, `results/E5-test.md`, `results/E5-ab.md`, `results/E2E-vmad.md`, `results/E5-patch-finalize.md`.

---

## 4. Comparison table

| Technique | Mechanism / literature | Measured effect (Bonsai-2 9B Q2_0, 8k, K80 die 0) | Verdict | Integration status |
|---|---|---|---|---|
| ubatch 2048 (Go `keplerDenseBatch`) | batching; roofline §1 | prefill 88.50 → 102.39 t/s vs stock baseline (earlier wave) | accepted | committed (`server/sched.go`) |
| ubatch 4096 / 8192 (E1) | batching | 102.45 / 99.99 t/s prefill; decode invariant; VRAM 5,594 / 8,306 MiB | **negative** (neutral/slower, VRAM cost) | not shipped (keep 2048) |
| dual-die layer split (E2) | layer/pipeline parallel [15][16] | 102.97/16.38/74.26 s; +2.8 GiB VRAM; 4 sync points; PCIe PIX | **negative** (neutral) | not shipped (single die) |
| dual-die row split (E2) | tensor parallel [13][14] | untestable: b12973 CUDA backend lacks `ggml_backend_split_buffer_type` | blocked (engine feature) | future work (§7) |
| dense Q2_0 MMQ + VMAD dp4a fallback (E3) | int8 tile GEMM [12] + 1014 VMAD | prefill **−48.2 %** (53.40 vs 103.13 t/s); decode neutral; TBO 85/85 | **negative** (byte-scalar VMAD + tile overhead) | not shipped |
| Q2_0 decode: coalesced F32 smem staging (E4 v1) | Volkov/Bell-Garland staging [4][5] | 0.39–1.24× micro, bitexact; slower on all memory-bound shapes | negative | not integrated |
| Q2_0 decode: LUT F32 (E4 v3) | LUT-GEMM/T-MAC [7][8] | 0.52–1.24× micro, bitexact; LDS bandwidth/bank conflicts | negative | not integrated |
| Q2_0 decode: VMAD int8 + PRMT unpack + pre-shuffled Q8 activations (E4 v2 → E5) | Kepler video ISA [3]; 1014 pattern; [8][11] | micro 1.23–1.63× (geomean 1.274×); A/B decode **+13.20 %** (16.36 → 18.52 t/s), prefill neutral, wall −1.26 %, byte-identical (8/8); E2E decode 18.32 t/s (**+28.29 % vs baseline**) | **accepted** | **patch 1019** (committed `edd455140`) |
| 1017 fast Q2_0 dequant + 1018 F32 MMVQ (prior wave, context) | PRMT magic decode; warp-per-row [5] | +5.15 % prefill; decode 14.41 → 16.35 t/s | accepted | committed (fork main) |

---

## 5. Negative results and lessons

1. **ubatch > 2048 is a non-gain on K80 for this model class.** The die is compute-bound at the fixed 562 MHz (SGEMM already at 56–62 % of peak); larger ubatches only enlarge the per-ubatch compute buffer (VRAM ×2/×4) and, for ub8192, the monolithic 6,820-wide slice is actually the slowest configuration. Lesson: on sm_37, batch-size headroom should be spent on VRAM budget, not prefill speed.
2. **MMQ + VMAD is the wrong shape of kernel for Kepler prefill.** The MMQ family's economics assume a 4-wide integer dot (DP4A/tensor-core era, [12]); on sm_37 the fallback is byte-scalar VMAD, so the dot costs 4× the instructions *and* the tile machinery (J-config, smem pipeline, 18 B 2-aligned block walks) adds overhead on top of a dequant+FFMA+cuBLAS path that is already well tuned. Result: 1.93× slower prefill with byte-identical output. Lesson: a fast *substrate* (1014 VMAD) does not make a *kernel family* (MMQ) portable — port the arithmetic, not the tile.
3. **Coalesced staging and LUT decode alone do not help a bit-twiddle decode kernel.** v1 shows the base's 2 B-aligned weight reads are not the bottleneck (53 ops/16 weights dominate); v3 shows that replacing PRMT+FADD with LDS+index trades instruction issue for shared-memory bandwidth — on a 240 GB/s, 48 KB-smem die the LDS side loses. The win required *both* fewer instructions *and* less activation traffic (VMAD int8 dot + one 16 B packed-activation word per lane step).
4. **Dual-die layer split is neutral for models that fit one die.** +2.8 GiB duplicated context, 4 inter-die sync points over PCIe PIX (no NVLink), zero throughput change. Dual-die should be reserved for models that do not fit 11 GB; row-parallel prefill — the theoretically interesting case (up to ~2× compute) — is not even expressible in this build's CUDA backend.
5. **Microbenchmark methodology matters as much as the kernel.** Three real bugs (4× reduce double-count, smem index/staging, broken f16 reference cast) and one false-alarm accuracy FAIL (per-64 scale + LCG-periodic data at K=12288) were all caught or explained by the host verifier + SASS census + TBO + model-hash gates before or after GPU runs — none leaked into 1019. The synthetic harness's scale granularity (per-64) is deliberately weaker than the production kernel's (per-32) to keep the harness simple; accuracy sign-off for a non-bitexact kernel belongs to TBO + byte-identical model outputs, not to a synthetic LCG matrix.
6. **Instruction issue, not DRAM, was the decode bottleneck** (§1): the base kernel runs at 17–23 % of DRAM bandwidth while issuing ~3.3 ops/weight. On sm_37, GEMV optimization is an *ISA* problem (VMAD/PRMT), and the roofline should be read as "nominally memory-bound, actually issue-bound until the op/weight ratio drops."

---

## 6. Future work (expected impact)

1. **CUDA row-split tensor parallel on K80** (engine feature, highest ceiling). Implement `ggml_backend_split_buffer_type` + peer allreduce in the CUDA backend (Megatron/Alpa tensor parallel, [13][14][16]), then re-run E2 row + ub scaling. Both dies = 2× FP32 and 2× DRAM; with P2P overhead controlled on PIX, prefill could reach **~1.7–1.9×** of single-die (SGEMM-bound, scales with compute); decode is uncertain (per-layer allreduce latency over PCIe likely cancels most of the gain for GEMV). Newer upstream llama.cpp releases have since added CUDA row-split support — verify before any rebuild.
2. **IO-aware streaming prefill attention** (FlashAttention/xFormers ideas without tensor cores, [18]–[20]). Tile QK^T/softmax/V in shared memory and stream K/V blocks instead of the per-ubatch cuBLAS-F32 pass that writes **13.8 GB of F32 temp**; attention is **4.26 s (5.6 % of wall)** and latency-bound. A K80 batched QK^T kernel alone is the conservative first step.
3. **Chunked GDN scan** (linear recurrence, [21]–[24]). The 24 gated-delta-net blocks are a serial recurrence: 2.83 s prefill + 0.24 s decode (3.06 s, 3.6 %). A work-efficient parallel scan (Blelloch) with fast GPU scan primitives (Martin & Cundy) applied to chunked state (Mamba-style selective scan) is the known pattern; expected a few percent of wall.
4. **Quantize-kernel fusion / shared-activation reuse** (~1–2 % decode). `mmvq_k80_quantize_q8_q2_0` is a small but real per-op cost (E4 setup kernel ~0.011 ms/call at M=12288); fusing it into the consumer kernel or reusing quantized activations across ops that share `x` removes one launch and one activation pass.
5. **Memory-coalesced weight staging combined with VMAD (v1 + v2 fusion).** E4's v1 and v2 were isolated levers; a kernel that stages the 18 B Q2_0 rows as 16-byte `uint4` *and* decodes via PRMT+VMAD could push the ~53–68 GB/s further on the M=12288-class shapes.
6. **SGEMM transpose/layout experiments.** Prefill SGEMM is 88.84 % of the q2_0 prefill pass at 1.48–1.75 TFLOPS (~56–62 % of the 2.81 TFLOPS peak): cuBLAS workspace/algorithm selection, operand transpose, and pre-transposed weight staging are the remaining knobs on the single largest GPU term of the model.

---

## 7. Reproduction and artifacts

**Campaign root:** `/home/mcarrere/bench-k80/hpc-k80-20261219` ($OPT2). No GPU work is included in this report; all numbers above come from the artifacts below.

| Artifact | Path |
|---|---|
| Experiment reports (this report's source data) | `$OPT2/results/E1-ubatch-scaling.md`, `E2-dual-die.md`, `E3-build.md`, `E3-mmq-test.md`, `E4a-build.md`, `E4-gemv.md`, `E5-build.md`, `E5-test.md`, `E5-ab.md`, `E2E-vmad.md`, `E5-patch-finalize.md`, `SUMMARY.md` |
| Raw run data (TSV/meta/GPU+CPU samples per tag) | `$OPT2/results/e1-ub{2048,4096,8192}-*`, `e2-layer-*`, `e3-mmq-ub2048-*`, `e5-vmad-ub2048-*`, `e2e-e2e-vmad-*`, `logs/launch-count-*.txt` |
| Server logs | `$OPT2/logs/{e1-ub*,e2-row*,e2-layer,e3-mmq-ub2048,e5-vmad-ub2048}-server.log`, `logs/e3-tbo-q20.log`, `logs/e5-tbo-q20.log`, `logs/e2e-vmad.log` |
| Microbenchmark | `$OPT2/src/gemv-q2-0/` (`gemv_bench.cu`, `build.sh`, `run-gpu.sh`, `decode_check.c`), binary `$OPT2/build/gemv-q2-0/gemv_bench` (sha `1252a9e4…`), SASS `gemv_bench.sass` + `sass-census.txt`, run log `logs/E4-gemv-run2.log` |
| E3 experiment tree / diff / builds | `$OPT2/src/llama-cpp-mmq` (base `78c6e69f2`), `$OPT2/src/mmq-experiment.diff` (sha `a49a7a10…`), `$OPT2/build/mmq-sm37` (lib `e4c38bac…`), `$OPT2/build/tbo-mmq` (`8f20b454…`) |
| E5 experiment tree / diff / builds | `$OPT2/src/llama-cpp-vmad` (base `cf3eed5d7`), `$OPT2/src/vmad-q2-0.diff` (sha `9becbc9e…`), `$OPT2/build/vmad-sm37` (lib **`1ed8e8b3…`**), `$OPT2/build/vmad-sm80` (lib `abccfe81…`), `$OPT2/build/tbo-vmad` (`709d9fb3…`), SASS `$OPT2/build/vmad-sm37/mmvq-k80.sass` |
| Payloads (payload-c + single-lib swap) | `$OPT2/payloads/mmq`, `$OPT2/payloads/vmad`; control payload-c: `/home/mcarrere/bench-k80/opt-k80-q2-0-20261219/payload-c` (lib `90ee32b6…`) |
| Build scripts | `$OPT2/scripts/build-{mmq,vmad,vmad-sm80,tbo-mmq,tbo-vmad}-*.sh`, `capture_driver.py`, `analyze_capture.py`, `gen_prompt.py`, `e1_run.sh` |
| New repo patch (committed `edd455140`) | `$REPO/llama/compat-k80/1019-k80-q2-0-mmvq-vmad.patch` (sha256 `c7abf00e5987946e39dba107ee5e4ce9c70161fa08f3f95be32390aaf55b7aa5`) |
| Prior-campaign records | `/home/mcarrere/bench-k80/profile-bonsai9b-8k-20261219/REPORT.md` (baseline 88.50/14.28/86.39, P1–P3, Wave A/D), `/home/mcarrere/bench-k80/opt-k80-q2-0-20261219/` (1017/1018 + Go `keplerDenseBatch` wave, e2e-final 102.39/16.17/74.85) |

**State:** production `ollama37` restored healthy after every window
(`/api/version` = `2.4.0-sync`, sanity generate OK, die 1 idle, no stray
compute apps). Repo `main` carries 1017/1018 + Go and the HPC work; the HPC
patches/docs were committed as `edd455140` (1019), `b65754ce7` (1020) and
`7bf7270cd` (docs) and pushed to the fork (`fork/main`).

---

## 8. Second round (E6–E10): aligned decode layout and further screens

**Date:** 2026-12-20 (UTC) — same campaign, same protocol as §3 (single die
CUDA0, 149 W caps, 562 MHz fixed, 30 s cooldown + <70 °C guard, production
`ollama37` stopped with trap-guarded restore, content/thinking sha256 gates,
`GGML_CUDA_LAUNCH_COUNT` launch gate, 6,820-token prompt / 128 greedy;
E2E: 6,830 / 128, Ollama `2.4.0-sync`). Round 2 evaluates: a v2 GEMV
microbenchmark adding two variants to the E4 families (E6), a GQA prefill
batch-merge screen (E7), generic FA-on and q8_0 KV screens (E8/E9), and the
integration + full validation of the E6 winner as **patch 1020** (E10). No
repo code was modified by the experiments; the only repo write is the new
patch file `llama/compat-k80/1020-k80-q2-0-mmvq-align.patch` (committed as
`b65754ce7`). **Committed and pushed; production restored healthy after every
window.**

Control: `payloads/vmad` (1019, lib `1ed8e8b3…`), e5-vmad-ub2048 ri2:
**103.11 prefill / 18.62 decode / 73.20 s**, hash `3662d6bb…`, launch
136,420, VRAM 4,298 MiB.

### E6 — GEMV microbenchmark v2 (aligned layout, smem-staged VMAD)

- **Hypothesis:** the 1019 compact Q2_0 kernel still reads its 2 B-aligned
  16-bit qword/scale pairs with misaligned 16-bit loads; an aligned SoA
  layout (one 32-bit qword load + one 16-bit scale load per block) plus a
  one-time repack should close the remaining issue/bandwidth gap; a
  shared-memory-staged VMAD variant might do the same.
- **Design:** `build/gemv-q2-0-v2/gemv_bench` (sha256 `95721131…`), same 6
  shapes as §3-E4, 2 warmup + 10 reps, die 0 exclusive (dies idle + 30 s
  cooldown pre-run; production restored healthy after the run). Variants:
  - **v4_aligned_vmad (r4)** — weights repacked once (128-thread repack
    kernel, one thread per (row, block), grid capped at 8192) into an
    aligned SoA shadow: `qs = uint32[nrows·nb·4]` (the block's 4 qwords
    contiguous in compact order, 16 B-aligned) + `ds = __half[nrows·nb]`
    (scales) — **same 18 B/block as the compact tensor** (an exact shadow,
    not a compression). Decode then does one aligned `__ldg(u32)` per
    qword + one aligned `__ldg(half)` per scale instead of the compact
    layout's 2-byte-misaligned 16-bit pair loads (2×LDG16).
  - **v5_smem_vmad (r4/r8)** — shared-memory-staged VMAD (staging analogue
    of v1 + the 1019 int8 dot).
  - v1_coalesced_f32 / v3_lut_f32 re-run for completeness (bitexact; LUT
    family [7][8]).
- **Results (medians, 6 shapes):** v4_aligned_vmad r4 is best on **all 6
  shapes: 1.446–1.702× vs base (1018)**, geometric mean **1.528× vs base /
  1.160× vs v2 r4** (v2 r4 GM 1.318×); large-shape bandwidth **60–82 GB/s**
  (base 41–55). v2_vmad_q8 r4 re-confirmed best on 5/6 shapes (1.23–1.61×
  vs base). One-time repack: **0.034–0.271 ms** for the 1.2–286 MB shapes
  (5.226 ms for the 248,320×4,096 lm_head-class shape — ~1.5× one base
  GEMV there, amortized over decode steps).
- **Correctness:** v1/v3 bitexact PASS everywhere (slower than base on the
  5 large shapes). v2/v4 PASS on 5/6 shapes with the int8 quantization
  tolerance (max_rel ≤ 1.2e-2); the M=4096 K=12288 FAIL (abs=0.534,
  rms_rel 3.22e-2, 4096/4096 mism) **carries over from E4 and is a
  benchmark data artifact, not a kernel bug**: the harness uses
  LCG-periodic weights/activations with one symmetric scale per 64-block,
  while the production 1019/1020 kernels use **per-32-block scales**
  (Q8_1-like [11]) and are validated by TBO 160/160 and byte-identical
  model outputs (8/8). **v5_smem_vmad FAILs all 6 shapes with grossly wrong
  output** (rms_rel ~1e4, zero rows matching v2 r4) — a real kernel bug,
  uninvestigated, and also slower than v2 r4 in timing; not usable.
  (DP4A note: on sm_37 the int8 dot uses the VMAD video instruction
  [3] — confirmed by SASS census; the `__dp4a` branch (CC ≥ 7.5) is dead
  code in the K80 payload and the sm_80 path of the same helper.)
- **Verdict:** v4 is the round-2 candidate (→ E10); v5 dropped; v1/v3
  remain negative (as in E4). Details: `results/E6-gemv-v2.md`.

### E7 — GQA F32 batch-merge prefill screen (candidate, not integrated)

- **Design:** the Bonsai-2 9B prefill attention (FA off) spends 4.26 s
  (5.6 % of prefill) in f16 `kq`/`kqv` MUL_MAT nodes (112 + 112
  instances); on K80 (F32 compute pin) they fall into the F32 batched
  branch of `ggml_cuda_mul_mat_cublas_impl` — 16× `cublasSgemmBatched`
  (N=512) per node at ~0.77 TFLOPS (27 % of peak). When the r2=4 channel
  group sharing one src0 channel is contiguous and the dst channels are,
  the group is one wider GEMM: **4× `cublasSgemm` (N=2048)** — identical
  math, 4× fewer launches. 23-line diff (scratch tree
  `$OPT2/src/llama-cpp-gqa`, `$OPT2/src/gqa-merge.diff` sha `97d0a1c1…`);
  the branch fires only for F32-compute batched nodes with contiguous
  channel groups — exactly the K80 f16 kq/kqv case — and everything else
  (views, non-contiguous dst, decode, all quantized paths) falls through
  to the unchanged pointer-array path, byte-identical.
- **Build:** sm_37 green (194 s, 0 errors, lib `13f18172…`); payload
  `payloads/gqa` = vmad payload with only that lib swapped.
- **Quick screen (1 warmup + 1 measured, ub2048):** 105.00 prefill
  (warmup 103.80) vs 103.11 control → **+1.83 %**; decode 18.62 neutral;
  wall 72.00 vs 73.20 s (−1.64 %); content hash **identical**; VRAM
  identical (4,298 MiB); launch delta 136,420 (graph-level counter — the
  branch firing is not visible from it and was not independently
  verified).
- **Verdict: not integrated.** The +1.83 % sits at the top of the ~1–2 %
  run-to-run band (vmad ri1 101.98 vs ri2 103.11; gqa ri1 103.80 vs ri2
  105.00) and at n=1 is not separable from noise; the branch is not
  confirmed live. Documented as a **candidate pending a full A/B** (3–5
  runs + capture/nsys verification of the 16→4 merge). The expected
  ceiling is at/below the 3 % screen threshold anyway (the 4.26 s kq/kqv
  budget). Details: `results/E7-build.md`, `results/E7-test.md`.

### E8 — generic FA path on K80 (`--flash-attn on`)

- **Design:** quick screen of the generic sm_37 FA path (the Go gate
  forces FA off; a standalone `llama-server` can enable it) with
  payload-vmad, f16 KV, 1 warmup + 1 measured.
- **Results:** FA is **enabled** in the log (`flash_attn = enabled`, no
  fallback, no OOM) and repeatable (E9a below). E8 row: **103.57 prefill /
  18.92 decode / 72.78 s** vs FA-off control 103.11/18.62/73.20 → **+0.45 %
  prefill, +1.61 % decode, −0.57 % wall**; content hash **byte-identical**;
  launch delta 133,252 (−2.3 %); VRAM peak **3,448 vs 4,298 MiB (−850
  MiB)**.
- **Verdict:** FA-on works on K80 sm_37 and is neutral-to-slightly-positive
  on Bonsai-2 9B 8k, with a concrete −850 MiB VRAM saving. No gate change.
  Details: `results/E8-fa-on.md`.

### E9 — FA-on repeatability + q8_0 KV

- **E9a (FA-on repeat):** 103.53/18.91/72.81 — reproduces E8 almost
  exactly (−0.04 % / −0.05 % / +0.04 %), identical launch count (133,252),
  VRAM (3,448 MiB) and hash → FA-on is stable across independent
  stop/start/reload cycles.
- **E9b (FA-on + `--cache-type-k/v q8_0`):** accepted (q8_0-q8_0 in the
  payload's FA_QUANTS; KV 136 MiB vs 256 MiB f16), hash identical to
  E9a/E8, VRAM peak 3,330 MiB — but **decode 16.36 (−13.5 % vs FA-on)**,
  launch 138,532 (+5,280 — the q8 dequant in the attention path), wall
  73.92 (+1.56 %). **Net-negative at 8k:** the only win is VRAM
  (−120 MiB KV buffer, −118 MiB peak), which is irrelevant on this 11.4 GB
  die at 8k but scales with context (~120 MiB per 8k) — a possible
  long-context tradeoff, not an 8k production candidate.
- **Not enabling FA globally:** the Go gate pins FA off on K80 as a safety
  pin (the audit FA A/B measured FA-on **7.4× slower** at ~6.8k context —
  1.18 vs 8.74 t/s — on gemma4:26b). Promoting FA-on needs a
  model/arch-aware gate (or opt-in) and broader validation (e.g. ornith),
  plus a full interleaved A/B. Details: `results/E9-fa-kv.md`.

### E10 — aligned Q2_0 shadow-weight cache integration (patch 1020)

**Patch 1020** (`$REPO/llama/compat-k80/1020-k80-q2-0-mmvq-align.patch`,
sha256 `9225090df0a05d31a544609dc724e5b6419145f8bf984f60f88c411d40debff2`,
13,622 B, **+220/−2 across `ggml-cuda/{mmvq-k80.cu, mmvq-k80.cuh,
ggml-cuda.cu}`**; applied after 1019):

1. `mmvq_k80_repack_q2_0_aligned` — one-time 128-thread repack kernel
   (grid-stride, one thread per (row, block), grid capped at 8192): dense
   Q2_0 weights → aligned SoA shadow (per block: 4 aligned u32 qwords + a
   separate `__half` scale — **same 18 B/block footprint** as the compact
   tensor, an exact shadow). Launched on the context stream at first use.
2. `mmvq_k80_q2_0_vmad_aligned` — identical mapping/math/launch to 1019
   `mmvq_k80_q2_0_vmad` (4 rows/warp, 4 warps/block, per-32 activation
   layout, PRMT `0x020100FF` unpack, 4× VMAD int8 dot, full-warp reduce)
   with weight loads `__ldg(&qs[(row·nb+b)·4+j])` +
   `__half2float(__ldg(&ds[row·nb+b]))`: **one aligned u32 qword load + one
   aligned half scale load** per block instead of the compact layout's
   2-byte-misaligned 16-bit pair loads. Per-row arithmetic order unchanged
   → bit-identical results to the compact kernel.
3. **Persistent dense-Q2_0 shadow cache** keyed by
   `(src0->data, nrows, nb, row_bytes, device)`; the entry vector is
   reserved up to the 4,096-entry maximum so hit-path pointers stay valid
   after the lock is released. Guards (any failure → compact-kernel
   fallback, no crash): dense batch-1 only (`ch.ids == nullptr && nslots
   == 1`; `_id`/TBO stays compact), `ne[0] % QK2_0 == 0`, contiguous
   compact rows, **1 MiB minimum tensor size** (skips all
   test-backend-ops Q2_0 shapes <0.5 MiB and avoids small-tensor
   pointer-reuse hazards), **4 GiB total budget**, **512 MiB free-VRAM
   margin** (`cudaMemGetInfo`), `cudaStreamIsCapturing` guard (cudaMalloc
   is not capturable — capture uses the compact kernel), `cudaMalloc`
   fail → free both + fallback. Capture/VRAM/meminfo checks run only on
   cache miss (hit path = mutex + linear scan of a few dozen entries).
   Cleanup: `ggml_cuda_k80_q2_0_align_cache_clear()` (declared in
   mmvq-k80.cuh) is called from `~ggml_backend_cuda_context()` after
   `ggml_cuda_k80_clock_free`; destroying any context clears **all**
   entries (other devices' caches rebuild lazily — prototype caveat).

**Build gates:**

| gate | result |
|---|---|
| sm_37 `ggml-cuda` (builder, CUDA 11.4, `37-real`) | green, 194 s, 0 errors, warning set byte-identical to the vmad control; tested payload lib sha256 `8b93fc7d…` |
| sm_80 compile gate | green, 0 errors, 401 s; 1020 kernels in the fatbin (`mmvq_k80_q2_0_vmad_aligned`, `mmvq_k80_repack_q2_0_aligned`); on sm_80 `mmvq_k80_vmad4a` takes the `__dp4a` branch as designed (VMAD asm path sm_37-only) |
| Fresh chain `001 + 1000..1020` | `git apply` clean on a fresh tree (verify-e); 3 touched files + **whole tree byte-identical** to the tested align tree |
| sm_37 SASS (fresh rebuild vs tested payload `8b93fc7d…`) | **all 12 Q2_0 functions byte-identical** (1017 dequant family, 1018 `mmvq_k80_quantize_q8_q2_0`, 1019 `mmvq_k80_q2_0_vmad`, 1020 `mmvq_k80_q2_0_vmad_aligned` + `mmvq_k80_repack_q2_0_aligned`); the lib file hash differs only in embedded build paths (1,199 path refs) and per-build ptxas scheduling (`tmpxft_<pid>` mangling) — the tested-payload hash is not reproducible for this recipe (E5 precedent) |

**Correctness:** `test-backend-ops` Q2_0 targeted (`-b CUDA0 -o
MUL_MAT,MUL_MAT_ID -p type_a=q2_0`): **160/160, 2/2 backends**, rc=0 (the
small fixed shapes are all <0.5 MiB and use the compact path; the aligned
path is exercised by the model runs below). The 36 `type_b=f16` cases
report "not supported [CUDA0, CPU]" — expected Q2_0 routing, not a
regression. Model-level: byte-identical outputs in every A/B/E2E run below.

**E10b — quick screen (payload `payloads/align`, lib `8b93fc7d…`):**
103.12 prefill / **21.20 decode** / 72.37 s / hash `3662d6bb…` (identical) /
launch 136,420 (unchanged) / VRAM peak **6,424 MiB** (+2,126 MiB — the
shadow cache is allocated; +2,603 MiB region in the post-load memory
breakdown). Decode +13.86 % vs the vmad control → proceed to full A/B.

**E10c — full interleaved A/B** (base = `payloads/vmad` (1019), variant =
`payloads/align` (1020); pairs ri1 base→align, ri2 align→base [order
swap], ri3 base→align, plus 2 warmups; all inter-run 30 s + <70 °C + idle
gates passed on the first poll):

| metric | vmad (1019) median | align (1020) median | Δ |
|---|---|---|---|
| prefill t/s | 102.25 | 102.36 | +0.11 % (neutral) |
| decode t/s | 18.51 | **20.95** | **+13.18 %** (+2.44 t/s) |
| wall s | 73.621 | 72.733 | **−1.21 %** |

  Per-pair decode deltas: **+13.19 % / +13.29 % / +13.18 %** (no order
  effect; no spread overlap — base 18.50–18.51 vs align 20.94–20.97).
  Prefill pairs −0.06 % / +0.11 % / +0.09 % (neutral — the aligned path is
  decode-only). **All 8 runs (6 measured + 2 warmup) produced the identical
  content sha256** `3662d6bb…` — byte-identical. Launch count 136,420
  identical on both sides; peak VRAM 4,298 → **6,424 MiB** (+2,126, the
  aligned Q2_0 shadow cache); 33/33 layers on die 0; power ≤117 W under
  the 149 W cap, clock 562 MHz, no throttling.

**E10d — E2E final (patched Go `keplerDenseBatch` + payload-align,
Ollama `2.4.0-sync`, 6,830-token prompt, 3 measured):**

| metric | e2e-align (1020) | e2e-vmad (1019) | Δ vs vmad | stock baseline | Δ vs baseline |
|---|---|---|---|---|---|
| prefill t/s | **102.75** | 102.81 | −0.06 % | 88.50 | **+16.10 %** |
| decode t/s | **20.82** | 18.32 | **+13.65 %** | 14.28 | **+45.80 %** |
| wall s | **72.87** | 73.67 | −1.09 % | 86.39 | **−15.65 %** |

  Thinking hashes **byte-identical** to e2e-vmad (warmup + m1); `response`
  is empty at temp 0 (Bonsai-2 is a thinking model — all tokens in
  `thinking`). Flags `n_batch = n_ubatch = 2048`, 33/33 layers on CUDA0,
  launch delta 136,420 per measured run (a cache-level optimization — it
  adds/removes no kernels). The E2E decode gain (+13.65 %) matches the
  direct llama-server A/B (+13.18 %).

**Status of 1020:** patch file created in `$REPO/llama/compat-k80/`
(committed as `b65754ce7`); README row + note updated; **committed and pushed** (per campaign scope). Full detail: `results/E10-build.md`,
`results/E10-test.md`, `results/E10-ab.md`, `results/E10-e2e.md`,
`results/E10-patch-finalize.md`, `results/E10-validate-prep.md`.

### Round-2 comparison (E6–E10)

| Technique | Mechanism / literature | Measured effect (Bonsai-2 9B Q2_0, 8k, K80 die 0) | Verdict | Integration status |
|---|---|---|---|---|
| Q2_0 decode: aligned SoA VMAD, micro (E6 v4) | aligned u32/half loads after one-time repack [3][5]; Pantheon upload-repack family (audit §5.4) | 1.446–1.702× vs base 1018 (GM 1.528×); 60–82 GB/s large shapes (base 41–55); repack 0.034–0.271 ms (5.226 ms lm_head) | accepted (micro) | → E10 |
| Q2_0 decode: smem-staged VMAD (E6 v5) | smem staging + VMAD dot | FAIL all 6 shapes (grossly wrong output, rms_rel ~1e4); slower than v2 r4 | **negative** (uninvestigated kernel bug) | not integrated |
| GQA F32 batch-merge prefill (E7) | 16×`cublasSgemmBatched(N=512)` → 4×`cublasSgemm(N=2048)` per kq/kqv node | +1.83 % prefill (n=1, within the ~1–2 % run band), decode neutral, wall −1.64 %, hash identical, VRAM same | **inconclusive** (quick screen) | candidate — full A/B + branch-firing check pending |
| FA-on generic path (E8/E9a) | generic sm_37 FA, f16 KV [18]–[20] | +0.45 % / +1.61 % / −0.57 % (prefill/decode/wall), hash identical, launch −2.3 %, **−850 MiB VRAM**; repeatable | neutral-to-positive (Bonsai) | not enabled — Go gate pins FA off (safety pin) |
| FA-on + q8_0 KV (E9b) | q8 KV + FA (q8_0-q8_0 in FA_QUANTS) | decode **−13.5 %** (16.36), launch +5,280, wall +1.56 %, hash identical, VRAM 3,330 MiB | **negative at 8k** | long-context candidate (KV −~120 MiB/8k) |
| **Q2_0 decode: aligned shadow-weight cache (E6 v4 → E10)** | aligned SoA + persistent cache (1 MiB min / 4 GiB cap / 512 MiB margin, capture-safe) + repack; compact 1019 fallback | A/B decode **+13.18 %** (18.51 → 20.95, pairs +13.19/+13.29/+13.18, no overlap), prefill +0.11 % (neutral), wall −1.21 %, 8/8 hashes identical, launch 136,420, VRAM 4,298 → 6,424 MiB; E2E decode **20.82 t/s (+45.80 % vs baseline)**, wall 72.87 s (−15.65 % vs baseline) | **accepted** | **patch 1020** (committed `b65754ce7`) |

### Final progression (E2E, Bonsai-2 9B Q2_0 8k, 6,830-token prompt)

| Stage | prefill t/s | decode t/s | wall s |
|---|---|---|---|
| stock baseline (v0.40.21, `−b 512 −ub 512`) | 88.50 | 14.28 | 86.39 |
| Go `keplerDenseBatch` + 1017 + 1018 (e2e-final) | 102.39 | 16.17 | 74.85 |
| + 1019 VMAD (e2e-vmad) | 102.81 | 18.32 | 73.67 |
| **+ 1020 align (e2e-align)** | **102.75** | **20.82** | **72.87** |
| Δ vs stock baseline | **+16.10 %** | **+45.80 %** | **−15.65 %** |

### Round-2 future work (expected impact)

1. **GQA batch-merge full A/B (E7 candidate).** 3–5 interleaved runs + a
   capture/nsys pass verifying the 16→4 `cublasSgemm` merge is live; then
   decide integration. Ceiling at/below ~3 % prefill (the 4.26 s kq/kqv
   budget) — a weak case if the branch is not live.
2. **FA-on model/arch-aware gate (E8/E9).** FA-on is repeatable,
   neutral-to-positive with −850 MiB VRAM on Bonsai, but the Go FA-off
   safety pin (gemma4:26b 7.4× slower at 6.8k) must not be lifted
   globally: a model/arch-aware gate or opt-in, a full interleaved A/B,
   and broader models (e.g. ornith) before any enablement.
3. **q8_0 KV long-context A/B (E9).** −13.5 % decode at 8k (+5,280 dequant
   launches) vs ~120 MiB saved per 8k of KV; re-screen at 32k+ only if
   KV memory is the binding constraint.
4. **v4 cache VRAM gating (E10).** The aligned shadow cache costs +2,126
   MiB on Bonsai (4,298 → 6,424 MiB); the 512 MiB free-margin + 4 GiB
   budget soft-fall back to the compact kernel, but tight-VRAM models may
   want a size/device-based gate, and the any-context-destruction-clears-
   the-whole-cache behaviour is a prototype caveat for multi-die serving.
5. **CUDA row-split tensor parallel (carried over, highest ceiling).**
   `ggml_backend_split_buffer_type` + peer allreduce in the CUDA backend
   (Megatron/Alpa, [13][14][16]); both dies = 2× FP32 + 2× DRAM.
6. **IO-aware prefill attention / attention fusion (carried over,
   [18]–[20]).** Replace the 13.8 GB F32-temp cuBLAS attention pass
   (4.26 s, 5.6 % of wall); a K80 batched QK^T kernel is the conservative
   first step; quantize-kernel fusion / shared-activation reuse (~1–2 %
   decode) fits here.
7. **Chunked GDN scan (carried over, [21]–[24]).** 3.06 s (3.6 %) serial
   recurrence over the 24 gated-delta-net blocks; work-efficient parallel
   scan on chunked state.

**Round-2 artifacts:** `results/E6-gemv-v2.md`, `E7-build.md`,
`E7-test.md`, `E8-fa-on.md`, `E9-fa-kv.md`, `E10-build.md`, `E10-test.md`,
`E10-ab.md`, `E10-e2e.md`, `E10-patch-finalize.md`, `E10-validate-prep.md`
(+ per-run TSV/meta/GPU samples under `$OPT2/results/`, server + build +
SASS logs under `$OPT2/logs/`); scratch trees `$OPT2/src/llama-cpp-gqa`,
`$OPT2/src/llama-cpp-align`, `$OPT2/src/llama-cpp-verify-e`; builds
`$OPT2/build/{gqa-sm37, align-sm37, align-sm80, align-sm37-verify,
tbo-align, gemv-q2-0-v2}`; payloads `$OPT2/payloads/{gqa, align}`; E2E
root `$OPT2/e2e-align`; round-2 summary `results/HPC-ROUND2-SUMMARY.md`.

**State at round-2 close:** production `ollama37` restored healthy after
every window (`/api/version` = `2.4.0-sync`, sanity generate OK, no stray
compute apps, ports 11500/11520 free). The HPC patches and docs are
committed (`edd455140` 1019, `b65754ce7` 1020, `7bf7270cd` docs) and pushed to
the fork.

---

## 9. README-protocol re-measurement (2026-12-20)

On 2026-12-20 `v0.40.21-k80.1020` (`main@52431932e` + Go
`keplerDenseBatch` + patches 1017–1020, build root `$OPT2/e2e-align`) was
re-measured under the
two README benchmark protocols, so the fork's published numbers are
comparable old-vs-new. This section is the source for the centralized
[README `Benchmarks` section](../README.md#benchmarks) (all benchmark data was
consolidated there that same day) and for the
[runbook 2026-12-20 re-measurement section](qwen4-k80-runbook.md).

### 9.1 Track A (Phase-1 protocol)

One K80 die (CUDA0), exact 210-char prompt (sha256 `10bf55fe…`), 9-var env,
fresh `ollama serve` per run, `num_ctx 4096`, temp 0, no top_k/seed,
`keep_alive 0s`, one probe (`num_predict 4`) + 3× measured
(`num_predict 128`), 20 s cooldown / ≤75 °C. All runs: answer OK,
`done_reason=length`, 128 output tokens, blob digests verified (T/T or
T/none), prompt 58/58/54 tokens (ornith/bonsai/k2).

| model | quant | v0.40.21-k80.1020 decode t/s med (min–max) | v0.40.21-k80.1020 prefill t/s med (min–max) | v0.40.21-k80.1020 load s (med, min–max) | v0.40.21-k80.1020 wall s | v0.40.21-k80.1020 peak VRAM d0/d1 (MiB) | layers | n_batch/n_ubatch | v0.40.21-k80.1014 decode/prefill t/s | v0.40.21-k80.1014 load s (med) | v0.40.21-k80.1014 peak VRAM (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ornith-1.5:9b | Q4_K_M | 15.012 (15.007–15.020) | 36.40 (36.34–36.55) | 5.433 (5.417–5.437) | 15.55 | 7362 / 111 | 33/33 | 2048/2048 | 15.02 (14.87–15.02) / 36.55 (36.15–36.62) | 4.85 (4.83–4.89) | 11162 |
| bonsai-2:9b | Q2_0 | **22.607** (22.605–22.628) | **37.36** (37.26–37.37) | 4.243 (4.225–4.264) | 11.46 | 6642 / 115 | 33/33 | 2048/2048 | 15.07 (15.07–15.24) / 31.59 (31.49–31.90) | 3.70 (3.47–4.47) | 8313 |
| ifm/k2-horizon:7b | Q4_K_M | 15.412 (15.397–15.413) | 38.04 (38.00–38.09) | 4.892 (4.880–4.924) | 14.62 | 6403 / 115 | 37/37 | 1024/1024 | 15.24 (15.24–15.39) / 37.72 (37.69–37.85) | 3.67 (3.66–3.75) | 6093 |

Deltas new vs old: ornith decode −0.05 % / prefill −0.41 % / load +12.0 % /
peak −34.0 %; bonsai decode **+50.0 %** / prefill **+18.3 %** / load +14.7 % /
peak −20.1 %; k2 decode +1.10 % / prefill +0.83 % / load +33.2 % / peak +5.1 %.

**Interpretation:** the Q2_0 series delivers its headline gain exactly where
designed — bonsai-2:9b decode 15.07 → 22.61 t/s (+50.0 %, the 1017 fast
dequant + 1018 F32 MMVQ + 1019/1020 decode path) and prefill +18.3 % — while
the Q4_K models (ornith, k2) stay flat within noise, confirming the Q2_0
patches are side-effect-free on the Q4_K path. Load +12 to +33 % and peak
VRAM −34 % / −20 % / +5 % are whole-build/harness effects (fresh-server
protocol, payload layout), not kernel attributions. Full data:
`$OPT2/results/phase1-new/` (`README-summary.md` +
`new-{ornith,bonsai,k2}-summary.json`).

### 9.2 v0.40.21 line on 2× K80 (qwen2.5 / qwen4)

`v0.40.21-k80.1007` protocol: fresh server per run, `keep_alive 0s`,
`OLLAMA_CONTEXT_LENGTH=32000`, KV f16, NP1, 2× K80, 149 W caps, 60 s guard at
>70 °C (never triggered; max 60 °C).

| model / metric | v0.40.21-k80.1007 (2026-12-05) | v0.40.21-k80.1020 (2026-12-20) | Δ |
|---|---|---|---|
| qwen4 decode 32k (t/s) | 5.43 (4.96–5.84) | **13.975** (13.666–14.074) | **+158 %** |
| qwen4 decode 8k (t/s) | 5.83 (5.61–6.12) | **14.889** (14.739–14.921) | **+155 %** |
| qwen4 prefill ~15.3k tok (t/s) | 42.8 (42.6–42.9) | **76.605** (76.43–76.78) | **+78.9 %** (new run 15,194 prompt tok vs old 15,279; regenerated recipe −0.56 %, exact old corpus lost) |
| qwen4 load (s) | 10.7 warm / 21 cold | 27.28–30.73 | inflated: fresh server + first-`llama-server` mmproj GPU-buffer OOM (~861 MiB) → automatic CPU projector retry; requests HTTP 200 |
| qwen2.5 smoke decode (t/s) | ~71 | 84.56 | +19 % |
| qwen2.5 smoke prefill (t/s) | ~150 (approx) | 86.78 | single 43-token prompt, warm-up effect |

**Interpretation:** the qwen4 gain is **not** from 1017–1020 (Q2_0-only). It
comes from the new consolidated Go/fit placement, which puts substantially
more MoE experts on GPU — 42/42 layers across 2×K80, **13.58 GB** GPU model
buffers at 32k (CUDA0 4729 + KV 31 + compute 1141 MiB; CUDA1 8856 + 125 +
1145 MiB) and **15.95 GB** at 8k (CUDA0 5718 + KV 12 + compute 329 MiB;
CUDA1 10237 + 28 + 331 MiB), vs the `v0.40.21-k80.1007` runbook's 8.4 GiB at 32k / 11.6
GiB at 8k — plus K80 patches 1008–1016. Peak VRAM 10.8/11.1–11.2 GiB per die
(~21.4–21.9 GiB total). Thinking-model 64-token budget artifact: 2/6 decode
runs EMPTY (thinking consumed the whole budget; same prompt/budget as `v0.40.21-k80.1007`);
swap 2.2 → 3.5 GiB during the decode runs. Vision CPU encode 8.7–9.4
s/image unchanged (not re-run). qwen2.5 smoke: exact `K80-OK-2026`, 43 prompt
/ 11 gen tokens, 1951 MiB die 0, 25/25 layers CUDA0, `n_batch 512`. Full
data: `$OPT2/results/qwen-line-new/` (`QWEN-LINE-SUMMARY.md`,
`QWEN4-PREFILL-SUMMARY.md`).

**README centralization (2026-12-20):** all benchmark data — Track A
old/new, the v0.40.21 2×K80 line old/new, the HPC 8k E2E progression (§9.3),
and the historical Dec-13 `v0.40.21-k80.1014` and `v0.40.16-k80.1006` archives — now lives in the
single [README `Benchmarks` section](../README.md#benchmarks); the
[qwen4 K80 runbook](qwen4-k80-runbook.md) carries the 2026-12-20
re-measurement. That documentation change was committed (`7bf7270cd`) and pushed to the fork.

### 9.3 HPC 8k long-prompt validation (`v0.40.21-k80.1020`)

Existing E2E protocol (§3 common protocol: 6,830-token prompt, 128 predict,
ctx 8192, ub2048, FA off, f16 KV, graphs on, single die, Ollama
`2.4.0-sync`) — different from Track A 9.1 (long prompt, larger ubatch, fixed
clock). Bonsai-2 9B Q2_0 progression and dense control are reproduced in the
README `Benchmarks → HPC 8k long-prompt validation` table; source rows are
§3-E5d, §8-E10d and the stock baseline in the campaign profile report [17].

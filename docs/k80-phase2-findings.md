# K80 Phase 2A findings — perf kernels 1008-1013 on the b12973 pin

Generated 2026-12-06 on branch `archive/compat-k80-perf-kernels` (formerly `compat-k80-perf-kernels`) (cut from
`sync/upstream-v0.40.21` tip `1e4eed291`). Record of Phase 2A of the K80
continuation plan: the six deferred K80 perf kernels ported from the fork's
main tree onto the b12973 pin as compat-k80 patches, with gates, the two
defects found, and the artifacts.

> **Post-Phase 2A status (2026-12-19).** This record stops at 1013; the
> series has since grown to 1000–1016 and is consolidated on `main`. 1014
> (VMAD dp4a fallback) closed the doc gap: Q4_0 decode 10.00 → 12.12 tok/s
> (+21.15%), Q4_K_M control and prefill neutral, 603/603 `test-backend-ops`,
> 48 `VMAD.S8.S8` in the sm_37 SASS — see §8. 1001's `k80_fill_prev` race
> (§4.2) is fixed by a mutex in the official upstream-reference patch; 1015
> (launch count) and 1016 (IQ4_NL + `_ny` 5-8 tokens) came from the same
> official line. The chain `001 + 1000..1016` was re-verified to apply
> cleanly on a fresh b12973 clone. Details: llama/compat-k80/README.md
> ("Consolidation 2026-12-19") and docs/k80-optimization-audit-2026-12-18.md
> (post-audit status).

## 1. Scope

Phase 2A of the K80 continuation plan
(`.kilo/plans/1796561134546-k80-phase2-continuation-plan.md`): port the six
deferred K80 perf kernels from the fork's main tree (vendor base
`392a27026`) onto the b12973 pin as compat-k80 patches 1008-1013. DeltaNet
excluded (native, no patch — re-audit 2026-12-05, README "Absorbed upstream":
`select_gdn_mma_path` declines pre-Ampere and falls through to the pure-FP32
step kernel on cc 370).

Patches, in numeric apply order (each a separate commit on this branch):

| # | Files (additions) | Dispatch guard |
|---|---|---|
| 1008 | `ggml-cuda.cu` 17+ / `mmvq-k80.cu` 865+ / `mmvq-k80.cuh` 20+ | `GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500` |
| 1009 | `ggml-cuda.cu` 13+ / `mmid-k80.cu` 409+ / `mmid-k80.cuh` 8+ | `GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500` |
| 1010 | `ggml-cuda.cu` 45+ / `mmvf-k80.cu` 255+ / `mmvf-k80.cuh` 13+ (313+) | `GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500` |
| 1011 | `convert.cu` 35+ / `convert.cuh` 3+ / `ggml-cuda.cu` 7+/−1 (+45/−1) | `cublas_cc < 500 && src0->type == Q4_K`, F32 compute type only |
| 1012 | `fattn.cu` 19+ | n/a (dispatch only; selection delegated to 1013's gate) |
| 1013 | `fattn-wmma-f16.cu` 677+ / `fattn-wmma-f16.cuh` 51+ / `fattn.cu` 1+/−6 | exactly-Volta (`ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA`) |

## 2. Per-patch record

**1008 `mmvq-k80` (q4_K/q6_K/q5_1/q8_0/MXFP4 dense mat-vec).** The K80 decode
path. Adapted to b12973's per-device `ggml_cuda_mul_mat` signature; the
`_id` entry is inserted in the restructured `ne2 <= MMVQ_MAX_BATCH_SIZE`
quantized branch of `ggml_cuda_mul_mat_id`, ahead of `get_mmvq_mmid_max_batch`.
`use_mmq_few` is provably false on K80 (its kernel compiles only for
`__CUDA_ARCH__ >= 800`), so the insertion site is safe. `_ny` (2-4 token,
speculative-decoding check) and `_id` (single-token MoE decode) entries.
Kernel bodies byte-verbatim from the vendor base; the guard
`ggml_cuda_should_use_mmvq_k80*` in `mmvq-k80.cuh` carries
`GGML_CUDA_CC_IS_NVIDIA(cc) && cc < 500` plus the q4_K 16-byte src0
alignment check.

**1009 `mmid-k80` (grouped-expert MoE prefill).** Routing count/plan/scatter
+ tile GEMM for MUL_MAT_ID prefill on Q4_K/Q6_K/Q5_1/Q8_0, routed on device
(no host sync; the generic path would sync without dp4a).
`GGML_K80_MMID_SLOTS` env override for the routing slot count. Mirrors the
new b12973 `ggml_cuda_mul_mat_id_needs_sync` CUDA-graphs compat check: the
K80 branch is added there so graphs do not capture the (non-synchronizing)
path as if it synced.

**1010 `mmvf-k80` + `kqv_k80` (F16 dense mat-vec + decode attention).** F16
dense mat-vec over the K80 decode path, plus the `kqv_k80` decode-attention
helper (K*Q then V*softmax, F16 KV) and `ggml_cuda_k80_attn_per_token`
for the 2-4 token case (speculative-decoding check, #461): runs the 1-token
K80 kernels once per token on views of the batch tensors so each column
equals the 1-token result; returns false (launching nothing) when either
kernel declines the views.

**1011 `dequantize_block_q4_K_k80` (prefill cuBLAS dequant).** One warp per
block, lane `t` decoding `qs` word `t` with one PRMT per value and storing
two float4 — q4_K dequantizes at the K80's read ceiling (values
bit-identical to `dequantize_block_q4_K`'s). Selection in the F32 cuBLAS
prefill path: b12973's `ggml_cuda_mul_mat_cublas_impl` is templated on the
compute type and its `const auto convert_func = traits::convert(src0->type);`
ternary site does not exist — adapted to `auto convert_func` +
`if constexpr (compute_type == GGML_TYPE_F32)` wrapping the K80 override, so
the BF16 instantiations are untouched and the pre-existing
`GGML_ASSERT(convert_func != nullptr)` (which §4.1 shows can trip on
non-contiguous inputs upstream) still guards the fallthrough.

**1012 K80 dense-prefill FA dispatch.** `fattn.cu` only: the
`BEST_FATTN_KERNEL_WMMA_F16 = 300` enum, the WMMA-F16 selection branch in
`ggml_cuda_get_best_fattn_kernel` (with the `K->ne[1] % FATTN_KQ_STRIDE == 0`
and Q!=40/576 exclusions, and the VEC exception for Q->ne[1] <= 2), the
launch case, and the alloc-size case (`need_f16_K`/`need_f16_V`).
Self-sufficient: it forward-declares `ggml_cuda_should_use_wmma_fattn` and
`ggml_cuda_flash_attn_ext_wmma_f16` so numeric apply order holds without
1013; 1013 swaps the `ggml_cuda_should_use_wmma_fattn` declaration for an
`#include "fattn-wmma-f16.cuh"`.

**1013 Volta WMMA FA kernel.** `fattn-wmma-f16.cu` (677) + `.cuh` (51)
restored onto b12973's restructured `fattn_kernel_t` ABI: Q is
`const float2 *` (was `const char *`), mask `half *`, sinks `float *`,
plus the new `KV_rows` / `fattn_bias_indexed` parameters and element
strides; `GGML_PREC_DEFAULT` renamed to `GGML_PREC_UNDEFINED` (b12973
rename). Gate: exactly-Volta via
`ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA` — inert on K80
(sm_37) by design; restores FA speed on sm_70 cards in the 470 datacenter
sweep.

## 3. Gates

**(a) Compile.** `ggml-cuda` target, nvcc 11.4.3 (`kilo-compilecheck:cuda11.4`),
`GGML_CUDA_NCCL=OFF`, both sm_37 and sm_80 — GREEN both rounds. Logs:
`/tmp/compile-k80-a-sm37.log`, `/tmp/compile-k80-a-sm80.log` (round A,
1008-1009) and `/tmp/compile-k80-b2-sm37.log`, `/tmp/compile-k80-b2-sm80.log`
(round B, 1008-1013). One drift fixed in 1013 pre-gate: the
`GGML_PREC_DEFAULT` → `GGML_PREC_UNDEFINED` rename (see §2); re-gated green.

**(b) Correctness — MUL_MAT.** b12973 `test-backend-ops` on a Tesla K80:
**1089/1089 PASS, 0 FAIL** (q4_K/q5_K/q6_K/q8_0/f16; MUL_MAT 793 cases incl.
few-row/wide/batched/permute/broadcast; MUL_MAT_ID 293). This is the plan's
primary bar and it is met decisively.

**E2E temp-0.** Each build is byte-deterministic (repeatable output on the
same binary). Token-identity vs the unpatched sync line DIVERGED on both
benchmark models: ornith-1.5:9b first diff at char 335, Mellum2.1 first diff
at char 133, with identical first-diff positions in rounds A and B — the
signature of near-tie argmax flips (different F32 accumulation orders), and
the outputs are coherent on both sides.

**Attribution probe** (256 tokens, 4 questions × 3 images; S = unpatched
sync, A = 1008-1009, B = 1008-1013): the flip is introduced by 1008-1009 —
A == B on all four answers, so 1010-1013 are output-neutral. S diverges only
on Q1, where S and the 2.3.0 main-line binary both reach the correct 126 and
A/B reach a stable '193'; on the sibling multi-step question all three
binaries agree (all wrong, '170') — a shared model weakness, patch-neutral.

**Judgment.** The plan's byte-identity clause is unmet as written — it is
unachievable across different F32 accumulation orders — and the temp-0
token-identity divergence is documented here as a known, reproducible
property of the fast kernels, flagged for the maintainer. If strict
byte-identity is required, 1008/1009 are the removable set (1010-1013
proved output-neutral), at the cost of the 1.99-2.28x decode gains.

**(c) Runtime A/B.** Single K80 die, 70 °C thermal guard, 30 s cooldowns,
interleaved 3 pairs, num_ctx 4096, temp 0, think off, keep_alive 0s,
placement single-die full offload, `--flash-attn off` + f16 K/V on both
sides. Evidence: `.kilo/ab-k80-phase2/results/` (driver
`ab-phase2-roundA.sh`). Round A (1008-1009): ornith-1.5:9b decode
14.49 vs 7.43 t/s (1.95x), prefill 27.2 vs 24.6; Mellum decode
16.92 vs 12.82 t/s (1.32x), prefill 153.0 vs 104.9 t/s (1.46x) @1205 tok.
Round B (1008-1013): ornith 14.88 vs 7.48 t/s (1.99x), prefill 34.6 vs
28.7; Mellum 29.63 vs 13.01 t/s (2.28x), prefill 165.0 vs 110.5 t/s (1.49x).
Per-patch attribution: +75% Mellum decode from 1010's `kqv_k80` (F16 KV
decode attention), +27% ornith prefill from 1011's Q4_K dequant; 1012/1013
K80-neutral by design (WMMA is exactly-Volta). Zero thermal-guard firings;
max die 51 °C.

## 4. Defects found

**4.1 Upstream b12973 `to_fp32_nc` K-quant gap (ready to file).**
`ggml_get_to_fp32_nc_cuda` (convert.cu:802) has no K-quant/IQ/MXFP4/NVFP4
entries, while `ggml_backend_cuda_device_supports_op` reports all quant types
supported. K-quant MUL_MAT with a k_v/m_v src0 view (non-contiguous) on the
cuBLAS fallback path therefore hits `GGML_ASSERT(convert_func != nullptr)`
(ggml-cuda.cu:1991). Repro (any GPU, b12973 + test-backend-ops):
`MUL_MAT(type_a=q4_K,type_b=f32,m=1000,n=16,k=1024,k_v=1280)`. On K80 the
exposed class is q4_K/q5_K/q6_K k_v=1280 n∈{5,8,9,13,16} plus
q4_K k_v=5120 n=13; n≤4 is served by 1008's `_ny` kernel and passes. Not
caused by the K80 series — convert.cu and the crashing branch are unmodified
upstream code — but it is a live crash path on this engine.

Issue text:

- **Title:** CUDA: K-quant MUL_MAT with non-contiguous (k_v/m_v) src0 view
  asserts in ggml_cuda_mul_mat_cublas_impl — to_fp32_nc table lacks K-quant
  entries
- **Body:** The contiguity check in `ggml_cuda_mul_mat_cublas_impl`
  (ggml-cuda.cu) falls through to the `ggml_get_to_fp32_nc_cuda` lookup for
  non-contiguously-allocated src0; that table (convert.cu:802) is populated
  only for the non-K quant types, so the subsequent
  `GGML_ASSERT(convert_func != nullptr)` (ggml-cuda.cu:1991) fires for
  q4_K/q5_K/q6_K (and IQ/MXFP4/NVFP4) inputs with a k_v/m_v view.
  `ggml_backend_cuda_device_supports_op` reports all quant types supported,
  so the graph is admitted and the assert trips at compute time — the
  over-optimistic capability report is the root of the surprise. Repro:
  build llama.cpp b12973 with `-DLLAMA_BUILD_TESTS=ON`, run
  `test-backend-ops` with `MUL_MAT(type_a=q4_K,type_b=f32,m=1000,n=16,
  k=1024,k_v=1280)`; reproduces on any GPU (observed on Tesla K80, driver
  470). Two fix candidates: populate the missing `to_fp32_nc` entries, or
  make `supports_op` decline the non-contiguous K-quant view so the op
  routes to a path that dequantizes the contiguous base.

**4.2 1001 `k80_fill_prev` multi-context teardown race.** Under
`test-backend-ops -j>1` (multiple CUDA contexts per die), the existing
`k80_fill_prev` static-pointer race (README "Known limitations", 1001)
escalated from formal UB to a silent segfault at worker destruction: 2 of 2
multi-worker runs died mid-run, while the same in-flight cases pass serially.
Production config (one context per die, sequential teardown) is unaffected.
Recommend a per-device slot (or mutex) before anyone runs multi-context
workloads on one die; re-verify at runtime first (see §7).

## 5. Harness notes

A/B driver: `.kilo/ab-k80-phase2/ab-phase2-roundA.sh`. Two deterministic bugs
fixed during round A: a python argv unpack and `local` under `set -u`; the
GARBAGE output heuristic is now word-boundary-based, and the placement grep
was extended to match the v0.40.21 log format.

`test-backend-ops` build quirk in `kilo-compilecheck:cuda11.4`: GCC 8.5's
libstdc++ lacks `std::filesystem` → link with
`-DCMAKE_CXX_STANDARD_LIBRARIES=-lstdc++fs`; the tests require
`-DLLAMA_BUILD_TESTS=ON` (not in the default preset).

## 6. Artifacts

- Branch `archive/compat-k80-perf-kernels` (formerly `compat-k80-perf-kernels`; archived on the fork) with the six
  patch commits + README + this doc.
- Images: `ollama37:sync-v0.40.21-k80a-10081009` (1008-1009) and
  `ollama37:sync-v0.40.21-k80b-10081013` (1008-1013), both version
  2.4.0-sync, built locally (never pulled from a registry).
- Results dirs (`.kilo/ab-k80-phase2/results/`): `roundA-20261206-161730`,
  `roundB-20261206-170836`, `mathretest-20261206-174837`,
  `attrprobe-20261206-175850`, `probe-20261206-172653`.
- Phase 2B note `.kilo/ab-k80-phase2/bonsai-mellum-pr-note.md`: the working
  Mellum pull ref is `huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF:Q4_K_M`
  — the README matrix's `hf.co/JetBrains/Mellum2.1-12B-A2.5B` base ref
  fails on the v0.40.21 client (host-alias check) and the base repo is
  HF-gated.

## 7. Open items

1. File the upstream issue (§4.1; text ready).
2. Optional 1001 `k80_fill_prev` race fix (§4.2) — runtime-re-verify the
   current patch first before re-generating it.
3. Maintainer decision on the temp-0 byte-identity clause (§3b): accept the
   documented near-tie divergence, or remove 1008/1009 (costs the 1.99-2.28x
   decode gains).
4. bonsai-2:4b/9b re-measure on the v0.40.21 line if requested (not in any
   store currently).

## 8. 1014 record and consolidation (2026-12-19)

**1014 `vmad-dp4a-fallback`.** `ggml_cuda_dp4a` for `__CUDA_ARCH__ < 500`:
four `vmad.s32.s32.s32` instructions replace the int8 byte loop (Kepler's
video instruction VMAD multiplies and adds one sign-extended byte per
operand natively). This was already integrated at the branch tip when Phase
2A was written but was not documented here — the Phase 0/1 evidence:
Q4_0 decode **10.00 → 12.12 tok/s (+21.15%)** with the Q4_K_M control and
prefill neutral, **603/603** `test-backend-ops`, and the sm_37 SASS of the
candidate Q4_0 kernel byte-identical to the Phase 2A-B tested kernel
(48 `VMAD.S8.S8`, SHA-256 `471729c7…e12cb`).

**1015 / 1016 (official reference line).** Taken as-is from
`origin/ref/upstream-k80` (`e5c14f614`): 1015 adds the
`GGML_CUDA_LAUNCH_COUNT` probe (backed by the `cicd` launch-count gate,
`.github/workflows/test-launches.yml`), 1016 extends the K80 decode kernels
with IQ4_NL support and the `_ny` 2-8-token path. No K80 runtime change when
1015's env var is unset.

**Consolidation into `main` (2026-12-19).** The v0.40.21 K80 line is now
`main` itself (merge of `main` v2.3.9-lineage + `sync/upstream-v0.40.21-k80`
`07e0f0735`), carrying 1000–1016, the fork Go K80 semantics plus the
official ref Go tuning, and the launch-count CI. Status of §7 open items:
item 2 (1001 race) is resolved by the official mutex fix; item 1 (upstream
issue text) and item 3 (byte-identity clause) stand as written.

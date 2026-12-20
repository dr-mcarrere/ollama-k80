# Ollama37

**Run modern LLMs on the NVIDIA Tesla K80.** This repository is a fork of
[ollama37](https://github.com/dogkeeper886/ollama37) — itself a fork of
[Ollama](https://github.com/ollama/ollama) that restores CUDA compute capability
3.7 — so a 2014-era K80 can serve today's models (Gemma, Qwen, DeepSeek, and more)
long after upstream dropped Kepler support.

**Upstream sync v0.40.21.** This line merges upstream tag `v0.40.21`
(llama.cpp `b12973`) — the first upstream line that runs `qwen4`
(pre-tokenizer + renderer/parser) — with every K80 semantic re-applied on top
of the v0.40.16 line. **Consolidated into `main` on 2026-12-19, extended with
the HPC Q2_0 series on 2026-12-19/20**: `main` is now the v0.40.21 engine
line plus the fork overlay (K80 patch series **1000–1020** — including the
HPC Q2_0 series **1017–1020** and the Go `keplerDenseBatch` dense-Kepler
prefill-batch rule — Go K80 semantics incl. the official upstream-reference
tuning, build/CI/docs); the `sync/upstream-*` branches are historical. See
[Upstream sync v0.40.21](#upstream-sync-v04021),
[Benchmarks](#benchmarks) and
[docs/k80-hpc-optimizations-2026-12-20.md](docs/k80-hpc-optimizations-2026-12-20.md)
(and the v0.40.16 section below for the previous line).

Benchmark releases use canonical IDs of the form `v<upstream>-k80.<series>`
(for example `v0.40.21-k80.1020`); the mapping to images, dates and commits is
in [Benchmarks](#benchmarks).

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Docker image](https://img.shields.io/docker/v/dogkeeper886/ollama37?label=docker%20hub&sort=semver)](https://hub.docker.com/r/dogkeeper886/ollama37)
[![Docker pulls](https://img.shields.io/docker/pulls/dogkeeper886/ollama37.svg)](https://hub.docker.com/r/dogkeeper886/ollama37)

![Ollama37 brings modern LLMs to the Tesla K80](docs/images/readme/concept.png)

> [!IMPORTANT]
> **The Tesla K80 (compute capability 3.7) is the only tested target** — the hardware this
> project is built and tuned for. The published image now also compiles native CUBIN
> for the whole 470-era datacenter range (`sm_37`–`sm_86`, Kepler through Ampere), so a
> P100, V100, T4, A100 and similar cards *should* load it — but those are **not yet
> hardware-validated, so treat them as experimental**. Cards outside that range (Ada,
> Hopper) need a self-build — see [Building for other GPUs](#building-for-other-gpus).

## Contents

- [Why Ollama37](#why-ollama37)
- [Features](#features)
- [Requirements](#requirements)
- [Quick Start](#quick-start)
- [Tested Models](#tested-models)
- [Benchmarks](#benchmarks)
  - [Same-protocol comparison — Track A (4k, 210-char prompt, one K80 die, 128 tokens)](#same-protocol-comparison--track-a-4k-210-char-prompt-one-k80-die-128-tokens)
  - [v0.40.21 line on 2× K80 (qwen2.5/qwen4)](#v04021-line-on-2-k80-qwen25qwen4)
  - [HPC 8k long-prompt validation (v0.40.21-k80.1020)](#hpc-8k-long-prompt-validation-v04021-k801020)
  - [Historical archive — v0.40.21-k80.1014 capability matrix](#historical-archive--v04021-k801014-capability-matrix-dec-13-build-one-k80)
  - [Historical archive — v0.40.16-k80.1006 8-model matrix](#historical-archive--v04016-k801006-8-model-matrix)
- [How It's Built](#how-its-built)
- [Upstream sync v0.40.21](#upstream-sync-v04021)
- [Upstream sync v0.40.16](#upstream-sync-v04016)
- [Building for other GPUs](#building-for-other-gpus)
- [Troubleshooting](#troubleshooting)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## Why Ollama37

The Tesla K80 is a 24 GB (2×12 GB) datacenter GPU you can buy used for very little, but
modern Ollama won't run on it: CUDA 12, recent drivers, and upstream's prebuilt binaries
all dropped Kepler (`sm_37`). Ollama37 keeps that hardware useful by pinning the exact
toolchain the K80 still needs and shipping a ready-to-run image. Doing this by hand also
teaches the parts that "just works" hides — compiling CUDA kernels, matching GCC to CUDA,
and wrangling end-of-life drivers.

## Features

- **Tesla K80 support** — full CUDA compute capability 3.7 (`sm_37`), the tested target.
- **Broader datacenter range (experimental)** — the image also compiles native CUBIN for
  `sm_50`–`sm_86` (Maxwell through Ampere: P100, V100, T4, A100, …), so they can load it,
  though only the K80 is hardware-validated.
- **Fast cold start** — compiled to native CUBIN, so there's no multi-minute PTX JIT on
  container start (a PTX build re-JITs for ~3–4 min on every restart).
- **Qwen3.5 DeltaNet** — first Ollama fork to support the DeltaNet recurrent architecture.
- **Tool calling** — verified via the API and LangChain.
- **Synced to upstream v0.40.21** — llama.cpp `b12973` engine with all K80
  semantics re-applied; first upstream line that runs `qwen4` (see
  [Upstream sync v0.40.21](#upstream-sync-v04021)).

## Requirements

- A **Tesla K80** (the tested target), or another NVIDIA datacenter card in the
  `sm_37`–`sm_86` range (Maxwell→Ampere) — experimental, see the note at the top.
- **NVIDIA driver 470+** on the host. 470 is the last branch that supports Kepler —
  newer drivers dropped the K80.
- **Docker** with the **NVIDIA Container Runtime**.

The container ships no driver of its own. At run time the NVIDIA Container Runtime mounts
the host's driver in via `--gpus`, which is how the image reaches the K80:

![Host driver → NVIDIA Container Runtime → ollama37 image → Tesla K80](docs/images/readme/runtime-stack.png)

Why those exact versions? The K80's age pins the entire chain — newer drivers, CUDA, and
GCC have all removed Kepler support:

![K80 needs driver 470, which pairs with CUDA 11.4, which caps GCC at 10](docs/images/readme/version-chain.png)

## Quick Start

![Pull the image, start the server, pull a model, then chat](docs/images/readme/quickstart-flow.png)

Pull the prebuilt image from Docker Hub and run it (no build required):

```bash
docker run -d \
  --name ollama37 \
  --runtime=nvidia \
  --gpus all \
  -p 11434:11434 \
  -v ollama-data:/root/.ollama \
  dogkeeper886/ollama37:latest
```

Then pull a model and chat:

```bash
docker exec ollama37 ollama pull gemma3:4b
docker exec ollama37 ollama run gemma3:4b "Why is the sky blue?"
```

Or call the API:

```bash
curl http://localhost:11434/api/generate -d '{
  "model": "gemma3:4b",
  "prompt": "Why is the sky blue?",
  "stream": false
}'
```

For Docker Compose and the full configuration, see [docker/README.md](docker/README.md).

## Tested Models

![Small models run at full precision or Q8, medium at Q4_K_M, large at Q4_0 or multi-GPU](docs/images/readme/model-sizing.png)

A K80 has **12 GB VRAM per GPU** (24 GB for a dual-GPU board). Size quantization to fit:

| Model size    | Quantization         |
|---------------|----------------------|
| Small (1–4B)  | Full precision or Q8 |
| Medium (7–8B) | Q4_K_M               |
| Large (13B+)  | Q4_0 or multi-GPU    |

Verified on K80: `gemma3:4b`, `gemma3:27b`, `gemma4:e4b`, `gemma4:26b`, `qwen3.5:9b`,
`qwen3.5:27b`, `qwen3.8:27b`, `gpt-oss:20b`, `deepseek-r1:7b`, `ministral-3`, `functiongemma`.
The v0.40.16 sync matrix additionally ran on K80: `bonsai-2:4b`, `bonsai-2:9b`,
`qwen3.5:4b`, `granite4.2:8b`, Mellum2.1-12B-A2.5B (MoE), `ifm/k2-horizon:7b`,
`ornith-1.5:9b`, `nemotron-3.5-bolt:e4b` (historical matrix in
[Benchmarks → v0.40.16 8-model matrix](#historical-archive--v04016-k801006-8-model-matrix)).
The v0.40.21 line adds `qwen2.5:0.5b` (71 tok/s decode on v0.40.21-k80.1007,
84.56 on v0.40.21-k80.1020) and `qwen4:35b-a3b-q4_K_M` (35B MoE, ~5.4 tok/s
text decode on v0.40.21-k80.1007, 13.98/14.89 on v0.40.21-k80.1020; vision via
CPU encode — see the [qwen4 K80 runbook](docs/qwen4-k80-runbook.md) and
[Benchmarks](#benchmarks)).

**v0.40.21-k80.1014** (the Dec-13 build: v0.40.21 sync + K80 patches
1008–1014, a local validation image) additionally loads `ornith-1.5:9b`, `bonsai-2:9b` and
`ifm/k2-horizon:7b` at 8k on one K80 with 100% GPU placement. Its 4k engine
comparison, vision/task results and usable-context ladder are in
[Benchmarks → v0.40.21-k80.1014 capability matrix](#historical-archive--v04021-k801014-capability-matrix-dec-13-build-one-k80).

## Benchmarks

All benchmark data for this fork lives in this one section, grouped by
**protocol family**. Numbers from different families use different harnesses,
dates and prompts — **do not compare across families**, only within one. The
v0.40.21-k80.1020 rows (2026-12-20) were measured with the same protocols
as their v0.40.21-k80.1007 / v0.40.21-k80.1014 predecessors, so those pairs are
apples-to-apples.

### Version legend

**Canonical version format:** `<upstream>-k80.<series>` — `<upstream>` is the
upstream Ollama tag and `<series>` is the highest K80 compat patch applied
(four digits, from `llama/compat-k80/`). Go-only changes (e.g.
`keplerDenseBatch`) do not change the series number; they are identified by the
build's commit/image. Legacy image names are preserved and mapped below; dates
are build dates, not part of the version. Legacy labels from earlier docs
("Phase 1 candidate", "v0.40.21-HPC", "Dec-5 build") map to these IDs.
The current binary/API version is `2.4.0-k80.1020` (`ollama --version` and
`/api/version`); unsuffixed `vX.Y.Z` releases are reserved for the official
`dogkeeper886/ollama37` repository. The branch taxonomy and all release
snapshots (including the intermediate `1016`/`1018` builds) are in
[`docs/branching.md`](docs/branching.md).

| Version | Branch | Build ID / legacy image | Engine / patch series | Used in |
|---|---|---|---|---|
| `v0.40.16-k80.1006` (control) | `release/v0.40.16-k80.1006` | `ollama37:sync-v0.40.16-0e9a897b` (`0e9a897b…`) | v0.40.16 / llama.cpp b12177 + 1000–1006 | historical Ornith control; previous-line reference |
| `v0.40.21-k80.1007` (2026-12-05) | `release/v0.40.21-k80.1007` | `ollama37:sync-v0.40.21-cd1b73b` (`cd1b73b…`) | v0.40.21 / llama.cpp b12973 + 1000–1007 | 2×K80 qwen line, old column |
| `v0.40.21-k80.1014` (2026-12-13) | `release/v0.40.21-k80.1014` | `ollama37:phase0-vmad1014-20261213T102745Z` (source `07e0f073…`; legacy image name) | v0.40.21 / llama.cpp b12973 + 1000–1014 | Track A old column; capability matrix |
| **`v0.40.21-k80.1020`** (2026-12-20) | `release/v0.40.21-k80.1020` | build root `/home/mcarrere/bench-k80/hpc-k80-20261219/e2e-align` (`main@52431932e` + Go `keplerDenseBatch`) | v0.40.21 / llama.cpp b12973 + 1000–1020 | Track A new column; 2×K80 qwen line new; HPC 8k E2E |
| `main@f63c465` (2.3.0, external) | — | `ollama37:main-f63c465` | upstream-reference line, version 2.3.0 | historical Ornith row |

### Same-protocol comparison — Track A (4k, 210-char prompt, one K80 die, 128 tokens)

Protocol: one K80 die (CUDA0, 149 W cap), **fresh `ollama serve` per run**
(v0.40.21-k80.1020 harness; the v0.40.21-k80.1014 original used a throwaway container), the exact
recovered 210-char K80 prompt (sha256 `10bf55fe…`, 58/58/54 prompt tokens for
ornith/bonsai/k2), 9-variable env (KV f16, `NUM_PARALLEL=1`, `num_ctx=4096`,
temperature 0, no `top_k`/`seed`, `keep_alive 0s`), one probe
(`num_predict 4`) + three measured runs (`num_predict 128`) per model, 20 s
cooldown / ≤75 °C gate. v0.40.21-k80.1020 measured 2026-12-20; v0.40.21-k80.1014 from the Dec-13
Phase-1 report. Every new run: HTTP 200, answer OK,
`done_reason=length` (all 128 tokens), blob digests verified (model/mmproj
T/T, or T/none for k2's text-only tag).

| Model | Quant | v0.40.21-k80.1020 decode t/s med (min–max) | v0.40.21-k80.1020 prefill t/s med (min–max) | v0.40.21-k80.1020 load s (med, min–max) | v0.40.21-k80.1020 wall s | v0.40.21-k80.1020 peak VRAM d0/d1 (MiB) | Layers | n_batch/n_ubatch | v0.40.21-k80.1014 decode t/s (min–max) | v0.40.21-k80.1014 prefill t/s (min–max) | v0.40.21-k80.1014 load s (med, min–max) | v0.40.21-k80.1014 peak VRAM (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ornith-1.5:9b | Q4_K_M | 15.012 (15.007–15.020) | 36.40 (36.34–36.55) | 5.433 (5.417–5.437) | 15.55 | 7362 / 111 | 33/33 | 2048/2048 | 15.02 (14.87–15.02) | 36.55 (36.15–36.62) | 4.85 (4.83–4.89) | 11162 |
| bonsai-2:9b | Q2_0 | **22.607** (22.605–22.628) | **37.36** (37.26–37.37) | 4.243 (4.225–4.264) | 11.46 | 6642 / 115 | 33/33 | 2048/2048 | 15.07 (15.07–15.24) | 31.59 (31.49–31.90) | 3.70 (3.47–4.47) | 8313 |
| ifm/k2-horizon:7b | Q4_K_M | 15.412 (15.397–15.413) | 38.04 (38.00–38.09) | 4.892 (4.880–4.924) | 14.62 | 6403 / 115 | 37/37 | 1024/1024 | 15.24 (15.24–15.39) | 37.72 (37.69–37.85) | 3.67 (3.66–3.75) | 6093 |

Deltas, v0.40.21-k80.1020 vs v0.40.21-k80.1014:

| Model | Decode | Prefill | Load | Peak VRAM |
|---|---|---|---|---|
| ornith-1.5:9b | −0.05 % | −0.41 % | +12.0 % | −34.0 % |
| bonsai-2:9b | **+50.0 %** | **+18.3 %** | +14.7 % | −20.1 % |
| ifm/k2-horizon:7b | +1.10 % | +0.83 % | +33.2 % | +5.1 % |

Notes:
- The bonsai-2:9b (Q2_0) gain is the headline of the 1017–1020 Q2_0 series
  (1017 fast dequant, 1018 F32 MMVQ decode, 1019 VMAD, 1020 aligned shadow
  cache). The Q4_K models (ornith, k2) are flat within noise — the Q2_0
  patches are side-effect-free on the Q4_K path, as intended.
- Peak VRAM is lower and load time is higher on v0.40.21-k80.1020 across the
  board; both are whole-build/harness effects (fresh-server protocol, payload
  layout), **not kernel attributions**.
- Historical Ornith engine comparison (Dec-13, same prompt, same frozen
  Q4_K_M, old throwaway-container harness — kept for reference):

| Engine | Load (s) | Decode (t/s) | Prefill (t/s) | Notes |
|---|---|---|---|---|
| maintainer `main`@f63c465 (2.3.0) | 3.19 (3.16–3.20) | 14.22 (14.19–14.35) | 44.06 (44.05–44.59) | 56 prompt tokens; `think:false` ignored → all 128 tokens in `thinking`, visible `response` EMPTY; no vision projector; 7,807 MiB |
| v0.40.21-k80.1014 (Dec-13, "old" column above) | 4.85 | **15.02** | 36.55 | +5.57 % decode vs maintainer main |
| v0.40.16-k80.1006 (control image `sync-v0.40.16-0e9a897b`) | 4.99 (4.97–5.04) | 7.52 (7.44–7.52) | 28.92 (28.69–28.99) | 58 prompt tokens; historical reference only; 11,160 MiB |

Findings from the Dec-13 run (context for the "old" column):
- v0.40.21-k80.1014 decodes Ornith at 15.02 vs 6.38 published on the
  v0.40.16 line (+2.35×), Bonsai at 15.07 vs 8.79 (+1.71×), and K2 at 15.24 vs
  6.47 (+2.36×) — **whole-runtime** numbers on a different engine line and an
  adapted prompt, not a kernel attribution.
- The v0.40.16-k80.1006 control rerun measured 7.52 (the published 6.38 is not
  directly comparable — the ~40-token matrix prompt is lost, see the v0.40.16
  archive below); the maintainer's `main` measured 14.22, so the ~17 tok/s he
  reported was not reproduced on this 149 W-capped K80.
- The maintainer's `main` (2.3.0) cannot load Bonsai-2 (Q2_0 unsupported) or
  K2 Horizon (`unknown architecture 'k2-horizon'`), so those pairs have no
  maintainer reference; the v0.40.21-k80.1014/v0.40.21-k80.1020 prompt is the recovered
  210-char prompt, not the ~40-token prompt of the v0.40.16 matrix.

### v0.40.21 line on 2× K80 (qwen2.5/qwen4)

2× K80 (22.9 GB VRAM), `OLLAMA_CONTEXT_LENGTH=32000`, KV f16,
`NUM_PARALLEL=1`, `keep_alive 0s` (fresh server per run), 60 s thermal guard
at >70 °C (never triggered; max 60 °C; 149 W caps). v0.40.21-k80.1020 measured 2026-12-20; v0.40.21-k80.1007 reference from the
[qwen4 K80 runbook](docs/qwen4-k80-runbook.md).

| Model | Metric | v0.40.21-k80.1007 (2026-12-05) | v0.40.21-k80.1020 (2026-12-20) | Δ |
|---|---|---|---|---|
| qwen4:35b-a3b-q4_K_M (text) | decode 32k ctx (t/s) | 5.43 (4.96–5.84) | **13.975** (13.666–14.074) | **+158 %** |
| | decode 8k ctx (t/s) | 5.83 (5.61–6.12) | **14.889** (14.739–14.921) | **+155 %** |
| | prefill @ ~15.3k tokens (t/s) | 42.8 (42.6–42.9) | **76.605** (76.43–76.78) | **+78.9 %** |
| | load (s) | 10.7 warm / 21 cold | 27.28–30.73 | inflated (caveat 2 below) |
| qwen2.5:0.5b (smoke) | decode (t/s) | ~71 | 84.56 | +19 % |
| | prefill (t/s) | ~150 (approx) | 86.78 | −42 % (single 43-token prompt, warm-up effect) |
| | load (s) | 2.4 | 3.085 | +0.69 s |

Caveats:
1. **Placement changed build-wide.** The new consolidated Go/fit placement
   puts substantially more MoE experts on GPU: 42/42 layers across 2×K80 with
   **13.58 GB** of GPU model buffers at 32k (CUDA0 4729 + KV 31 + compute
   1141 MiB; CUDA1 8856 + 125 + 1145 MiB) and **15.95 GB** at 8k (CUDA0 5718 +
   KV 12 + compute 329 MiB; CUDA1 10237 + 28 + 331 MiB), vs the v0.40.21-k80.1007
   runbook's 8.4 GiB at 32k / 11.6 GiB at 8k. Peak VRAM is 10.8/11.1–11.2 GiB
   per die (~21.4–21.9 GiB total). This whole-build placement change —
   together with K80 patches 1008–1016 — explains much of the qwen4 gain;
   1017/1019/1020 are Q2_0-only and do not affect qwen4.
2. **mmproj fallback / load.** Every run's first `llama-server` startup
   aborted on the ~861 MiB mmproj GPU-buffer OOM; Ollama retried with the CPU
   projector and all requests returned HTTP 200. The crash/retry cycle inflates
   the 27–33 s load numbers — they are not a prefill-compute number.
3. **Regenerated needle.** The prefill run re-tokenized the v0.40.21-k80.1007 recipe to
   15,194 prompt tokens vs the old 15,279 (−0.56 %; the exact old corpus was
   lost) — the comparison is valid within that delta.
4. **Thinking-budget artifact.** qwen4 is a thinking model: 2 of the 6 decode
   runs came back EMPTY (the 64-token budget fully consumed by the thinking
   channel) — same prompt/budget as v0.40.21-k80.1007; swap usage 2.2 → 3.5 GiB during the
   decode runs.
5. **qwen2.5:0.5b smoke (v0.40.21-k80.1020):** response exactly `K80-OK-2026`, 43 prompt /
   11 gen tokens, 1951 MiB on die 0, 25/25 layers on CUDA0, `n_ctx 32000`,
   `n_batch 512`.
6. **Vision:** CPU encode 8.7–9.4 s/image is unchanged from the runbook (not
   re-run).

### HPC 8k long-prompt validation (v0.40.21-k80.1020)

Existing 8k E2E protocol (Bonsai-2 9B Q2_0): 6,830-token prompt, 128-token
predict, ctx 8192, `n_batch = n_ubatch = 2048`, FA off, f16 KV, CUDA graphs
on, single die, Ollama `2.4.0-sync`. This protocol **differs from Track A**
(long prompt, larger ubatch, fixed clock) — it is the HPC campaign's own
progression, not a Track A re-run. Full analysis:
[`docs/k80-hpc-optimizations-2026-12-20.md`](docs/k80-hpc-optimizations-2026-12-20.md).

| Stage | Prefill t/s | Decode t/s | Wall s | Δ vs baseline |
|---|---|---|---|---|
| baseline v0.40.21-k80.1016 (stored E2E, `-b 512 -ub 512`) | 88.50 | 14.28 | 86.39 | — |
| v0.40.21-k80.1016 + Go `keplerDenseBatch` | 101.09 | 14.29 | 76.76 | |
| v0.40.21-k80.1018 | 102.39 | 16.17 | 74.85 | |
| v0.40.21-k80.1019 | 102.81 | 18.32 | 73.67 | |
| v0.40.21-k80.1020 | **102.75** | **20.82** | **72.87** | **+16.10 % / +45.80 % / −15.65 %** |
| v0.40.21-k80.1020 standalone (ub2048, llama-server) | 102.36 | 20.95 | 72.73 | — |

Dense control (Ornith-1.5 9B Q4_K_M, same E2E protocol): 89.92 / 14.96 / 17.73
s → **102.94 / 14.96 / 16.04 s** (+14.48 % prefill, decode flat, wall −9.53 %)
— the `keplerDenseBatch` prefill win is a dense-Kepler effect, not a Q2_0
artifact. Output hashes are byte-identical across all stages.

### Historical archive — v0.40.21-k80.1014 capability matrix (Dec-13 build, one K80)

Capability matrix for v0.40.21-k80.1014 (the Dec-13 build: v0.40.21
sync + K80 patches 1008–1014, image
`ollama37:phase0-vmad1014-20261213T102745Z`), one K80. This matrix was
**not re-run** on v0.40.21-k80.1020 — it remains the reference for vision/task
capability and the usable-context ladder.

| Model | 8k placement | Vision | Text tasks (7×3) | Highest verified text ctx | Peak VRAM @8k |
|---|---|---|---|---|---|
| ornith-1.5:9b | 33/33 GPU | 3/3 + 3/3 at **4096** (8192 OOM) | 10/21 | 65,536 (full GPU) | 11,426 MiB (99.9 %) |
| bonsai-2:9b | 33/33 GPU | 3/3 + 3/3 at **8192** | 9/21 | 65,536 (full GPU) | 8,577 MiB |
| ifm/k2-horizon:7b | 37/37 GPU | N/A (no projector) | 13/21 | 32,768 (partial CPU offload; 8k full GPU) | 6,933 MiB |

Text tasks = C, Python, SQL, terminal, mock tools (MCP-equivalent protocol),
DE→FR, EN→FR, three repeats each, deterministic scoring; vision scored
separately. The context ladder used f16 KV with a 20-minute cap: 256k was not
met (128k timed out; 256k only with full CPU offload for Ornith/Bonsai, OOM
for K2). Full protocol, raw data and caveats are recorded in the Phase 1
benchmark report (2026-12-13).

### Historical archive — v0.40.16-k80.1006 8-model matrix

Original v0.40.16-k80.1006 sync matrix (dedicated K80 die, 11.4 GiB, driver
470.256.02, away from production): throwaway container per run,
`OLLAMA_KEEP_ALIVE=0` (fresh load per request), `OLLAMA_KV_CACHE_TYPE=f16`,
`OLLAMA_NUM_PARALLEL=1`, `num_ctx=4096`, temperature 0, thinking off, fixed
~40-token prompt, 128-token generations, timings from the API payload; the
149 W cap throttles under sustained load, so the matrix was thermal-controlled
— back-to-back runs on the same die, order alternated across models, 20 s
cooldown between pairs.

| Model | Quant | Load (s) | Decode (t/s) | Prefill (t/s) |
|---|---|---|---|---|
| bonsai-2:4b | Q2_0 | 4.1 | 17.66 | 28.4 |
| qwen3.5:4b | Q4_K_M | 5.1 | 11.65 | 27.3 |
| granite4.2:8b | Q4_K_M | 4.8 | 6.93 | 19.9 |
| bonsai-2:9b | Q2_0 | 4.8 | 8.79 | 16.6 |
| hf.co/JetBrains/Mellum2.1-12B-A2.5B (MoE) | Q4_K_M | 6.0 | 15.64 | 27.9 |
| ifm/k2-horizon:7b | Q4_K_M | 4.9 | 6.47 | 16.2 |
| ornith-1.5:9b | Q4_K_M | 6.9 | 6.38 | 15.9 |
| nemotron-3.5-bolt:e4b | Q4_K_M | 7.8 | 2.20 | 14.1 |

Notes. `k2-horizon:7b` and `ornith-1.5:9b` decoded about 1.9× faster than on
the previous line (v0.40.13) — a genuine llama.cpp `b11963`→`b12177` engine
gain. `nemotron-3.5-bolt:e4b` regressed on the new line (MoE decode path) and
was flagged for a follow-up issue before release. The exact ~40-token matrix
prompt was never recorded and is lost, so this matrix cannot be re-run locally
— only `bonsai-2:9b`, `ornith-1.5:9b` and `ifm/k2-horizon:7b` remain in the
local store for a re-run (the others are absent) — and the newer-line results
in the Track A table above supersede this matrix.

## How It's Built

Ollama37 is split into two Docker images so the thing you run stays small:

![Source compiles in a ~15 GB builder image into a ~1 GB runtime image, published to Docker Hub](docs/images/readme/build-pipeline.png)

- **`ollama37-builder` (~15 GB)** — the build environment only: CUDA 11.4 toolkit, GCC 10
  and CMake 4 (compiled from source, ~90 min the first time), and Go. It is never shipped.
- **`ollama37` (~1 GB)** — a multi-stage build. Two CMake builds run *inside* the builder
  (upstream's split: the `cpu` preset installs `llama-server` and the core libraries, the
  `llama_cuda_v11_linux` preset installs the GPU backend with native CUBIN for `sm_37`–`sm_86`,
  the 470 datacenter sweep), then only the
  artifacts — the `ollama` binary, the GGML/CUDA libraries, the bundled CUDA runtime libs
  (cuBLAS, cuBLASLt, cudart), and the GCC 10 runtime libs — are copied onto a slim
  `rockylinux:8-minimal` base. This is the image published to Docker Hub.

To build it yourself:

```bash
cd docker
make build          # builds the builder image (first time only), then the runtime image
docker compose up -d
```

## Upstream sync v0.40.16

The fork tracks one immutable upstream tag per release line. The
`sync/upstream-v0.40.16` branch merges upstream tag **`v0.40.16`** (`d63b70260`)
on top of the previous sync point (**`v0.40.13`**, llama.cpp `b11963`) and bumps
the pinned engine to **llama.cpp `b12177`** — and it becomes the new `main` of
this fork once the pull request is merged.

- **Structural merge** resolved per the documented path policy
  ([`docs/upstream-sync.md`](docs/upstream-sync.md) §3): the fork's workflows and
  two-build payload are kept, and every auto-merged Go/CMake file was verified
  hunk by hunk to preserve the fork's semantics.
- **Go semantics re-applied** — flash-attention gate, graph safety multiplier,
  `/api/metrics` memory components, K80 model templates.
- **`llama/compat-k80/` re-audited for `b12177`** — the full chain (`001` +
  `1000`–`1006`) applies cleanly on a fresh llama.cpp clone; only `1001` needed
  re-basing (a new `ggml-cuda` include shifted its hunk), and `ggml-cuda` compiles
  green (nvcc 11.4.3, `sm_37`, `GGML_CUDA_NCCL=OFF`).
- **New in `b12177`: the `GGML_CUDA_NCCL` allreduce path** — ON by default, needs
  NCCL ≥ 2.17. The builder image ships no NCCL, so the option degrades to a
  warning and is inert for the K80 payload; future builds must stay NCCL-free or
  pass `-DGGML_CUDA_NCCL=OFF`.

**Gates.** `go build` / `go vet` / `go test` green (53 packages; the MLX stack is
excluded — a pre-existing builder link issue, not a regression). Full local
payload: CPU preset + `llama_cuda_v11_linux` (`sm_37`–`sm_86` CUBIN) + Go binary,
reporting `ollama version is 2.4.0-sync`.

**K80 benchmark matrix.** The original 8-model v0.40.16 matrix (4k ctx,
128-token generations, thermal-controlled) is preserved in
[Benchmarks → Historical archive — v0.40.16 8-model matrix](#historical-archive--v04016-k801006-8-model-matrix),
along with the newer-line results that supersede it; do not mix the two engine
lines.

**Before merge to `main`.** sm37 CI canary + full pipeline (build → deploy →
canary → models → throughput → mcp) on the sm37 runner, and the
`nemotron-3.5-bolt:e4b` follow-up. Rollback assets are verified pullable
(`ollama37:sync-v0.40.13-c293a5a6`, `ollama37:pre-sync-rollback`); the agent
judge pin is unchanged.

## Upstream sync v0.40.21

> **Consolidated into `main` (2026-12-19; HPC Q2_0 series added
> 2026-12-19/20).** `main` now carries this line: upstream v0.40.21 /
> llama.cpp b12973 + the fork overlay — the `llama/compat-k80/` series
> **1000–1020** (1015/1016 and the 1001 mutex fix from the official
> upstream-reference line, `origin/ref/upstream-k80` `e5c14f614`; the HPC Q2_0
> series **1017–1020** — 1017 fast dequant, 1018 F32 MMVQ decode, 1019 VMAD,
> 1020 aligned shadow cache — plus the Go `keplerDenseBatch` dense-Kepler
> prefill-batch rule), the fork Go K80 semantics plus the official Kepler Go
> tuning, and the launch-count CI. The `sync/upstream-v0.40.21*` branches
> remain as history. Overlay map and the update workflow for the next upstream
> tag: [`docs/upstream-sync.md`](docs/upstream-sync.md) ("Current state", §9);
> HPC campaign: [`docs/k80-hpc-optimizations-2026-12-20.md`](docs/k80-hpc-optimizations-2026-12-20.md).

The `sync/upstream-v0.40.21` branch merges upstream tag **`v0.40.21`**
(`e0e730131`, llama.cpp **`b12973`**) on top of the v0.40.16 line. 80 commits /
414 files / +44333/−4668, mostly MLX/mlxrunner and `cmd/launch` (inert on the
K80, still compiled). Full analysis:
[`docs/upstream-sync-delta-v0.40.21.md`](docs/upstream-sync-delta-v0.40.21.md).

- **First upstream line that runs `qwen4`.** The `qwen4` pre-tokenizer landed in
  llama.cpp b12969; v0.40.21 adds the Go side (`renderer:"qwen4"`,
  `parser:"qwen4"`, the `h_nextn` VRAM component). The previous line failed with
  `unknown pre-tokenizer type: 'qwen4'` (5 deterministic load failures in the
  prod log).
- **Structural merge** per the path policy
  ([`docs/upstream-sync.md`](docs/upstream-sync.md) §3): `llama/compat/001` taken
  from upstream verbatim (b12973 + `tools/mtmd/mtmd-model.cpp` hooks — vision in
  scope), `LLAMA_CPP_VERSION` → b12973, fork docs/CI divergences kept; all six
  structurally sensitive Go/CMake files auto-merged, and the fork's six semantics
  re-verified live (FA gate, graph multiplier, `/api/metrics` ghost flagging,
  functiongemma fallback, sorted tool defs, VRAM components).
- **`llama/compat-k80/` re-audited for `b12973`** — the full chain
  (`001` v0.40.21 + `1000`–`1007`) applies byte-identical, no rebase; pre-Volta
  re-audit of the 551-commit window: GDN SIMT FP32 fallback confirmed for sm_37,
  FA indexed-bias never reaches the MMA (guarded) path, no deprecations; new
  patch **1007** (nvcc 11.4 EDG `if constexpr` port for the b12969
  `mul_mat_q_few` kernel), compile-verified at sm_37 and sm_80.
- **Builder: Go 1.26.10 → 1.26.11** (upstream `go.mod`); gates green
  (`go build` / `go vet` / `go test`, 45 packages, MLX excluded as pre-existing).
  Full clean build: patch chain applied via CMake `PATCH_COMMAND`, `ggml-cuda`
  green, 154 sm_37 ELF sections in the payload, `ollama version is 2.4.0-sync`.
  Image: **`ollama37:sync-v0.40.21-cd1b73b`** (two-payload layout).
- **Two pre-existing findings (documented, not fixed in this sync)** — A1:
  single-GPU runners on host GPU ≥ 1 mis-account VRAM (Go host-name keying vs
  runner-local log token); A2: qwen4's vision-graph allocation is invisible to
  `/api/metrics`. See the delta doc §6.

**K80 benchmark — v0.40.21 line.** The 2×K80 qwen2.5/qwen4 numbers on v0.40.21-k80.1007 and
their 2026-12-20 re-measurement on v0.40.21-k80.1020, with the placement and
mmproj-fallback caveats, are in
[Benchmarks → v0.40.21 line on 2× K80](#v04021-line-on-2-k80-qwen25qwen4).
Full protocol, the placement study (incl. the no-op
`OLLAMA_GRAPH_SAFETY_MULTIPLIER` finding) and the vision OOM analysis:
[qwen4 K80 runbook](docs/qwen4-k80-runbook.md).

**Dec-13 K80 benchmark (`v0.40.21-k80.1014`).** v0.40.21-k80.1014 (v0.40.21 sync +
K80 patches 1008–1013 + 1014, image
`ollama37:phase0-vmad1014-20261213T102745Z`, a local validation build and not a
published release tag) 4k engine comparison — and its 2026-12-20
re-measurement on v0.40.21-k80.1020 — are in
[Benchmarks → Same-protocol comparison — Track A](#same-protocol-comparison--track-a-4k-210-char-prompt-one-k80-die-128-tokens),
and its capability matrix (vision, text tasks, context ladder) is
preserved in
[Benchmarks → Historical archive — v0.40.21-k80.1014 capability matrix](#historical-archive--v04021-k801014-capability-matrix-dec-13-build-one-k80).

## Building for other GPUs

The published image now targets the whole 470-era datacenter range (`sm_37` through
`sm_86`, Kepler through Ampere), but **only the K80 is tested** — the other architectures
are compiled in and should load, yet are unvalidated, so you are on your own there.

For cards **outside** that range — Ada (RTX 40-series) and Hopper (H100), which need
CUDA 12+ and a newer driver — you have to build it yourself: `CMakePresets.json` ships
`CUDA 12` / `CUDA 13` presets for them. Note that moving to a newer CUDA/driver **drops
K80 support** — the very thing this project pins CUDA 11.4 / driver 470 to keep. See
[docker/README.md](docker/README.md).

## Troubleshooting

The most common K80 snag: `nvidia-smi` works inside the container but Ollama reports **0
GPUs**, because the host is missing the UVM device files. Fix it on the host with:

```bash
nvidia-modprobe -u -c=0
```

This and other issues (GPU not detected, model load failures, build problems) are covered
in [docker/README.md](docker/README.md#troubleshooting).

## Documentation

- **[docker/README.md](docker/README.md)** — full build system: architecture, build
  commands, configuration, and troubleshooting.
- **[docs/branching.md](docs/branching.md)** — branch taxonomy, release snapshots and
  the canonical version-to-branch mapping.
- **[docs/upstream-sync.md](docs/upstream-sync.md)** — how the fork is kept in sync
  with upstream Ollama tags, and the `llama/compat-k80/` patch workflow.
- **[CLAUDE.md](CLAUDE.md)** — development process and contribution workflow.
- **[Upstream Ollama](https://github.com/ollama/ollama)** — the original project.

## Contributing

Issues and pull requests are welcome — Tesla K80 compatibility reports and fixes
especially. See the [issue tracker](https://github.com/dogkeeper886/ollama37/issues).

## License

MIT, the same as upstream Ollama. See [LICENSE](LICENSE).

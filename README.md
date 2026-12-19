# Ollama37

**Run modern LLMs on the NVIDIA Tesla K80.** This repository is a fork of
[ollama37](https://github.com/dogkeeper886/ollama37) — itself a fork of
[Ollama](https://github.com/ollama/ollama) that restores CUDA compute capability
3.7 — so a 2014-era K80 can serve today's models (Gemma, Qwen, DeepSeek, and more)
long after upstream dropped Kepler support.

**Upstream sync v0.40.21.** This line merges upstream tag `v0.40.21`
(llama.cpp `b12973`) — the first upstream line that runs `qwen4`
(pre-tokenizer + renderer/parser) — with every K80 semantic re-applied on top
of the v0.40.16 line. **Consolidated into `main` on 2026-12-19**: `main` is
now the v0.40.21 engine line plus the fork overlay (K80 patch series
1000–1016, Go K80 semantics incl. the official upstream-reference tuning,
build/CI/docs); the `sync/upstream-*` branches are historical. See
[Upstream sync v0.40.21](#upstream-sync-v04021) (and the v0.40.16 section
below for the previous line).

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
- [How It's Built](#how-its-built)
- [Upstream sync v0.40.21](#upstream-sync-v04021)
  - [Phase 1 K80 benchmark (2026-12-13)](#phase-1-k80-benchmark-2026-12-13)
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
`ornith-1.5:9b`, `nemotron-3.5-bolt:e4b` (see the
[benchmark matrix](#k80-benchmark-matrix)).
The v0.40.21 line adds `qwen2.5:0.5b` (71 tok/s decode) and
`qwen4:35b-a3b-q4_K_M` (35B MoE, ~5.4 tok/s text decode; vision via CPU encode —
see the [qwen4 K80 runbook](docs/qwen4-k80-runbook.md)).

The **Phase 1 candidate** (v0.40.21 sync + K80 patches 1008–1013 + 1014, a local
validation image) additionally loads `ornith-1.5:9b`, `bonsai-2:9b` and
`ifm/k2-horizon:7b` at 8k on one K80 with 100% GPU placement. Its 4k engine
comparison, vision/task results and usable-context ladder are in the
[Phase 1 K80 benchmark](#phase-1-k80-benchmark-2026-12-13).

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

### K80 benchmark matrix

Measured on a dedicated K80 die (11.4 GiB, driver 470.256.02), away from the
production instance: throwaway container per run, `OLLAMA_KEEP_ALIVE=0` (fresh
load per request), `OLLAMA_KV_CACHE_TYPE=f16`, `OLLAMA_NUM_PARALLEL=1`,
`num_ctx=4096`, temperature 0, thinking off, fixed ~40-token prompt,
128-token generations, timings from the API payload. The K80's 149 W cap
throttles clocks under sustained load, so the matrix was thermal-controlled —
back-to-back runs on the same die, order alternated across models, 20 s cooldown
between pairs.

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

**Notes.** `k2-horizon:7b` and `ornith-1.5:9b` decode about 1.9× faster than on
the previous line (`v0.40.13`) — a genuine llama.cpp `b11963`→`b12177` engine
gain. `nemotron-3.5-bolt:e4b` regressed on the new line (MoE decode path) and is
flagged for a follow-up issue before release.

> **Newer line:** the v0.40.21 + K80-patch candidate results are in the
> [Phase 1 K80 benchmark](#phase-1-k80-benchmark-2026-12-13). The table above is
> the historical v0.40.16 matrix, kept for comparison; do not mix the two engine
> lines.

**Before merge to `main`.** sm37 CI canary + full pipeline (build → deploy →
canary → models → throughput → mcp) on the sm37 runner, and the
`nemotron-3.5-bolt:e4b` follow-up. Rollback assets are verified pullable
(`ollama37:sync-v0.40.13-c293a5a6`, `ollama37:pre-sync-rollback`); the agent
judge pin is unchanged.

## Upstream sync v0.40.21

> **Consolidated into `main` (2026-12-19).** `main` now carries this line:
> upstream v0.40.21 / llama.cpp b12973 + the fork overlay — the
> `llama/compat-k80/` series **1000–1016** (1015/1016 and the 1001 mutex fix
> from the official upstream-reference line, `origin/ref/upstream-k80`
> `e5c14f614`), the fork Go K80 semantics plus the official Kepler Go tuning,
> and the launch-count CI. The `sync/upstream-v0.40.21*` branches remain as
> history. Overlay map and the update workflow for the next upstream tag:
> [`docs/upstream-sync.md`](docs/upstream-sync.md) ("Current state", §9).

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

### K80 benchmark — v0.40.21 line

2× K80 (22.9 GB VRAM), throwaway container on port 11437,
`OLLAMA_CONTEXT_LENGTH=32000`, KV f16, FA off, `NUM_PARALLEL=1`; fresh load per
request; variants interleaved per run with a 60 s thermal guard (149 W/die cap —
4 guard firings, no clock throttling: ≤ 88 W load, 73 °C peak). 25 runs, zero
NaN/abort.

| Model | Quant | Load (s) | Decode (t/s) | Prefill (t/s) | Notes |
|---|---|---|---|---|---|
| qwen2.5:0.5b | gguf | 2.4 | 71 | 150 | single GPU, 1.95 GiB; exact-string + tool call |
| qwen4:35b-a3b-q4_K_M (text) | Q4_K_M | 11–21 | 5.4 | 42.8 | 2× K80; prefill at ~15.3k tokens; 8.4 GiB weights on GPU / ~25 GiB host |
| qwen4:35b-a3b-q4_K_M @ 8k ctx | Q4_K_M | 11–21 | 5.8 | — | 11.6 GiB weights on GPU (the fit changes, not just KV); zero swap delta |
| qwen4 vision (CPU encode) | Q4_K_M | — | 6.3–6.8 | — | `MTMD_BACKEND_DEVICE=none`; 8.7–9.4 s/image encode; **hard 500 without it** |

`qwen4` decode is RAM-bound (~25 GB of MoE experts CPU-side) — expected for a
35B model on 22.9 GB VRAM; q4_K_M is the only viable GGUF. Full protocol, the
placement study (incl. the no-op `OLLAMA_GRAPH_SAFETY_MULTIPLIER` finding) and
the vision OOM analysis: [qwen4 K80 runbook](docs/qwen4-k80-runbook.md).

### Phase 1 K80 benchmark (2026-12-13)

Local validation candidate: **v0.40.21 sync + K80 patches 1008–1013 + 1014
(VMAD dp4a fallback)**, llama.cpp `b12973`
(`59b716523f1ba73be12a9f0f51eb4c072b7fa523`), image
`ollama37:phase0-vmad1014-20261213T102745Z`
(`sha256:4b6b7eca70d7218166643acddc7ad6f5f13ef38115ce266970961b68fc89c41d`,
source `07e0f0735675b902b50d57c5956cf62bea9e4bc6`). This is a local validation
build, **not a published release tag**. The maintainer comparison used
`ollama37:main-f63c465` (commit `f63c4653985d235d7deba0be612cedd9c1f31226`,
version 2.3.0; tag/date provenance, no VCS stamp in the binary) and the control
`ollama37:sync-v0.40.16-0e9a897b` (commit
`0e9a897b65fd17ad8794b557f62b2cb50ac64353`; VCS-verified).

Protocol: one K80 die (`GPU-39db3229…`, 149 W cap, OCuLink), throwaway container
per run, `OLLAMA_KEEP_ALIVE=0`, KV f16, `NUM_PARALLEL=1`, FA off, 4k ctx,
temperature 0, thinking off, 128-token generation, 3 pairs, 20 s between pairs;
timings from `/api/generate`. The prompt is the recovered 210-char K80
description prompt (58/56/54 tokens), **not** the ~40-token prompt of the
v0.40.16 matrix — treat this as an adapted comparison.

**4k decode/prefill (candidate; medians, n=3, min–max in Notes):**

| Model | Quant | Load (s) | Decode (t/s) | Prefill (t/s) | Notes |
|---|---|---|---|---|---|
| ornith-1.5:9b | Q4_K_M | 4.85 | **15.02** | 36.55 | 14.87–15.02; 33/33 GPU; 11,162 MiB; visible answer |
| bonsai-2:9b | Q2_0 | 3.70 | **15.07** | 31.59 | 15.07–15.24; 33/33 GPU; 8,313 MiB |
| ifm/k2-horizon:7b | Q4_K_M | 3.67 | **15.24** | 37.72 | 15.24–15.39; 37/37 GPU; 6,093 MiB; tag `7b`, 9.0B params |

**Ornith engine comparison (same prompt, same frozen Q4_K_M):**

| Engine | Load (s) | Decode (t/s) | Prefill (t/s) | Notes |
|---|---|---|---|---|
| maintainer `main`@f63c465 (2.3.0) | 3.19 | 14.22 | 44.06 | 14.19–14.35; `think:false` ignored → all 128 tokens in `thinking`; no vision projector loaded; 7,807 MiB |
| candidate (above) | 4.85 | **15.02** | 36.55 | +5.57% decode vs main; 11,162 MiB |
| control `sync-v0.40.16-0e9a897b` | 4.99 | 7.52 | 28.92 | 7.44–7.52; historical reference only |

**What changed vs the v0.40.16 matrix.** The candidate decodes Ornith at 15.02 vs
6.38 published (+2.35×), Bonsai at 15.07 vs 8.79 (+1.71×), and K2 at 15.24 vs
6.47 (+2.36×). These are **whole-runtime** numbers on a different engine line
and an adapted prompt, not a kernel attribution. The local v0.40.16 control
rerun measured 7.52 (the published 6.38 is not directly comparable); the
maintainer's `main` measured 14.22, so the ~17 tok/s he reported was not
reproduced on this 149 W-capped K80. `main` cannot load Bonsai-2 (Q2_0
unsupported) or K2 Horizon (`unknown architecture 'k2-horizon'`).

**Capability summary (candidate, one K80):**

| Model | 8k placement | Vision | Text tasks (7×3) | Highest verified text ctx | Peak VRAM @8k |
|---|---|---|---|---|---|
| ornith-1.5:9b | 33/33 GPU | 3/3 + 3/3 at **4096** (8192 OOM) | 10/21 | 65,536 (full GPU) | 11,426 MiB (99.9%) |
| bonsai-2:9b | 33/33 GPU | 3/3 + 3/3 at **8192** | 9/21 | 65,536 (full GPU) | 8,577 MiB |
| ifm/k2-horizon:7b | 37/37 GPU | N/A (no projector) | 13/21 | 32,768 (partial CPU offload; 8k full GPU) | 6,933 MiB |

Text tasks = C, Python, SQL, terminal, mock tools (MCP-equivalent protocol),
DE→FR, EN→FR, three repeats each, deterministic scoring; vision is scored
separately. Context ladder used f16 KV and a 20-minute cap: 256k was not met
(128k timed out; 256k only with full CPU offload for Ornith/Bonsai and OOM for
K2). Full protocol, raw data and caveats are recorded in the Phase 1 benchmark
report (2026-12-13).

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
- **[docs/upstream-sync.md](docs/upstream-sync.md)** — how the fork is kept in sync
  with upstream Ollama tags, and the `llama/compat-k80/` patch workflow.
- **[CLAUDE.md](CLAUDE.md)** — development process and contribution workflow.
- **[Upstream Ollama](https://github.com/ollama/ollama)** — the original project.

## Contributing

Issues and pull requests are welcome — Tesla K80 compatibility reports and fixes
especially. See the [issue tracker](https://github.com/dogkeeper886/ollama37/issues).

## License

MIT, the same as upstream Ollama. See [LICENSE](LICENSE).

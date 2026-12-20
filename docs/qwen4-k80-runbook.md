# Running qwen4:35b-a3b-q4_K_M (and qwen2.5) on the 2× Tesla K80

Measured 2026-12-05 as **`v0.40.21-k80.1007`** (the `v0.40.21` sync line;
image `ollama37:sync-v0.40.21-cd1b73b`, version `2.4.0-sync`, llama.cpp
`b12973`), and re-measured on 2026-12-20 as **`v0.40.21-k80.1020`**
(`main@52431932e` + Go `keplerDenseBatch` + K80 patches 1017–1020) — see
[2026-12-20 re-measurement — v0.40.21-k80.1020](#2026-12-20-re-measurement--v04021-k801020)
near the end. The `v0.40.21-k80.1007` sections below are kept as historical. Companion docs:
[`upstream-sync-delta-v0.40.21.md`](upstream-sync-delta-v0.40.21.md) (sync
analysis, incl. the A1/A2 findings), [`../llama/compat-k80/README.md`](../llama/compat-k80/README.md)
(engine patches, b12973 re-audit) and the
[README `Benchmarks` section](../README.md#benchmarks) (centralized
old-vs-new comparison).

## Hardware / why the numbers look the way they do

- 2× Tesla K80 (11 441 MiB each, 22.9 GB total VRAM), driver 470.256.02, CUDA 11.4,
  149 W/die cap (298 W/GPU). No clock throttling was observed in any measurement
  (≤ 88 W load, 73 °C peak).
- 23 GiB RAM (~20 GiB available) + 43 GiB swap. qwen4 is 36.1 GB of weights:
  ~8.4–11.6 GB land on the K80s, ~15–25 GB stay CPU-side (mmap). Swap usage stayed
  at 1.3–1.9 GiB across all runs — the CPU side mostly fits in RAM; decode is
  RAM/PCIe-bound, not swap-bound.

## Container (test, port 11437)

```bash
docker run -d --name ollama37-test --runtime=nvidia --gpus all \
  -p 11437:11434 \
  -e OLLAMA_KV_CACHE_TYPE=f16 \
  -e OLLAMA_NUM_PARALLEL=1 \
  -e OLLAMA_DEBUG=1 \
  -e OLLAMA_CONTEXT_LENGTH=32000 \
  -v ollama37-data:/root/.ollama:ro \
  ollama37:sync-v0.40.21-cd1b73b
```

**`OLLAMA_CONTEXT_LENGTH` is mandatory.** qwen4's native context is 1 048 576;
without the pin the server would attempt a ~20+ GB KV allocation. 32 000 is the
tested default; for short-context workloads use the per-request override
`"options": {"num_ctx": 8192}` (no restart).

Production (11435) stays on its pinned image; this container is throwaway
(`/root/.ollama` is the prod store, mounted read-only — models are already in it:
`qwen4:35b-a3b-q4_K_M` + mmproj, `qwen2.5:0.5b`, …).

## VRAM placement

| Config | Weights on GPU | Weights on host | Notes |
|---|---|---|---|
| Default auto (32k ctx) | 8.4 GiB (7.4 + 1.0) | ~25 GiB | 42/42 layers "offloaded" (fit), MoE experts stay CPU-mapped; graph reservation ~1.14 GiB/die (safety multiplier 2.5) |
| `num_ctx: 8192` (per-request) | **11.6 GiB** (8.9 + 2.7) | ~15 GiB | the smaller fit changes the split, not just KV; +0.4 tok/s decode, zero swap delta |
| `OLLAMA_GRAPH_SAFETY_MULTIPLIER=1.25` | 8.4 GiB (identical) | ~25 GiB | **no-op for qwen4** — the multiplier scales the Go-side prediction only; `common_params_fit` (engine) makes the real split, and 36.1 GB > 22.9 GB VRAM regardless |
| `OLLAMA_NUM_GPU=1` / single die | — | — | not recommended: 11.4 GiB cannot take the model + graphs, and the A1 accounting bug (below) makes single-GPU-on-GPU≥1 free-VRAM estimates wrong |

Fresh load ≈ 11–21 s (mmap page-in; ~11 s with a warm page cache).

## Measured performance (qwen4:35b-a3b-q4_K_M, text)

Interleaved A/B (variants alternated per run; 60 s thermal guard when a die > 70 °C;
4 guard firings, no throttling). 25 runs, zero NaN/abort.

| Metric | Default (32k) | 8k ctx |
|---|---|---|
| Decode (mean of 3, 64-tok gen) | **5.43 tok/s** (4.96–5.84) | **5.83 tok/s** (5.61–6.12) |
| Prefill @ ~15.3k tokens (mean of 2) | **42.8 tok/s** (42.6–42.9) | n/a (15k > 8k ctx → HTTP 400) |
| Load (warm / cold) | 10.7 / 21 s | same |

Thinking mode: qwen4 is a thinking model (`/think high` default effort). A 64-token
budget is fully consumed by the thinking channel — budget ≥ 50 extra tokens for the
answer in `response` (the 16k needle answer appeared verbatim at 128 tokens).
`/no_think` is honored (`thinking` empty, e.g. `27*43` → `1161`).
Tool calls: parse correctly **via `/api/chat`** (e.g. `get_weather` with correct
args). In this fork `/api/generate` does not support the `tools` field for this
renderer — use `/api/chat`.

Correctness @ 16k context: 15 279-token needle document — the embedded vault phrase
was recovered verbatim (in `thinking`; in `response` with a larger budget).

### qwen2.5:0.5b (smoke gate)

71 tok/s decode (11-tok probe; runner-internal 64.7), prefill ~150 tok/s, load 2.4 s,
1.95 GiB on one GPU, exact-string compliance + parsed tool call. Runner args
confirmed `--flash-attn off --cache-type-k f16 --cache-type-v f16`.

## Vision (user scope: text **and** vision)

**As shipped (no extra env): vision is NOT usable on 2×K80 — hard HTTP 500.**
The vision projector (mtmd) is pinned to the runner's *first visible* CUDA device
(`mtmd-subcontext.cpp:55-62`), which in the default 2-GPU placement is the die
holding 94% of the LLM (10.76/11.44 GiB). Its F32/VEC worst-case compute buffer
(4657.81 MiB — F32 cuBLAS pinned pre-Volta, patch 1005; FA gated off, patch 1003)
cannot fit the ~0.7 GiB left → `cudaMalloc` OOM at request time → the runner exits
mid-encode (no CPU fallback in the request path). Every image request returns
`500 unexpected EOF`. Deterministic (reproduced across containers and sessions).

**Working configuration: `MTMD_BACKEND_DEVICE=none`** (CPU projector):

```bash
docker run -d --name ollama37-test --runtime=nvidia --gpus all \
  -p 11437:11434 \
  -e OLLAMA_KV_CACHE_TYPE=f16 -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_DEBUG=1 \
  -e OLLAMA_CONTEXT_LENGTH=32000 -e MTMD_BACKEND_DEVICE=none \
  -v ollama37-data:/root/.ollama:ro \
  ollama37:sync-v0.40.21-cd1b73b
```

- The runner inherits container env (`llm/llama_server.go`: `cmd.Env = os.Environ()`),
  so the plain `-e` is enough.
- Measured: `mtmd_backends: using CPU backend`, 4657.81 MiB buffer in system RAM
  (swap untouched), **CPU encode 8.7–9.4 s/image** (`image decoded (batch 1/1) in
  ~9 s`), correct object-level description of the test image (512 px photo: white
  bicycle road-marking on dark asphalt + autumn leaves — all objects right),
  fresh-placement total ≈ 35.8 s (load 11 + encode 9 + prefill + 64-tok decode at
  6.3–6.8 tok/s), GPU VRAM unchanged from text-only.
- **GPU steering is blocked as shipped**: `MTMD_BACKEND_DEVICE=cuda1` cannot
  resolve — the fork's per-die discovery probes run `--list-devices` with one die
  visible (remapped to `CUDA0`), so any `cuda1` token dies the probe
  (`invalid device: cuda1` → both dies filtered → `gpu_count=0`). No token points
  at the second die and survives the 1-die probe. Fixing this means changing the
  fork's discovery design or an upstream mtmd change — out of scope of this sync.
- Per `porting-k80.md` §2 this is the documented trade-off, not a silent
  degradation: vision works at ~9 s/image CPU encode; the GPU encode path is a hard
  OOM on this VRAM layout.

## 2026-12-20 re-measurement — v0.40.21-k80.1020

Re-measured on 2026-12-20 as **`v0.40.21-k80.1020`** (`main@52431932e` +
Go `keplerDenseBatch` + K80 patches 1017–1020; build root
`/home/mcarrere/bench-k80/hpc-k80-20261219/e2e-align`). Same protocol as
`v0.40.21-k80.1007`: fresh `ollama serve` per run (`keep_alive 0s`),
`OLLAMA_CONTEXT_LENGTH=32000`, KV f16, `NUM_PARALLEL=1`, 2× K80 both visible,
149 W caps, 60 s thermal guard at >70 °C (never triggered; max 60 °C). Central
old-vs-new comparison:
[README → Benchmarks → v0.40.21 line on 2× K80](../README.md#v04021-line-on-2-k80-qwen25qwen4).

### qwen4:35b-a3b-q4_K_M — decode (64-token generations, 3 runs per variant, interleaved)

| Metric | 32k default (env ctx) | 8k ctx (override) | `v0.40.21-k80.1007` reference | Δ vs `k80.1007` |
|---|---|---|---|---|
| Decode (median, min–max) | **13.975** (13.666–14.074) tok/s | **14.889** (14.739–14.921) tok/s | 5.43 (4.96–5.84) / 5.83 (5.61–6.12) tok/s | **+158 %** / **+155 %** |
| Load (median, min–max) | 27.28 (26.84–29.03) s | 30.73 (30.69–32.63) s | 10.7 warm / 21 cold | inflated — mmproj OOM retry (caveat 2) |
| Peak VRAM (die0 / die1) | 10830 / 11076 MiB | 10790 / 11151 MiB | — | ~21.4–21.9 GiB total |

### qwen4 — prefill (~15.3k-token needle, 2 runs)

| Metric | `v0.40.21-k80.1020` | `v0.40.21-k80.1007` reference | Δ |
|---|---|---|---|
| Prefill (median, min–max) | **76.605** (76.43–76.78) tok/s | 42.8 (42.6–42.9) tok/s | **+78.9 %** |
| Prompt tokens | 15,194 | 15,279 | −0.56 % (regenerated needle, caveat 1) |
| Load (s) | 27.71–27.96 | 10.7 warm / 21 cold | inflated — mmproj OOM retry (caveat 2) |

### Placement (`v0.40.21-k80.1020`, 42/42 layers across 2×K80)

| Config | GPU model buffers | Notes |
|---|---|---|
| 32k default | **13.58 GB** — CUDA0 4729 + KV 31 + compute 1141 MiB; CUDA1 8856 + KV 125 + compute 1145 MiB | peak 10.8 / 11.1 GiB per die (~21.4 GiB total) |
| 8k override | **15.95 GB** — CUDA0 5718 + KV 12 + compute 329 MiB; CUDA1 10237 + KV 28 + compute 331 MiB | peak 10.8 / 11.2 GiB per die (~21.9 GiB total); the smaller fit keeps more experts on GPU and decodes ~7 % faster |

The `v0.40.21-k80.1007` runbook placement was 8.4 GiB GPU at 32k / 11.6 GiB at 8k — the new
consolidated Go/fit placement puts substantially more MoE experts on GPU. This
whole-build placement change (plus K80 patches 1008–1016) explains much of the
qwen4 gain; **1017/1019/1020 are Q2_0-only and do not affect qwen4**.

### Caveats (2026-12-20 run)

1. **Regenerated needle.** The needle file is the `v0.40.21-k80.1007` recipe (69,216 chars,
   same sha) but re-tokenizes to 15,194 prompt tokens vs the old 15,279
   (−0.56 %; the exact old corpus was lost). Prefill is prompt-length-normalized,
   so the comparison is valid within that delta.
2. **mmproj GPU-buffer OOM → automatic CPU retry (every run).** Each run's
   first `llama-server` startup aborted (core dump) on the ~861 MiB projector
   buffer `cudaMalloc` OOM on CUDA0 — the dies are ~full after model+KV+compute
   placement. Ollama retried with the CPU projector and all requests completed
   HTTP 200. The crash/retry cycle inflates the 27–33 s load numbers — they are
   not a prefill-compute number.
3. **Thinking-budget EMPTY artifact.** 2 of the 6 decode runs (32k-r2, 8k-r3)
   came back EMPTY: the 64-token budget was fully consumed by the thinking
   channel (298 / 282 thinking chars, 0 response chars). Same prompt/budget as
   `v0.40.21-k80.1007` — a protocol artifact, not a failure
   (`done_reason=length`, no error).
   Swap usage 2.2 → 3.5 GiB during the decode runs.
4. **qwen2.5:0.5b smoke (`v0.40.21-k80.1020`):** response exactly
   `K80-OK-2026`, 43 prompt / 11 gen tokens, decode **84.56 tok/s**
   (`v0.40.21-k80.1007` ~71, +19 %), prefill 86.78 tok/s
   (`v0.40.21-k80.1007` ~150 — single 43-token prompt, in-request warm-up
   effect; old value approximate), load 3.085 s (`v0.40.21-k80.1007` 2.4 s),
   1951 MiB on die 0, 25/25
   layers on CUDA0, `n_ctx 32000`, `n_batch 512`.
5. **Vision** CPU encode 8.7–9.4 s/image: unchanged from the `v0.40.21-k80.1007` runbook
   (not re-run).

## Known limitations (this line)

1. **A1 — single-GPU runner on host GPU ≥ 1 mis-accounts VRAM** (pre-existing fork
   bug, not a merge regression — see the delta doc §6). The Go side keys runner
   buffers by host name while the (single-visible-die) runner logs `CUDA0`, so
   `VRAMByGPU`/`GetDeviceInfos`/`updateFreeSpace` undercount that die (observed:
   ~10 GiB inflated "available"). Multi-GPU runners and GPU0 placements are
   unaffected. Fix (filed, follow-up): remap the runner-local token to the host
   device at parse time using the launch's visible-device list.
2. **A2 — qwen4's vision-graph allocation (~1.8 GiB on GPU0) is invisible to
   `/api/metrics`** (no `mtmd_context` line emitted for qwen4; bonsai's is
   parsed). Trust `nvidia-smi` for physical VRAM.
3. **Decode is RAM-bound** (~5.4–5.8 tok/s) — expected for a 35B MoE with ~25 GB
   of experts on CPU; q4_K_M is the only viable GGUF (bf16 = 114 GB, nvfp4 =
   MLX-only).
4. Load-time `warmup: … cudaMalloc failed` for the 1472×1472 dummy batch is a
   **non-fatal, expected warning** in this config (it appears even for text-only
   loads; the request-time retry is what kills the as-shipped vision path).
5. Store mount must be `:ro` for the throwaway container (a writable prod store
   risks recommendation-snapshot writes; model blobs are content-addressed and
   never modified, but keep it clean).

## Reproduce

1. Image: `ollama37:sync-v0.40.21-cd1b73b` (build: `OLLAMA_VERSION=2.4.0-sync
   ./build-local.sh --clean` then `docker build --build-arg
   OLLAMA_VERSION=2.4.0-sync --build-arg GIT_COMMIT=<short-sha> -f
   docker/runtime/Dockerfile.local -t ollama37:sync-v0.40.21-<short-sha> .`).
2. Container: commands above (add `MTMD_BACKEND_DEVICE=none` for vision).
3. Benchmark protocol: fresh placement per run (`"keep_alive": "0s"` in every
   request), prefill measured with a ~15.3k-token needle prompt
   (`prompt_eval_count` 14 000–17 000), decode with a 1k-ctx prompt + 64 tokens,
   variants interleaved, `nvidia-smi` + `free -h` around each run, 60 s guard when
   a die > 70 °C.

# Syncing the fork with a new upstream Ollama release

The fork carries two kinds of work over upstream Ollama: Go-level behaviour the K80 needs
(memory estimate, flash-attention gate, metrics, templates) and a numbered patch series on
the pinned llama.cpp. A sync lands both on top of one immutable upstream tag, on a
dedicated branch, without ever touching `main` until the gates pass.

This document is the procedure. The K80 *porting* rules — never bend the builder, benchmark
every ported optimization — live in [porting-k80.md](./porting-k80.md).

## Current state — consolidated 2026-12-19

`main` **is** the upstream v0.40.21 / llama.cpp `b12973` engine line plus the fork overlay
below. The historical `sync/upstream-*` branches (including `sync/upstream-v0.40.21-k80`,
merged into `main` on 2026-12-19 as a real merge, first parent the v2.3.9 fork lineage with
its audit doc, second parent the validated sync tip `07e0f0735`) are kept for reference only —
do not cut new work from them. The official upstream-reference line
(`origin/ref/upstream-k80`, `e5c14f614`) has been incorporated: patch 1001 now carries its
mutex fix, patches 1015/1016 and the launch-count CI come from it, and its Kepler Go tuning
(default ctx 4096 without FA, `disableDefaultDraft`, 512 MiB `--fit` target, MoE batch 1024,
minimal GPU-subset placement, 15 s discovery timeout, `remapRunnerDeviceName`) is merged into
the fork Go semantics.

### The fork overlay

Everything fork-owned lives in these places; everything else is upstream v0.40.21 untouched.
When updating, touch only this list:

**llama.cpp — patches only** (no direct edits to fetched sources):

- `llama/compat-k80/` — the numbered patch series **1000–1020**, applied **after**
  upstream's `llama/compat/` by the FetchContent `PATCH_COMMAND` chain.
  `llama/compat-k80/README.md` is the manifest (one row per patch).
- `llama/server/CMakeLists.txt`, `llama/server/CMakePresets.json` — the compat-k80 apply
  hook and the `llama_cuda_v11_linux` preset (CUDA 11.4, `sm_37`–`sm_86` CUBIN).

**Go-level K80 semantics:**

- `envconfig/config.go` — `OLLAMA_GRAPH_SAFETY_MULTIPLIER`, `OLLAMA_KV_CACHE_TYPE`
- `llm/llama_server.go` (+`_test.go`) — `LlamaServerFlashAttention` hardware gate,
  `PredictServerVRAM` graph headroom / hybrid KV / qwen4exp PLE exclusion,
  `keplerFitTargetMiB` `--fit` target, `--image-max-tokens` vision cap,
  per-device VRAM component parsing, `remapRunnerDeviceName`
- `ml/device.go` (+`_test.go`) — CUDA 11.4 FA support (Volta-only, #385)
- `server/metrics.go` (+`_test.go`) — `GET /api/metrics`
- `server/sched.go` (+`_test.go`) — `serverMetrics` counters, `keplerMoEBatch1024`,
  `keplerDenseBatch`, `hasKeplerDevice`, `bestMinimalGPUSubsetFit`,
  `applyAutomaticGenerationBatch`
- `server/routes.go` (+`routes_options_test.go`) — `/api/metrics` route,
  `disableDefaultDraft` (Kepler), default ctx 4096 when the GPUs cannot run FA
- `discover/runner.go` — 15 s bootstrap/refresh timeout (multi-die Kepler)
- `template/template.go`, `template/functiongemma.{gotmpl,json}` (+testdata)
- `tools/tools.go` (+`_test.go`)

**Build / docker / CI / docs:**

- `build-local.sh`, `docker/` (Makefile, compose files, runtime + builder Dockerfiles,
  `.env.example`)
- `.github/workflows/` (`pipeline`, `test-canary`, `test-launches`, `test-models`,
  `test-throughput`, `test-mcp`, `pr-check`, …), `.github/actions/` (`identify-host`,
  `setup-tests`), `cicd/` (runner scripts, `tests/`, launch-count baseline
  `cicd/tests/launches.json`)
- fork docs: `docs/k80-*.md`, `docs/porting-k80.md`, `docs/upstream-sync-delta-*.md`,
  `docs/qwen4-k80-runbook.md`, `docs/server-log-metrics.md`, `LLAMA_CPP_VERSION`,
  the `README.md` K80 sections, `archive/` (retired v1 test framework)

## 0. Ground rules

- **Target an immutable tag**, never upstream `main`. Record its SHA.
- **One branch per sync**, cut from `main`: `sync/upstream-<tag>`.
- **`main` stays deployable** on the previous release throughout; production keeps serving it.
- **Never re-pin the agent judge** (`cicd/scripts/judge-up.sh`) to a build under test.

## 1. Prepare

```sh
git remote add upstream https://github.com/ollama/ollama.git   # once
git fetch upstream --tags
git merge-base main upstream/v<tag>        # record it
git switch -c sync/upstream-v<tag> main
```

Record the rollback assets before building anything: the previous release image and the
judge image digest must be pullable.

Since v0.40.13, llama.cpp is **not vendored**: `LLAMA_CPP_VERSION` names the pinned ref,
`llama/server/CMakeLists.txt` fetches it with FetchContent, upstream's `llama/compat/`
patches are applied at configure time, and the fork's `llama/compat-k80/` series is
applied right after (see [section 5](#5-the-llamacompat-k80-patch-series)).

## 2. Delta analysis

Before merging, answer three questions in a report committed to the sync branch:

1. **What did upstream absorb?** Anything natively supported in the pinned llama.cpp
   (architectures, kernels, gates) is dropped from the fork's patch series, not duplicated.
2. **What did the fork change and where does it live now?** The engine rewrite
   (cgo → llama-server) moved Go semantics: map each fork behaviour onto its new home
   (`llm/llama_server.go`, `server/`, `discover/`, `model/`, `create/`).
3. **Which old `llama/patches/*.patch` still matter?** Classify each as upstream-owned,
   fork-added, absorbed, or obsolete under the new engine.

## 3. Structural merge

```sh
git merge --no-commit --no-ff upstream/v<tag>
```

Resolve per path, by intent:

| Path | Policy |
|---|---|
| `cicd/`, `docker/`, `docs/` (fork pages), `.github/`, `build-local.sh` | keep fork |
| `llama/`, `ml/`, `cmake/`, root `CMakeLists.txt`, root `Dockerfile`, `LLAMA_CPP_VERSION` | take upstream; fork additions come back in Phase 3/4 |
| `convert/`, `runner/`, `kvcache/`, `sample/` | accept upstream deletions |
| `harmony/`, `thinking/` | take upstream; port fork deltas only |
| `llm/`, `server/`, `discover/`, `model/`, `template/`, `api/`, `cmd/` | take upstream structure, re-apply fork semantics in Phase 4 |
| `go.mod`, `go.sum` | take upstream |

Never resolve a conflict by keeping a stale textual copy of fork code on a rewritten
engine — re-express the behaviour instead. Commit the merge (no green build expected).

## 4. Go layer

Re-apply fork semantics one commit per area, then gate:

```sh
go build ./... && go vet ./... && go test ./...      # CPU-only, as pr-check.yml runs it
```

Current areas: graph safety multiplier (+ `OLLAMA_GRAPH_SAFETY_MULTIPLIER`), flash-attention
gate on CUDA < 11.8, `/api/metrics` K80 baselines, template/renderer fallbacks.

## 5. The `llama/compat-k80` patch series

Ordered `*.patch` files applied to the fetched llama.cpp **after** `llama/compat/`,
against the pinned `LLAMA_CPP_VERSION`. `llama/compat-k80/README.md` is the manifest:
one row per patch with the issue it answers.

Rules:

- Numbering starts at **1000** to stay disjoint from upstream's compat numbers.
- One concern per patch; it must apply after the whole chain, not just after upstream.
- A kernel that cannot compile under CUDA 11.4 is CMake-gated off and filed — the K80
  build stays green.

Adding a patch:

```sh
# scratch tree at the pinned ref, sibling of llama/
git clone --depth 1 --branch "$(cat LLAMA_CPP_VERSION)" https://github.com/ggml-org/llama.cpp wc
cd wc
# The loop is one-shot: plain `git apply` fails on a tree where the patches
# are already applied. Start from a fresh clone (or use --3way) when re-running.
for p in ../llama/compat/*.patch ../llama/compat-k80/1*.patch; do git apply "$p"; done
git commit -am base            # freeze the chain as the diff base
# ... edit the source ...
# The diff base is this scratch repo, so run git from inside wc/:
git diff > ../llama/compat-k80/1NNN-<slug>.patch
```

Then verify, in this order:

1. `git apply --check` the new patch on a fresh chain (`compat` + all `1*.patch`).
2. Compile the touched target under nvcc 11.4 / sm_37 (scratch image, or the builder).
3. For a CPU-side patch, compile the `cpu` preset under GCC 10.
4. Ship it: rebuild the runtime image, then test on the K80.

Fast runtime check without a full image rebuild: build `libggml-cuda.so` in a scratch tree
with the same architecture list and bind-mount it over the shipped one:

```sh
docker run -d --runtime nvidia -v /path/to/build/bin/libggml-cuda.so.0.28.0:/usr/lib/ollama/cuda_v11/libggml-cuda.so:ro ...
```

### Pre-Volta constraints — the checklist for the next sync

Every new upstream llama.cpp release must be re-audited against these; the fork's patches
exist because of them.

| Constraint | Where it bites | Fork answer |
|---|---|---|
| `cublasGemmEx` / `*Ex` batched need cc ≥ 5.0 | every cuBLAS matmul | 1000: legacy `cublasSgemm*` + `CUBLAS_GEMM_DEFAULT` |
| BF16 GEMM (`CUDA_R_16BF`) needs cc ≥ 8.0 | small-matrix matmul keeps BF16 | 1005: pin compute type F32 pre-Volta |
| `CUBLAS_GEMM_DEFAULT_TENSOR_OP` needs Volta | matmul algorithm choice | 1000 |
| MMA_F16 flash attention needs CUDA 11.8+ on cc ≥ 7.5 | `fattn.cu` NaN | 1003: Volta-only else VEC |
| CUDA graphs gated to Ampere upstream | decode launch cost | 1002: keep them on Kepler |
| No autoboost clock filler between dies | K80 decode clock drop | 1001 |
| `__CUDA_ARCH_LIST__` only from nvcc ≥ 11.5 | ollama cannot filter unmatched GPUs | 1006: emit `ARCHS` from CMake |
| AMX / AVX512-BF16 / AVX-VNNI CPU variants need GCC 11 + binutils 2.36 | `cpu` preset build | 1004: compiler feature guards |
| cuBLAS paths gated away on pre-Volta (`use_blas` needs fast FP16; `ssm-scan` SSD needs Turing) | conv2d/conv3d, Mamba | no patch — verify the gate still exists |

## 6. Build entry

- Presets live in `llama/server/CMakePresets.json`; the K80 preset is
  `llama_cuda_v11_linux` (`OLLAMA_RUNNER_DIR=cuda_v11`, `sm_37`–`sm_86` `-real` CUBIN).
  **Not `cuda_v12`**: the runner dir names the ABI, and `cuda_v12` selects
  `filterOldCUDADriver`, which hides the K80 on 470 drivers.
- The payload is **two builds**, as upstream's root Dockerfile does: the `cpu` preset
  installs `llama-server` and the core libraries to `dist/lib/ollama/`, the CUDA preset
  installs the backend and bundled CUDA runtime to `dist/lib/ollama/cuda_v11/`.
- `cmake --build <dir> --preset <name>` resolves presets from the **current working
  directory**, not from `<dir>`. From the repo root only the root presets exist
  (`Default`, `MLX Metal`), so the build fails; the Dockerfiles pass targets instead
  (`--target llama-server --target llama-quantize` for `cpu`, `--target ggml-cuda` for
  `llama_cuda_v11_linux`).
- Builder pins stay: CUDA 11.4, GCC 10, CMake 4. Only Go tracks upstream's `go.mod`.

## 7. Validation gates

1. **Local image + smoke matrix** (per iteration, minutes): build
   `ollama37:sync-<tag>-<sha>`, run it beside production on another port, check CUDA
   detection (`compute=3.7` via `cuda_v11`), `/api/metrics`, and one short generation per
   model family present in the store. Each family proves a different path: DeltaNet
   (`qwen3.5`), tool/thinking parsers (`deepseek-r1`), BF16/vision models (`gemma4`,
   `qwen3-vl`), embeddings.
2. **CI canary** (`test-canary.yml` on sm37): the pinned v2.3.4 judge must still call word
   salad garbage and pass a sound reply. The judge model only exists on the runner.
3. **Full matrix** (`pipeline.yml` on sm37): build → deploy → canary → models → throughput →
   mcp, with throughput compared against the previous release.
4. Spot-check `sm61`/`sm86` for the multi-arch CUBIN claim.

## 8. Release

PR the sync branch into `main` (merge commit, keep history), update
`.env.example`/docs, and rehearse the rollback: redeploy the previous release image,
judge pin unchanged. Reserve unsuffixed `vX.Y.Z` tags for the official
`dogkeeper886/ollama37` repository; fork-local builds use a scoped version such as
`v2.4.0-k80.1020` and an `OLLAMA_VERSION=2.4.0-k80.1020` binary.

## 9. Updating the consolidated `main` to a newer upstream tag

Since the 2026-12-19 consolidation, `main` rides the upstream engine line directly; the
`sync/upstream-*` branch dance (§1–§8) is the historical procedure. For a new upstream tag
(e.g. `v0.40.22` / a newer llama.cpp), the overlay above is what gets re-landed:

```sh
git fetch upstream --tags
git switch -c sync/upstream-v<tag> main
git merge --no-ff upstream/v<tag>      # resolve per the §3 table: take upstream, keep fork overlay
```

1. **Re-pin the engine:** update `LLAMA_CPP_VERSION` to the tag's llama.cpp ref.
2. **Re-audit the patch chain** with the scratch-tree loop (§5, "Adding a patch"):
   fresh clone at the pinned ref → apply `llama/compat/*.patch` then
   `llama/compat-k80/[0-9]*.patch` in numeric order (`git apply --check` per patch,
   strict pre-image match) → rebase any patch whose pre-image drifted (keep the series
   green: a patch that no longer applies means upstream absorbed or moved the code —
   classify it, drop it if absorbed, rebase otherwise). Walk the
   §5 "Pre-Volta constraints" checklist against the new llama.cpp window.
3. **Re-apply the Go overlay** one commit per area (§4): re-land the fork behaviours
   listed in "The fork overlay" onto the new `llm/`, `server/`, `discover/`, `ml/`,
   `envconfig/`, `template/`, `tools/` files, preserving both the fork semantics and
   any upstream behaviour that the overlay must coexist with. If
   `origin/ref/upstream-k80` (or its successor) has moved, take its K80 tuning
   delta first and reconcile — it tracks the same engine line.
4. **Gates:** `go build ./... && go vet ./... && go test ./...` (excluding
   `mlx`/`mlxrunner` on Linux); then the §7 gates — local image + smoke matrix,
   sm37 CI canary, full pipeline, and `test-backend-ops` on the K80
   (MUL_MAT correctness bar). The launch-count gate (`test-launches.yml`) fails any
   model whose GPU launch count grew: if a legitimate edit changes counts, update
   `cicd/tests/launches.json` with the new baseline and say why in the commit.
5. **Land:** merge the sync branch into `main` (keep history), keep the old
   `sync/upstream-*` branches as history.

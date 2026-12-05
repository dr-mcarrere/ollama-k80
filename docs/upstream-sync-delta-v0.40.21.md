# Phase 0 delta analysis — sync to upstream v0.40.21

Generated 2026-12-05 on branch `sync/upstream-v0.40.21` (cut from
`sync/upstream-v0.40.16-qwen4`, which carries the qwen4 engine prep: pin
b12177 → b12969, 001 re-base text-only, 1001/1003/1006 re-base, new 1007).
Feeds Phases 1–4 of the sync plan. All findings verified against local git
objects, a `git merge-tree --write-tree` dry-run, and a scratch llama.cpp
tree at `b12973` (`/home/mcarrere/scratch-llama-b12973/llama.cpp`).

## Verified SHAs

| Item | Value |
|---|---|
| Branch tip before merge | `b8c51fefd` (4 fork commits over `sync/upstream-v0.40.16` tip `e903cef71`) |
| Target tag `v0.40.21` | `e0e730131950d51c7a75b4381237212d9d1652e1` (annotated tag; **no `upstream/v0.40.21` branch exists — merge the tag**) |
| Merge-base (branch, v0.40.21) | `d63b702609c4300a2ca07be2bdb0adb9834725e5` — the v0.40.16 tag commit itself |
| `LLAMA_CPP_VERSION` | `b12969` (branch) → `b12973` (upstream; conflict — take upstream, matches its 001 re-base) |
| `MLX_VERSION` | `54a70511f…` → `6a4891e5b…` (bumped); fork does not build MLX — inert, take upstream |
| Upstream `go.mod` / `go.sum` | `go 1.26.10` → **`go 1.26.11`** + x/sync v0.25.0, x/sys v0.50.0, x/crypto v0.59.0 (05414188a) — **builder image must be rebuilt to Go 1.26.11 before the Go gate** |
| Rollback assets (2026-12-05) | `ollama37:sync-v0.40.13-c293a5a6` (`8449819978f7` — the image the prod container runs on 11435, healthy), `ollama37:sync-v0.40.16-0e9a897b` (`e3a7f6b38232`), `ollama37:pre-sync-rollback` (`d4fb57d3262c`) all local; judge pin `v2.3.4@sha256:2804a259…` (`cicd/scripts/judge-up.sh:15`) resolvable, unchanged. Note: the `ollama37:latest` tag was re-pointed to an external build (`824f13206c8b`) today at 20:17; the prod container is unaffected (it runs `8449819978f7`) and rollback uses the explicit tags. |

Delta size: 80 upstream commits, 414 files, +44333/−4668. Concentrated in
`mlxrunner/` (inkling2, molmo3, qwen4_exp, gemma4, phonon, ripple — the bulk
of the lines), `model/` (qwen4 renderer +269 + reference tests +937 +
testdata template +220; molmo3; inkling2), `create/` (qwen4_exp +38, molmo3,
inkling2), `cmd/launch/` (codex_app, opencode, pi_catalog), `openai/`
(mid-stream SSE errors, shared response IDs), `server/` (sched 51/39, routes
86/9, show_safetensors, model_caches, prompt; **`metrics.go` zero diff**),
`llm/` (llama_server 73/8, server.go +6), `api/types.go` +128
(multi-license), `types/model/structured.go` +11 (structured output),
`Dockerfile` −25 (jetpack5 stage), `cmake/local.cmake` 78/20,
`llama/server/CMakePresets.json` 1/34, `llama/server/CMakeLists.txt` −3
(jetpack5 branch), `envconfig/config.go` 3/3, `llama/compat/001` 20/20.
Zero diff upstream: `ml/` (fork FA gate — no conflict), `template/`,
`thinking/`, `harmony/`, `server/metrics.go`, `tools/`.

## 1. What did upstream absorb?

- **llama.cpp pin b12177 → b12973** via four bump commits (b12257 #19646,
  b12651 #19865 + jetpack5 removal, b12910 #20086, b12973 #20145). The window
  carries: the `mtmd` rename (b12257, `clip.cpp` → `tools/mtmd/mtmd-model.cpp`),
  the **qwen4 pre-tokenizer** (b12969, 74e7f44 "model: qwen4 (#33626)"),
  FA with indexed bias (2a335259c), GDN replay (d35dc4d9e), Pascal matvec
  fusion off (10152bc4a), BF16 `supports_op` tightening (3fcb10c06), and new
  kernels (inkling2, fusion, internal-ops, fp8, mmq-few, sleep). **Nothing
  from the fork's patch series is absorbed** — the full chain (upstream 001 +
  1000–1007) applies byte-identical to b12973 (§3).
- **qwen4 Go side** (5b221ce2b "New model (#20144)", 13 files/+1739):
  `model/renderers/qwen4.go` + its reference tests/testdata, `model/parsers/`
  qwen35 +5 and `parsers.go` alias (`Qwen35Parser{closedThinkPrefill: true}`),
  `llm/llama_server.go` `h_nextn` in `bufferSizeRegex` (qwen4exp MTP buffer
  VRAM component).
- **New upstream features, taken as-is** (no fork interaction): molmo3
  (renderer/parser/MLX + server grounding), inkling2 (MLX + renderer),
  Gemma 4 tool-call repair, openai mid-stream SSE error frames + shared
  response IDs, multi-license display, `ServingContextLength`, structured
  output (`FormatFrames`/`prepareStructuredOutput` + `types/model/structured.go`),
  drop chunks after parser error (0af46ed42), disabled-thinking → lowest
  level mapping (563261918), Claude Code fixed local context + deferred tool
  loading, `OLLAMA_NUM_PARALLEL` default 1 → 0 (backend default; prod compose
  pins `=1` explicitly → unaffected), Vulkan iGPU mmap + Windows
  `--load-mode no-host`, sm120 preset, jetpack5 support deletion, go 1.26.11.
- **Docs restructuring.** Fork pages (`upstream-sync.md`, `porting-k80.md`,
  `server-log-metrics.md`, `upstream-sync-delta*.md`) confirmed absent from
  upstream v0.40.21 — no name collision. Fork-divergent pages (local-only
  framing, cloud sections removed, `docs/api.md` + `docs/development.md`
  deleted by d92668cfd) keep the fork side per the v0.40.16 docs policy.

## 2. Where does the fork's work live now?

| Fork behaviour | Home after this sync |
|---|---|
| Graph safety multiplier + `OLLAMA_GRAPH_SAFETY_MULTIPLIER` | `llm/llama_server.go` (`PredictServerVRAM`), `envconfig/config.go` |
| Flash-attention gate (CUDA 11.4, Volta-only, #337/#385) | `llm/llama_server.go` (`LlamaServerFlashAttention`), `ml/device.go` (`FlashAttentionSupported`) — `ml/` zero diff upstream, no conflict |
| Per-device VRAM components (weights/KV/graph) | `llm/llama_server.go` (`VRAMComponents`, `componentsByDevice`) — `bufferSizeRegex` gains `h_nextn` **from upstream**, no fork delta needed |
| `/api/metrics` with K80 baselines (#98) | `server/metrics.go` (fork-only, added by the merge), `server/routes.go` (route), `server/sched.go` (counters) |
| functiongemma template fallback + escape-args parser (#38) | `template/functiongemma.*`, `template/template.go` — `template/` zero diff upstream |
| Sorted tool definitions / tool-call args (#555) | `tools/tools.go` — zero diff upstream |
| compat-k80 patch series 1000–1007 | `llama/compat-k80/` — re-audited vs b12973 (§3), all clean |
| llama.cpp loader hooks (001) | `llama/compat/001` — **taken from upstream v0.40.21 verbatim** (b12973 offsets + `tools/mtmd/mtmd-model.cpp` hooks; qwen4 vision is in scope, superseding the qwen4 branch's text-only 001) |
| K80 build entry (`llama_cuda_v11_linux` preset) | `llama/server/CMakePresets.json`, `llama/server/CMakeLists.txt`, `build-local.sh`, `docker/` |

## 3. Which fork patches matter under b12973?

Scratch tree `/home/mcarrere/scratch-llama-b12973/llama.cpp` at b12973
(`59b716523`), chain applied cumulatively, `git apply --check` each:

| patch | result at b12973 | notes |
|---|---|---|
| 001 (v0.40.21 version) | ✅ clean | 2 files / 10 hunks: `src/llama-model-loader.cpp` (6) + `tools/mtmd/mtmd-model.cpp` (4) |
| 1000 cublas pre-Volta | ✅ clean | context unchanged in window |
| 1001 clock pinning | ✅ clean | byte-identical to its b12969 base |
| 1002 kepler cuda graphs | ✅ clean | |
| 1003 FA guard cuda11 | ✅ clean | guard still lands at `fattn.cu` `mma_f16_ok` |
| 1004 cpu variant guards | ✅ clean | |
| 1005 cublas bf16 pre-Volta | ✅ clean | |
| 1006 arch list from cmake | ✅ clean | |
| 1007 mmq-few if-constexpr | ✅ clean | **compile-verified**: `mmq-few.cu` builds under nvcc 11.4.3 (kilo-compilecheck:cuda11.4, `-std=c++17`) for `sm_37` and `sm_80` |

**No rebase of any patch needed.** `b12969..b12973` = 4 commits (hexagon
conv2d_dw split `59b716523`, vulkan pool1d `8c9895f1b`, rpc alloc_size
`b9fcf77a4`, ui `2d4f84836`) — zero `ggml-cuda/` or model-loader files
touched, so the qwen4 branch's b12969 re-bases hold at b12973.

**Pre-Volta re-audit of the full b12177..b12973 window (551 commits):**

- `d35dc4d9e` GDN replay: the SIMT `gated_delta_net_cuda` kernel gains a
  `replay` template param — pure FP32 SIMT (no wmma/ldmatrix/cp.async/bf16),
  `if constexpr (replay)` on a template param (EDG 11.4 safe). Dispatch: MMA
  path requires `ampere_mma_available` + cc ∈ {GA10X, Ada, Blackwell, GB10}
  → cc 370 rejected → SIMT replay path selected. Correct, no patch.
- `4b69c79cc` GDN `supports_op`: arch-neutral q/k stride check (falls back to
  CPU if they diverge — correctness-preserving).
- `111f42974` short-conv fusion: host-only dispatch relaxation; fused kernels
  are plain F32 SIMT (inkling2.cu), no arch gating; only Inkling-2-style
  graphs match → existing K80 workloads untouched.
- `2a335259c` FA with indexed bias (QSA full-attention layers): biased ops
  are **never dispatched to the MMA kernel** (the K80's NaN path, 1003
  guards it); they take VEC (decode) or TILE (prefill). The VEC path gained
  an `if constexpr (indexed_bias)` variant (plain int32 table gather + float
  add — SIMT-safe); the non-indexed instantiation is semantically unchanged.
  Bonus: `fattn_normalize` 0/0 → 0 (instead of NaN) now guards every
  division site, including the K80 path. Residual: the indexed-VEC variant is
  new code — covered by the qwen4 runtime smoke (G5/G6).
- `10152bc4a` Pascal matvec fusion: K80 (370) was already excluded
  (`cc <= PASCAL` → `cc < VOLTA`); unchanged.
- `3fcb10c06` BF16 `supports_op` tightening: arch-neutral; BF16-input ops
  that were previously (incorrectly) accepted now fall back to CPU.
- New `.cu` files in window: `fp8` (empty TU on CUDA < 11.8), `fusion`
  (host-only, zero kernels), `inkling2` / `internal-ops` / `sleep` (plain
  SIMT), `mmq-few` (cp.async + NVFP4 sections self-gated at
  `__CUDA_ARCH__ >= 800` / `CUDART >= 11080`; register-based fallback for
  all archs; 1007 fixes the EDG issue). No unconditional arch-11.4 hazards.
- No sm_37/Kepler deprecation, hard-fail, or removed pre-Volta SIMT/FP32
  fallback anywhere in the window (full-window `ggml-cuda/` diff grepped).
- GDN sm_37 SIMT FP32 fallback: **confirmed present and selected at b12973
  for cc 370** (re-verified for qwen4's linear-attention layers).

## 4. Conflict forecast (`git merge-tree --write-tree HEAD v0.40.21`, 2026-12-05)

10 content conflicts + 4 delete/modify; the six structurally sensitive
Go/CMake files **auto-merge cleanly** (fork semantics must be re-verified
post-merge, not textually resolved):

| File | Outcome |
|---|---|
| `LLAMA_CPP_VERSION` | CONFLICT (b12969 vs b12973). **Take upstream: b12973** (consistency with the upstream 001 re-base). |
| `llama/compat/001-llama-cpp-hooks.patch` | CONFLICT. **Take upstream v0.40.21 verbatim** (b12973 offsets + mtmd-model.cpp hooks) — vision in scope; supersedes the qwen4 branch's text-only 001. |
| `envconfig/config.go` | CONFLICT. Keep both: upstream `NumParallel` default 0 + fork `GraphSafetyMultiplier` func and map entry; `gofmt` after. |
| `docs/api/authentication.mdx`, `docs/api/openai-compatibility.mdx`, `docs/capabilities/thinking.mdx`, `docs/cloud.mdx`, `docs/docs.json`, `docs/faq.mdx`, `docs/openapi.yaml` | CONFLICT. **Keep fork side** (intentional local-only divergence: cloud/ollama.com sections removed, `docs.json` drops the `/development` redirect to the deleted page, `faq.mdx` fork context default, `openapi.yaml` fork local framing); only integrate an upstream hunk if it documents newly-local behaviour from this delta. |
| `.github/workflows/release.yaml`, `.github/workflows/test.yaml` | DELETE/MODIFY (fork deleted upstream CI, 29cb9d3a2/84210db18). **Keep deletion** (`git rm`). |
| `docs/api.md`, `docs/development.md` | DELETE/MODIFY (fork removed "pages that are false for this fork", d92668cfd). **Keep deletion** (`git rm`). |
| `server/sched.go`, `server/routes.go`, `llm/llama_server.go`, `llm/llama_server_test.go`, `llama/server/CMakePresets.json`, `llama/server/CMakeLists.txt` | Auto-merge (no textual overlap: fork work post-merge-base is in `llama/compat*`, `LLAMA_CPP_VERSION`, docs, CI). **Verify post-merge**: fork `serverMetrics` field + 4 counter sites in sched.go; FA gate / graph multiplier / `VRAMComponents` + `h_nextn` regex + upstream `noShiftNumPredict` machinery in llama_server.go; `/api/metrics` route + upstream `ServingContextLength`/`Licenses` in routes.go; fork `llama_cuda_v11_linux` preset intact vs upstream sm120 + jetpack5 deletion in CMakePresets.json; `compat-k80.cmake` include + jetpack5 branch deletion in CMakeLists.txt. |

## 5. The qwen4 gap chain (why v0.40.21 is the first runnable line)

- `qwen4:35b-a3b-q4_K_M` failed on the prod v0.40.13 line (b11963) and would
  fail identically on the v0.40.16 line (b12177): `error loading model
  vocabulary: unknown pre-tokenizer type: 'qwen4'` — the pre-tokenizer string
  landed in llama.cpp **b12969** (74e7f44 "model: qwen4 (#33626)").
- v0.40.21 additionally carries the Go side the registry manifest demands:
  `renderer:"qwen4"` (`model/renderers/qwen4.go`), `parser:"qwen4"`
  (`Qwen35Parser{closedThinkPrefill: true}` via the parsers alias), and the
  `h_nextn` buffer kind in `llm/llama_server.go`'s `bufferSizeRegex`
  (qwen4exp's MTP block — without it the fork's VRAM prediction drops a
  component).
- The manifest's `"requires":"0.40.21"` is a pull-time-only semver gate
  (`checkPullRequires`, `server/images.go:1412`); the fork's `v2.4.0`
  versioning passes it — not a blocker.
- `qwen2.5:0.5b` (`runner: ggml`) is served by the same llama-server at
  b12973 — no regression risk; it is the smoke gate (G3).

## 6. Findings post-merge (2026-12-05)

- **Merge surface as forecast.** The six structurally sensitive files
  (`server/sched.go`, `server/routes.go`, `llm/llama_server.go`,
  `llm/llama_server_test.go`, `llama/server/CMakePresets.json`,
  `llama/server/CMakeLists.txt`) all auto-merged with zero textual overlap;
  the post-merge diff on fork files is 403 insertions / 60 deletions, entirely
  upstream content. `server/sched.go` merged byte-identical to upstream plus
  the 18-line fork `serverMetrics` overlay (field + 4 counter sites); the
  `contextShift bool` on the runner ref is **upstream's** field (coexists with
  the API-level `Shift *bool`), not a fork leftover. `template/`, `tools/`,
  `ml/`, `server/metrics.go` have zero net diff (blob-identical).
- **NCCL.** Re-confirmed inert on the NCCL-free builder at b12973: configure
  logs `Could NOT find NCCL` + a multi-GPU performance warning only; the
  default-ON `GGML_CUDA_NCCL` path (unchanged since b12177) degrades to a
  warning. Build stays green with no flag.
- **Go gate (Phase 3).** On the rebuilt builder (`go1.26.11`, image
  `314fa93abf05`): `go build ./...` ✓, `go vet ./...` ✓,
  `go test $(go list ./... | grep -vE 'mlx|mlxrunner')` ✓ — 45 packages ok,
  0 failures (~2 min). Module cache fetched only x/sync v0.25.0 / x/sys
  v0.50.0 / x/crypto v0.59.0. The mlx dlopen link failure on glibc 2.28
  remains pre-existing and excluded.
- **Six fork-semantics areas verified intact** (semantic audit of the merged
  tree): graph safety multiplier (in the `PredictServerVRAM` total), FA gate
  (support check inside the `userSet` branch — gate wins over opt-in),
  `/api/metrics` ghost-flagging (only while a model is loaded), functiongemma
  fallback, sorted tool defs, VRAM components. The `h_nextn` kind now matches
  `bufferSizeRegex` and is counted in per-device totals (pre-merge it matched
  nothing) — a strict improvement, with a dedicated test
  (`llm/llama_server_test.go:3193`). Pre-existing caveat (not a merge
  regression): the labeled `vram_breakdown` struct has only Weights/KVCache/
  Graph fields, so auxiliary kinds (h_nextn, layer input, rotation, output,
  RS) appear in `vram_by_gpu` but not in the three labeled components.
- **Full clean build (Phase 4).** `OLLAMA_VERSION=2.4.0-sync ./build-local.sh
  --clean` (~33 min): fresh llama.cpp clone at b12973 (`59b716523`), the full
  patch chain (001 v0.40.21 + 1000–1007) applied via CMake PATCH_COMMAND with
  zero errors, `ggml-cuda` green, **154 sm_37 ELF sections** in
  `dist/lib/ollama/cuda_v11/libggml-cuda.so` (9-arch sweep, 1386 sections
  total), `dist/bin/ollama --version` → `2.4.0-sync`. No new-kernel nvcc 11.4
  failures — the mmq-few / fattn-vec / GDN instantiations compile with
  warnings only (1007 carries the EDG fix; GDN replay is template-param
  `if constexpr`).
- **Builder cache miss.** The `rockylinux:8` base tag had moved, invalidating
  every builder layer → one full GCC 10 + CMake 4 source rebuild (~40 min
  one-off). Recommendation (deferred, not part of this sync): pin the base by
  digest in `docker/builder/Dockerfile` to restore layer caching.
- **Smoke matrix (Phase 5): G1–G5 all PASS** on `ollama37:sync-v0.40.21-cd1b73b`
  (2× K80, test port 11437): both GPUs `compute=3.7` via `cuda_v11`, patch-1006
  arch line present, zero NCCL lines; `/api/metrics` idle = 2 GPU entries, no
  ghost (idle baseline 121 MiB/die); qwen2.5:0.5b exact-string generation at
  ~71 tok/s decode + parsed tool call, runner args `--flash-attn off
  --cache-type-k f16 --cache-type-v f16`; bonsai-2:2b thinking + k2-horizon
  tool call both parse on the merged Go tree; qwen4 one-token probe: **no
  `unknown pre-tokenizer type: 'qwen4'`**, mmproj (840.7 MiB) loaded with
  vision encoder, `h_nextn` line present and parsed, 42/42 layers fit, ~9 GiB
  weights on the K80s / ~25 GiB host, prefill 7.7 tok/s on the probe.
- **A1 — pre-existing fork bug, NOT a merge regression (diagnosed 2026-12-05,
  not fixed in this sync).** Single-GPU runners placed on host GPU ≥ 1 are
  mis-keyed in the Go VRAM tracking: the runner (launched with
  `CUDA_VISIBLE_DEVICES=<host ID>`, one visible device, `--main-gpu` rewritten
  to 0 by `singleLlamaServerGPUPlacement`) logs its buffers as `CUDA0`, while
  `vramByDevice`/`componentsByDevice`/`systemFreeAtLoad` are keyed by the host
  name `CUDA1` — so that GPU's resident VRAM is invisible to `VRAMByGPU`,
  `GetDeviceInfos`, `VRAMComponents` and `updateFreeSpace` (observed: ~10 GiB
  inflated "available" on a 10.5 GiB-resident GPU1). Evidence it pre-dates
  this sync: the device-keying code is byte-identical pre/post merge (merge
  diff touches none of it), and the engine prints runner-local ordinals
  identically at b12177 and b12973 (emission, naming and `main_gpu` selection
  byte-identical; no `-S` hits in the window). Origin: fork `/api/metrics`
  (b203b56eb, #98) × upstream single-GPU filter (#13317) + MainGPU rewrite
  (#16031). Correct fix (filed as follow-up): at parse time, remap each runner-
  local token to the host device name using the launch's visible-device
  mapping (position in `CUDA_VISIBLE_DEVICES`), keeping the host-name lookups
  intact. Multi-GPU runners and GPU0 placements are unaffected (local == host
  index).
- **A2 — qwen4 vision-graph blind spot in /api/metrics (minor).** qwen4's load
  emits no `mtmd_context` compute-buffer line (bonsai's does), so its ~1.8 GiB
  vision-graph allocation on GPU0 is absent from the parsed totals (metrics
  `vram_free` 2.6 GiB vs physical 0.77 GiB). Cosmetic for placement (the
  runner's own accounting is correct); noted for the metrics follow-up.

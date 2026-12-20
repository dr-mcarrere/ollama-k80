# Branch naming and release snapshots

This repository separates **upstream sync lines**, **release snapshots**,
**experiments**, and **archived work** by branch prefix. Version IDs follow the
canonical format `<upstream>-k80.<series>` documented in the
[README benchmarks section](../README.md#version-legend):

- `<upstream>` is the upstream Ollama tag (`v0.40.16`, `v0.40.21`).
- `<series>` is the highest K80 compat patch applied, four digits.

## Branch classes

| Prefix | Purpose | Rules |
|---|---|---|
| `main` | Moving integration line; current fork state | Default branch. Tracks `fork/main`. |
| `release/v<upstream>-k80.<series>` | Immutable snapshot of a validated canonical build | Created from the exact validated commit; never force-pushed; used for benchmark/release traceability. |
| `sync/<upstream>[-variant]` | Upstream sync staging and historical line branches | Historical; not the canonical release name. |
| `bench/<topic>` | Experimental benchmark branches | Disposable; keep the topic in the name. |
| `validation/<canonical-version>` | Local validation/worktree branch | Not a published release; may be deleted after validation. |
| `archive/<topic>` | Retired experiments/old names | Read-only history; do not add new work. |

Do not encode dates or build IDs in branch names; dates and commits belong in
the version legend and build records. Use slashes for grouping, lowercase for
the rest.

## Release identity

- Official `dogkeeper886/ollama37` releases use unsuffixed `vX.Y.Z` tags
  (latest official: `v2.3.9`). Reserve those numbers for the official
  repository.
- This fork's binary/API version uses `<release>-k80.<series>`; the current
  build reports **`2.4.0-k80.1020`** in `ollama --version` and
  `/api/version`.
- The Docker/build identity is `v<upstream>-k80.<series>`
  (`v0.40.21-k80.1020`); the source snapshot is
  `release/v0.40.21-k80.1020`.
- If the official maintainer publishes a `v2.4.0`, the next fork build must
  not reuse that bare tag: merge their release and bump the fork suffix
  (`v2.4.1-k80.<series>`), or rebase onto their tag with a new suffix.

## Release snapshots currently published on the fork

| Branch | Canonical version | Commit | Notes |
|---|---|---|---|
| `release/v0.40.16-k80.1006` | `v0.40.16-k80.1006` | `e903cef71` | v0.40.16 sync line; control/matrix build |
| `release/v0.40.16-k80.1007` | `v0.40.16-k80.1007` | `b8c51fefd` | v0.40.16-qwen4 line with patch 1007 |
| `release/v0.40.21-k80.1007` | `v0.40.21-k80.1007` | `1e4eed291` | Dec-5 qwen2.5/qwen4 benchmark build |
| `release/v0.40.21-k80.1014` | `v0.40.21-k80.1014` | `07e0f0735` | Dec-13 Track A candidate |
| `release/v0.40.21-k80.1016` | `v0.40.21-k80.1016` | `6a7d125d8` | Consolidated `main` baseline |
| `release/v0.40.21-k80.1018` | `v0.40.21-k80.1018` | `52431932e` | 1017/1018 + Go `keplerDenseBatch` starting point |
| `release/v0.40.21-k80.1020` | `v0.40.21-k80.1020` | `0513aa412` | Current HPC series (1019/1020 + docs); binary/API `2.4.0-k80.1020` |

The moving `main` branch may advance past the latest release snapshot; create a
new `release/...` branch only after a build is validated and benchmarked.

## Historical and local branches

| Branch | Status |
|---|---|
| `sync/upstream-v0.40.16` | Historical upstream sync line (same tree as release 1006). |
| `sync/upstream-v0.40.16-qwen4` | Historical upstream sync line (same tree as release 1007). |
| `sync/upstream-v0.40.21` | Historical upstream sync line (same tree as v0.40.21-k80.1007). |
| `sync/upstream-v0.40.21-k80` | Historical K80 candidate sync branch (same tree as release 1014); use the release branch for reference. |
| `archive/compat-k80-perf-kernels` | Retired Phase-2 experiment (pre-1014). |
| `archive/consolidation-v0.40.21` | Local-only archive of the pre-HPC consolidation branch (same tree as release 1016). |
| `bench/bonsai2-k80`, `bench/bonsai2-k80-flavors` | Benchmark worktrees; experimental. |
| `validation/v0.40.21-k80.1014` | Local validation worktree for the 1014 candidate; not published. |

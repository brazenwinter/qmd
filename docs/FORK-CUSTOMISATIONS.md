# Fork customisations

This fork adds a **model server** (`qmd serve`) and a **remote client** on top of
upstream `tobi/qmd`, plus a small set of retrieval-performance changes. It is
kept as a rebasable patch series on our fork branch — upstream is pull-only.

This document says **what we changed and why**, so a future rebase can resolve
conflicts deliberately instead of rediscovering each decision.

> Keep this file factual: no hostnames, network addresses, or personal paths.

---

## 1. The model server (`src/serve.ts`)

Upstream has no server component. This fork ships one (`qmd serve`) that holds
the models warm and serves them over HTTP to one or more clients:

- `POST /embed`, `/embed-batch`, `/rerank`, `/expand`, `/tokenize`
- `GET /health` — reports which models are actually loaded
- index endpoints: `/status`, `/collections`, `/search`, `/vsearch`, `/browse`

Backends: `--backend vllm` (OpenAI-compatible `/v1/embeddings` and
`/v1/chat/completions`), plus the older ollama-compatible and local
node-llama-cpp paths.

**Why:** one process holds the embed, rerank and query-expansion models; clients
over the network get the warm models instead of loading their own copies.

### Model names are resolved from the server

`embedModel` / `rerankModel` / `expandModel` are labels; `servedModelId()` and
`servedExpandModelId()` ask `/v1/models` and adopt the served id when the
configured one is not there. `QMD_EMBED_MODEL` and `QMD_RERANK_MODEL` override
the embed and rerank labels.

### Important: the server does NOT own the index

`qmd serve` answers index endpoints, but on this deployment the client's index
lives where the client runs. Scans therefore happen client-side. Shipping the
index to the server would be a separate piece of work.

---

## 2. The remote client (`src/llm-remote.ts`)

`RemoteLLM` implements the `LLM` interface over HTTP (`QMD_SERVER` or
`--server`), so the CLI/MCP can run against a `qmd serve` instance with no local
model files.

- retries transient network errors only (a returned HTTP status is not retried)
- `tokenize()` falls back to a character estimate on failure
- `embedModelName` etc. are labels; the server owns the real models

### Bug fixed here (keep the fix on rebase)

`getActiveRemoteLLM()` used a bare `require(...)` in an ESM module. It now uses
`createRequire` (`3c823c5`).

### Second fix: don't shadow the remote LLM

`setDefaultLlamaCpp()` is bound unconditionally in CLI setup, which bypassed
`QMD_SERVER` — `store.llm` now prefers the active remote client (`ba0600d`).

---

## 3. Retrieval-performance changes (2026-12)

These landed on the same branch after the rebase; each is measured, not
theoretical (numbers from a ~2.3 GB index, 277k vector rows):

### 3a. Remote-embedding boundary fast path (`ac7f5ad`)

`assertRemoteEmbeddingBoundary()` walked every vector row (~128 ms, called
twice per `searchVec`). It now first probes `content_vectors` on its covering
index (~1 ms) and returns immediately when no `remote-openai:*` row exists.
Remote models keep the full row-level check.

### 3b. SQLite mmap (`ac7f5ad`)

`openDatabase()` now sets `PRAGMA mmap_size = 4 GiB` (env
`QMD_SQLITE_MMAP_SIZE`). Best-effort: a database that refuses mmap still opens.

### 3c. Vector-query caps (`ac7f5ad`, `5547672`)

Each vector query is a full sqlite-vec scan. Both expansion loops are capped at
4 (env `QMD_MAX_VEC_QUERIES`):

- `hybridQuery` — original first, vec lines in expansion order, one slot
  reserved for the hyde line; order stays vec-then-hyde.
- `vectorSearchQuery` (`vsearch`) — same cap, same reservation.

Verified the top hit at cap 4 matched the uncapped top hit for test queries.

### 3d. Chunking must use the store's LLM (`2d80043`)

`getLlamaCpp(store)` returns the LOCAL singleton when the store's LLM is a
remote client, so `qmd embed` with `QMD_SERVER` set tried to load a local model
file and failed chunking for every pending doc. Widened `LLMSession`,
`lifecycleFor`, `runWithSession`, `withLLMSessionForLlm` and
`chunkDocumentByTokensWithLlm` to accept the `LLM` interface, and pass
`getLlm(store)` at both chunking call sites.

### 3e. Reindex size cap is configurable (`QMD_REINDEX_MAX_FILE_MB`)

Upstream's `REINDEX_MAX_FILE_SIZE` (10 MB) does not merely skip an oversized
file: `retireIndexedFile()` **deactivates it and drops its vectors**. The cap is
now `QMD_REINDEX_MAX_FILE_MB` (default 10), so raising it keeps large evidence
files indexed and lowering it excludes more.

---

## 4. Embed tuning (from the original fork work)

`QMD_CHUNK_SIZE_TOKENS` (default 800 here — sized for a 2048-token embedding
context), `QMD_CHUNK_CONCURRENCY`, `QMD_EMBED_CONCURRENCY`, `QMD_EMBED_BATCH_SIZE`
are read by the chunk/embed loops. See the CHANGELOG for the history.

---

## 5. Rebase checklist

When moving this fork onto a new upstream release:

1. `git log --oneline <upstream>..HEAD` — six commits, four themes (serve,
   client, perf trio, chunker LLM fix).
2. Conflicts are most likely in `src/store.ts` (searchVec, hybridQuery,
   vectorSearchQuery, chunking) and `src/cli/qmd.ts` (serve wiring, embed model
   resolution).
3. Re-run `tsc --noEmit` and the store tests. The baseline before the last rebase
   was 42 pre-existing failures — compare, don't assume green.
4. Re-verify the two behaviour pins:
   - the **#680 routing test** expects vec-then-hyde order in `hybridQuery`;
   - `serve --backend vllm` must pick up `QMD_EMBED_MODEL` and `QMD_RERANK_MODEL`.
5. Build with `node scripts/build.mjs`; the client binary is `<repo>/qmd` →
   `dist/cli/qmd.js`.
6. Never commit the index database (`*.sqlite` is gitignored).

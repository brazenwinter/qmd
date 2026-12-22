/**
 * serve.ts - QMD model server
 *
 * Runs a lightweight HTTP server that exposes embedding, reranking, and query
 * expansion via a JSON API.  Designed to be started once on a host that has
 * enough RAM/GPU for the GGUF models, so that multiple QMD clients (e.g. in
 * LXC containers) can share the same loaded models over the network.
 *
 * Supports two backends:
 *   - "local"   (default) — loads GGUF models via node-llama-cpp (CPU/Vulkan)
 *   - "ollama" — proxies to an Ollama-compatible server (ollama, rkllama, etc.)
 *
 * Usage:
 *   qmd serve [--port 7832] [--bind 0.0.0.0]
 *   qmd serve --backend ollama [--backend-url http://localhost:11434]
 *
 * Endpoints:
 *   POST /embed           { text: string, options?: EmbedOptions }              -> EmbeddingResult
 *   POST /embed-batch     { texts: string[] }                                   -> EmbeddingResult[]
 *   POST /rerank          { query: string, documents: RerankDocument[] }         -> RerankResult
 *   POST /expand          { query: string, options?: ExpandOptions }             -> Queryable[]
 *   POST /tokenize        { text: string }                                      -> { tokens: number }
 *   GET  /health          -> { ok: true, models: { embed, rerank, generate } }
 *   GET  /status          -> IndexStatus (collection counts, embedding status)
 *   GET  /collections     -> CollectionInfo[] (names, doc counts, last modified)
 *   GET  /search?q=...    -> { results: SearchResult[], total: number }
 *   GET  /browse?limit=N  -> { chunks: [...], total, limit, offset }
 *   POST /vsearch        { query: string, limit?: number }             -> { results: SearchResult[] }
 */

import { createServer, type IncomingMessage, type ServerResponse } from "http";
import {
  LlamaCpp,
  type LlamaCppConfig,
  type EmbedOptions,
  type RerankDocument,
  type EmbeddingResult,
  type RerankResult,
  type RerankDocumentResult,
  type Queryable,
  DEFAULT_EMBED_MODEL_URI,
  DEFAULT_RERANK_MODEL_URI,
  DEFAULT_GENERATE_MODEL_URI,
} from "./llm.js";

import {
  createStore,
  enableProductionMode,
  searchFTS,
  searchVec,
  listCollections,
  type Store,
} from "./store.js";

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const MAX_BODY_BYTES = 50 * 1024 * 1024; // 50MB

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    req.on("data", (chunk: Buffer) => {
      totalBytes += chunk.length;
      if (totalBytes > MAX_BODY_BYTES) {
        req.destroy();
        reject(new Error(`Request body exceeds ${MAX_BODY_BYTES / 1024 / 1024}MB limit`));
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf-8")));
    req.on("error", reject);
  });
}

function json(res: ServerResponse, status: number, body: unknown): void {
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    "Content-Type": "application/json",
    "Content-Length": Buffer.byteLength(payload),
  });
  res.end(payload);
}

/**
 * Concurrency limit for VLLM per-string embedding requests (when the server
 * rejects batch arrays). Reads QMD_EMBED_PARALLELISM (default 8), clamped to
 * a sane upper bound to avoid overwhelming the embed server with HTTP.
 */
function resolveEmbedParallelismForServe(): number {
  const envValue = process.env.QMD_EMBED_PARALLELISM?.trim();
  const parsed = envValue ? Number(envValue) : 8;
  if (!Number.isInteger(parsed) || parsed < 1) return 8;
  return Math.min(parsed, 32);
}

// ---------------------------------------------------------------------------
// Backend interface
// ---------------------------------------------------------------------------

interface ModelBackend {
  embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null>;
  embedBatch(texts: string[]): Promise<(EmbeddingResult | null)[]>;
  rerank(query: string, documents: RerankDocument[]): Promise<RerankResult>;
  expandQuery(query: string, options?: { context?: string; includeLexical?: boolean; intent?: string }): Promise<Queryable[]>;
  tokenize(text: string): Promise<number>;
  health(): Promise<{ models: Record<string, string> }>;
  /** Pre-load embedding contexts at startup (local backend only). */
  warmup(): Promise<void>;
  /** Real runtime GPU/device diagnostics (local backend only). */
  deviceInfo(): Promise<unknown>;
  /** Runtime embedding deployment probe: contexts + VRAM delta. */
  embedServeInfo(): Promise<unknown>;
  dispose(): Promise<void>;
}

// ---------------------------------------------------------------------------
// Local backend (node-llama-cpp)
// ---------------------------------------------------------------------------

class LocalBackend implements ModelBackend {
  private llm: LlamaCpp;
  private config: LlamaCppConfig;

  constructor(config: LlamaCppConfig = {}) {
    this.config = config;
    this.llm = new LlamaCpp(config);
  }

  get rerankModelName(): string {
    return this.llm.rerankModelName;
  }

  get generateModelName(): string {
    return this.llm.generateModelName;
  }

  get embedModelName(): string {
    return this.llm.embedModelName;
  }

  async embed(text: string, options?: EmbedOptions) {
    return this.llm.embed(text, options);
  }

  async embedBatch(texts: string[]) {
    return this.llm.embedBatch(texts);
  }

  async rerank(query: string, documents: RerankDocument[]) {
    return this.llm.rerank(query, documents);
  }

  async expandQuery(query: string, options?: { context?: string; includeLexical?: boolean; intent?: string }) {
    return this.llm.expandQuery(query, options);
  }

  async tokenize(text: string) {
    const tokens = await this.llm.tokenize(text);
    return tokens?.length ?? Math.ceil(text.length / 4);
  }

  async health() {
    return {
      models: {
        embed: this.config.embedModel ?? DEFAULT_EMBED_MODEL_URI,
        rerank: this.config.rerankModel ?? DEFAULT_RERANK_MODEL_URI,
        generate: this.config.generateModel ?? DEFAULT_GENERATE_MODEL_URI,
      },
    };
  }

  async warmup(): Promise<void> {
    await this.llm.warmupEmbedding();
  }

  async deviceInfo(): Promise<unknown> {
    return await this.llm.getDeviceInfo();
  }

  async embedServeInfo(): Promise<unknown> {
    return await this.llm.getEmbedServeInfo();
  }

  async dispose() {
    await this.llm.dispose();
  }
}

// ---------------------------------------------------------------------------
// RKLLama NPU backend
// ---------------------------------------------------------------------------

class OllamaCompatBackend implements ModelBackend {
  private baseUrl: string;
  private embedModel: string;
  private rerankModel: string;
  private expandModel: string;

  constructor(options: {
    url?: string;
    embedModel?: string;
    rerankModel?: string;
    expandModel?: string;
  } = {}) {
    this.baseUrl = (options.url ?? "http://localhost:8080").replace(/\/+$/, "");
    this.embedModel = options.embedModel ?? "qwen3-embedding-0.6b";
    this.rerankModel = options.rerankModel ?? "qwen3-reranker-0.6b";
    this.expandModel = options.expandModel ?? "qmd-query-expansion";
  }

  private async post<T>(path: string, body: unknown): Promise<T> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(`ollama-compat ${path} returned ${res.status}: ${text}`);
    }
    return (await res.json()) as T;
  }

  async embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null> {
    // Format text for Qwen3-Embedding (instruction-based format)
    const formattedText = options?.isQuery
      ? `Instruct: Retrieve relevant documents for the given query\nQuery: ${text}`
      : text;

    const result = await this.post<{ embeddings: number[][] }>("/api/embed", {
      model: this.embedModel,
      input: formattedText,
    });

    if (!result.embeddings || result.embeddings.length === 0) return null;

    return {
      embedding: result.embeddings[0]!,
      model: this.embedModel,
    };
  }

  async embedBatch(texts: string[]): Promise<(EmbeddingResult | null)[]> {
    if (texts.length === 0) return [];

    // Send all texts in one /api/embed call — Ollama API accepts arrays
    // and returns one embedding per input, saving HTTP round-trips.
    try {
      const result = await this.post<{ embeddings: number[][] }>("/api/embed", {
        model: this.embedModel,
        input: texts,
      });

      if (!result.embeddings) return texts.map(() => null);

      return result.embeddings.map((emb) =>
        emb ? { embedding: emb, model: this.embedModel } : null,
      );
    } catch {
      // Fallback to individual embeds if batch fails
      const results: (EmbeddingResult | null)[] = [];
      for (const text of texts) {
        results.push(await this.embed(text));
      }
      return results;
    }
  }

  async rerank(query: string, documents: RerankDocument[]): Promise<RerankResult> {
    // Use the /api/rerank endpoint which uses logit-based
    // cross-encoder scoring (softmax over yes/no token probabilities).
    // This produces accurate relevance scores directly from the NPU.
    const docTexts = documents.map((d) => d.text);

    const result = await this.post<{
      model: string;
      results: { index: number; relevance_score: number }[];
    }>("/api/rerank", {
      model: this.rerankModel,
      query,
      documents: docTexts,
    });

    // Map the response format to QMD's RerankResult format
    const results: RerankDocumentResult[] = result.results.map((r) => ({
      file: documents[r.index]?.file ?? `doc-${r.index}`,
      score: r.relevance_score,
      index: r.index,
    }));

    // Sort by score descending
    results.sort((a, b) => b.score - a.score);

    return { results, model: this.rerankModel };
  }

  async expandQuery(
    query: string,
    options?: { context?: string; includeLexical?: boolean; intent?: string },
  ): Promise<Queryable[]> {
    // The QMD query expansion model is fine-tuned to output structured lines:
    //   lex: keyword terms for BM25
    //   vec: semantic rephrasing for vector search
    //   hyde: hypothetical document for HyDE search
    // Without grammar constraints (Ollama doesn't support GBNF), we use
    // the model's training + a clear prompt to get structured output.
    const intent = options?.intent;
    const prompt = intent
      ? `/no_think Expand this search query: ${query}\nQuery intent: ${intent}`
      : `/no_think Expand this search query: ${query}`;

    const result = await this.post<{ response: string }>("/api/generate", {
      model: this.expandModel,
      prompt,
      stream: false,
      options: { temperature: 0.7, top_k: 20, top_p: 0.8, num_predict: 600 },
    });

    // Parse the response - the fine-tuned model should output lex:/vec:/hyde: lines
    const response = result.response.trim();
    const queryables: Queryable[] = [];
    const queryLower = query.toLowerCase();
    const queryTerms = queryLower.replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);

    // Check if a generated line relates to the original query
    const hasQueryTerm = (text: string): boolean => {
      const lower = text.toLowerCase();
      if (queryTerms.length === 0) return true;
      return queryTerms.some(term => lower.includes(term));
    };

    for (const line of response.split("\n")) {
      const trimmed = line.trim();
      const colonIdx = trimmed.indexOf(":");
      if (colonIdx === -1) continue;
      const type = trimmed.slice(0, colonIdx).trim().toLowerCase();
      if (type !== "lex" && type !== "vec" && type !== "hyde") continue;
      const text = trimmed.slice(colonIdx + 1).trim();
      if (!text || !hasQueryTerm(text)) continue;
      queryables.push({ type: type as "lex" | "vec" | "hyde", text });
    }

    // If the model produced valid structured output, return it
    const includeLexical = options?.includeLexical ?? true;
    const filtered = includeLexical ? queryables : queryables.filter(q => q.type !== "lex");
    if (filtered.length > 0) return filtered;

    // Fallback: if model produced free text instead of structured lines,
    // wrap it as a vec query and add the original as lex
    const fallback: Queryable[] = [
      { type: "hyde", text: `Information about ${query}` },
      { type: "lex", text: query },
      { type: "vec", text: query },
    ];
    return includeLexical ? fallback : fallback.filter(q => q.type !== "lex");
  }

  async tokenize(text: string): Promise<number> {
    // No tokenizer endpoint in Ollama API - estimate
    return Math.ceil(text.length / 4);
  }

  async health() {
    const res = await fetch(`${this.baseUrl}/api/tags`);
    const data = (await res.json()) as { models: { name: string }[] };
    const modelNames = data.models.map((m) => m.name);
    return {
      models: {
        embed: modelNames.find((n) => n.includes("embed")) ?? this.embedModel,
        rerank: modelNames.find((n) => n.includes("rerank")) ?? this.rerankModel,
        generate: modelNames.find((n) => n.includes("expansion") || n.includes("query")) ?? this.expandModel,
      },
    };
  }

  async dispose() {
    // Nothing to dispose - we don't own the external process
  }

  async warmup(): Promise<void> {
    // Ollama backend has nothing to pre-load locally
  }

  async deviceInfo(): Promise<unknown> {
    return {
      backend: "ollama",
      url: this.baseUrl,
      local: false,
    };
  }

  async embedServeInfo(): Promise<unknown> {
    return { backend: "ollama", local: false };
  }
}

// ---------------------------------------------------------------------------
// VLLM backend (OpenAI-compatible /v1/embeddings)
// ---------------------------------------------------------------------------
//
// Sends embeddings to VLLM's OpenAI-compatible `/v1/embeddings` endpoint using
// an `input` field. Verified against `ghcr.io/timothystewart6/vllm-gb10`:
//   - input: "text"            -> { data: [{ index:0, embedding:[...] }] }
//   - input: ["a","b"]         -> { data: [{index:0},{index:1}] }  (batch)
//   - /v2/embed texts:[...]    -> { embeddings: { float: [[...]] } } (also OK)
// This is ideal on hosts where node-llama-cpp cannot load a CUDA build (ARM
// Grace-Blackwell DGX) but VLLM already owns the GPU. Rerank/expand fall back
// to local node-llama-cpp.

class VLLMBackend implements ModelBackend {
  private baseUrl: string;
  private embedModel: string;
  private rerankUrl: string | null;
  private rerankModel: string | null;
  private expandUrl: string | null;
  private expandModel: string | null;
  private local: LocalBackend;

  constructor(options: {
    url?: string;
    embedModel?: string;
    rerankUrl?: string;
    rerankModel?: string;
    expandUrl?: string;
    expandModel?: string;
    config?: LlamaCppConfig;
  } = {}) {
    this.baseUrl = (options.url ?? "http://localhost:8000").replace(/\/+$/, "");
    this.embedModel = options.embedModel ?? "Qwen/Qwen3-Embedding-0.6B";
    this.rerankUrl = options.rerankUrl?.trim() ? options.rerankUrl.replace(/\/+$/, "") : null;
    this.rerankModel = options.rerankModel?.trim() || null;
    this.expandUrl = options.expandUrl?.trim() ? options.expandUrl.replace(/\/+$/, "") : null;
    this.expandModel = options.expandModel?.trim() || null;
    this.local = new LocalBackend(options.config ?? {});
  }

  /**
   * Resolve the actually-served embedding model id from /v1/models when the
   * configured name isn't what VLLM registered.
   */
  private async resolveServedModelId(): Promise<string | null> {
    try {
      const tags = await this.get<{ data: { id: string }[] }>("/v1/models");
      const ids = (tags.data ?? []).map((m) => m.id);
      if (ids.length === 0) return null;
      if (ids.includes(this.embedModel)) return this.embedModel;
      const targetBase = this.embedModel.split("/").pop()!.toLowerCase();
      return ids.find((id) => {
        const base = id.split("/").pop()!.toLowerCase();
        return base.includes("embed") || base.includes(targetBase);
      }) ?? null;
    } catch {
      return null;
    }
  }

  private async post<T>(path: string, body: unknown): Promise<T> {
    return this.postUrl(this.baseUrl, path, body);
  }

  private async postUrl<T>(baseUrl: string, path: string, body: unknown): Promise<T> {
    const res = await fetch(`${baseUrl}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(`vllm ${path} returned ${res.status}: ${text}`);
    }
    return (await res.json()) as T;
  }

  private async get<T>(path: string): Promise<T> {
    return this.getUrl(this.baseUrl, path);
  }

  private async getUrl<T>(baseUrl: string, path: string): Promise<T> {
    const res = await fetch(`${baseUrl}${path}`);
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      throw new Error(`vllm ${path} returned ${res.status}: ${text}`);
    }
    return (await res.json()) as T;
  }

  private async servedModelId(): Promise<string> {
    if (!this.embedResolved) {
      const served = await this.resolveServedModelId();
      if (served) {
        if (served !== this.embedModel) {
          process.stderr.write(`QMD Warning: VLLM embed model "${this.embedModel}" not served; using detected "${served}".\n`);
        }
        this.embedModel = served;
      }
      this.embedResolved = true;
    }
    return this.embedModel;
  }

  private embedResolved = false;

  /**
   * Resolve the rerank model id served on the rerank server (/v1/models).
   * Auto-detects the actual served name when none is configured, so callers
   * don't 404 with a placeholder ("rerank").
   */
  private async servedRerankModelId(): Promise<string> {
    if (this.rerankModel === null || !this.rerankModelResolved) {
      try {
        const url = this.rerankUrl;
        if (url) {
          const tags = await this.getUrl<{ data: { id: string }[] }>(url, "/v1/models");
          const ids = (tags.data ?? []).map((m) => m.id);
          // Prefer the configured name if present, else the first served id.
          if (this.rerankModel && ids.includes(this.rerankModel)) {
            this.rerankModelResolved = true;
            return this.rerankModel;
          }
          if (ids.length > 0) this.rerankModel = ids[0]!;
        }
      } catch {
        // Leave the configured/default; caller falls back to local on failure.
      }
      this.rerankModelResolved = true;
    }
    return this.rerankModel ?? "rerank";
  }

  private rerankModelResolved = false;

  /**
   * Resolve the expansion LLM id served on the expansion server (/v1/models).
   * Auto-detects the actual served name when none is configured.
   */
  private async servedExpandModelId(): Promise<string> {
    if (this.expandModel === null || !this.expandModelResolved) {
      try {
        const url = this.expandUrl;
        if (url) {
          const tags = await this.getUrl<{ data: { id: string }[] }>(url, "/v1/models");
          const ids = (tags.data ?? []).map((m) => m.id);
          if (this.expandModel && ids.includes(this.expandModel)) {
            this.expandModelResolved = true;
            return this.expandModel;
          }
          if (ids.length > 0) this.expandModel = ids[0]!;
        }
      } catch {
        // Leave the configured/default; caller falls back to local on failure.
      }
      this.expandModelResolved = true;
    }
    return this.expandModel ?? "qmd-query-expansion";
  }

  private expandModelResolved = false;

  /**
   * Some FlagEmbedding-based servers reject strings that contain lone/unpaired
   * UTF-16 surrogates (common in session transcripts or content that was
   * truncated mid-emoji). ArrayBuffer/TextEncoder round-trip replaces invalid
   * sequences with U+FFFD, producing a clean sequence that the server accepts.
   */
  private sanitizeText(s: string): string {
    // Fast path: if there are no surrogates at all, return as-is.
    // eslint-disable-next-line no-control-regex
    if (!/[\uD800-\uDFFF]/.test(s)) return s;
    try {
      return Buffer.from(s, "utf8").toString("utf8");
    } catch {
      return s;
    }
  }

  /**
   * Parse an embeddings response into indexed [embedding, model] entries.
   * Handles OpenAI { data: [{index, embedding}] } and Cohere
   * { embeddings: { float: [...] } } shapes.
   */
  private parseResponse(result: unknown, count: number): (EmbeddingResult | null)[] {
    const out: (EmbeddingResult | null)[] = new Array(count).fill(null);
    const r = result as {
      data?: { index?: number; embedding?: number[] }[];
      embeddings?: number[][] | Record<string, number[][]>;
    };
    if (Array.isArray(r?.data)) {
      for (const item of r.data) {
        const i = item.index ?? 0;
        if (item.embedding && out[i] === null) out[i] = { embedding: item.embedding, model: this.embedModel };
      }
      return out;
    }
    let embeds: number[][] | undefined;
    if (Array.isArray(r?.embeddings)) {
      embeds = r.embeddings as number[][];
    } else if (r?.embeddings && typeof r.embeddings === "object") {
      const dict = r.embeddings as Record<string, number[][]>;
      embeds = Array.isArray(dict.float) ? dict.float : Object.values(dict)[0];
    }
    if (embeds) {
      embeds.forEach((emb, i) => {
        if (emb && i < count && out[i] === null) out[i] = { embedding: emb, model: this.embedModel };
      });
    }
    return out;
  }

  async embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null> {
    const modelId = await this.servedModelId();
    const isNomic = /nomic.*embed/i.test(modelId) || /embed.*nomic/i.test(modelId);
    const payloadNoPrefix = options?.isQuery
      ? (isNomic ? text : `Instruct: Retrieve relevant documents for the given query\nQuery: ${text}`)
      : text;
    // nomic-embed-text-v1.5 REQUIRES the search_query:/search_document:/ task
    // prefixes; without them embeddings are garbled and vector search breaks.
    const payload = this.sanitizeText(isNomic
      ? (options?.isQuery ? `search_query: ${payloadNoPrefix}` : `search_document: ${payloadNoPrefix}`)
      : payloadNoPrefix);
    try {
      const result = await this.post<unknown>("/v1/embeddings", {
        model: modelId,
        input: payload,
      });
      const parsed = this.parseResponse(result, 1);
      if (parsed[0]) return parsed[0]!;
      process.stderr.write(`QMD Warning: VLLM returned no embedding; falling back to local node-llama-cpp.\n`);
    } catch (err) {
      process.stderr.write(`QMD Warning: VLLM embed failed (${err instanceof Error ? err.message : String(err)}); falling back to local node-llama-cpp.\n`);
    }
    return this.local.embed(text, options);
  }

  async embedBatch(texts: string[]): Promise<(EmbeddingResult | null)[]> {
    if (texts.length === 0) return [];
    const modelId = await this.servedModelId();
    // Sanitize each text to remove lone surrogates that can 400 the server.
    const safeTexts = texts.map((t) => this.sanitizeText(t));
    // Send the whole batch in one /v1/embeddings call with input as an array —
    // VLLM returns one embedding per input, which is true cross-sequence
    // batching (the throughput win). Fall back to per-string only on failure.
    try {
      const result = await this.post<unknown>("/v1/embeddings", {
        model: modelId,
        input: safeTexts,
      });
      const parsed = this.parseResponse(result, safeTexts.length);
      // Return a result even if only some populated (callers retry nulls).
      if (parsed.some((r) => r !== null)) return parsed;
      process.stderr.write(`QMD Warning: VLLM /v1/embeddings returned no parseable embeddings for this batch.\n`);
    } catch (err) {
      process.stderr.write(
        `QMD Warning: VLLM /v1/embeddings batch failed (${err instanceof Error ? err.message : String(err)}); using concurrent per-string embeds.\n`
      );
    }
    // Fallback: concurrent per-string embeds.
    const concurrency = resolveEmbedParallelismForServe();
    const results: (EmbeddingResult | null)[] = new Array(texts.length);
    let cursor = 0;
    const worker = async () => {
      while (true) {
        const idx = cursor++;
        if (idx >= texts.length) return;
        results[idx] = await this.embed(texts[idx]!);
      }
    };
    await Promise.all(Array.from({ length: Math.min(concurrency, texts.length) }, () => worker()));
    return results;
  }

  async rerank(query: string, documents: RerankDocument[]): Promise<RerankResult> {
    // Route reranking through a VLLM /v1/rerank (Cohere API) server if one is
    // configured; otherwise fall back to local node-llama-cpp.
    if (this.rerankUrl) {
      try {
        const modelId = await this.servedRerankModelId();
        const docTexts = documents.map((d) => d.text);
        const result = await this.postUrl<{ results: { index: number; relevance_score: number }[] }>(
          this.rerankUrl,
          "/v1/rerank",
          {
            model: modelId,
            query,
            documents: docTexts,
            top_n: docTexts.length,
          }
        );
        const results: RerankDocumentResult[] = (result.results ?? []).map((r) => ({
          file: documents[r.index]?.file ?? `doc-${r.index}`,
          score: r.relevance_score,
          index: r.index,
        }));
        results.sort((a, b) => b.score - a.score);
        return { results, model: this.rerankModel ?? "vllm-rerank" };
      } catch (err) {
        process.stderr.write(
          `QMD Warning: VLLM rerank failed (${err instanceof Error ? err.message : String(err)}); falling back to local node-llama-cpp.\n`
        );
      }
    }
    return this.local.rerank(query, documents);
  }

  async expandQuery(
    query: string,
    options?: { context?: string; includeLexical?: boolean; intent?: string },
  ): Promise<Queryable[]> {
    // Route query expansion through a VLLM /v1/chat/completions server if one
    // is configured; otherwise fall back to local node-llama-cpp.
    if (this.expandUrl) {
      try {
        const intent = options?.intent;
        // Few-shot structured prompt: small models (e.g. SmolLM2-135M) need
        // explicit format examples to emit lex:/vec:/hyde: lines reliably.
        const prompt = buildExpansionPrompt(query, intent);
        const modelId = await this.servedExpandModelId();
        const result = await this.postUrl<{ choices: { message?: { content: string } | { content?: string } }[] }>(
          this.expandUrl,
          "/v1/chat/completions",
          {
            model: modelId,
            messages: [{ role: "user", content: prompt }],
            temperature: 0,
            max_tokens: 600,
          }
        );
        const response = result.choices?.[0]?.message?.content?.trim() ?? "";
        const queryables = parseExpansionResponse(response, query);
        if (queryables.length > 0) return queryables;
        process.stderr.write(`QMD Warning: VLLM expansion produced no usable output; falling back to local node-llama-cpp.\n`);
      } catch (err) {
        process.stderr.write(
          `QMD Warning: VLLM expand failed (${err instanceof Error ? err.message : String(err)}); falling back to local node-llama-cpp.\n`
        );
      }
    }
    return this.local.expandQuery(query, options);
  }

  async tokenize(text: string): Promise<number> {
    // VLLM doesn't expose a tokenizer count API; estimate.
    return Math.ceil(text.length / 4);
  }

  async health() {
    // Verify the VLLM server is reachable and an embedding model is loaded.
    let embedOk = false;
    let detected = this.embedModel;
    try {
      // /v1/models is GET.
      const tags = await this.get<{ data: { id: string }[] }>("/v1/models");
      const ids = (tags.data ?? []).map((m) => m.id);
      embedOk = ids.some((id) => id.includes("Embedding") || id === this.embedModel);
      // If our configured name isn't among them, surface the actually-served id.
      if (!ids.includes(this.embedModel)) {
        const served = await this.resolveServedModelId();
        if (served) detected = served;
      }
    } catch {
      // health() should not throw; report reachability only.
    }
    return {
      models: {
        embed: embedOk || detected !== this.embedModel ? detected : `${this.embedModel} (unreachable)`,
        rerank: this.local.rerankModelName,
        generate: this.local.generateModelName,
      },
    };
  }

  async warmup(): Promise<void> {
    // Pre-warm the local fallback? Only if it's actually needed; leave lazy.
  }

  async deviceInfo(): Promise<unknown> {
    return {
      backend: "vllm",
      url: this.baseUrl,
      embedModel: this.embedModel,
      local: false,
    };
  }

  async embedServeInfo(): Promise<unknown> {
    return { backend: "vllm", local: false };
  }

  async dispose() {
    await this.local.dispose();
  }
}

/**
 * Build a few-shot prompt that coaxes small models into emitting qmd's
 * structured lex:/vec:/hyde: expansion format. Explicit examples + a strict
 * instruction dramatically improve format compliance for tiny models.
 */
function buildExpansionPrompt(query: string, intent?: string): string {
  const intentLine = intent ? `\nQuery intent: ${intent}` : "";
  return [
    "Expand the search query into keyword (lex), semantic (vec), and hypothetical-document (hyde) variants.",
    "Output ONLY lines starting with lex:, vec:, or hyde:. No explanations.",
    "",
    "Query: how to fix gx10 errors",
    "lex: gx10 error fix",
    "lex: gx10 troubleshooting",
    "vec: how to resolve gx10 errors",
    "vec: troubleshooting common gx10 problems",
    "hyde: If you encounter gx10 issues, check your configuration first. Common causes include driver mismatches and incorrect settings.",
    "",
    `Query: ${query}${intentLine}`,
  ].join("\n");
}

/**
 * Parse a vLLM query-expansion response into typed Queryable entries
 * (lex:/vec:/hyde: lines). Filters lines that are unrelated to the original
 * query. Falls back to a minimal fallback set if nothing usable is found.
 */
function parseExpansionResponse(response: string, query: string): Queryable[] {
  const queryables: Queryable[] = [];
  const queryLower = query.toLowerCase();
  const queryTerms = queryLower.replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);

  const hasQueryTerm = (text: string): boolean => {
    const lower = text.toLowerCase();
    if (queryTerms.length === 0) return true;
    return queryTerms.some((term) => lower.includes(term));
  };

  for (const line of response.split("\n")) {
    const trimmed = line.trim();
    // Match "lex:", "vec:", or "hyde:" as a prefix, optionally after a bullet
    // or dash (e.g. "- lex: foo", "* vec: bar"). Case-insensitive.
    const m = trimmed.match(/^[-*•\s]*\b(lex|vec|hyde)\s*:\s*(.+)$/i);
    if (!m) continue;
    const type = m[1]!.toLowerCase() as "lex" | "vec" | "hyde";
    const text = m[2]!.trim();
    if (!text || !hasQueryTerm(text)) continue;
    queryables.push({ type, text });
  }
  if (queryables.length > 0) return queryables;

  // Fallback if the model produced free text instead of structured lines.
  return [
    { type: "hyde", text: `Information about ${query}` },
    { type: "lex", text: query },
    { type: "vec", text: query },
  ];
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

export interface ServeOptions {
  port?: number;
  bind?: string;
  backend?: "local" | "ollama" | "vllm";
  backendUrl?: string;
  /** @deprecated Use backendUrl instead */
  rkllamaUrl?: string;
  /** For vllm backend: URL of a VLLM server serving a reranker (/v1/rerank). */
  rerankUrl?: string;
  /** For vllm backend: URL of a VLLM server serving an LLM (/v1/chat/completions) for query expansion. */
  expandUrl?: string;
  config?: LlamaCppConfig;
  dbPath?: string;
}

export async function startServer(options: ServeOptions = {}): Promise<void> {
  const port = options.port ?? 7832;
  const bind = options.bind ?? "127.0.0.1";
  const backendType = options.backend ?? "local";

  let backend: ModelBackend;

  if (backendType === "ollama") {
    const url = options.backendUrl ?? options.rkllamaUrl ?? "http://localhost:11434";
    backend = new OllamaCompatBackend({ url });
    console.log(`[qmd serve] Backend: ollama-compatible (${url})`);
  } else if (backendType === "vllm") {
    const url = options.backendUrl ?? options.rkllamaUrl ?? "http://localhost:8000";
    const embedModel = process.env.QMD_EMBED_MODEL?.replace(/^hf:/, "") ?? "Qwen/Qwen3-Embedding-0.6B";
    const rerankUrl = options.rerankUrl ?? process.env.QMD_VLLM_RERANK_URL ?? undefined;
    const rerankModel = process.env.QMD_VLLM_RERANK_MODEL ?? undefined;
    const expandUrl = options.expandUrl ?? process.env.QMD_VLLM_EXPAND_URL ?? undefined;
    const expandModel = process.env.QMD_VLLM_EXPAND_MODEL ?? undefined;
    backend = new VLLMBackend({ url, embedModel, rerankUrl, rerankModel, expandUrl, expandModel, config: options.config ?? {} });
    console.log(`[qmd serve] Backend: vllm (OpenAI-compatible, ${url})`);
    console.log(`  embed(vllm): ${embedModel}`);
    if (rerankUrl) {
      console.log(`  rerank(vllm): ${rerankUrl} (${rerankModel ?? "auto"})`);
    } else {
      console.log(`  rerank(local): node-llama-cpp (set QMD_VLLM_RERANK_URL to use VLLM)`);
    }
    if (expandUrl) {
      console.log(`  expand(vllm): ${expandUrl} (${expandModel ?? "auto"})`);
    } else {
      console.log(`  expand(local): node-llama-cpp (set QMD_VLLM_EXPAND_URL to use VLLM)`);
    }
  } else {
    backend = new LocalBackend(options.config ?? {});
    console.log(`[qmd serve] Backend: local (node-llama-cpp)`);
    console.log(`  embed:    ${options.config?.embedModel ?? DEFAULT_EMBED_MODEL_URI}`);
    console.log(`  rerank:   ${options.config?.rerankModel ?? DEFAULT_RERANK_MODEL_URI}`);
    console.log(`  generate: ${options.config?.generateModel ?? DEFAULT_GENERATE_MODEL_URI}`);
    const gpuMode = process.env.QMD_LLAMA_GPU?.trim().toLowerCase() || "auto";
    const gpuLayers = options.config?.gpuLayers;
    console.log(`  gpu:      ${gpuMode}` + (gpuLayers !== undefined ? ` (gpuLayers=${gpuLayers})` : ""));
  }

  const healthInfo = await backend.health().catch(() => ({
    models: { embed: "unknown", rerank: "unknown", generate: "unknown" },
  }));
  console.log(`  Models: ${Object.values(healthInfo.models).join(", ")}`);

  // Eagerly load the embedding model + contexts so the "silent CPU fallback"
  // surfaces NOW at startup, not silently midway through a client embed run.
  if (backendType === "local") {
    console.log(`[qmd serve] Pre-loading embedding model (first load can take a while)...`);
    await backend.warmup();
    const diag = await backend.deviceInfo().catch(() => null);
    if (diag && typeof diag === "object" && "gpu" in diag) {
      const d = diag as { gpu: string | false; gpuOffloading: boolean; gpuDevices: string[]; vram?: { total: number; used: number; free: number }; cpuCores: number };
      const vram = d.vram
        ? `; VRAM ${(d.vram.free / 1024 / 1024).toFixed(0)} MiB free / ${(d.vram.total / 1024 / 1024).toFixed(0)} MiB`
        : "";
      const devices = d.gpuDevices.length ? ` (${d.gpuDevices.join(", ")})` : "";
      console.log(`[qmd serve] Runtime accelerator: ${d.gpu ? d.gpu : "(none)"}`);
      console.log(`  gpuOffloading: ${d.gpuOffloading}${devices}${vram}`);
      if (!d.gpuOffloading || d.gpu === false) {
        console.warn(`[qmd serve] ⚠ Embedding will run on CPU — offloading did not engage. Check VRAM contention and QMD_GPU_LAYERS.`);
      }
    } else {
      console.warn(`[qmd serve] ⚠ Could not read runtime accelerator state.`);
    }
  }

  // Open the QMD index database for search/browse/collections endpoints.
  // If no dbPath is specified, uses the default (~/.cache/qmd/index.sqlite).
  enableProductionMode();
  let store: Store | null = null;
  try {
    store = createStore(options.dbPath);
    console.log(`[qmd serve] Index: ${store.dbPath}`);
  } catch (err) {
    console.warn(`[qmd serve] No index database found — search/browse endpoints disabled`);
  }

  const server = createServer(async (req, res) => {
    // CORS for local network
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type");

    if (req.method === "OPTIONS") {
      res.writeHead(204);
      res.end();
      return;
    }

    const url = new URL(req.url ?? "/", `http://${req.headers.host}`);
    const path = url.pathname;

    try {
      // ----- Health -----------------------------------------------------------
      if (path === "/health" && req.method === "GET") {
        const info = await backend.health();
        // Lazy device info — don't force a native init on every health poll.
        const device = await backend.deviceInfo().catch(() => null);
        json(res, 200, { ok: true, version: "2", backend: backendType, ...info, device });
        return;
      }

      // ----- Debug: runtime embedding deployment ---------------------------
      // Runs a real inference probe on the embed context and reports the VRAM
      // working-set delta. On a GPU backend this is tens/hundreds of MiB; on
      // CPU it is ~0. Use to confirm the model actually runs on the GPU.
      if (path === "/debug" && req.method === "GET") {
        const info = await backend.embedServeInfo().catch(() => null);
        json(res, 200, { ok: true, backend: backendType, embed: info });
        return;
      }

      // ----- Index endpoints (require store) -----------------------------------

      if (path === "/status" && req.method === "GET") {
        if (!store) { json(res, 503, { error: "No index database loaded" }); return; }
        const status = store.getStatus();
        json(res, 200, status);
        return;
      }

      if (path === "/collections" && req.method === "GET") {
        if (!store) { json(res, 503, { error: "No index database loaded" }); return; }
        const collections = listCollections(store.db);
        json(res, 200, collections);
        return;
      }

      if (path === "/search" && req.method === "GET") {
        if (!store) { json(res, 503, { error: "No index database loaded" }); return; }
        const query = url.searchParams.get("q") || url.searchParams.get("query");
        if (!query) { json(res, 400, { error: "q or query parameter is required" }); return; }
        const limit = parseInt(url.searchParams.get("limit") || "20", 10);
        const collection = url.searchParams.get("collection") || undefined;
        const results = searchFTS(store.db, query, limit, collection);
        json(res, 200, { results, total: results.length });
        return;
      }

      if (path === "/browse" && req.method === "GET") {
        if (!store) { json(res, 503, { error: "No index database loaded" }); return; }
        const limit = parseInt(url.searchParams.get("limit") || "20", 10);
        const offset = parseInt(url.searchParams.get("offset") || "0", 10);
        const collection = url.searchParams.get("collection") || undefined;

        let sql = `
          SELECT c.hash, substr(c.doc, 1, 500) as snippet, c.created_at,
                 d.collection, d.path, d.title
          FROM content c
          JOIN documents d ON d.hash = c.hash AND d.active = 1
        `;
        const params: (string | number)[] = [];
        if (collection) {
          sql += ` WHERE d.collection = ?`;
          params.push(collection);
        }
        sql += ` ORDER BY c.created_at DESC LIMIT ? OFFSET ?`;
        params.push(limit, offset);

        const rows = store.db.prepare(sql).all(...params);

        // Get total count
        let countSql = `SELECT COUNT(*) as total FROM content c JOIN documents d ON d.hash = c.hash AND d.active = 1`;
        const countParams: string[] = [];
        if (collection) {
          countSql += ` WHERE d.collection = ?`;
          countParams.push(collection);
        }
        const countRow = store.db.prepare(countSql).get(...countParams) as { total: number };

        json(res, 200, { chunks: rows, total: countRow.total, limit, offset });
        return;
      }

      // Only POST below
      if (req.method !== "POST") {
        json(res, 405, { error: "Method not allowed" });
        return;
      }

      const body = JSON.parse(await readBody(req));

      // ----- Vector Search (semantic) -------------------------------------------
      if (path === "/vsearch") {
        if (!store) { json(res, 503, { error: "No index database loaded" }); return; }
        const { query: vsQuery, limit: vsLimit, collection: vsCollection } = body as {
          query: string;
          limit?: number;
          collection?: string;
        };
        if (typeof vsQuery !== "string" || vsQuery.length === 0) {
          json(res, 400, { error: "query must be a non-empty string" });
          return;
        }
        // Step 1: embed the query via our backend
        const embedResult = await backend.embed(vsQuery, { isQuery: true });
        if (!embedResult) {
          json(res, 500, { error: "Failed to embed query" });
          return;
        }
        // Step 2: vector search with precomputed embedding
        const results = await searchVec(
          store.db, vsQuery, embedResult.model,
          vsLimit ?? 20, vsCollection ?? undefined,
          undefined, embedResult.embedding,
        );
        json(res, 200, { results, total: results.length });
        return;
      }

      // ----- Embed ------------------------------------------------------------
      if (path === "/embed") {
        const { text, options: embedOpts } = body as {
          text: string;
          options?: EmbedOptions;
        };
        if (typeof text !== "string" || text.length === 0) {
          json(res, 400, { error: "text must be a non-empty string" });
          return;
        }
        const result = await backend.embed(text, embedOpts);
        json(res, 200, result);
        return;
      }

      // ----- Embed Batch ------------------------------------------------------
      if (path === "/embed-batch") {
        const { texts } = body as { texts: string[] };
        if (!Array.isArray(texts) || texts.length === 0 || !texts.every(t => typeof t === "string")) {
          json(res, 400, { error: "texts must be a non-empty array of strings" });
          return;
        }
        const results = await backend.embedBatch(texts);
        json(res, 200, results);
        return;
      }

      // ----- Rerank -----------------------------------------------------------
      if (path === "/rerank") {
        const { query, documents } = body as {
          query: string;
          documents: RerankDocument[];
        };
        if (typeof query !== "string" || query.length === 0 || !Array.isArray(documents) || documents.length === 0) {
          json(res, 400, { error: "query must be a non-empty string and documents must be a non-empty array" });
          return;
        }
        const result = await backend.rerank(query, documents);
        json(res, 200, result);
        return;
      }

      // ----- Expand Query -----------------------------------------------------
      if (path === "/expand") {
        const { query, options: expandOpts } = body as {
          query: string;
          options?: { context?: string; includeLexical?: boolean; intent?: string };
        };
        if (typeof query !== "string" || query.length === 0) {
          json(res, 400, { error: "query must be a non-empty string" });
          return;
        }
        const result = await backend.expandQuery(query, expandOpts);
        json(res, 200, result);
        return;
      }

      // ----- Tokenize ---------------------------------------------------------
      if (path === "/tokenize") {
        const { text } = body as { text: string };
        if (typeof text !== "string" || text.length === 0) {
          json(res, 400, { error: "text must be a non-empty string" });
          return;
        }
        const count = await backend.tokenize(text);
        json(res, 200, { tokens: count });
        return;
      }

      json(res, 404, { error: "Not found" });
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`[qmd serve] Error on ${path}: ${message}`);
      json(res, 500, { error: message });
    }
  });

  // Return a Promise that stays pending until the server shuts down.
  return new Promise<void>((resolve) => {
    const shutdown = async () => {
      console.log("\n[qmd serve] Shutting down...");
      server.close();
      if (store) store.close();
      await backend.dispose();
      resolve();
    };
    process.on("SIGINT", shutdown);
    process.on("SIGTERM", shutdown);

    server.listen(port, bind, () => {
      console.log(`[qmd serve] Listening on http://${bind}:${port}`);
      console.log(`[qmd serve] Endpoints: /embed, /embed-batch, /rerank, /expand, /tokenize, /health`);
      if (store) {
        console.log(`[qmd serve] Index endpoints: /status, /collections, /search, /vsearch, /browse`);
      }
    });
  });
}

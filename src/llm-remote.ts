/**
 * llm-remote.ts - Remote LLM implementation for QMD
 *
 * Connects to a `qmd serve` instance over HTTP, implementing the same LLM
 * interface as LlamaCpp but without loading any models locally.
 *
 * Usage:
 *   qmd query "search terms" --server http://192.168.6.123:7832
 */

import type {
  LLM,
  EmbedOptions,
  EmbeddingResult,
  GenerateOptions,
  GenerateResult,
  ModelInfo,
  Queryable,
  RerankDocument,
  RerankOptions,
  RerankResult,
} from "./llm.js";
import {
  DEFAULT_EMBED_MODEL_URI,
  DEFAULT_GENERATE_MODEL_URI,
  DEFAULT_RERANK_MODEL_URI,
} from "./llm.js";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

export interface RemoteLLMConfig {
  /** Base URL of the qmd serve instance, e.g. "http://192.168.6.123:7832" */
  serverUrl: string;
  /** Request timeout in ms (default: 300 000 — 5 minutes, generous for CPU-only ARM SBCs) */
  timeoutMs?: number;
  /** Embedding model URI/name the remote server uses (label only; falls back to default). */
  embedModel?: string;
  /** Generation model URI/name the remote server uses (label only; falls back to default). */
  generateModel?: string;
  /** Rerank model URI/name the remote server uses (label only; falls back to default). */
  rerankModel?: string;
}

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

export class RemoteLLM implements LLM {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;
  private readonly maxRetries = 3;
  readonly embedModelName: string;
  readonly generateModelName: string;
  readonly rerankModelName: string;

  constructor(config: RemoteLLMConfig) {
    // Normalise: strip trailing slash
    this.baseUrl = config.serverUrl.replace(/\/+$/, "");
    this.timeoutMs = config.timeoutMs ?? 300_000;
    // Model names are labels used for DB fingerprinting/keys; the remote server
    // owns the actual models. Fall back to the canonical default URIs.
    this.embedModelName = config.embedModel ?? DEFAULT_EMBED_MODEL_URI;
    this.generateModelName = config.generateModel ?? DEFAULT_GENERATE_MODEL_URI;
    this.rerankModelName = config.rerankModel ?? DEFAULT_RERANK_MODEL_URI;
  }

  // ---- helpers ----------------------------------------------------------

  /**
   * Determine whether an error is a transient network/socket failure that is
   * safe to retry (dropped connection, socket closed, ECONNRESET, fetch failed
   * without an HTTP status). A returned HTTP 4xx/5xx is NOT retried.
   */
  private isTransientError(err: unknown): boolean {
    const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
    return !/(returned \d{3}|\b4\d\d\b|\b5\d\d\b)/.test(msg)
      && (
        msg.includes("socket") ||
        msg.includes("fetch failed") ||
        msg.includes("econnreset") ||
        msg.includes("econnrefused") ||
        msg.includes("eai_again") ||
        msg.includes("timeout") ||
        msg.includes("abort") ||
        msg.includes("surpass") ||
        msg.includes("socket hang up")
      );
  }

  private async post<T>(path: string, body: unknown): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    let lastErr: unknown;
    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);
      try {
        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          signal: controller.signal,
        });
        if (!res.ok) {
          // HTTP error status — not transient, don't retry.
          const text = await res.text().catch(() => "");
          throw new Error(`qmd-server ${path} returned ${res.status}: ${text}`);
        }
        return (await res.json()) as T;
      } catch (err) {
        lastErr = err;
        if (!this.isTransientError(err) || attempt >= this.maxRetries) throw err;
        // Backoff before retrying a transient failure.
        await new Promise((r) => setTimeout(r, 200 * (attempt + 1)));
        process.stderr.write(`QMD Warning: retrying ${path} (attempt ${attempt + 1}) after transient error.\n`);
      } finally {
        clearTimeout(timer);
      }
    }
    throw lastErr;
  }

  private async get<T>(path: string): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    let lastErr: unknown;
    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);
      try {
        const res = await fetch(url, { signal: controller.signal });
        if (!res.ok) {
          throw new Error(`qmd-server ${path} returned ${res.status}`);
        }
        return (await res.json()) as T;
      } catch (err) {
        lastErr = err;
        if (!this.isTransientError(err) || attempt >= this.maxRetries) throw err;
        await new Promise((r) => setTimeout(r, 200 * (attempt + 1)));
        process.stderr.write(`QMD Warning: retrying ${path} (attempt ${attempt + 1}) after transient error.\n`);
      } finally {
        clearTimeout(timer);
      }
    }
    throw lastErr;
  }

  // ---- LLM interface ----------------------------------------------------

  async embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null> {
    return this.post<EmbeddingResult | null>("/embed", { text, options });
  }

  async embedBatch(texts: string[], options?: EmbedOptions): Promise<(EmbeddingResult | null)[]> {
    return this.post<(EmbeddingResult | null)[]>("/embed-batch", { texts, options });
  }

  async generate(_prompt: string, _options?: GenerateOptions): Promise<GenerateResult | null> {
    // Generation is not exposed via serve (only used internally for query expansion)
    // expandQuery handles this end-to-end
    return null;
  }

  async modelExists(model: string): Promise<ModelInfo> {
    try {
      const health = await this.get<{ ok: boolean; models: Record<string, string> }>("/health");
      const loaded = Object.values(health.models);
      return {
        name: model,
        exists: loaded.some((m) => m.includes(model) || model.includes(m)),
      };
    } catch {
      return { name: model, exists: false };
    }
  }

  async expandQuery(
    query: string,
    options?: { context?: string; includeLexical?: boolean; intent?: string },
  ): Promise<Queryable[]> {
    return this.post<Queryable[]>("/expand", { query, options });
  }

  async rerank(
    query: string,
    documents: RerankDocument[],
    _options?: RerankOptions,
  ): Promise<RerankResult> {
    return this.post<RerankResult>("/rerank", { query, documents });
  }

  /**
   * Tokenize remotely - falls back to char-based estimate on failure.
   */
  async tokenize(text: string): Promise<number[]> {
    try {
      const result = await this.post<{ tokens: number }>("/tokenize", { text });
      // Return a dummy token array of the right length (actual IDs don't matter for chunking)
      return new Array(result.tokens).fill(0);
    } catch {
      // Fallback: ~4 chars per token
      return new Array(Math.ceil(text.length / 4)).fill(0);
    }
  }

  /**
   * Detokenize remotely is not supported — tokenize() returns dummy IDs over the
   * wire, so there is nothing meaningful to reconstruct. Returns an empty string;
   * callers (chunk-by-token truncation) fall back to char-based chunking.
   */
  async detokenize(_tokens: readonly unknown[]): Promise<string> {
    return "";
  }

  async dispose(): Promise<void> {
    // Nothing to dispose - we don't own the models
  }
}

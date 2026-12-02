import "server-only";

import { appendFileSync, mkdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import { randomUUID } from "node:crypto";
import type { AiModelConfig } from "./providers";

export type PoolEntry = {
  id: string;
  provider: "google" | "groq" | "openai";
  apiKey: string;
  modelId: string;
  quotaGroup: string;
};

/** Scope operator credentials to the explicitly configured workspace. */
export function isOperatorPoolWorkspace(workspaceId: string | undefined): boolean {
  return Boolean(workspaceId && process.env.HARLY_AI_POOL_WORKSPACE_ID === workspaceId);
}

function fileKeys(path: string | undefined): string[] {
  if (!path) return [];
  try {
    return readFileSync(path, "utf8").split(/\r?\n/).map(s => s.trim())
      .filter(s => s && !s.startsWith("#") && !/^(gemini|groq)$/i.test(s));
  } catch { return []; }
}

export function loadProviderPool(): PoolEntry[] {
  const entries: PoolEntry[] = [];
  const seen = new Set<string>();
  for (const [prefix, provider, defaultModel] of [
    ["GEMINI", "google", "gemini-2.5-flash"],
    ["GROQ", "groq", "llama-3.3-70b-versatile"],
  ] as const) {
    const fromFile = fileKeys(process.env[`HARLY_${prefix}_KEYS_FILE`]);
    const modelId = process.env[`HARLY_${prefix}_MODEL_ID`]?.trim() || defaultModel;
    for (let i = 1; i <= 3; i++) {
      const apiKey = process.env[`${prefix}_API_KEY_${i}`]?.trim() || fromFile[i - 1];
      if (!apiKey || seen.has(apiKey)) continue;
      seen.add(apiKey);
      // Unknown quota topology is treated as shared, not as extra quota.
      // Assign separate groups only for independently authorized quotas.
      const group = process.env[`HARLY_${prefix}_QUOTA_GROUP_${i}`]?.trim();
      const suffix = group && /^[a-zA-Z0-9_-]{1,64}$/.test(group) ? group : "shared";
      entries.push({ id: `${prefix.toLowerCase()}-${i}`, provider, apiKey, modelId, quotaGroup: `${provider}:${suffix}` });
    }
  }
  // Luna is not a native provider or an executable API key. An explicitly
  // supplied OpenAI-compatible credential and valid OpenAI model are required.
  const apiKey = process.env.HARLY_LUNA_API_KEY?.trim();
  const modelId = process.env.HARLY_LUNA_MODEL_ID?.trim();
  if (apiKey && modelId && !seen.has(apiKey)) {
    entries.push({ id: "luna-1", provider: "openai", apiKey, modelId, quotaGroup: "openai:luna" });
  }
  return entries;
}

export function poolModelConfig(slot: PoolEntry): AiModelConfig {
  return { provider: slot.provider, modelId: slot.modelId, apiKey: slot.apiKey };
}

const globalPool = globalThis as typeof globalThis & { __rpHarlyPoolCooldowns?: Map<string, number> };
const cooldowns = globalPool.__rpHarlyPoolCooldowns ??= new Map<string, number>();

function statusOf(error: unknown): number | undefined {
  if (!error || typeof error !== "object") return undefined;
  const e = error as Record<string, unknown>;
  const status = e.statusCode ?? e.status;
  return typeof status === "number" && Number.isInteger(status) ? status : undefined;
}

export function isQuotaOrProviderFailure(error: unknown): boolean {
  const status = statusOf(error);
  if (status === 429) return true;
  if (status !== undefined && status !== 403) return false;
  const e = error && typeof error === "object" ? error as Record<string, unknown> : {};
  return /\bRESOURCE_EXHAUSTED\b|\binsufficient_quota\b|\bquota_exceeded\b/i.test(`${String(e.code ?? "")} ${String(e.message ?? "")}`);
}

function retryUntil(error: unknown): number {
  const now = Date.now();
  const e = error && typeof error === "object" ? error as Record<string, unknown> : {};
  const headers = e.responseHeaders;
  let raw: unknown;
  if (headers instanceof Headers) raw = headers.get("retry-after");
  else if (headers && typeof headers === "object") {
    raw = Object.entries(headers).find(([k]) => k.toLowerCase() === "retry-after")?.[1];
  }
  if (typeof raw === "string" && raw.trim()) {
    const seconds = Number(raw);
    const until = Number.isFinite(seconds) && seconds >= 0 ? now + seconds * 1000 : Date.parse(raw);
    if (Number.isFinite(until) && until > now) return Math.max(now + 1000, until);
  }
  // No provider reset time was supplied. Conservative local cooldown.
  return now + 15 * 60 * 1000;
}

export function markQuota(slot: PoolEntry, error: unknown): number {
  const until = Math.max(cooldowns.get(slot.quotaGroup) ?? 0, retryUntil(error));
  cooldowns.set(slot.quotaGroup, until);
  return until;
}

export function isCoolingDown(slot: PoolEntry): boolean {
  return (cooldowns.get(slot.quotaGroup) ?? 0) > Date.now();
}

export type PoolOutcome = "attempt" | "ok" | "quota" | "error" | "aborted" | "stream_incomplete";

function tokens(usage: unknown, field: "inputTokens" | "outputTokens"): number | null {
  if (!usage || typeof usage !== "object") return null;
  const value = (usage as Record<string, unknown>)[field];
  const total = typeof value === "object" && value !== null ? (value as Record<string, unknown>).total : value;
  return typeof total === "number" && Number.isFinite(total) && total >= 0 ? total : null;
}

export function poolAttemptId(): string { return randomUUID(); }

/** Never log prompts, credentials, request bodies, raw errors or candidate data. */
export function logPoolEvent(slot: PoolEntry, attemptId: string, operation: "generate" | "stream", outcome: PoolOutcome, started: number, extra: { error?: unknown; usage?: unknown; cooldownUntil?: number } = {}): void {
  const path = process.env.HARLY_AI_POOL_LOG_FILE;
  if (!path) return;
  const event = { time: new Date().toISOString(), attemptId, slot: slot.id, provider: slot.provider,
    modelId: slot.modelId, quotaGroup: slot.quotaGroup, operation, outcome,
    latencyMs: Date.now() - started, httpStatus: statusOf(extra.error) ?? null,
    cooldownUntil: extra.cooldownUntil ? new Date(extra.cooldownUntil).toISOString() : null,
    inputTokens: tokens(extra.usage, "inputTokens"), outputTokens: tokens(extra.usage, "outputTokens") };
  try {
    mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
    appendFileSync(path, JSON.stringify(event) + "\n", { encoding: "utf8", mode: 0o600 });
  } catch { console.warn("Harly operator pool telemetry write failed"); }
}

export function safePoolError(slot: PoolEntry, error: unknown): Error {
  const status = statusOf(error);
  const safe = new Error(`Harly AI slot ${slot.id} failed${status ? ` (HTTP ${status})` : ""}.`);
  if (status !== undefined) Object.assign(safe, { statusCode: status });
  return safe;
}

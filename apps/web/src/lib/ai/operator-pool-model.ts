import "server-only";

import { wrapLanguageModel, type LanguageModel, type LanguageModelMiddleware } from "ai";
import { isCallerAbort } from "./health-model";
import { isCoolingDown, isQuotaOrProviderFailure, logPoolEvent, markQuota, poolAttemptId, safePoolError, type PoolEntry } from "./provider-pool";

type ModelV3 = Exclude<LanguageModel, string> & { specificationVersion: "v3" };
function asV3(model: LanguageModel): ModelV3 {
  if (typeof model === "string" || model.specificationVersion !== "v3") throw new Error("Harly AI pool requires a v3 SDK model.");
  return model;
}

/** Retry only a definite quota rejection, never a partial response or a tool action. */
export function withOperatorPool(entries: PoolEntry[], factory: (slot: PoolEntry) => LanguageModel): LanguageModel {
  const first = entries[0];
  if (!first) throw new Error("Harly AI operator pool has no configured credentials.");
  const primary = asV3(factory(first));
  async function execute<T>(operation: "generate" | "stream", signal: AbortSignal | undefined,
    call: (model: ModelV3, slot: PoolEntry, id: string, started: number) => Promise<T>): Promise<T> {
    for (const slot of entries) {
      if (signal?.aborted) throw signal.reason ?? new DOMException("Aborted", "AbortError");
      if (isCoolingDown(slot)) continue;
      const id = poolAttemptId();
      const started = Date.now();
      logPoolEvent(slot, id, operation, "attempt", started);
      try {
        return await call(asV3(factory(slot)), slot, id, started);
      } catch (error) {
        if (signal?.aborted || isCallerAbort(error)) {
          logPoolEvent(slot, id, operation, "aborted", started);
          throw new DOMException("Aborted", "AbortError");
        }
        if (isQuotaOrProviderFailure(error)) {
          const until = markQuota(slot, error);
          logPoolEvent(slot, id, operation, "quota", started, { error, cooldownUntil: until });
          continue;
        }
        logPoolEvent(slot, id, operation, "error", started, { error });
        throw safePoolError(slot, error);
      }
    }
    // Do not cause the outer SDK retry loop to re-hit exhausted providers.
    throw new Error("Harly AI pool has no available authorized quota. Retry after the cooldown.");
  }
  const middleware: LanguageModelMiddleware = {
    specificationVersion: "v3",
    wrapGenerate: async ({ params }) => execute("generate", params.abortSignal, async (model, slot, id, started) => {
      const result = await model.doGenerate(params);
      logPoolEvent(slot, id, "generate", "ok", started, { usage: result.usage });
      return result;
    }),
    wrapStream: async ({ params }) => execute("stream", params.abortSignal, async (model, slot, id, started) => {
      const result = await model.doStream(params);
      let ended = false;
      const stream = result.stream.pipeThrough(new TransformStream({
        transform(part, controller) {
          if (part.type === "error") {
            if (!ended) {
              ended = true;
              if (isQuotaOrProviderFailure(part.error)) {
                const until = markQuota(slot, part.error);
                logPoolEvent(slot, id, "stream", "quota", started, { error: part.error, cooldownUntil: until });
              } else {
                logPoolEvent(slot, id, "stream", params.abortSignal?.aborted || isCallerAbort(part.error) ? "aborted" : "error", started, { error: part.error });
              }
            }
            controller.enqueue({ ...part, error: safePoolError(slot, part.error) });
            return;
          }
          if (part.type === "finish" && !ended) {
            ended = true;
            logPoolEvent(slot, id, "stream", "ok", started, { usage: part.usage });
          }
          controller.enqueue(part);
        },
        flush() {
          if (!ended) logPoolEvent(slot, id, "stream", params.abortSignal?.aborted ? "aborted" : "stream_incomplete", started);
        },
      }));
      return { ...result, stream };
    }),
  };
  return wrapLanguageModel({ model: primary, middleware });
}

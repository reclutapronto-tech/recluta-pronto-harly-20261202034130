import { NextResponse } from "next/server";
import { z } from "zod";

import { matchJobsForCandidate, matchJobsForCandidateDetailed } from "@/features/matching/data";
import { getWorkspaceAiConfig } from "@/lib/ai/config";
import { authenticateApiKey } from "@/server/api/auth";
import { enforceRateLimit } from "@/server/api/ratelimit";

export const runtime = "nodejs";

const querySchema = z.object({
  candidateId: z.uuid(),
  limit: z.coerce.number().int().min(1).max(100).default(20),
});

/** Authenticated inverse matching for Luna and other Harly API clients. */
export async function GET(request: Request) {
  const auth = await authenticateApiKey(request);
  if (!auth) return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  const parsed = querySchema.safeParse(Object.fromEntries(new URL(request.url).searchParams));
  if (!parsed.success) return NextResponse.json({ error: "Invalid query" }, { status: 400 });
  const config = await getWorkspaceAiConfig(auth.workspaceId);
  if (!config) return NextResponse.json({ error: "Workspace matching is not configured" }, { status: 503 });
  const matches = await matchJobsForCandidate(config, auth.workspaceId, parsed.data.candidateId, parsed.data.limit);
  return NextResponse.json({ data: matches });
}

// RP_PROFILE_MATCHING_API_V2: read-only evaluation of an existing candidate.
const profileSchema = z.object({
  accessKeys: z.array(z.string().trim().min(1).max(300)).max(100).optional(),
  schedules: z.array(z.string().trim().min(1).max(300)).max(30).optional(),
  acceptsAnySchedule: z.boolean().optional(),
  completedEducation: z.enum(["none", "primary", "secondary", "high-school", "technical", "university"]).optional(),
  experienceMonths: z.number().int().min(0).max(1200).optional(),
  skills: z.array(z.string().trim().min(1).max(300)).max(100).optional(),
  minimumSalary: z.object({
    amount: z.number().positive().max(100000000),
    currency: z.string().regex(/^[A-Z]{3}$/),
    period: z.enum(["hourly","daily","weekly","biweekly","semimonthly","monthly","annual"]),
    basis: z.enum(["gross","net"]),
  }).strict().optional(),
}).strict();
const bodySchema = z.object({
  candidateId: z.uuid(),
  limit: z.number().int().min(1).max(100).default(20),
  profile: profileSchema,
}).strict();

export async function POST(request: Request) {
  const auth = await authenticateApiKey(request);
  if (!auth) return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  // Require both permissions; unknown scope shapes fail closed.
  const scopes = auth.scopes;
  if (!Array.isArray(scopes) || !scopes.includes("candidates:read") || !scopes.includes("jobs:read"))
    return NextResponse.json({ error: "Forbidden" }, { status: 403 });
  if (!request.headers.get("content-type")?.toLowerCase().startsWith("application/json"))
    return NextResponse.json({ error: "Expected JSON" }, { status: 415 });
  try {
    await enforceRateLimit(`rp-profile-match:${auth.workspaceId}`, { limit: 60, windowMs: 60_000 });
  } catch {
    return NextResponse.json({ error: "Matching rate limit" }, { status: 429 });
  }
  // Bound the request before parsing JSON, including chunked requests.
  const reader = request.body?.getReader();
  if (!reader) return NextResponse.json({ error: "Invalid body" }, { status: 400 });
  const chunks: Uint8Array[] = [];
  let length = 0;
  let body: unknown;
  try {
    for (;;) {
      const next = await reader.read();
      if (next.done) break;
      length += next.value.byteLength;
      if (length > 65536) {
        await reader.cancel();
        return NextResponse.json({ error: "Body too large" }, { status: 413 });
      }
      chunks.push(next.value);
    }
    body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    return NextResponse.json({ error: "Invalid JSON" }, { status: 400 });
  } finally {
    reader.releaseLock();
  }
  const parsed = bodySchema.safeParse(body);
  if (!parsed.success) return NextResponse.json({ error: "Invalid profile" }, { status: 400 });
  try {
    const config = await getWorkspaceAiConfig(auth.workspaceId);
    if (!config) return NextResponse.json({ error: "Workspace matching is not configured" }, { status: 503 });
    const result = await matchJobsForCandidateDetailed(config, auth.workspaceId, parsed.data.candidateId,
      parsed.data.limit, { ...parsed.data.profile, refreshEmbeddings: false });
    return NextResponse.json({ data: result }, { headers: { "Cache-Control": "no-store" } });
  } catch (error) {
    if (error instanceof Error && error.message === "Candidate not found.")
      return NextResponse.json({ error: "Candidate not found" }, { status: 404 });
    console.error("RP profile matching failed");
    return NextResponse.json({ error: "Matching unavailable" }, { status: 500 });
  }
}

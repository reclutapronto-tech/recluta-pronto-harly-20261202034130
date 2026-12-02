import "server-only";

import { createHash } from "node:crypto";

import { and, eq, isNull, sql } from "drizzle-orm";

import {
  candidateEmbeddings,
  candidates,
  db,
  jobEmbeddings,
  jobs,
  poolEntries,
} from "@harly/db";

import type { AiModelConfig } from "@/lib/ai/providers";
import { buildCandidateAiContext, type AnonymizationSettings } from "@/lib/ai/candidate-context";
import { cosineSimilarity, embedText, EMBEDDING_MODEL_ID } from "@/lib/ai/embeddings";
import { loadResumeText } from "@/lib/resume/load-resume-text";
import { enforceRateLimit } from "@/server/api/ratelimit";

function hashText(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

/** Number of active Talent Pool candidates available to rank in a workspace. */
export async function countCandidatePool(workspaceId: string): Promise<number> {
  const [row] = await db
    .select({ n: sql<number>`count(distinct ${poolEntries.candidateId})::int` })
    .from(poolEntries)
    .innerJoin(
      candidates,
      and(
        eq(candidates.id, poolEntries.candidateId),
        eq(candidates.workspaceId, workspaceId),
        isNull(candidates.deletedAt),
      ),
    )
    .where(
      and(
        eq(poolEntries.workspaceId, workspaceId),
        isNull(poolEntries.removedAt),
      ),
    );
  return row?.n ?? 0;
}

/** Strip HTML tags from rich-text fields so the embedding input stays compact. */
function plain(html: string | null): string {
  if (!html) return "";
  return html.replace(/<[^>]+>/g, " ").replace(/&nbsp;/g, " ").replace(/\s+/g, " ").trim();
}

/** Per-workspace budget so one workspace can't drain its (or a shared) OpenAI
 *  embeddings quota. Re-throws as a plain Error so callers can treat it as a
 *  transient failure rather than an API error. */
async function consumeEmbeddingBudget(workspaceId: string): Promise<void> {
  try {
    await enforceRateLimit(`embed:${workspaceId}`, { limit: 300, windowMs: 60_000 });
  } catch {
    throw new Error("Embedding rate limit exceeded. Try again shortly.");
  }
}

function buildJobEmbeddingText(job: {
  title: string;
  description: string;
  requirements: string | null;
  sector: string | null;
  experienceLevel: string | null;
  keywords: unknown;
}): string {
  const keywords = Array.isArray(job.keywords) ? (job.keywords as string[]) : [];
  return [
    job.title,
    job.sector ? `Sector: ${job.sector}` : null,
    job.experienceLevel ? `Experience level: ${job.experienceLevel}` : null,
    keywords.length > 0 ? `Keywords: ${keywords.join(", ")}` : null,
    plain(job.description),
    job.requirements ? plain(job.requirements) : null,
  ]
    .filter(Boolean)
    .join("\n");
}

/**
 * Text embedded for one candidate. With anonymization on the name line is
 * dropped and the headline and résumé are redacted, through the same context the
 * chat surfaces use. Anonymized vectors are hashed under a distinct prefix so the
 * two modes never reuse each other's cache entry.
 */
function buildCandidateEmbeddingText(
  candidate: {
    firstName: string;
    lastName: string;
    headline: string | null;
    experienceYears: number | null;
    skills: unknown;
  },
  resumeText: string | null,
  anonymize: boolean,
): string {
  const skills = Array.isArray(candidate.skills) ? (candidate.skills as string[]) : [];
  const context = buildCandidateAiContext(
    {
      firstName: candidate.firstName,
      lastName: candidate.lastName,
      fullName: `${candidate.firstName} ${candidate.lastName}`,
      headline: candidate.headline,
      skills,
      experienceYears: candidate.experienceYears,
      resumeText,
    },
    { anonymize },
  );
  return [
    anonymize ? null : `${candidate.firstName} ${candidate.lastName}`,
    context.headline,
    context.experienceYears != null ? `${context.experienceYears} years experience` : null,
    context.skills.length > 0 ? `Skills: ${context.skills.join(", ")}` : null,
    context.resumeText,
  ]
    .filter(Boolean)
    .join("\n");
}

function candidateEmbeddingHash(text: string, anonymize: boolean): string {
  return hashText(anonymize ? `anonymized-v1\n${text}` : text);
}

/** Generate (or refresh, if stale) the embedding for one job. Skips the API call if unchanged. */
export async function ensureJobEmbedding(
  config: AiModelConfig,
  workspaceId: string,
  jobId: string,
): Promise<{ skipped: boolean }> {
  const [job] = await db
    .select({
      title: jobs.title,
      description: jobs.description,
      requirements: jobs.requirements,
      sector: jobs.sector,
      experienceLevel: jobs.experienceLevel,
      keywords: jobs.keywords,
    })
    .from(jobs)
    .where(and(eq(jobs.id, jobId), eq(jobs.workspaceId, workspaceId), isNull(jobs.deletedAt)))
    .limit(1);

  if (!job) throw new Error("Job not found.");

  const text = buildJobEmbeddingText(job);
  const sourceHash = hashText(text);

  const [existing] = await db
    .select({ sourceHash: jobEmbeddings.sourceHash })
    .from(jobEmbeddings)
    .where(and(eq(jobEmbeddings.workspaceId, workspaceId), eq(jobEmbeddings.jobId, jobId)))
    .limit(1);

  if (existing?.sourceHash === sourceHash) {
    return { skipped: true };
  }

  await consumeEmbeddingBudget(workspaceId);
  const embedding = await embedText(config, text);

  await db
    .insert(jobEmbeddings)
    .values({ workspaceId, jobId, model: EMBEDDING_MODEL_ID, embedding, sourceHash })
    .onConflictDoUpdate({
      target: [jobEmbeddings.workspaceId, jobEmbeddings.jobId],
      set: { embedding, sourceHash, model: EMBEDDING_MODEL_ID, updatedAt: new Date() },
    });

  return { skipped: false };
}

/** Generate (or refresh, if stale) the embedding for one candidate. */
export async function ensureCandidateEmbedding(
  config: AiModelConfig & AnonymizationSettings,
  workspaceId: string,
  candidateId: string,
): Promise<{ skipped: boolean }> {
  const [candidate] = await db
    .select({
      firstName: candidates.firstName,
      lastName: candidates.lastName,
      headline: candidates.headline,
      experienceYears: candidates.experienceYears,
      skills: candidates.skills,
    })
    .from(candidates)
    .where(and(eq(candidates.id, candidateId), eq(candidates.workspaceId, workspaceId), isNull(candidates.deletedAt)))
    .limit(1);

  if (!candidate) throw new Error("Candidate not found.");

  const { text: resumeText } = await loadResumeText({ workspaceId, candidateId });
  const anonymize = config.resumeAnonymization === true;
  const text = buildCandidateEmbeddingText(candidate, resumeText, anonymize);
  const sourceHash = candidateEmbeddingHash(text, anonymize);

  const [existing] = await db
    .select({ sourceHash: candidateEmbeddings.sourceHash })
    .from(candidateEmbeddings)
    .where(
      and(
        eq(candidateEmbeddings.workspaceId, workspaceId),
        eq(candidateEmbeddings.candidateId, candidateId),
      ),
    )
    .limit(1);

  if (existing?.sourceHash === sourceHash) {
    return { skipped: true };
  }

  await consumeEmbeddingBudget(workspaceId);
  const embedding = await embedText(config, text);

  await db
    .insert(candidateEmbeddings)
    .values({ workspaceId, candidateId, model: EMBEDDING_MODEL_ID, embedding, sourceHash })
    .onConflictDoUpdate({
      target: [candidateEmbeddings.workspaceId, candidateEmbeddings.candidateId],
      set: { embedding, sourceHash, model: EMBEDDING_MODEL_ID, updatedAt: new Date() },
    });

  return { skipped: false };
}

/** Active Talent Pool candidates never embedded, or edited since their last embedding. */
export async function countCandidatesNeedingIndex(workspaceId: string): Promise<number> {
  const [row] = await db
    .select({ n: sql<number>`count(distinct ${candidates.id})::int` })
    .from(candidates)
    .innerJoin(
      poolEntries,
      and(
        eq(poolEntries.candidateId, candidates.id),
        eq(poolEntries.workspaceId, workspaceId),
        isNull(poolEntries.removedAt),
      ),
    )
    .leftJoin(
      candidateEmbeddings,
      and(
        eq(candidateEmbeddings.workspaceId, workspaceId),
        eq(candidateEmbeddings.candidateId, candidates.id),
      ),
    )
    .where(
      and(
        eq(candidates.workspaceId, workspaceId),
        isNull(candidates.deletedAt),
        sql`(${candidateEmbeddings.id} is null or ${candidates.updatedAt} > ${candidateEmbeddings.updatedAt})`,
      ),
    );
  return row?.n ?? 0;
}

/** Next batch of active Talent Pool candidate IDs that need (re-)indexing, oldest-first. */
async function nextCandidatesToIndex(workspaceId: string, limit: number): Promise<string[]> {
  const rows = await db
    .selectDistinct({ id: candidates.id, updatedAt: candidates.updatedAt })
    .from(candidates)
    .innerJoin(
      poolEntries,
      and(
        eq(poolEntries.candidateId, candidates.id),
        eq(poolEntries.workspaceId, workspaceId),
        isNull(poolEntries.removedAt),
      ),
    )
    .leftJoin(
      candidateEmbeddings,
      and(
        eq(candidateEmbeddings.workspaceId, workspaceId),
        eq(candidateEmbeddings.candidateId, candidates.id),
      ),
    )
    .where(
      and(
        eq(candidates.workspaceId, workspaceId),
        isNull(candidates.deletedAt),
        sql`(${candidateEmbeddings.id} is null or ${candidates.updatedAt} > ${candidateEmbeddings.updatedAt})`,
      ),
    )
    .orderBy(candidates.updatedAt)
    .limit(limit);
  return rows.map((r) => r.id);
}

export type IndexBatchResult = { succeeded: number; failed: number; remaining: number };

/** Index up to `limit` stale/never-embedded candidates. Resumable , call again until `remaining` is 0. */
export async function indexCandidateBatch(
  config: AiModelConfig & AnonymizationSettings,
  workspaceId: string,
  limit = 20,
): Promise<IndexBatchResult> {
  const ids = await nextCandidatesToIndex(workspaceId, limit);
  let succeeded = 0;
  let failed = 0;

  for (const candidateId of ids) {
    try {
      await ensureCandidateEmbedding(config, workspaceId, candidateId);
      succeeded++;
    } catch (error) {
      console.error("Could not embed candidate", candidateId, error);
      failed++;
    }
  }

  const remaining = await countCandidatesNeedingIndex(workspaceId);
  return { succeeded, failed, remaining };
}

export type JobMatch = {
  candidateId: string;
  fullName: string;
  headline: string | null;
  skills: string[];
  experienceYears: number | null;
  avatarUrl: string | null;
  similarityPct: number;
};



/** Rank active Talent Pool candidates against a job by embedding similarity. */
export async function matchCandidatesForJob(
  config: AiModelConfig,
  workspaceId: string,
  jobId: string,
  limit = 20,
): Promise<JobMatch[]> {
  await ensureJobEmbedding(config, workspaceId, jobId);

  const [jobRow] = await db
    .select({ embedding: jobEmbeddings.embedding })
    .from(jobEmbeddings)
    .where(and(eq(jobEmbeddings.workspaceId, workspaceId), eq(jobEmbeddings.jobId, jobId)))
    .limit(1);

  if (!jobRow) return [];
  const jobVector = jobRow.embedding as number[];

  const rows = await db
    .select({
      candidateId: candidates.id,
      firstName: candidates.firstName,
      lastName: candidates.lastName,
      headline: candidates.headline,
      skills: candidates.skills,
      experienceYears: candidates.experienceYears,
      avatarUrl: candidates.avatarUrl,
      embedding: candidateEmbeddings.embedding,
    })
    .from(candidateEmbeddings)
    .innerJoin(
      candidates,
      and(
        eq(candidates.id, candidateEmbeddings.candidateId),
        eq(candidates.workspaceId, workspaceId),
        isNull(candidates.deletedAt),
      ),
    )
    .innerJoin(
      poolEntries,
      and(
        eq(poolEntries.candidateId, candidates.id),
        eq(poolEntries.workspaceId, workspaceId),
        isNull(poolEntries.removedAt),
      ),
    )
    .where(eq(candidateEmbeddings.workspaceId, workspaceId));

  const ranked = Array.from(new Map(rows.map((row) => [row.candidateId, row])).values())
    .map((row) => {
      const similarity = cosineSimilarity(jobVector, row.embedding as number[]);
      return {
        candidateId: row.candidateId,
        fullName: `${row.firstName} ${row.lastName}`,
        headline: row.headline,
        skills: Array.isArray(row.skills) ? (row.skills as string[]) : [],
        experienceYears: row.experienceYears,
        avatarUrl: row.avatarUrl,
        // Cosine ranges [-1, 1]; embeddings of related text cluster near [0, 1], but
        // clamp defensively before mapping to a 0-100 "match" percentage for display.
        similarityPct: Math.round((Math.max(-1, Math.min(1, similarity)) + 1) * 50),
      };
    })
    .sort((a, b) => b.similarityPct - a.similarityPct)
    .slice(0, limit);

  return ranked;
}

/** Rank available jobs against a candidate's existing embedding. */
// RP_REVERSE_MATCHING_V2: explicit operational eligibility, then native semantic ranking.
export type RpEducation = "none" | "primary" | "secondary" | "high-school" | "technical" | "university";
export type RpProfile = {
  accessKeys?: string[];
  schedules?: string[];
  acceptsAnySchedule?: boolean;
  completedEducation?: RpEducation;
  experienceMonths?: number;
  skills?: string[];
  minimumSalary?: { amount: number; currency: string; period: string; basis: "gross" | "net" };
  refreshEmbeddings?: boolean;
};
type RpRule = {
  version: 1;
  sourceRef: string;
  verifiedAt: string;
  validUntil: string;
  operationalStatus: "active" | "paused";
  accessKeys: string[];
  schedules: string[];
  educationMin: RpEducation;
  experienceMinMonths: number;
  requiredSkills: string[];
  salaryBasis: "gross" | "net";
  commissionMxn?: number;
};
export type CandidateJobMatch = {
  jobId: string;
  title: string;
  location: string | null;
  employmentType: (typeof jobs.$inferSelect)["employmentType"];
  similarityPct: number | null;
};
export type RpReview = { jobId: string; title: string; reasons: string[] };
const rpEducationLevels: RpEducation[] = ["none", "primary", "secondary", "high-school", "technical", "university"];
const rpPeriods = ["hourly", "daily", "weekly", "biweekly", "semimonthly", "monthly", "annual"];
function rpObject(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}
function rpNormalize(value: string): string {
  return value.normalize("NFD").replace(/[\u0300-\u036f]/g, "").trim().toLowerCase().replace(/\s+/g, " ");
}
function rpStrings(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(v => typeof v === "string" && v.trim().length > 0);
}
function rpPositive(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}
function rpNonnegativeInt(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}
function rpReadRule(board: unknown): RpRule | undefined {
  const r = rpObject(rpObject(board)?.reclutaProntoMatching);
  if (!r || r.version !== 1 || typeof r.sourceRef !== "string" || !r.sourceRef.trim() ||
      typeof r.verifiedAt !== "string" || typeof r.validUntil !== "string" ||
      !Number.isFinite(Date.parse(r.verifiedAt)) || !Number.isFinite(Date.parse(r.validUntil)) ||
      Date.parse(r.validUntil) <= Date.parse(r.verifiedAt) ||
      (r.operationalStatus !== "active" && r.operationalStatus !== "paused") ||
      !rpStrings(r.accessKeys) || !r.accessKeys.length || !rpStrings(r.schedules) || !r.schedules.length ||
      !rpEducationLevels.includes(r.educationMin as RpEducation) || !rpNonnegativeInt(r.experienceMinMonths) ||
      !rpStrings(r.requiredSkills) || (r.salaryBasis !== "gross" && r.salaryBasis !== "net") ||
      (r.commissionMxn !== undefined && (typeof r.commissionMxn !== "number" || !Number.isFinite(r.commissionMxn) || r.commissionMxn < 0))) return undefined;
  return r as RpRule;
}
function rpEducation(value: unknown): RpEducation | undefined {
  if (typeof value !== "string") return undefined;
  const s = rpNormalize(value);
  const completed: Record<string, RpEducation> = {
    "primaria terminada": "primary", "primaria certificada": "primary", "secundaria terminada": "secondary",
    "secundaria certificada": "secondary", "preparatoria terminada": "high-school", "bachillerato terminado": "high-school",
    "preparatoria certificada": "high-school", "carrera tecnica terminada": "technical", "licenciatura terminada": "university",
  };
  return completed[s];
}
// Technical school and high school are not treated as equivalent without explicit proof.
function rpEducationSatisfies(have: RpEducation, need: RpEducation): boolean {
  if (need === "none" || have === need) return true;
  if (need === "technical") return false;
  if (have === "technical") return false;
  return rpEducationLevels.indexOf(have) >= rpEducationLevels.indexOf(need);
}
function rpVector(value: unknown): value is number[] {
  return Array.isArray(value) && value.length > 0 && value.every(v => typeof v === "number" && Number.isFinite(v)) && value.some(v => v !== 0);
}
export async function matchJobsForCandidateDetailed(
  config: AiModelConfig,
  workspaceId: string,
  candidateId: string,
  limit = 20,
  profile: RpProfile = {},
): Promise<{ matches: CandidateJobMatch[]; review: RpReview[]; rejected: RpReview[]; semanticWarnings: string[] }> {
  if (!Number.isSafeInteger(limit) || limit < 1 || limit > 100) throw new Error("Invalid matching limit (1-100)");
  const [candidate] = await db.select({ location: candidates.location, skills: candidates.skills,
    experienceYears: candidates.experienceYears, educationEntries: candidates.educationEntries,
  }).from(candidates).where(and(eq(candidates.id, candidateId), eq(candidates.workspaceId, workspaceId), isNull(candidates.deletedAt), isNull(candidates.anonymizedAt))).limit(1);
  if (!candidate) throw new Error("Candidate not found.");
  const rows = await db.select({ jobId: jobs.id, title: jobs.title, location: jobs.location,
    employmentType: jobs.employmentType, description: jobs.description, requirements: jobs.requirements,
    sector: jobs.sector, experienceLevel: jobs.experienceLevel, keywords: jobs.keywords,
    status: jobs.status, validThrough: jobs.validThrough, applicationConfig: jobs.applicationConfig,
    boardConfig: jobs.boardConfig, salaryMin: jobs.salaryMin, salaryMax: jobs.salaryMax,
    currency: jobs.currency, salaryPeriod: jobs.salaryPeriod,
  }).from(jobs).where(and(eq(jobs.workspaceId, workspaceId), isNull(jobs.deletedAt)));
  const review: RpReview[] = [], rejected: RpReview[] = [], semanticWarnings: string[] = [];
  const eligible: { row: typeof rows[number]; rule: RpRule; similarityPct: number | null }[] = [];
  const access = new Set([...(rpStrings(profile.accessKeys) ? profile.accessKeys : []), ...(candidate.location?.trim() ? [candidate.location] : [])].map(rpNormalize));
  const schedules = new Set((rpStrings(profile.schedules) ? profile.schedules : []).map(rpNormalize));
  const skills = new Set([...(rpStrings(candidate.skills) ? candidate.skills : []), ...(rpStrings(profile.skills) ? profile.skills : [])].map(rpNormalize));
  const education = rpEducationLevels.includes(profile.completedEducation as RpEducation) ? [profile.completedEducation as RpEducation] :
    (Array.isArray(candidate.educationEntries) ? candidate.educationEntries.map(e => rpEducation(e?.degree)).filter((e): e is RpEducation => e !== undefined) : []);
  const exactMonths = rpNonnegativeInt(profile.experienceMonths) ? profile.experienceMonths : undefined;
  const lowerMonths = rpNonnegativeInt(candidate.experienceYears) ? candidate.experienceYears * 12 : undefined;
  const minSalary = profile.minimumSalary;
  if (minSalary && (!rpPositive(minSalary.amount) || !/^[A-Z]{3}$/.test(minSalary.currency) || !rpPeriods.includes(minSalary.period) || !["gross", "net"].includes(minSalary.basis))) throw new Error("Invalid salary preference");
  const now = Date.now();
  for (const row of rows) {
    const reasons: string[] = [], pending: string[] = [];
    const operational = rpObject(row.applicationConfig)?.operationalAvailability;
    if (row.status !== "open") reasons.push("vacancy_not_open");
    if (operational === "unavailable" || operational === "paused" || operational === "closed") reasons.push("operationally_unavailable");
    if (row.validThrough && row.validThrough.getTime() <= now) reasons.push("vacancy_expired");
    const rule = rpReadRule(row.boardConfig);
    if (!rule) pending.push("verified_operational_rules_missing");
    else {
      if (rule.operationalStatus !== "active") reasons.push("paused_by_source");
      if (Date.parse(rule.verifiedAt) > now || Date.parse(rule.validUntil) <= now) pending.push("verification_not_current");
      if (!access.size) pending.push("candidate_transport_unknown");
      else if (!rule.accessKeys.some(k => access.has(rpNormalize(k)))) pending.push("transport_not_confirmed");
      if (profile.acceptsAnySchedule !== true) {
        if (!schedules.size) pending.push("candidate_schedule_unknown");
        else if (!rule.schedules.some(k => schedules.has(rpNormalize(k)))) reasons.push("schedule_incompatible");
      }
      if (rule.educationMin !== "none" && !education.some(e => rpEducationSatisfies(e, rule.educationMin))) {
        pending.push("education_not_confirmed");
      }
      if (rule.experienceMinMonths > 0) {
        if (exactMonths !== undefined && exactMonths < rule.experienceMinMonths) reasons.push("experience_below_minimum");
        else if (exactMonths === undefined && (lowerMonths === undefined || lowerMonths < rule.experienceMinMonths)) pending.push("experience_not_confirmed");
      }
      if (rule.requiredSkills.some(k => !skills.has(rpNormalize(k)))) pending.push("required_skills_not_confirmed");
      if (!rpPositive(row.salaryMin) || !row.currency || !row.salaryPeriod || !rpPeriods.includes(row.salaryPeriod) || (row.salaryMax !== null && (!rpPositive(row.salaryMax) || row.salaryMax < row.salaryMin))) pending.push("salary_not_confirmed");
      if (minSalary) {
        if (row.currency !== minSalary.currency || row.salaryPeriod !== minSalary.period || rule.salaryBasis !== minSalary.basis) pending.push("salary_basis_not_comparable");
        else if (rpPositive(row.salaryMin) && row.salaryMin < minSalary.amount) {
          if (rpPositive(row.salaryMax) && row.salaryMax < minSalary.amount) reasons.push("salary_below_minimum");
          else pending.push("salary_offer_not_guaranteed");
        }
      }
    }
    const info = { jobId: row.jobId, title: row.title };
    if (reasons.length) rejected.push({ ...info, reasons: [...reasons, ...pending] });
    else if (pending.length || !rule) review.push({ ...info, reasons: pending });
    else eligible.push({ row, rule, similarityPct: null });
  }
  // Commercial margin cannot override candidate eligibility. Used only as a tie-breaker.
  eligible.sort((a, b) => (b.rule.commissionMxn ?? -1) - (a.rule.commissionMxn ?? -1) || a.row.jobId.localeCompare(b.row.jobId));
  if (eligible.length) {
    // Use Harly's own hashing, model, vectors and cache. Never fabricate a score.
    // Explicit opt-in to spend tokens on refreshing at most three job vectors per invocation.
    if (profile.refreshEmbeddings === true) {
      try { await ensureCandidateEmbedding(config, workspaceId, candidateId); }
      catch { semanticWarnings.push("candidate_embedding_refresh_failed"); }
      for (const entry of eligible.slice(0, 3)) {
        try { await ensureJobEmbedding(config, workspaceId, entry.row.jobId); }
        catch { semanticWarnings.push("job_embedding_refresh_failed:" + entry.row.jobId); }
      }
    }
    const [cv] = await db.select({ embedding: candidateEmbeddings.embedding, model: candidateEmbeddings.model,
      sourceHash: candidateEmbeddings.sourceHash }).from(candidateEmbeddings).where(and(eq(candidateEmbeddings.workspaceId, workspaceId), eq(candidateEmbeddings.candidateId, candidateId))).limit(1);
    // Recalculate the candidate source hash with the same native helper, including resume changes.
    const [identity] = await db.select({ firstName: candidates.firstName, lastName: candidates.lastName,
      headline: candidates.headline, experienceYears: candidates.experienceYears, skills: candidates.skills,
    }).from(candidates).where(and(eq(candidates.id, candidateId), eq(candidates.workspaceId, workspaceId), isNull(candidates.deletedAt), isNull(candidates.anonymizedAt))).limit(1);
    let candidateFresh = false;
    if (identity && cv && cv.model === EMBEDDING_MODEL_ID && rpVector(cv.embedding)) {
      try {
        const { text: resumeText } = await loadResumeText({ workspaceId, candidateId });
        const anonymize = (config as AiModelConfig & AnonymizationSettings).resumeAnonymization === true;
        candidateFresh = cv.sourceHash === candidateEmbeddingHash(buildCandidateEmbeddingText(identity, resumeText, anonymize), anonymize);
      } catch { semanticWarnings.push("candidate_source_verification_failed"); }
    }
    if (candidateFresh && cv && rpVector(cv.embedding)) {
      const vectors = await db.select({ jobId: jobEmbeddings.jobId, model: jobEmbeddings.model, embedding: jobEmbeddings.embedding,
        sourceHash: jobEmbeddings.sourceHash }).from(jobEmbeddings).where(eq(jobEmbeddings.workspaceId, workspaceId));
      const byJob = new Map(vectors.map(v => [v.jobId, v]));
      const candidateVector = cv.embedding;
      for (const entry of eligible) {
        const v = byJob.get(entry.row.jobId);
        if (!v || v.model !== cv.model || v.sourceHash !== hashText(buildJobEmbeddingText(entry.row)) || !rpVector(v.embedding) || v.embedding.length !== candidateVector.length) continue;
        const s = cosineSimilarity(candidateVector, v.embedding);
        if (Number.isFinite(s)) entry.similarityPct = Math.round((Math.max(-1, Math.min(1, s)) + 1) * 50);
      }
    } else semanticWarnings.push("candidate_embedding_missing_or_stale");
    if (eligible.some(e => e.similarityPct === null)) semanticWarnings.push("some_job_embeddings_missing_or_stale");
  }
  eligible.sort((a, b) => (b.similarityPct ?? -1) - (a.similarityPct ?? -1) || (b.rule.commissionMxn ?? -1) - (a.rule.commissionMxn ?? -1) || a.row.jobId.localeCompare(b.row.jobId));
  return { matches: eligible.slice(0, limit).map(({ row, similarityPct }) => ({ jobId: row.jobId, title: row.title, location: row.location, employmentType: row.employmentType, similarityPct })), review, rejected, semanticWarnings };
}
export async function matchJobsForCandidate(config: AiModelConfig, workspaceId: string, candidateId: string, limit = 20, profile: RpProfile = {}): Promise<CandidateJobMatch[]> {
  const result = await matchJobsForCandidateDetailed(config, workspaceId, candidateId, limit, profile);
  return result.matches;
}


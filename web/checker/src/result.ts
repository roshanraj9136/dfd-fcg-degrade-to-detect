export type Result = {
  verdict: "REAL" | "FAKE";
  p: number; p_original: number; p_strict: number; verdict_original: "REAL" | "FAKE";
  quality_shift: number; spurious_logit: number[]; blur_response: number[]; heads: number[];
  regions: Record<"eyes" | "nose" | "lips" | "skin", number>;
  parts: Record<string, number>;
  face_png: string; heat_png: string;
  sure?: boolean; agreement?: number; margin?: number;
  confidence?: number; p_dfd?: number; members?: Record<string, number> | null; detectors?: string[];
  faces?: { p: number; p_original: number; p_strict: number; p_dfd?: number }[];
  timeline?: { start: number; end: number; p: number; faces: number[] }[];
  meta: {
    fps: number; frames_used: number; clips: number; width: number; height: number; degrade: string; seconds: number;
    device?: string; faces_checked?: number; face_shown?: number; mirrored?: boolean; seconds_covered?: number;
    recovered?: boolean;
  };
};

const object = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const probability = (v: unknown): v is number => finite(v) && v >= 0 && v <= 1;
const positive = (v: unknown): v is number => finite(v) && v > 0;
const vector = (v: unknown) => Array.isArray(v) && v.length > 0 && v.every(finite);
const label = (p: number) => p >= 0.5 ? "FAKE" : "REAL";

/** Expose conflicting raw network predictions, even when fusion is confident.
 * The calibrated and uncalibrated variants are not independent votes.
 */
export function detectorDisagreement(r: Pick<Result, "members">) {
  const released = r.members?.pe;
  const retrained = r.members?.pe_ft;
  if (!probability(released) || !probability(retrained) || label(released) === label(retrained)) return null;
  return { released, retrained };
}

/** A TypeScript cast cannot validate an API response. Never render missing/invalid scores as REAL. */
export function parseResult(value: unknown): Result {
  const fail = () => { throw new Error("The checker returned an invalid result. Please run the check again."); };
  if (!object(value)) return fail();
  const r = value;
  if (!probability(r.p) || r.verdict !== label(r.p) ||
      !probability(r.p_original) || r.verdict_original !== label(r.p_original) ||
      !probability(r.p_strict) || !finite(r.quality_shift) ||
      !vector(r.spurious_logit) || !vector(r.blur_response) || !vector(r.heads)) return fail();
  if (r.confidence !== undefined && (!probability(r.confidence) ||
      Math.abs(r.confidence - Math.max(r.p, 1 - r.p)) > 1e-6)) return fail();
  if (r.p_dfd !== undefined && !probability(r.p_dfd)) return fail();
  if (!object(r.regions) || !["eyes", "nose", "lips", "skin"].every(k => finite((r.regions as Record<string, unknown>)[k])) ||
      !object(r.parts) || !Object.values(r.parts).every(finite)) return fail();
  if (r.members != null && (!object(r.members) || !Object.values(r.members).every(probability))) return fail();
  if (typeof r.face_png !== "string" || typeof r.heat_png !== "string") return fail();
  if (!object(r.meta) || !["fps", "frames_used", "clips", "width", "height"].every(k => positive((r.meta as Record<string, unknown>)[k])) ||
      !finite(r.meta.seconds) || r.meta.seconds < 0 || typeof r.meta.degrade !== "string") return fail();
  for (const key of ["seconds_covered", "faces_checked", "face_shown"]) {
    if (r.meta[key] !== undefined && !positive(r.meta[key])) return fail();
  }
  if (r.meta.recovered !== undefined && typeof r.meta.recovered !== "boolean") return fail();
  if (r.faces !== undefined && (!Array.isArray(r.faces) || !r.faces.every(f => object(f) &&
      [f.p, f.p_original, f.p_strict].every(probability) && (f.p_dfd === undefined || probability(f.p_dfd))))) return fail();
  if (r.timeline !== undefined && (!Array.isArray(r.timeline) || !r.timeline.every(t => object(t) &&
      finite(t.start) && t.start >= 0 && finite(t.end) && t.end >= t.start && probability(t.p) &&
      Array.isArray(t.faces) && t.faces.every(probability)))) return fail();
  return r as Result;
}

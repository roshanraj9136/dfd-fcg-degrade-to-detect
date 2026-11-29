import { Client, handle_file } from "@gradio/client";
import type { SpaceStatus } from "@gradio/client";

// The checker runs as a Hugging Face Space on ZeroGPU (a free GPU is attached for each check).
export const SPACE = ((import.meta.env.VITE_CHECKER_SPACE as string | undefined) || "roshan9136/dfd-fcg-checker").trim();
export const SPACE_URL = `https://huggingface.co/spaces/${SPACE}`;
// The local launcher serves this same UI at /demo/ and the API on the same origin.
const LOCAL = ["localhost", "127.0.0.1"].includes(window.location.hostname) && window.location.pathname.startsWith("/demo");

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
  };
};
export type Health = { status: "ready" | "waking" | "error"; detail?: string; analysed_total?: number | null; error?: string };
export type Progress = { phase: "upload" | "queue" | "run" | "step"; position?: number; step?: string; frac?: number };

let client: Promise<Client> | null = null;
let lastStatus: SpaceStatus | null = null;
const listeners = new Set<(s: SpaceStatus) => void>();

export function onSpaceStatus(fn: (s: SpaceStatus) => void) {
  listeners.add(fn);
  if (lastStatus) fn(lastStatus);
  return () => { listeners.delete(fn); };
}

function connect(): Promise<Client> {
  if (!client) {
    client = Client.connect(SPACE, {
      events: ["data", "status"],
      status_callback: (s) => { lastStatus = s; listeners.forEach((f) => f(s)); },
    }).catch((e) => { client = null; throw e; });
  }
  return client;
}

export async function health(): Promise<Health> {
  if (LOCAL) {
    try {
      const h = await localJson("/api/health");
      return { ...h, status: h.status === "loading" ? "waking" : h.status } as Health;
    } catch (e) { return { status: "error", error: friendly(e) }; }
  }
  try {
    const c = await connect();
    const r = await c.predict("/health", []);
    const h = (r.data as unknown[])[0] as { analysed_total?: number | null };
    return { status: "ready", analysed_total: h?.analysed_total ?? null };
  } catch (e) {
    const s = lastStatus;
    if (s && s.status === "error") return { status: "error", detail: s.detail, error: s.message };
    return { status: "error", error: friendly(e) };
  }
}

/** Upload one video and wait for the verdict. */
export async function check(file: Blob, name: string, degrade: string, onProgress: (p: Progress) => void): Promise<Result> {
  onProgress({ phase: "upload" });
  if (LOCAL) {
    const body = new FormData();
    body.append("file", file, name);
    body.append("degrade", degrade);
    const submitted = await localJson("/api/analyze", { method: "POST", body });
    const deadline = Date.now() + 15 * 60 * 1000;
    while (Date.now() < deadline) {
      const job = await localJson(`/api/jobs/${submitted.job}`);
      if (job.status === "error") throw new Error(String(job.error));
      if (job.status === "done") return job.result as Result;
      if (job.status === "queued") onProgress({ phase: "queue", position: Number(job.ahead ?? 0) + 1 });
      else onProgress({ phase: "step", step: job.step === "model" ? "gpu" : String(job.step), frac: Number(job.progress) });
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    throw new Error("The local check took too long. See the server log before retrying.");
  }
  const c = await connect();
  const f = file instanceof File ? file : new File([file], name, { type: file.type || "video/mp4" });
  const job = c.submit("/analyze", [handle_file(f), degrade]);
  for await (const msg of job) {
    if (msg.type === "status") {
      if (msg.stage === "error") throw new Error(friendly(msg.message));
      if (msg.stage === "pending") {
        const pd = msg.progress_data?.[0];
        // the checker reports its steps as "<step id>: <text>" (face, gpu, cpu, quality)
        if (pd?.desc) onProgress({ phase: "step", step: pd.desc.split(":")[0].trim(), frac: pd.progress ?? undefined });
        else if (msg.position && msg.position > 0) onProgress({ phase: "queue", position: msg.position });
        else if (msg.position === 0) onProgress({ phase: "run" });
      }
    } else if (msg.type === "data") {
      return (msg.data as unknown[])[0] as Result;
    }
  }
  throw new Error("The check ended without a result. Please try again.");
}

async function localJson(path: string, options?: RequestInit): Promise<Record<string, any>> {
  const r = await fetch(path, { ...options, signal: AbortSignal.timeout(30000) });
  const data = await r.json();
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : `Local checker: HTTP ${r.status}`);
  return data;
}

function friendly(m: unknown): string {
  let s = typeof m === "string" ? m : m instanceof Error ? m.message : Array.isArray(m) ? m.map(String).join(" ") : String(m ?? "");
  s = s.replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
  if (/quota/i.test(s)) {
    return "The free daily GPU time for your internet connection is used up (Hugging Face gives every visitor a few " +
      "minutes per day). Please try again later, or from another network.";
  }
  if (/no gpu was available/i.test(s)) return "All free GPUs are busy right now. Please try again in a minute.";
  if (!s || /could not resolve|failed to fetch|networkerror/i.test(s)) {
    return "Could not reach the checker. It may be waking up, which takes a minute or two. Please try again shortly.";
  }
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export const SAMPLES = [
  { id: "real", label: "Sample: real video", name: "sample_real_000.mp4",
    urls: LOCAL ? ["/api/samples/real"] : ["https://cdn.jsdelivr.net/gh/aiiu-lab/DFD-FCG@main/resources/videos/000.mp4",
      "https://raw.githubusercontent.com/aiiu-lab/DFD-FCG/main/resources/videos/000.mp4"] },
  { id: "fake", label: "Sample: deepfake", name: "sample_fake_000_003.mp4",
    urls: LOCAL ? ["/api/samples/fake"] : ["https://cdn.jsdelivr.net/gh/aiiu-lab/DFD-FCG@main/resources/videos/000_003.mp4",
      "https://raw.githubusercontent.com/aiiu-lab/DFD-FCG/main/resources/videos/000_003.mp4"] },
];

/** Download a sample video: each source gets 20 s, then the next one is tried. */
export async function fetchSample(urls: readonly string[]): Promise<Blob> {
  let last: unknown;
  for (const u of urls) {
    const ctl = new AbortController();
    const t = setTimeout(() => ctl.abort(), 20000);
    try {
      const r = await fetch(u, { signal: ctl.signal });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return await r.blob();
    } catch (e) {
      last = e;
    } finally {
      clearTimeout(t);
    }
  }
  throw last instanceof Error ? last : new Error("download failed");
}

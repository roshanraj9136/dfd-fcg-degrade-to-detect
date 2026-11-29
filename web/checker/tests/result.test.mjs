import assert from "node:assert/strict";
import { test } from "node:test";
import { parseResult } from "../src/result.ts";

function result(p = 0.2) {
  return {
    verdict: p >= 0.5 ? "FAKE" : "REAL", p, confidence: Math.max(p, 1-p),
    p_original: 0.4, verdict_original: "REAL", p_strict: 0.3, p_dfd: 0.2,
    quality_shift: 0.2, heads: [0, 1, 2], spurious_logit: [0, 0, 0], blur_response: [0, 0, 0],
    regions: {eyes: 0, nose: -1, lips: 1, skin: 0}, parts: {}, face_png: "", heat_png: "",
    members: {dfd: 0.2, pe_ft_sc: 0.3},
    meta: {fps: 30, frames_used: 60, clips: 8, width: 640, height: 480, seconds: 22, degrade: "none", seconds_covered: 10},
    timeline: [{start: 0, end: 3, p: 0.2, faces: [0.2]}],
    faces: [{p: 0.2, p_original: 0.4, p_strict: 0.3}],
  };
}

test("preserves valid scores and the exact 0.5 decision boundary", () => {
  for (const p of [0, 0.499999, 0.5, 0.500001, 1]) {
    const r = result(p);
    assert.equal(parseResult(r), r);
  }
});
test("missing and corrupt API results cannot fall through to REAL", () => {
  for (const value of [undefined, null, {}, [], {error: "failed"},
    ...[NaN, Infinity, null, "0.2", -0.1, 1.1].map(p => ({...result(), p})),
    {...result(), verdict: undefined}, {...result(), verdict: "FAKE"},
    {...result(), confidence: 0.99}, {...result(), members: {dfd: null}},
    {...result(), regions: {}}, {...result(), meta: null},
    {...result(), timeline: [{start: 0, end: 3, p: NaN, faces: []}]},
  ]) assert.throws(() => parseResult(value), /invalid result/);
});
test("accepts optional fields from older valid server responses", () => {
  const r = result();
  for (const k of ["confidence", "members", "faces", "timeline", "p_dfd"]) delete r[k];
  delete r.meta.seconds_covered;
  assert.equal(parseResult(r), r);
});

# Demo review — 30 November 2026 (India time)

## Confirmed and corrected

- Docker context omitted `fusion.json` and the fine-tuned GenD tensors. It could
  silently use DFD-FCG alone. The build now includes the ensemble artifacts and
  GenD dependencies; upstream DFD-FCG is pinned to the evaluated commit.
- Local uploads could queue forever after a model startup failure. They now
  receive a clear 503; empty and oversized uploads are rejected and removed.
- Added a cached-model localhost launcher, the same UI, and local sample URLs.
  Both face preparation and inference use the laptop GPU by default.
- The confidence FAQ incorrectly described confidence as detector agreement.
  It now describes the combiner score. Heatmaps are explicitly spatial-head
  attribution, and the UI compares released/corrected DFD-FCG scores.
- Recovered the deployed GenD-PE training log and verified identical SHA-256
  hashes for the local checkpoint and the committed fine-tuned weights.
  See [training provenance](../docs/TRAINING.md).

## Checks performed

- 46 regression tests passed in the existing DFD-FCG Python environment; GitHub
  CPU regression and viva build jobs passed.
- Checker TypeScript/Vite build and generated viva-evidence consistency passed.
- Built Docker context contains the ensemble config and fine-tuned tensors.
  A full Docker image was not built.
- Production HTML, theme and JS returned HTTP 200; deployed JS contains the
  self-calibration comparison. Local HTML, CSS, JS and sample endpoints passed.
- Live Space fusion configuration matches the repository. Model weights,
  decision threshold, fusion coefficients and published accuracy are unchanged.

| Upstream labelled example | Live verdict / fake score | Laptop verdict / fake score | Laptop time |
|---|---|---|---|
| `000.mp4` (real) | REAL / 0.207 | REAL / 0.21569 | 24.2 s |
| `000_003.mp4` (fake) | FAKE / approximately 1.000 | FAKE / 0.99985 | 22.3 s |

Timings exclude startup/model loading. Local uses GPU face preparation; live
uses CPU face preparation. Scores are close but not bit-identical. The two
examples are smoke tests, not a new accuracy study.

## Still unresolved

The owner reported incorrect predictions, but no failing video or ground-truth
label was supplied during this review. Its cause is therefore **not diagnosed
or fixed** by these changes. The known false-alarm/generalisation limitations
in `results/ensemble/PLAN.md` remain. No new accuracy gain is claimed.

Browser automation was unavailable/not approved in this session, so visual
layout and interactive clicks were not independently checked in a browser.
The system Python's SciPy import was blocked by Windows application control;
the existing project virtual environment passed the checks without changing
that policy. The launcher selects that environment on this laptop.

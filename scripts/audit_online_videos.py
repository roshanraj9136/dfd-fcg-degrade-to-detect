"""Download and score a fixed public diagnostic set; never trains or modifies weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import requests

REV = "95cf60e5d60d49d32071422fcc97fc2a216e6c38"
BASE = f"https://raw.githubusercontent.com/nuriachandra/Deepfake-Eval-2024/{REV}/labeling-examples/"
LABEL_SOURCE = "https://arxiv.org/html/2503.02857v5#A2"
CASES = [(3, "REAL", "non-AI overlays"), (4, "REAL", "non-AI overlays"),
         (5, "FAKE", "synthetic lip motion"), (6, "REAL", "dubbed real video"),
         (7, "REAL", "edited montage of real clips"), (8, None, "filters; unknown visual label"),
         (9, "REAL", "human lip sync/parody"), (10, "REAL", "talking head pasted on background")]


def fetch_case(case, cache):
    number, label, category = case
    name = f"Example_{number}.mp4"
    path = cache / name
    url = BASE + name
    if not path.exists():
        r = requests.get(url, timeout=45)
        r.raise_for_status()
        path.write_bytes(r.content)
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return dict(id=f"dfe24_example_{number}", filename=name, label=label, category=category,
                source=url, label_source=LABEL_SOURCE, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                media=dict(fps=fps, frames=int(frames), duration=frames/fps if fps else None,
                           width=int(width), height=int(height)), bytes=path.stat().st_size)


def score(case, cache, api):
    t0 = time.monotonic()
    with (cache / case["filename"]).open("rb") as fh:
        response = requests.post(api + "/api/analyze", files={"file": (case["filename"], fh, "video/mp4")},
                                 data={"degrade": "none"}, timeout=45)
    response.raise_for_status()
    jid = response.json()["job"]
    while time.monotonic() - t0 < 600:
        poll = requests.get(api + f"/api/jobs/{jid}", timeout=20)
        poll.raise_for_status()
        job = poll.json()
        if job["status"] == "error":
            return dict(status="error", error=job["error"], wall_seconds=round(time.monotonic()-t0, 1))
        if job["status"] == "done":
            r = job["result"]
            keys = ["verdict", "p", "p_original", "p_dfd", "p_strict", "confidence", "members",
                    "detectors", "heads", "blur_response", "spurious_logit", "faces", "timeline", "meta"]
            return dict(status="done", correct=None if case["label"] is None else r["verdict"] == case["label"],
                        wall_seconds=round(time.monotonic()-t0, 1), **{k:r.get(k) for k in keys})
        time.sleep(1)
    raise TimeoutError(f"Job {jid} still running after ten minutes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("D:/dfd-data/online-audit-20261130"))
    parser.add_argument("--api", default="http://127.0.0.1:7860")
    parser.add_argument("--out", type=Path, default=Path("results/online_audit/baseline.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists; choose a new filename to preserve prior results")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        cases = list(pool.map(lambda c: fetch_case(c, args.cache), CASES))
    h = requests.get(args.api + "/api/health", timeout=20)
    h.raise_for_status()
    if h.json()["status"] != "ready":
        raise RuntimeError("Start the local checker and wait for ready")
    report = dict(source_revision=REV, purpose="diagnostic only; no threshold/model tuning", cases=cases)
    for case in cases:
        case["result"] = score(case, args.cache, args.api.rstrip("/"))
        args.out.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        r = case["result"]
        print(case["id"], "expected", case["label"], "->", r.get("verdict", r.get("error")),
              "p", r.get("p"), "members", r.get("members"), flush=True)


if __name__ == "__main__":
    main()

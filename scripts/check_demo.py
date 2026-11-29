"""Check the local server with both labelled upstream examples (not an accuracy benchmark)."""
import argparse
import json
import time

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--output")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    deadline = time.monotonic() + 300
    while True:
        try:
            h = requests.get(base + "/api/health", timeout=15)
        except (requests.ConnectionError, requests.Timeout):
            if time.monotonic() > deadline:
                raise
            print("Waiting for the local server...", flush=True)
            time.sleep(5)
            continue
        h.raise_for_status()
        state = h.json()
        if state["status"] == "ready":
            break
        if state["status"] == "error" or time.monotonic() > deadline:
            raise RuntimeError(state)
        print("Waiting for model loading...", flush=True)
        time.sleep(5)
    results = []
    for sample, expected in [("real", "REAL"), ("fake", "FAKE")]:
        video = requests.get(base + f"/api/samples/{sample}", timeout=30)
        video.raise_for_status()
        t = time.monotonic()
        r = requests.post(base + "/api/analyze", files={"file": (sample + ".mp4", video.content, "video/mp4")},
                          data={"degrade": "none"}, timeout=30)
        r.raise_for_status()
        jid = r.json()["job"]
        while True:
            response = requests.get(base + f"/api/jobs/{jid}", timeout=15)
            response.raise_for_status()
            job = response.json()
            if job["status"] == "done":
                break
            if job["status"] == "error" or time.monotonic() - t > 600:
                raise RuntimeError(job)
            time.sleep(2)
        result = job["result"]
        record = dict(sample=sample, expected=expected, verdict=result["verdict"], p=result["p"],
                      confidence=result["confidence"], members=result["members"],
                      seconds=round(time.monotonic() - t, 1))
        results.append(record)
        print(json.dumps(record), flush=True)
        if result["verdict"] != expected:
            raise AssertionError(f"{sample} sample predicted {result['verdict']}; expected {expected}")
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

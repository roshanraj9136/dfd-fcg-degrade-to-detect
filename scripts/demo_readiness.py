"""Quick readiness check for the presentation; does not load models or judge accuracy."""
import argparse
import sys
import urllib.request

from demo_support import existing_checker, local_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    try:
        if not existing_checker(args.port):
            print("NOT STARTED: double-click Start Laptop Demo, then run this check again.")
            return 1
        state = local_json(args.port, "/api/health")
        if state.get("status") != "ready":
            print("NOT READY:", state.get("error") or "Models are still loading. Wait for Ready.")
            return 1
        url = f"http://127.0.0.1:{args.port}/demo/"
        with urllib.request.urlopen(url, timeout=5) as response:
            if b'id="root"' not in response.read():
                raise RuntimeError("The local website build is missing or incorrect.")
        queue = int(state.get("queue", 0))
        if queue:
            print(f"BUSY: {queue} analysis task(s) pending. Wait before presenting.")
            return 1
        print("READY: model loaded, website available, no pending analysis.")
        print(url)
        print("Before presenting, try one REAL and one FAKE sample. This readiness check does not measure accuracy.")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print("CHECK FAILED:", str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())

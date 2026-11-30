"""Run the same three-network checker locally, with cached weights and no cloud GPU.

Run with the project's DFD-FCG Python environment. See docs/DEMO.md.
"""
import argparse
import os
from pathlib import Path
import sys
import threading

from demo_support import existing_checker, launcher_lock, open_when_ready, wait_ready

ROOT = Path(__file__).resolve().parents[1]


def first_existing(*paths):
    return next((str(p) for p in paths if p.exists()), str(paths[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    home = Path.home()
    parser.add_argument("--upstream", default=os.environ.get("DFD_FCG_UPSTREAM") or first_existing(
        ROOT.parent / "DFD-FCG", home / "dfd-work/DFD-FCG"))
    parser.add_argument("--checkpoint", default=os.environ.get("DFD_FCG_CKPT") or first_existing(
        home / "B.Tech-Projects/checkpoint/weights.ckpt", ROOT.parent / "DFD-FCG/checkpoint/weights.ckpt"))
    parser.add_argument("--cache", default=os.environ.get("HF_HUB_CACHE") or first_existing(
        Path("D:/hf-cache"), home / ".cache/huggingface/hub"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--face-device", choices=["cuda", "cpu"], help="Defaults to the inference device")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--online", action="store_true", help="Allow missing model downloads; offline by default")
    parser.add_argument("--check", action="store_true", help="Check files/dependencies without starting the server")
    parser.add_argument("--open-browser", action="store_true", help="Open the local website when its model is ready")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.check:
        return serve(args, parser)
    try:
        if existing_checker(args.port):
            return reuse(args)
        with launcher_lock(args.port) as acquired:
            if not acquired:
                print("Another launcher is starting the checker; waiting for it...", flush=True)
                wait_ready(args.port)
                return reuse(args)
            if existing_checker(args.port):
                return reuse(args)
            return serve(args, parser)
    except (OSError, RuntimeError) as exc:
        parser.error(str(exc))


def reuse(args):
    print(f"Checker already running: http://127.0.0.1:{args.port}/demo/", flush=True)
    if args.open_browser and not open_when_ready(args.port):
        raise RuntimeError("The checker is not ready. See the original server window for details.")


def serve(args, parser):
    upstream, checkpoint = Path(args.upstream).resolve(), Path(args.checkpoint).resolve()
    for path in [upstream / "src", upstream / "misc/20words_mean_face.npy", checkpoint,
                 ROOT / "web/checker/dist/index.html", ROOT / "service/app/fusion.json",
                 ROOT / "service/app/gend_pe_ft.pt"]:
        if not path.exists():
            parser.error(f"Missing {path}. See docs/DEMO.md for setup.")
    os.environ.update(DFD_FCG_UPSTREAM=str(upstream), DFD_FCG_CKPT=str(checkpoint),
                      HF_HUB_CACHE=args.cache, TORCHDYNAMO_DISABLE="1",
                      DFD_DATA=str(ROOT / ".demo-data"), MODEL_DIR=str(ROOT / ".demo-models"),
                      DFD_UI_DIR=str(ROOT / "web/checker/dist"),
                      DFD_SAMPLE_DIR=str(upstream / "resources/videos"),
                      ALLOWED_ORIGINS=f"http://127.0.0.1:{args.port},http://localhost:{args.port}")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if not args.online:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Local demo never needs the optional remote analytics database.
    os.environ.pop("DATABASE_URL", None)
    sys.path[:0] = [str(ROOT / "service/app"), str(ROOT)]
    import torch
    import scipy.special  # check binary dependencies before starting a server
    import timm
    import uvicorn
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    os.environ["DFD_DEVICE"] = device
    os.environ["DFD_FACE_DEVICE"] = args.face_device or device
    from models import ensure_models
    ensure_models()
    print(f"Model files ready; device={device}; timm={timm.__version__}", flush=True)
    if args.check:
        return
    print(f"Open http://127.0.0.1:{args.port}/demo/ (wait for Ready before uploading)", flush=True)
    if args.open_browser:
        threading.Thread(target=open_when_ready, args=(args.port,), daemon=True).start()
    uvicorn.run("main:app", host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()

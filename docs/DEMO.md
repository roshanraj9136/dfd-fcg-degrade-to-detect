# Presentation demo

Live: https://dfd-fcg-degrade-to-detect.vercel.app

Open it several minutes before presenting; the free Hugging Face backend sleeps.
Try both built-in samples and wait for each result. These are labelled upstream
examples, not evidence of general accuracy. Keep your own labelled example as a
separate check. The model can make both false-positive and false-negative errors.

## Laptop backup (same weights and five-score fusion)

On Roshan's configured laptop, build the website once:

```powershell
cd C:\Users\hp\dfd-fcg-demo-ready\web\checker
npm ci --no-audit --no-fund
npm run build
```

Then double-click `Start-Demo.cmd` in the repository. Keep its server window open;
the browser opens **http://127.0.0.1:7860/demo/** when the model is **Ready**.
Repeated clicks reuse the checker; a startup lock prevents simultaneous GPU loads.
An unrelated application on the port is reported before loading the models.
Sample buttons load the
videos already on the laptop; inference uses the local GPU, with no HF quota.
Close the command window to stop it. First-time model loading can take a few minutes.
Face detection also uses the GPU on this laptop. If another GPU app leaves too
little memory, start with `Start-Demo.cmd --face-device cpu` (slower face preparation).

Before presenting, double-click `Check-Demo.cmd`. It checks the loaded model status,
local website and pending jobs without loading another model. It is a readiness
check, not an accuracy test; still try one real and one fake sample. The laptop's
**Deepfake Demo** folder contains shortcuts for both commands. Starting the Python
launcher directly does not open a browser unless `--open-browser` is supplied.

To check setup without launching:

```powershell
& "$env:USERPROFILE\dfd-explain\DFD-FCG\.venv\Scripts\python.exe" scripts/start_demo.py --check
```

On another machine, use Python 3.12 with the dependencies in `service/requirements.txt`
(CPU PyTorch; install the matching CUDA build separately if needed), the authors'
DFD-FCG checkout and checkpoint, and cached CLIP/face-alignment/GenD-PE weights.
Build `web/checker`, then supply `--upstream`, `--checkpoint`, and `--cache` to
`scripts/start_demo.py`. `--online` allows missing model downloads; the private
DFD-FCG weights require your own authorized access. The server binds to localhost.

## Two-minute explanation

1. Show an authentic face video and a manipulated face video, including mistakes
   if they occur. REAL/FAKE is a model prediction, not proof.
2. Expand **Our contribution: quality self-calibration**. The two displayed
   scores compare released DFD-FCG with its corrected score on the same input.
3. Optionally add blur and explain why image quality can move a decision score.
   A demo video does not have to improve under every perturbation.
4. Explain that the final decision combines DFD-FCG and two GenD-PE networks.
   The heatmap explains DFD-FCG's spatial head only.

## Defending the contribution

The new work is the degradation/calibration study, a class-agnostic read-out of
DFD-FCG features to estimate quality-induced logit drift, and exact attribution
of that drift. The base detectors belong to Han et al. and Yermakov et al.
GenD-PE fine-tuning and the validation-trained combiner are extensions of the
system, not newly invented backbone architectures. See [training provenance](TRAINING.md).

The reported 85.1% accuracy is for the specified 705 held-out videos, not every
internet video. The ensemble's FF++ clean/blur/compression balanced accuracy
dropped from 84.6% to 79.0%, so its original switch rule was not met. The deployed
choice favored the newer datasets. Preserve this trade-off when presenting.

If a video is wrong, retain its known label, filename, degradation option, scores
and whether it ran live or locally. Use new validation examples for subsequent
model selection; do not tune thresholds to make one demo video pass.

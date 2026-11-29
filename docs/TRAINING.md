# Training code and provenance

Standalone training repository: [roshanraj9136/dfd-fcg-training](https://github.com/roshanraj9136/dfd-fcg-training).

The original video training code is also versioned directly in this repository:

| Component | Code | Role |
|---|---|---|
| DFD-FCG side-network fine-tune | `service/train/train.py` | Round 1 experiment; not the live DFD-FCG weights |
| Face tracking/alignment | `service/train/prep_crops.py` | Video to aligned 150 x 150 RGB faces |
| Frame store | `service/ens/build_store.py` | Packs train/validation faces into `frames.npy` |
| Deployed GenD-PE fine-tune | `service/ens/train_gend.py` | LayerNorm + linear head, 106,498 parameters in 104 tensors |
| Paired continuation | `scripts/train_paired_candidate.ps1` | Later experiment; no improved checkpoint was deployed |
| Combiner and export | `service/ens/evaluate.py`, `export_live.py` | Validation-fitted fusion of five scores |

## Recovered original run

Found locally in `D:\dfd-data\ens\ft_pe`: `best.pt` and `train_log.jsonl`.
The original job is `D:\dfd-data\ens\jobs\025_train_pe.ps1`.
It ran `train_gend.py <output> 4000 1e-4 pe`, batch 32, 3 workers,
validation every 500 steps, on 1,669 train and 353 validation videos.
Validation mean AUROC (clean/degraded) went from 0.7190 to 0.9185 at step 4,000.
This is a validation metric, not test accuracy.

The recovered `best.pt` and committed `service/app/gend_pe_ft.pt` have the same SHA-256:

```text
4a80c7c2ff0d6eb1b24b7b2538964eadebc9e1df502ae44857b211c9c6dce66a
```

The original metric log is archived as
[`results/training/gend_pe_train_log.jsonl`](../results/training/gend_pe_train_log.jsonl).
Dataset videos and the research-only DFD-FCG weights are not redistributed.

## Reproduce the original GenD-PE run

Use the separate GenD training environment, with the authors' `GenD` source
checkout (`GEND_SRC`), CUDA PyTorch, timm 1.0.29, transformers 5.20.2,
NumPy, SciPy, scikit-learn, OpenCV, safetensors and huggingface_hub. Run only
one GPU job at a time on a 4 GB card. The original run takes about two hours.

```powershell
powershell -File scripts/train_gend.ps1 -Output D:\dfd-data\ens\my_new_pe_run
```

The wrapper refuses to overwrite an existing run. `-Store`, `-GenDSource`,
`-Python`, `-Steps`, `-BatchSize` and `-Workers` are configurable. It does not
replace the live checkpoint. Choose/export a replacement only after validation
selection and held-out release checks.

## Training with your own videos

Create a CSV with `vid,set,source,method,label,path` columns. `label=0` means real,
`label=1` means fake; `set` is `train`, `val`, `test` or `test_open`. Both training
and validation need real and fake videos. Keep the same identity/source video
and all its manipulated variants in one split. Never include evaluation videos
or DFDC in the original experiment's training cohort.

`path` is relative to `<PREP_VIDEOS>/<source>/`. For example:

```csv
vid,set,source,method,label,path
my_train_real,train,mydata,real,0,train_real.mp4
my_train_fake,train,mydata,swap,1,train_fake.mp4
my_val_real,val,mydata,real,0,val_real.mp4
my_val_fake,val,mydata,swap,1,val_fake.mp4
```

This is a format example, not enough data to train a useful detector.

```powershell
$env:PREP_VIDEOS = 'D:\my-videos'
$env:PREP_ONCE = '1'  # process available local files; do not wait for downloads
$env:DFD_FCG_UPSTREAM = "$env:USERPROFILE\dfd-work\DFD-FCG"
& "$env:USERPROFILE\dfd-explain\DFD-FCG\.venv\Scripts\python.exe" service/train/prep_crops.py cpu D:\my-crops D:\my-sets.csv
$env:STORE_CROPS = 'D:\my-crops'
$env:STORE_SETS = 'D:\my-sets.csv'
python service/ens/build_store.py D:\my-store
powershell -File scripts/train_gend.ps1 -Output D:\my-pe-run -Store D:\my-store
```

Inspect `.fail` files after face preparation; they record unreadable, too-short,
or no-face videos. A separate evaluation protocol is needed for a custom dataset;
the historical 705-video result does not describe your new model.

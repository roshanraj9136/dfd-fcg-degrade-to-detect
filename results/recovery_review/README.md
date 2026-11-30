# Review and verification of face recovery / checkpoint loading

Built on Antigravity's PR #10. Model tensors, five-score fusion, 0.5 threshold and
quality self-calibration are unchanged. The failed calibration searches are recorded
under `results/ensemble/{robust_fusion,condition_fusion}`; neither was deployed.

## Corrected review findings

- Partial recovery previously selected only one substantial shot in a two-person,
  two-shot fixture. Another manipulated face could then be omitted. Incompatible
  substantial tracks now produce a clear request to check continuous shots separately.
  Multiple people sharing the recovered window remain included.
- A recovered result now carries `meta.recovered` and the UI explicitly describes
  partial coverage and the range of sampled clips. Geometric tracking does not prove
  identity continuity across cuts; the code no longer claims that it does.
- The fallback checkpoint reader used read/bytearray/clone copies for each tensor.
  It now validates file bounds/shapes/offsets before allocation and reads into a
  buffer whose lifetime is retained by the tensor. It still holds a full state dict.

## Checks

55 Python regression checks, 3 frontend checks and the TypeScript/Vite build passed.
A forced-fallback fixture matched exact values, dtypes, shapes, empty/scalar tensors
and retained-buffer lifetime. In fresh CPU processes, the 16 MiB checkpoint fixture
used approximately 40.3 MiB of additional private memory with the old fallback and
16.0 MiB with the corrected fallback. See loader_memory.json. This is not a full-model
peak-memory benchmark or proof that Windows error 1455 can never occur.

A single local GPU checker started successfully. Normal labelled examples still
returned REAL (p=0.21195, 22.2 s) and FAKE (p=0.99985, 58.5 s). Small score differences
from earlier GPU runs are not an accuracy gain. See demo_samples.json.

Online Example 4, previously a tracking error, now returns REAL (p=0.23114) with
partial recovery explicitly marked. Example 7 has incompatible substantial tracks;
it retains a processing error requesting separate continuous shots. Full before/after
results and original source hashes are in videos.json. These are diagnostics on
previously inspected examples, not a new accuracy benchmark. Existing false positives
on Example 9 and the live borderline Example 6 have not been fixed by these changes.

A smaller-batch laptop setting was considered after observing high GPU memory usage,
but was not included: automatic approval review blocked the controlled local restart
needed to verify it. The running, tested server was retained. No second GPU Analyzer
was launched alongside it. Cloud verification completed successfully; details follow below.


## Production verification

Hugging Face Space revision `a485a045ad340423a83566c3dc778ca0ee7c9ac4`
returned REAL for the authentic control (p=0.20650), FAKE for the labelled deepfake
(p=0.99985), and REAL for previously failing Example 4 (p=0.22867,
`meta.recovered=true`). See [live.json](live.json) for numeric outputs.
The production website bundle was checked for the visible partial-coverage notice.

The laptop checker remains running at http://127.0.0.1:7860/demo/ using the reviewed
code. Its successful startup and sample checks are recorded above. Full browser
interaction was unavailable; verification covers API responses, served assets,
TypeScript/build and regression checks.

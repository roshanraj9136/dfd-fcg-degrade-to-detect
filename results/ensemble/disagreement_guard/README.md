# Disagreement guard: rejected

The live API reproduced a user-reported face-swap/filter false negative on
1 December 2026: final fake score 0.0859 (REAL), released DFD-FCG 0.5231,
calibrated DFD-FCG 0.4796, released GenD-PE 0.6977, fine-tuned GenD-PE 0.1059,
and calibrated fine-tuned GenD-PE 0.0602. The checked face was visually inspected:
one face, 8 clips, 70 sampled frames spanning approximately 0.0-4.0 seconds.
No partial-track recovery was used. This is a model disagreement, not evidence
of an upload/parser/face-selection failure. The exact generation tool and an
original counterpart are unavailable; the FAKE label is supplied by the user.
The fine-tuned branch dominates the learned fusion on this example. The deeper
cause of its miss is not established from one video.

The six rules in [PLAN.md](PLAN.md) were screened on 313 validation videos,
939 clean/blur/compression rows; 310 rows had raw GenD disagreement.
These are frozen-model validation metrics, not cross-validation or test scores.

| Rule | Macro balanced accuracy | Clean FF++ false alarms |
|---|---:|---:|
| Deployed baseline | 79.38% | 7.5% |
| Released, mix 0.5 | 70.30% | 10.0% |
| Released, mix 1.0 | 61.76% | 17.5% |
| Released + DFD, mix 0.5 | 76.08% | 10.0% |
| Released + DFD, mix 1.0 | 62.43% | 12.5% |
| Released + self-calibrated released, mix 0.5 | 71.62% | 10.0% |
| Released + self-calibrated released, mix 1.0 | 62.31% | 15.0% |

All six failed the frozen eligibility rule. No test-stage selection, model
replacement or threshold change was made. See [selection.json](selection.json)
for every source/condition, gates, coverage and input hashes. The script can be
rerun with a fresh `--output` directory; it refuses to overwrite frozen results.

The website now exposes raw GenD disagreement next to the final verdict and
calls the percentage a combined model score in that case. It does not apply
the full-cohort confidence-band accuracy to that unmeasured subgroup. This
improves reporting; it does not correct this clip's prediction or establish an
accuracy gain. The private video and face images are not committed.

# Online-video diagnostic audit — 30 November 2026

Written before scoring these examples. Freeze the existing weights, self-calibration,
fusion and 0.5 threshold. This is a small diagnostic stress test, not a new benchmark
accuracy claim and not training data.

Use all public MP4 labeling examples with a visual label in Appendix B of
[Deepfake-Eval-2024 v5](https://arxiv.org/html/2503.02857v5#A2): Examples
3, 4, 5, 6, 7, 9 and 10. Example 8 has an unknown/filter label and is retained
as an unscored robustness case. Exclude Example 12, whose example label is about
audio; this checker only analyzes visual faces. The full gated dataset was not
accessible. These files are intentionally public in the authors' GitHub repository.

Download from repository commit `95cf60e5d60d49d32071422fcc97fc2a216e6c38`.
Record source URLs, SHA-256, media metadata, output scores for every model,
face counts, timing and any processing errors. Do not replace difficult cases.
Score the original upload with no extra damage and the production sampling layout.

Inspect any failure to distinguish unsupported input/preprocessing errors from
classification failures. Generic processing bugs may be fixed with regression tests.
Do not choose a threshold, tune fusion, or train on these evaluation examples.
Any predictive model change still requires independent validation selection and the
existing release checks. Preserve the quality self-calibration and exact-attribution
contributions, their attribution to this project, and credit for upstream networks.

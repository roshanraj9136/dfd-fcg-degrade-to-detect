# Nonlinear video head on frozen PE features

Frozen 1 December 2026 before model training or candidate metrics. Linear ridge
heads on the frozen representation did not meet the validation gate. Test a small
neural classifier that can use nonlinear relationships between face features.
This is a trained classification head, not a retrained encoder/new backbone.

Use exactly the feature-head experiment's train-only cohort and source/class
weights: 1,669 clean main-face videos, excluding all 212 cached DFDC training IDs.
Input: mean L2-normalized released PE frame features, standardized by train-only
mean/std. No val/test features or labels affect neural weights or normalization.

Two architectures: 1024 -> {32,64} ReLU -> 1 logit. Hidden dropout 0.25 during
training. Train each once for 500 full-batch steps; save steps 200 and 500.
Weighted binary log loss plus 0.001/2 times squared weight matrices (biases
unpenalized). SGD momentum 0.9, cosine LR 0.05 -> 0.005 over all 500 steps,
gradient norm cap 5, Torch seed 0 for each width. No early stopping. TF32 off.
All trainable parameters are in this small head; cached encoder features stay fixed.

For each of four heads append its signed logit to the five deployed score logits.
Fit combiner C in {0.1,1}: eight candidates. The fold assignment, baseline,
source/class/condition weights, numerical solver and exclusions match feature_head.
Select only by five video-grouped validation folds: >=0.5 point macro bacc gain,
<=1 point recall loss, and no increase in clean FF++ false alarms. Rank by bacc
rounded to 0.1 points, then fewer hidden units, fewer steps, smaller C. Only the
selected combiner is refitted on full validation. Neural heads never refit on val.

Freeze all candidates, training losses, artifact hashes and the selected model
before test. Keep rejected head checkpoints locally; do not publish raw features.
Test the selected model once against exact production on identical coverage.
Use the existing seven release gates from feature_head/PLAN.md, followed by
NumPy/PyTorch readout parity, inference integration, regressions and live samples.
No runner-up after failure. Existing test results have been seen: this is a
follow-up benchmark, not a fresh blind evaluation. No user/private diagnostic
video enters training or selection. Architecture/training novelty is not claimed;
the project's quality self-calibration and exact DFD attribution are preserved.

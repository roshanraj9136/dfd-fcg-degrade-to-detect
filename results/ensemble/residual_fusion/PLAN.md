# Learned residual fusion, 1 December 2026

Frozen before candidate metrics. Earlier fixed disagreement overrides degraded
validation performance. Hypothesis: a small learned nonlinear correction can
condition on the pattern of all five detector scores, rather than trusting one
model on every disagreement. This trains a combiner, not a new neural backbone.
Self-calibration, face crops and exact DFD spatial attribution remain unchanged.

Use complete cached validation videos under clean/blur/comp, excluding DFDC and
ambiguous synth validation rows. No public diagnostic or user-provided clip is
used for training, selection, thresholds or eligibility. Previous benchmark
results have been seen; the follow-up test is not a new blind holdout.

Five folds are grouped by video. Sort unique IDs by SHA256 of `residual-v1:` plus
the ID, then assign index modulo five. All conditions remain in the same fold.
For every fold fit the existing C=1 weighted logistic baseline on its training
rows only. Source/class/condition sample weights are unchanged. Compare residual
boosted trees initialized at that baseline's logits on identical folds.

Six candidates: maximum depth 1 or 2, each with 25, 50 or 100 boosting rounds.
Fixed learning rate 0.05, leaf L2 penalty 10, minimum leaf 15 rows, minimum leaf
Hessian 1, leaf values clipped to [-2, 2]. Split thresholds are the training
fold's feature deciles (0.1 through 0.9) plus zero. No threshold fitting on a
held-out fold. Greedily maximize second-order regularized binary-logloss gain;
stop splitting at nonpositive gain. No stochastic sampling or early stopping.
The NumPy implementation follows the standard gradient/Hessian tree objective
described in https://xgboost.readthedocs.io/en/stable/tutorials/model.html;
it is a small project implementation, not the XGBoost library or novel algorithm.

Eligibility: improve source/condition macro CV balanced accuracy by >=0.5 points,
lose <=1 point macro fake recall, and no increase in clean FF++ false alarms.
Rank eligible candidates by bacc rounded to 0.1 points, then shallower trees,
then fewer rounds. Fit only the selected candidate on all eligible validation
rows; freeze it, all CV results, folds, input hashes and coefficients before
test evaluation. If none qualifies, stop. No runner-up after a test failure.

Test compares the one frozen candidate with the exact deployed model, on the
same complete videos and faces. Existing release checks: newer two-class mean
bacc increases, FF++ mean bacc does not decrease, DFDC and FaceShifter lose <=2
points, neither fake-only set loses >2 points recall, clean FF++ false alarms
do not increase. Test data are not reused to refit or pick hyperparameters.
If it passes, require inference/export parity, regression tests and live samples
before replacing the deployed combiner. Publish failures without changing scores
or the 0.5 decision boundary. No raw data or restricted weights go into GitHub.

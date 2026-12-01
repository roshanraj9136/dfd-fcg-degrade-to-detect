# Frozen encoder, newly trained video head

Frozen 1 December 2026 before candidate training/metrics. The residual score
combiner passed validation but failed the newer-set test release check. This
experiment uses additional information: 1024-dimensional released GenD-PE face
features, rather than its five scalar detector scores. No backbone is retrained.

Train only on cached clean, main-face features whose manifest split is `train`.
Explicitly exclude all DFDC, even though its cached metadata says train. The
1,881 available training IDs therefore yield 1,669 allowed videos after removing
212 reserved DFDC IDs. Test/test_open and validation never fit head parameters.
Use the mean of sampled L2-normalized frame features for each video. This is a
video head, not a claim of equivalent frame-by-frame probability aggregation.

Standardize features using training-video mean/std (floor std at 1e-6), then fit
weighted ridge targets -1 for real and +1 for fake with an unpenalized intercept.
Use existing source/class-balanced weights; normalize to mean 1. Three fixed
regularization values: alpha 10, 100, 1000. All heads train on the same videos.
DFD attribution and self-calibration remain unchanged; each new head is an extra
score from the existing released PE network, requiring no new backbone pass.

Selection uses the same complete validation cohort, exclusions and five
video-grouped SHA256 folds as the residual experiment. Baseline is the C=1
five-score logistic combiner refitted within each fold. For each head append its
signed ridge response as the sixth feature and fit C in {0.1,1}: six candidates.
Require >=0.5 points macro CV bacc improvement, <=1 point fake-recall loss and
no increase in clean FF++ false alarms. Rank by bacc rounded to 0.1 points,
then stronger head regularization, then smaller C. Fit the selected combiner
on full eligible validation rows only, freeze choice/heads/data hashes, then test.

Numerical implementation note before any candidate CV metrics: the original
Newton solver hit a floating-point plateau at its 1e-7 gradient tolerance.
Use the identical L2 logistic objective with 200 iterations, gradient tolerance
1e-6, or plateau acceptance only below gradient 1e-5. No model family, weighting,
regularization, split, selection threshold or data change is made for this fix.

Only the selected head/combiner enters test evaluation. No runner-up or tuning
after test metrics. Existing release rule against exact production: newer mean
bacc increases; FF++ mean bacc does not decrease; DFDC/FaceShifter bacc and both
fake-only recalls lose <=2 points; clean FF++ false alarms do not increase.
Both models must use exactly the same complete face/video coverage. Published
tests have been seen previously; this is not a fresh blind holdout. The user's
private video and public diagnostics cannot affect any fit or selection.

If eligible and all test gates pass, require training/inference readout parity,
regression checks and actual API examples before deployment. Otherwise retain
production. Publish the complete experiment and training provenance in both
project and training repositories; do not upload raw videos, face features or
restricted neural weights. There is no guaranteed gain from this protocol.

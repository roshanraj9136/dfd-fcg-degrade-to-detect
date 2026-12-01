# Released-model disagreement guard

Recorded 1 December 2026 before computing candidate validation metrics.

A user-reported face-swap/filter clip is classified REAL by the live checker.
The released GenD-PE score is 0.698 fake but the fine-tuned score is 0.106,
and the final fusion score is 0.086. The clip motivated this hypothesis and is
therefore a diagnostic case, not independent evidence of improved accuracy.
Its identity, video, frames and path are not published or added to training.

Hypothesis: retaining released-model evidence when the released and fine-tuned
GenD classifiers disagree may reduce damage from fine-tuning on other domains.
This experiment uses six fixed rules, not new neural weights or fitted cutoffs.
The current self-calibration and attribution calculations remain unchanged.

Use the existing five-member production logits. Disagreement means released
GenD-PE and raw fine-tuned GenD-PE lie on opposite sides of 0.5. In that case,
mix the deployed probability with one of three anchors:

1. released GenD-PE probability;
2. mean of released GenD-PE and calibrated DFD-FCG probabilities;
3. mean of released GenD-PE and calibrated released GenD-PE probabilities.

For each anchor, use fixed mixing weight 0.5 or 1.0. Outside disagreement,
retain the deployed probability exactly. The same rule applies in both
directions (fake-to-real and real-to-fake); no label-specific exceptions.

Screen using complete clean/blur/comp rows of validation videos only, excluding
DFDC and ambiguous synth validation rows. No coefficients are fitted. These
are validation screen metrics against the already-fitted deployed model, not
cross-validation estimates or a fresh holdout. Previously reported benchmarks
have already been seen. The user clip and public diagnostic clips are excluded
from eligibility, ranking and all fitting.

Eligibility requires at least +0.5 percentage points macro source/condition
balanced accuracy, no more than 1 point loss in macro fake recall, no increase
in clean FF++ false alarms, and no source/condition losing over 2 points bacc.
Rank eligible candidates by bacc rounded to 0.1 percentage points, then smaller
mixing weight, then anchor order above. Freeze the winner and all input hashes
before test evaluation. Never select a runner-up after a test failure.

If none qualifies, stop and retain production. Otherwise evaluate the one
frozen choice on exactly the same test videos/faces as the deployed model.
Release requires increased mean bacc on the four newer two-class sets, no
FF++ mean bacc decrease, no DFDC/FaceShifter loss over 2 points, no fake-only
recall loss over 2 points, and no increase in clean FF++ false alarms. Model
parity, API sample checks and regression checks must pass before deployment.
Publish all failures; a correct answer on the motivating clip is insufficient.

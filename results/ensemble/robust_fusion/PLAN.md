# Bounded and interaction fusion experiment

Recorded before computing candidate validation or test metrics, 30 November 2026.
The user requested a predictive accuracy fix after public-video diagnostics found
false alarms. Those online videos and all reported tests remain excluded from fitting
and selection. Prior test results have been seen; this is a follow-up benchmark,
not a fresh blind holdout.

Hypothesis: the current linear combination of unbounded, correlated detector logits
can extrapolate poorly on disagreement between detectors. Compare bounded inputs and
regularized pairwise interactions, with the same five frozen network/readout outputs.
This differs from earlier source reweighting, subset search and failed PE continuation.
No networks, training splits, sampling, self-calibration or 0.5 verdict threshold change.

Use cached production-readout validation scores only, requiring clean/blur/comp
for every video and every member. Exclude DFDC and ambiguous synth validation rows.
Keep all conditions of a video in the same five seed-0 folds; no identity-disjoint
claim. Source/class/condition weights are unchanged.

Predetermined feature families, in the current member order:
- identity: unchanged logits, as a control;
- clip2 and clip4: logits clipped symmetrically at 2 or 4;
- probability: centered probabilities (2*sigmoid(logit)-1);
- quadratic_probability: those five centered probabilities followed by all 15
  products x_i*x_j for i <= j (deterministic index order).
For each family compare L2 logistic regression C in {0.1, 1, 10}: 15 candidates.
The baseline is identity/C=1 refitted on the same restricted validation cohort.
Do not add candidates after inspecting the test results.

A candidate must improve grouped-CV source/condition macro balanced accuracy by
at least 0.5 points, lose at most 1 point of macro fake recall, and not increase
clean FF++ false alarms. Rank eligible candidates by macro balanced accuracy rounded
to 0.1 points, then fewer features, then smaller C. Freeze the single choice and
coefficients to disk before opening the test-evaluation stage. Report every CV option.

Release checks against the exact deployed baseline use the existing Round 3 rule:
newer-set mean balanced accuracy must increase; average FF++ balanced accuracy must
not decrease; neither DFDC nor FaceShifter may lose over 2 points; neither fake-only
set may lose over 2 points of recall. Additionally clean FF++ false alarms must
not increase. Evaluate all methods on the exact same videos/faces. Do not select
a runner-up after a test failure. Verify feature-transform parity and real/fake
samples before any deployment. Preserve attribution, limitations and the novelty.

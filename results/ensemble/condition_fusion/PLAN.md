# Condition-aware calibration, frozen before evaluation

30 November 2026. Bounded/interaction fusion produced no qualifying validation
candidate. A different hypothesis: a single intercept/combiner fitted jointly on
clean and damaged examples unnecessarily trades normal-upload accuracy against
performance under the user's explicit blur/compression stress-test options.

Fit conditional linear combinations of the SAME five frozen member logits. No model
weights, readouts, videos or thresholds change. This is not automatic detection of
unknown damage; dispatch is by the existing request mode (none/blur/compress), and
normal uploaded compression still uses the clean branch. The app must disclose this.

Same complete 313-video validation cohort, exclusions, five video-grouped folds and
source/class/condition weights as robust_fusion. No online diagnostic or test videos
enter fitting or selection. Predetermined candidates:
- separate: independent logistic regression per clean/blur/comp condition;
- shared_delta: one common linear term plus blur and compression deltas, each
  delta with five coefficients and an intercept, using L2 regularization.
C in {0.1, 1, 10}, six candidates. Baseline: pooled identity C=1 on the same cohort.

Use the same advancement thresholds: CV macro balanced accuracy improves >=0.5
points; macro fake recall drops <=1 point; clean FF++ false alarms do not increase.
Rank by bacc rounded to 0.1 points, then separate before shared_delta, then lower C.
Freeze one candidate before test evaluation. No runner-up substitution after tests.

Same release requirements as robust_fusion/PLAN.md and the existing Round 3 rule,
including no extra clean FF++ false alarms. Report all results. This is a follow-up
benchmark on previously reported tests, not a new blind holdout. If it fails, retain
production. A pass still requires conditional-transform parity and live samples.

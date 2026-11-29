# Condition-aware calibration result

Frozen validation selection (`selection.json`) chose `separate_C0.1` on the 313-video /
939-row cohort (excluding `synth` and `dfdc`), beating the refitted pooled baseline on
grouped validation CV balanced accuracy (`79.53%` vs `78.20%`) and cutting validation
clean FF++ false alarms (`5.0%` vs `7.5%`).

On the held-out evaluation (`test.json`), decoupling the `clean` intercept from the
heavy-compression (`comp`) branch improved clean newer-dataset performance and reduced
clean FF++ false alarms, **but failed the pre-registered multi-condition release rule**:

| Metric | Live pooled baseline | `separate_C0.1` | Rule |
|---|---:|---:|---|
| Mean of 4 newer two-class sets (`bacc`) | 85.02% | **87.33%** | Pass (`> baseline`) |
| Clean FF++ false alarms | 18.57% | **14.29%** | Pass (`<= baseline`) |
| FF++ 3-condition mean (`bacc`) | 79.05% | 78.85% | **Fail** (`< baseline`, due to `VC_5`) |
| FaceShifter 3-condition mean (`bacc`) | 63.49% | 61.35% | **Fail** (`> 2 pt` loss) |
| SynthForensics fake recall (`caught`) | 76.27% | 67.80% | **Fail** (`> 2 pt` loss) |
| DFDC 3-condition mean (`bacc`) | 60.42% | 60.83% | Pass |
| Counterfactual talking heads (`caught`) | 100.00% | 100.00% | Pass |

Because `metrics_pass` is `false` and the protocol forbids post-test runner-up selection,
the deployed combiner (`service/app/fusion.json`) is retained unchanged. This diagnostic
does isolate the core mechanism behind clean false alarms: pooling `clean` with CRF-40
`comp` (where compressed fakes produce negative detector logits) forces a large positive
intercept (`+1.607`) on normal uploads.

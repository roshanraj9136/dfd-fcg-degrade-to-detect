# Public online-video diagnostic audit

The frozen protocol is in [PLAN.md](PLAN.md); every local output, including errors,
is in [baseline.json](baseline.json). Sources and SHA-256 hashes are recorded per file.
Labels come from the authors' [Appendix B](https://arxiv.org/html/2503.02857v5#A2)
and [public labeling examples](https://github.com/nuriachandra/Deepfake-Eval-2024).
This tiny, mostly-real convenience set is not a representative accuracy benchmark.

| Example | Visual source label | Local result | Fake score |
|---|---|---|---:|
| 3: non-AI overlays | REAL | REAL | 0.1255 |
| 4: non-AI overlays | REAL | Face tracking error | -- |
| 5: synthetic lip motion | FAKE | FAKE | 0.7388 |
| 6: dubbed authentic footage | REAL | REAL | 0.4957 |
| 7: edited montage | REAL | Face tracking error | -- |
| 8: filters | Unknown | FAKE; excluded from correctness | 0.9119 |
| 9: human lip-sync/parody | REAL | **FAKE: false positive** | 0.6731 |
| 10: pasted talking head | REAL | REAL | 0.4710 |

Of seven labeled inputs, four were correct, one was misclassified and two could not
be processed. Do not omit the processing errors from the seven-input denominator.
Example 4 contains small talking heads and changes between panels/people; the tracker
cannot follow a consistent face. Example 7 also loses its main face across sampled clips.
These are processing failures, not evidence that the videos are fake.

## Live website comparison

The production Space returned FAKE for authentic Example 6 with p=0.5064, while the
laptop returned REAL at p=0.4957. This is a real false positive on the live service:
small execution/preprocessing differences can flip decisions near 0.5. The exact
contribution of face processing versus inference precision was not isolated.
The underlying weights and fusion configuration match. Do not claim bit-exact parity
across hardware or treat a 50% model confidence as proof.

Live Example 5: FAKE, p=0.7418. Held-out Celeb-DF demo clip
`id10_id13_0004.mp4`: FAKE, p=0.7466 live / 0.7535 local. Full numeric responses are in
[live_spot_checks.json](live_spot_checks.json). The latter is an additional selected
demo example, not part of the predeclared diagnostic set.

## Changes made after diagnosis

- Validate responses on both website API routes. Missing, non-finite, out-of-range
  or contradictory scores now produce an error before rendering a REAL/FAKE result.
- Keep the binary verdict while calling out scores below 65% confidence as close
  decisions, and show checked time coverage plus the visual-only scope beside the answer.
  The 65% boundary uses the existing published confidence band, not tuning on this set.
- Add frontend regression checks to CI. All 46 Python and 3 frontend checks pass;
  TypeScript/Vite build and a real local API response validation pass.
- Keep three verified deepfake clips and one authentic control on the owner's laptop,
  with hashes, raw results, sources, launch links and a Desktop folder shortcut.
  Successful demo selections must not be presented as unbiased accuracy evidence.

No threshold, model weights, fusion coefficients, training data or self-calibration
parameters were changed. These fixes improve failure handling and explanation;
they do **not** resolve the measured generalization errors. A predictive update needs
separate validation and the existing release rules. The earlier FF++ regression and
upstream model attribution remain documented. Full browser interaction was unavailable
in this session; API, build and served-bundle checks are the validation scope.

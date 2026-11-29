# Bounded fusion result

All 15 frozen candidates were evaluated on 313 validation videos / 939 condition
rows, excluding synth and DFDC. None met the advancement criteria. The best eligible
recall-preserving control improved macro balanced accuracy by only 0.491 points
(required 0.5), so the rule was not relaxed. No test metrics were computed and
no production model was changed. Full results: [selection.json](selection.json).

The initial NumPy Newton solver stalled on a clipped-input fit. The same L2 objective
was then fitted using scikit-learn logistic regression with strict convergence;
identity controls reproduced the initial CV predictions. No test results were used.

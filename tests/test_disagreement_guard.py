"""Safety properties of the rejected, offline-only fusion experiment."""
import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "service/ens"))
import disagreement_guard as G


class DisagreementGuardTests(unittest.TestCase):
    fusion = dict(members=list(G.W.MEMBERS), coef=[1, 0, 1, 0, 0], intercept=0.3)

    def test_agreement_never_changes_deployed_score(self):
        X = np.array([[0.3, 1, 2, 3, 4], [-0.4, -1, -2, -3, -4]])
        base, mask = G.predict(X, self.fusion)
        self.assertFalse(mask.any())
        for anchor in G.ANCHORS:
            for mix in (0.5, 1.0):
                np.testing.assert_array_equal(G.predict(X, self.fusion, anchor, mix)[0], base)

    def test_override_is_symmetric_not_fake_only(self):
        X = np.array([[0, -2, -3, 2, 1], [0, 2, 3, -2, -1]])
        p, mask = G.predict(X, self.fusion, "released", 1.0)
        self.assertTrue(mask.all())
        np.testing.assert_allclose(p, G.W.sigmoid(X[:, 3]))
        self.assertGreater(p[0], 0.5)
        self.assertLess(p[1], 0.5)

    def test_invalid_inputs_cannot_produce_real_scores(self):
        for X in (np.zeros((1, 4)), np.full((1, 5), np.nan)):
            with self.assertRaises(ValueError):
                G.predict(X, self.fusion)


if __name__ == "__main__":
    unittest.main()

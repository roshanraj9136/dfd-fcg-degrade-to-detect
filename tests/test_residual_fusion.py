import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "service/ens"))
import residual_fusion as R


class ResidualFusionTests(unittest.TestCase):
    def test_conditions_of_a_video_stay_in_one_fold(self):
        vids=np.array([f"v{i}" for i in range(25) for _ in range(3)])
        folds=R.folds_by_video(vids)
        self.assertEqual(set(folds),set(range(5)))
        for vid in set(vids):
            self.assertEqual(len(set(folds[vids == vid])),1)
        np.testing.assert_array_equal(R.folds_by_video(vids[::-1]),folds[::-1])

    def test_newton_tree_corrects_both_directions_and_survives_json(self):
        X=np.zeros((40,5)); X[20:,0]=1
        y=np.r_[np.zeros(20),np.ones(20)]
        model=R.train(X,y,np.ones(40),1,25,(np.zeros(5),0.0))
        scores=R.predict(model,X)
        self.assertTrue((scores[:20]<0).all())
        self.assertTrue((scores[20:]>0).all())
        before=np.log(2)
        after=float(np.mean(np.logaddexp(0,scores)-y*scores))
        self.assertLess(after,before)
        np.testing.assert_array_equal(scores,R.predict(json.loads(json.dumps(model)),X))

    def test_legacy_linear_model_predictions_are_unchanged(self):
        model=dict(members=list(R.W.MEMBERS),coef=[1,2,3,4,5],intercept=0.7)
        X=np.arange(15,dtype=float).reshape(3,5)
        np.testing.assert_array_equal(R.predict(model,X),X @ np.array(model['coef']) + 0.7)

    def test_invalid_predictions_are_rejected(self):
        model=dict(members=list(R.W.MEMBERS),coef=[1]*5,intercept=0)
        with self.assertRaises(ValueError): R.predict(model,np.full((1,5),np.nan))
        with self.assertRaises(ValueError): R.predict(model,np.zeros((1,4)))


if __name__ == '__main__': unittest.main()

import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'service/ens'))
import feature_head as H


class FeatureHeadTests(unittest.TestCase):
    def test_combiner_matches_existing_objective(self):
        X=np.array([[-2.,1.],[-1.,1.],[1.,1.],[2.,1.]])
        y=np.array([0,0,1,1]);w=np.ones(4)
        a,b=H.fit_combiner(X,y,w,1);c,d=H.W.fit_logistic(X,y,w,1)
        np.testing.assert_allclose(X@a+b,X@c+d,atol=1e-6)

    def test_training_and_serialized_readout_agree(self):
        X=np.array([[-2,1],[-1,1],[1,1],[2,1]],float);y=np.array([0,0,1,1])
        h=H.train_head(X,y,np.ones(4),1)
        scores=H.apply_head(h,X)
        self.assertTrue((scores[:2]<0).all());self.assertTrue((scores[2:]>0).all())
        np.testing.assert_array_equal(scores,H.apply_head(json.loads(json.dumps(h)),X))
        self.assertGreater(h['scale'][1],0)

    def test_invalid_training_is_rejected(self):
        for y,w in [(np.zeros(4),np.ones(4)),(np.array([0,0,1,1]),np.zeros(4))]:
            with self.assertRaises(ValueError): H.train_head(np.ones((4,2)),y,w,1)
        with self.assertRaises(ValueError): H.train_head(np.full((4,2),np.nan),np.array([0,0,1,1]),np.ones(4),1)


if __name__=='__main__':unittest.main()

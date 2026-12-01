import json
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'service/ens'))
import mlp_head as M


class MlpReadoutTests(unittest.TestCase):
    def test_exported_relu_head_keeps_signed_evidence(self):
        h=dict(mean=[0,0],scale=[1,2],w1=[[1,0],[-1,0]],b1=[0,0],w2=[[1,-1]],b2=0)
        X=np.array([[-2,4],[0,0],[3,2]],float)
        np.testing.assert_array_equal(M.apply_head(json.loads(json.dumps(h)),X),[-2,0,3])

    def test_invalid_inputs_fail_instead_of_real(self):
        with self.assertRaises(ValueError):M.apply_head({},np.full((1,2),np.nan))


if __name__=='__main__':unittest.main()

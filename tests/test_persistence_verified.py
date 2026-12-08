import unittest
import numpy as np
from recoverable_forgetting.analysis.persistence_diagnostic_verified import fit_predict


class VerifiedDiagnosticTests(unittest.TestCase):
    def test_intercept_is_exact_training_prevalence(self):
        for positives in (0, 713, 2160):
            y=[1]*positives+[0]*(2160-positives)
            np.testing.assert_allclose(fit_predict([[]]*2160,y,[[]]*3),[positives/2160]*3)

    def test_nonintercept_unchanged(self):
        from recoverable_forgetting.analysis.persistence_diagnostic import fit_predict as old
        x=[[0,-2],[1,-1],[0,-3],[1,-.5]]; y=[0,1,0,1]
        np.testing.assert_array_equal(fit_predict(x,y,x),old(x,y,x))


if __name__=='__main__':
    unittest.main()

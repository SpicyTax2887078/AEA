import unittest

from aea.agent.conflict import semantic_spectral_conflict


class ConflictTests(unittest.TestCase):
    def test_js_and_l1(self):
        for metric in ("js","l1"):
            self.assertAlmostEqual(semantic_spectral_conflict([1,0],[1,0],metric),0)
            self.assertAlmostEqual(semantic_spectral_conflict([1,0],[0,1],metric),1)
            score=semantic_spectral_conflict([.4,.3],[.2,.9],metric)
            self.assertTrue(0<score<1)

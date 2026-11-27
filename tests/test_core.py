import unittest
from creditguard.core import *

class ValidationTests(unittest.TestCase):
    def test_reliability_denominators(self):
        rows = reliability(np.array([0,1,1]), np.array([0., .5, 1.]))
        self.assertEqual(sum(r['n'] for r in rows), 3)
        self.assertEqual(rows[-1]['default_rate'], 1)

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            dataset({'rows':[{'time':i,'features':[i],'label':0} for i in range(10)]})

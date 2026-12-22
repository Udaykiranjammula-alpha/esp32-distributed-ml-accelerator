import unittest
from report import summarize

class Trials(unittest.TestCase):
    def test_tail(self):
        lines = [f"trial,{i},ok,22,{i},1,1" for i in range(1,31)]
        result = summarize(lines + ["trial,31,timeout","trial,32,mismatch"])
        self.assertEqual(result["total"],dict(median=20.5,p95=29))
        self.assertEqual(result["counts"],dict(ok=20,timeout=1,mismatch=1))
    def test_gap(self):
        with self.assertRaises(ValueError):
            summarize(["trial,2,timeout"])
    def test_no_success(self):
        self.assertNotIn("total",summarize(["trial,1,send_error"],0))

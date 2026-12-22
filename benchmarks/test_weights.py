"""Check dimensions, paired weights and the reference output of the source model."""
import ast
from pathlib import Path
import re
import unittest
from tempfile import TemporaryDirectory
from scale import generate, ROOT


def weights(folder):
    data = {}
    for path in folder.glob('ESP32_*/*.ino'):
        source = path.read_text(encoding="utf8")
        for name, raw in re.findall(r'const int(?:8|32)_t (\w+)\[.*?= (\{.*?\});',source,re.S):
            data[name] = ast.literal_eval(raw.replace('{','[').replace('}',']'))
    return data


def layer(inputs, matrix, biases):
    return [max(0, bias + sum(a*b for a,b in zip(inputs,row,strict=True)))
            for row,bias in zip(matrix,biases,strict=True)]


class Networks(unittest.TestCase):
    def check(self, folder, width):
        w = weights(folder)
        inputs = [i%7-3 for i in range(width)]
        master = layer(inputs,w["W1_master"],w["B1_master"])
        worker = layer(inputs,w["W1_worker"],w["B1_worker"])
        self.assertEqual(len(master),width//2)
        self.assertEqual(w["W1_master"],w["W1_worker"])
        self.assertEqual(w["B1_master"],w["B1_worker"])
        outputs = layer(master+worker,w["W2"],w["B2"])
        self.assertEqual(len(outputs),width//4)
        if width == 16:
            # Also checked by Clang constant evaluation of the original reference loop.
            self.assertEqual(outputs,[39,20,14,59])
        return outputs

    def test_baseline(self):
        self.check(ROOT,16)

    def test_larger(self):
        for width in (32,64,96):
            with TemporaryDirectory() as tmp:
                generate(width,Path(tmp))
                self.check(Path(tmp),width)

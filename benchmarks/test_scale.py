import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from scale import generate

class Scale(unittest.TestCase):
    def test_shapes(self):
        for width in (32,64,96):
            with TemporaryDirectory() as folder:
                generate(width,Path(folder))
                texts=[p.read_text(encoding='utf8') for p in Path(folder).glob('*/*.ino')]
                self.assertEqual(len(texts),2)
                for source in texts:
                    self.assertIn(f'#define WORKER_NEURONS {width//2}\n',source)
                    self.assertIn(f'#define INPUT_SIZE {width}\n',source)
                with self.assertRaises(FileExistsError):
                    generate(width,Path(folder))
    def test_over_budget(self):
        with self.assertRaises(ValueError):
            generate(128,None)

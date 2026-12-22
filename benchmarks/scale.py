"""Generate paired ESP32 benchmark sketches without overwriting the baseline."""
from pathlib import Path
import argparse
import random
import re

ROOT = Path(__file__).resolve().parents[1]

def generate(width, destination):
    # Wire budget includes message type, alignment, sequence, and worker time.
    if width not in (32, 64, 96):
        raise ValueError("Choose 32, 64 or 96 for a single reply packet")
    rng = random.Random(width)
    def vector(size):
        return '{' + ','.join(str(rng.choice([-2,-1,1,2])) for _ in range(size)) + '}'
    def matrix(count):
        return '{\n' + ',\n'.join(vector(width) for _ in range(count)) + '\n}'
    half = width // 2
    # The original reference computes both halves with the same parameters.
    weights = matrix(half)
    biases = vector(half)
    for role in ('Master','Worker'):
        name = 'ESP32_' + role
        text = (ROOT/name/(name+'.ino')).read_text(encoding='utf8')
        for key,value in dict(INPUT_SIZE=width,HIDDEN_SIZE=width,OUTPUT_SIZE=width//4,WORKER_NEURONS=half).items():
            text,n = re.subn(r'#define '+key+r' .*',f'#define {key} {value}',text)
            assert n == 1
        arrays = {'W1_'+role.lower():weights,'B1_'+role.lower():biases}
        if role=='Master':
            arrays.update(W2=matrix(width//4),B2=vector(width//4))
        for key,value in arrays.items():
            pattern = r'(const int(?:8|32)_t '+key+r'\[.*?= )\{.*?\};'
            text,n = re.subn(pattern,lambda m:m[1]+value+';',text,flags=re.S)
            assert n == 1
        directory = destination/name
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/(name+'.ino')).open('x',encoding='utf8') as sketch:
            sketch.write(text)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('width',type=int,choices=(32,64,96))
    parser.add_argument('destination',type=Path)
    options=parser.parse_args()
    generate(options.width,options.destination)

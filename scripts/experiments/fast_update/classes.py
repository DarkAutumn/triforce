"""The card's time in a trace of ``replay.py --what trace`` by the kind of work (docs: ~/zelda/research/fast-update/
measurements.md): ``python classes.py TRACE``."""
import gzip
import json
import re
import sys
from collections import defaultdict

KINDS = [('matrix multiplications', r'gemm(?!_indexed)|cutlass_80_simt_sgemm|Kernel2'),
         ('convolution, weight gradient', r'wgrad'),
         ('convolution, forward and input gradient', r'fprop|dgrad|convolve'),
         ('convolution, layout changes', r'convertTensor|Nhwc|nhwc|nchw|Padding'),
         ('attention', r'fmha'),
         ('embedding gradient (segments, atomics)', r'segment|compute_grad_weight|EmbeddingBackward|radix|merge_sort'),
         ('layer norm', r'layer_norm|GammaBeta'),
         ('sums over a dimension', r'reduce_kernel'),
         ('gather, scatter, index', r'gather|scatter|index|Index'),
         ('softmax', r'softmax'),
         ('elementwise and copies', r'elementwise|copy|fill|Clamp|foreach|Foreach')]


def main():
    events = json.loads(gzip.open(sys.argv[1], 'rt').read())['traceEvents']
    window = [(e['ts'], e['ts'] + e['dur']) for e in events
              if e.get('name') == '## optimize' and e.get('cat') == 'user_annotation']
    begin, end = window[0] if window else (0, float('inf'))
    out = defaultdict(lambda: [0, 0.0])
    left = defaultdict(float)
    for e in events:
        if not begin <= e.get('ts', -1) <= end or e.get('cat') not in ('kernel', 'gpu_memcpy', 'gpu_memset'):
            continue
        kind = e['name'].split(' (')[0] if e['cat'] != 'kernel' else next(
            (k for k, pattern in KINDS if re.search(pattern, e['name'])), 'other kernels')
        if kind == 'other kernels':
            left[e['name'][:90]] += e['dur'] / 1e3
        out[kind][0] += 1
        out[kind][1] += e['dur'] / 1e3
    total = sum(v[1] for v in out.values())
    for kind, (count, ms) in sorted(out.items(), key=lambda kv: -kv[1][1]):
        print(f'{kind:48s} {count:6d} {ms:9.1f} ms {100 * ms / total:5.1f}%')
    print('total', round(total, 1), sorted(left.items(), key=lambda kv: -kv[1])[:5])


if __name__ == '__main__':
    main()

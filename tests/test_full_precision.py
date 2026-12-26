"""Networks compute in full 32-bit floats on the card, never in TF32 (the owner, Dec 26; ``triforce/model.py``)."""
import copy
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from triforce import manifest, nets

from .networks import native_spec

SIZES = (1, 2, 3, 8, 33, 64, 100, 128, 256)


def test_a_process_that_can_load_a_network_has_tf32_off():
    """In a process of its own, with cuBLAS's own switch for TF32 on in the shell."""
    code = ("import torch; torch.backends.cudnn.allow_tf32 = True; from triforce import registry; "
            "print(torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                         env={**os.environ, 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE': '1'})
    assert out.stdout.split() == ['False', 'False']


def test_a_manifest_says_so_and_an_older_one_had_it_on():
    mine = manifest.build('train', arguments_={})
    assert mine['math'] == {'convolution_tf32': False, 'matmul_tf32': False}
    rough = {**mine, 'math': {**mine['math'], 'convolution_tf32': True}}
    assert [d['path'] for d in manifest.same_recipe(mine, rough)[0]] == ['math.convolution_tf32']
    older = {key: value for key, value in mine.items() if key != 'math'} | {'schema': 3}
    differences, unknown = manifest.same_recipe(mine, older)
    assert [(d['path'], d['a'], d['b']) for d in differences] == [('math.convolution_tf32', False, True)]
    assert not unknown
    assert manifest.same_recipe(mine, older, ['math']) == ([], [])


def test_nothing_else_of_the_package_sets_it():
    sets = re.compile(r'allow_tf32\s*=[^=]|set_float32_matmul_precision|fp32_precision')
    package = Path(manifest.__file__).parent
    assert {str(path.relative_to(package)) for path in package.rglob('*.py')
            if sets.search(path.read_text(encoding='utf-8'))} == {'model.py'}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")
@pytest.mark.parametrize('arch', ['wide', 'hitnet'])
def test_every_batch_size_answers_as_64_bit_math_to_rounding(arch, monkeypatch):
    """cuDNN picks a method by the batch's size: in TF32 they come to sixty times this bound."""
    torch.manual_seed(4)
    network = nets.create(arch, native_spec(), hidden_dim=64, depth=2).to('cuda').eval()
    exact = copy.deepcopy(network).double()
    rng = np.random.default_rng(4)
    obs = {k: torch.as_tensor(rng.integers(v['vocab'], size=(max(SIZES), *v['shape'])) if v['vocab'] else
                              rng.random((max(SIZES), *v['shape']))).to('cuda') for k, v in native_spec().items()}

    @torch.no_grad()
    def answers(net, size):
        heads, _ = net.heads({k: v[:size] for k, v in obs.items()})
        return torch.cat([heads.flat(), heads.value.unsqueeze(-1)], dim=-1).to(torch.float64)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, 'float', torch.Tensor.double)       # the networks widen their inputs by ``float()``
        want = answers(exact, max(SIZES))
    apart = {size: float((answers(network, size) - want[:size]).abs().max()) for size in SIZES}
    assert max(apart.values()) < 1e-5, apart

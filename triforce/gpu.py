"""The graphics card between the job queue and its jobs: what is on it, what a job may take, and what a setup is known
to take (docs/job-queue.md "Graphics memory").

- **The card** (``read_card``, ``nvidia-smi``): its memory, what is free now, what each process holds. The queue asks it
  before it starts a job that uses the card, and a job's wrapper measures its job by it.
- **The budget.** The queue gives a job's processes ``$TRIFORCE_PROCESS_VRAM_MB``: the megabytes one process of it may
  hold (``run --vram`` or the record, over ``--vram-processes``). A training holds itself to that (``hold``: PyTorch's
  per-process limit, less the CUDA context, which lies outside PyTorch's allocator), sizes what it keeps on the card by
  it (``room``, ``share_free``), never by what happens to be free, and ends with ``OVER_BUDGET_CODE`` and one line when
  it needs more (``over_budget``).
- **The setup** (``setup``): what names a tool's memory use for the queue's record, so that a run is looked up by the
  runs of the same recipe on the same code and by no others.

Standard library only (the training GUI imports the queue without the project's packages); torch is imported by the
functions a job's own process calls."""

import ast
import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

BUDGET_ENV = 'TRIFORCE_PROCESS_VRAM_MB'
OVER_BUDGET_CODE = 75       # a job that needed more graphics memory than it asked for
MB = 1 << 20
# The CUDA context and its libraries' kernels: what a process holds beside PyTorch's allocator (Dec 26, an RTX 4090 and
# torch 2.16: 590 MB for a lab training, the same for a few products, a convolution and a half-precision product).
CONTEXT_MB = 640
# What a chain or an evaluation is taken to need until a run of its setup is on record.
SERVE_MB = 1536.0         # 706 MB for one network of today's size and its CUDA graphs (Dec 26)
ASK_SECONDS = 10.0          # nvidia-smi answers in 60 ms; one that takes this long is not waited for


def gigabytes(megabytes: Optional[float]) -> str:
    """``6.6 GB`` (1 GB = 1024 MB, as nvidia-smi and torch count)."""
    return '?' if megabytes is None else f"{megabytes / 1024:.1f} GB"


# ------------------------------------------------------------------------------------------------ the card

@dataclass(frozen=True)
class Card:
    """The card at ``ts``: megabytes in all and free (None: it can't be read) and by process (``used``)."""
    ts: float
    total: Optional[float] = None
    free: Optional[float] = None
    used: dict = field(default_factory=dict)

    def held(self, pids: Iterable[int]) -> float:
        return sum(self.used.get(pid, 0.0) for pid in pids)


def _ask(query: str) -> list[list[str]]:
    out = subprocess.run(['nvidia-smi', query, '--format=csv,noheader,nounits'], capture_output=True, text=True,
                         timeout=ASK_SECONDS, check=True).stdout
    return [[part.strip() for part in line.split(',')] for line in out.splitlines() if line.strip()]


def read_card() -> Card:
    """The first card as ``nvidia-smi`` reports it; without one, or without an answer, a ``Card`` that knows nothing."""
    now = time.time()
    try:
        total, free = (float(value) for value in _ask('--query-gpu=memory.total,memory.free')[0])
        used: dict = {}
        for pid, held in _ask('--query-compute-apps=pid,used_memory'):
            used[int(pid)] = used.get(int(pid), 0.0) + float(held)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return Card(now)
    return Card(now, total, free, used)


# ------------------------------------------------------------------------------------------------ the budget

_LIMIT: Optional[int] = None        # bytes this process's allocator may hold (``hold``)


def budget_mb() -> Optional[float]:
    value = os.environ.get(BUDGET_ENV, '').strip()
    return float(value) if value else None


def hold() -> Optional[int]:
    """Holds this process to its budget, once and before it puts anything on the card; the allocator's limit in bytes,
    None without a budget or a card."""
    global _LIMIT       # pylint: disable=global-statement
    budget = budget_mb()
    if budget is None:
        return None
    import torch        # pylint: disable=import-outside-toplevel
    if not torch.cuda.is_available():
        return None
    if budget <= CONTEXT_MB:
        raise ValueError(f"{gigabytes(budget)} of graphics memory: CUDA alone takes {gigabytes(CONTEXT_MB)}")
    total = torch.cuda.get_device_properties(0).total_memory
    _LIMIT = min(total, int((budget - CONTEXT_MB) * MB))
    torch.cuda.set_per_process_memory_fraction(_LIMIT / total)
    return _LIMIT


def _limit(device) -> int:
    import torch        # pylint: disable=import-outside-toplevel
    return _LIMIT if _LIMIT is not None else torch.cuda.get_device_properties(device).total_memory


def room(device) -> int:
    """The bytes this process may still keep on the card beside the most its tensors have taken so far: its limit's
    (the whole card's without one), whatever else is on the card."""
    import torch        # pylint: disable=import-outside-toplevel
    return _limit(device) - torch.cuda.max_memory_allocated(device)


def share_free(device) -> int:
    """The bytes of the limit (the whole card without one) that no tensor of this process holds now."""
    import torch        # pylint: disable=import-outside-toplevel
    return _limit(device) - torch.cuda.memory_allocated(device)


def out_of_memory(error: Optional[BaseException]) -> bool:
    """Whether ``error``, or what caused it, is the card's out of memory (the serving thread's arrives as text)."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if type(error).__name__ == 'OutOfMemoryError' or 'CUDA out of memory' in str(error):
            return True
        error = error.__cause__ or error.__context__
    return False


def over_budget(error: BaseException) -> Optional[str]:
    """``asked for 6.0 GB, needed more`` when ``error`` is an allocation past this process's budget; None for any other
    error, one of a card that others filled included."""
    if _LIMIT is None or not out_of_memory(error):
        return None
    import torch        # pylint: disable=import-outside-toplevel
    if torch.cuda.mem_get_info()[0] < _LIMIT - torch.cuda.memory_reserved():
        return None
    return asked_text(budget_mb())


def asked_text(megabytes: Optional[float]) -> str:
    return f"asked for {gigabytes(megabytes)}, needed more"


# ------------------------------------------------------------------------------------------------ the setup

def _without_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        body = getattr(node, 'body', None)
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:]
    return tree


def code_digest(patterns: Iterable[str], package: Path = Path(__file__).parent) -> str:
    """The package's files of ``patterns`` as code (comments and docstrings change nothing), and torch's version."""
    digest = hashlib.sha1()
    for path in sorted({path for pattern in patterns for path in package.glob(pattern)}):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(ast.dump(_without_docstrings(ast.parse(path.read_text(encoding='utf-8')))).encode())
    digest.update(importlib.metadata.version('torch').encode())
    return digest.hexdigest()


def setup(text: str, parts: dict, code: Iterable[str], first: Optional[float] = None) -> dict:
    """What ``jobs.announce`` tells the queue of a tool's use of the card: ``key``, the name of its setup on record
    (``text`` for the reader, then a digest of ``parts``, everything of the recipe its memory depends on, and of the
    ``code`` that decides it), and ``first``, the megabytes it is taken to need while no run of the setup is on record
    (None: it must be measured, or stated with ``--vram``)."""
    digest = hashlib.sha1(json.dumps([parts, code_digest(code)], sort_keys=True, default=str).encode()).hexdigest()
    return {'key': f'{text} #{digest[:12]}', 'first': first}


# What decides how much a process that plays networks holds, and one that trains them.
SERVE_CODE = ('gpu.py', 'model.py', 'nets/*.py')
TRAIN_CODE = (*SERVE_CODE, 'lean.py', 'ppo.py', 'rollout_buffer.py')


def serving(tool: str, **parts) -> Optional[dict]:
    """The ``setup`` of a tool that plays networks (a chain, an evaluation, a batch, a race); None without a card."""
    import torch        # pylint: disable=import-outside-toplevel
    return setup(tool, parts, SERVE_CODE, SERVE_MB) if torch.cuda.is_available() else None


def command_setup(command: list[str], commit: Optional[str]) -> dict:
    """The setup of a command the queue knows nothing of: the same words on the same commit."""
    digest = hashlib.sha1(json.dumps([command, commit]).encode()).hexdigest()
    return {'key': f'command #{digest[:12]}', 'first': None}

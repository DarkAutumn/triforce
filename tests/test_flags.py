"""Round 40: red flags (``jobs.flag``, the queue row's ``flags``, ``triforce job list`` / ``history``, the GUI's
badge) and the checks every job start makes (``job.checkout_flags``, ``triforce job doctor``)."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from triforce import build, job, jobs
from triforce import jobqueue as q

ROOT = Path(__file__).resolve().parents[1]


def _join(tmp_path, monkeypatch, **extra) -> int:
    monkeypatch.setenv(q.QUEUE_DIR_ENV, str(tmp_path / 'queue'))
    # The wrapper names its job in its own process's environment (``$TRIFORCE_JOB_ID``): set here so the test's end
    # gives the session's job 0 back. Left behind, it made the next test of the worker register its statistics under
    # another job (test_run_stats' store tests failed on '1-theirs' after this file, depending on the order).
    monkeypatch.setenv(jobs.JOB_ID_ENV, '0')
    wrapper = job.Wrapper(tmp_path / 'queue')
    fields = {'agent': 'Recipe40', 'task': 't', 'subtask': 's', 'description': 'd', 'verb': 'run', 'priority': 2,
              'kind': 'script', 'name': 'Recipe40-t-s', 'command': ['true'], **extra}
    job_id = wrapper.join(fields)
    wrapper.finish('completed', 0)
    return job_id


def _row(tmp_path, job_id: int) -> dict:
    con = q.connect(tmp_path / 'queue')
    try:
        return q.read_jobs(con, 'id = ?', (job_id,))[0]
    finally:
        con.close()


def test_a_flag_joins_the_jobs_row_and_every_listing_shows_it(tmp_path, monkeypatch, capsys):
    job_id = _join(tmp_path, monkeypatch, flags=[{'level': 'note', 'code': 'behind-main', 'text': 'x is 3 behind'}])
    monkeypatch.setenv(jobs.JOB_ID_ENV, str(job_id))
    jobs.flag('no-harvested', 'this training drew 0 harvested states where its reference drew 3396')
    assert 'RED FLAG no-harvested: this training drew 0' in capsys.readouterr().err
    row = _row(tmp_path, job_id)
    assert [f['code'] for f in row['flags']] == ['behind-main', 'no-harvested']
    lines = q.describe(row, row['finished_ts'])
    assert 'note behind-main: x is 3 behind' in lines and any(line.startswith('RED FLAG no-harvested') for line in lines)
    assert job.main(['history']) == 0
    assert 'RED FLAG no-harvested' in capsys.readouterr().out
    with pytest.raises(ValueError):
        jobs.flag('x', 'y', level='green')


def test_the_gui_draws_a_red_badge_with_its_sentence():
    spec = importlib.util.spec_from_file_location('training_gui_flags', ROOT / 'training-gui.py')
    gui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gui)
    view = gui.job_view({'id': 1, 'status': 'running', 'flags': [{'level': 'red', 'code': 'module-stale', 'text': 'stale'},
                                                                  {'level': 'note', 'code': 'behind-main', 'text': '3'}]}, 0.0)
    assert [(f['code'], f['color']) for f in view['flags']] == [('module-stale', gui.C.bad),
                                                                ('behind-main', gui.C.warn)]
    assert gui.flag_lines(view['flags'][0]) == ['⚑ RED FLAG module-stale', 'stale']
    assert any(section[1] == 'Flags' for section in gui.job_sections(view))


def _git(root: Path, *args):
    subprocess.run(['git', '-C', str(root), '-c', 'user.email=t@t', '-c', 'user.name=t', *args], check=True,
                   capture_output=True)


def test_every_job_start_looks_at_main_and_its_worktree(tmp_path, monkeypatch):
    main = tmp_path / 'triforce'
    (main / 'triforce').mkdir(parents=True)
    (main / 'triforce' / 'jobs.py').write_text(f"{jobs.JOB_ESTIMATE_ENV}\n")       # this code's tools (``announces``)
    (main / 'triforce' / 'build.py').write_text('')                     # a tree that stamps its builds
    (main / 'notes.txt').write_text('one\n')
    (main / 'uv.lock').write_text('lock\n')
    _git(main, 'init', '-q', '-b', 'main')
    _git(main, 'add', '.')
    _git(main, 'commit', '-qm', 'one')
    tree = tmp_path / 'triforce-x'
    _git(main, 'worktree', 'add', '-q', '-b', 'x', str(tree))
    monkeypatch.setattr(build, 'problem', lambda root: None)
    flags = job.checkout_flags(tree)
    assert [f['code'] for f in flags] == ['data-missing']
    for name in job.LEGACY_DATA:
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text('') if name.endswith('.nes') else (tree / name).mkdir()
    assert job.checkout_flags(tree) == []
    (main / 'uv.lock').write_text('changed\n')                     # the one file main may differ in
    (main / 'notes.txt').write_text('edited by an agent\n')
    flags = job.checkout_flags(tree)
    assert [f['code'] for f in flags] == ['main-edited'] and 'notes.txt' in flags[0]['text'] \
        and 'uv.lock' not in flags[0]['text'].split(': ', 1)[1]
    (main / 'notes.txt').write_text('one\n')
    (main / 'more.txt').write_text('x\n')
    _git(main, 'add', 'more.txt')
    _git(main, 'commit', '-qm', 'two')
    assert [f['code'] for f in job.checkout_flags(tree)] == ['behind-main']
    monkeypatch.setattr(build, 'problem', lambda root: 'crates changed since the module was built')
    assert [f['code'] for f in job.checkout_flags(tree)] == ['behind-main', 'module-stale']
    assert [f['code'] for f in job.checkout_flags(tree, module=False)] == ['behind-main']
    assert job.main(['doctor', str(tree)]) == 1
    monkeypatch.setattr(build, 'problem', lambda root: None)
    assert job.main(['doctor', str(tree)]) == 0
    (tree / 'video' / 'py').mkdir(parents=True)                  # a tree with the video's module: a stale one is a note
    (tree / 'video' / 'py' / 'pyproject.toml').write_text('')
    monkeypatch.setattr(build, 'problem', lambda root, module=build.NATIVE: 'stale' if module is build.VIDEO else None)
    assert [(f['code'], f['level']) for f in job.checkout_flags(tree)] == [('behind-main', 'note'),
                                                                           ('video-stale', 'note')]
    assert job.checkout_flags(tree, module=False) == job.checkout_flags(tree)[:1]
    assert job.main(['doctor', str(tree)]) == 0


def test_a_venv_that_is_not_the_locks_is_said(tmp_path, monkeypatch, capsys):
    """Dec 26: every worktree trained on torch 2.16.0 while main played on the lock's 2.15.0.  A job start names the
    libraries that compute; the doctor names every other one too."""
    root = tmp_path / 'triforce'
    (root / 'triforce').mkdir(parents=True)
    (root / 'triforce' / 'jobs.py').write_text(f"{jobs.JOB_ESTIMATE_ENV}\n")
    _git(root, 'init', '-q', '-b', 'main')
    packages = root / '.venv' / 'lib' / 'python3.12' / 'site-packages'

    def installed(**versions):
        for name, version in versions.items():
            for old in packages.glob(f'{name}-*.dist-info'):
                (old / 'METADATA').unlink()
                old.rmdir()
            folder = packages / f'{name}-{version}.dist-info'
            folder.mkdir(parents=True)
            (folder / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n')
    locked = {'torch': '2.16.0', 'nvidia-cublas': '13.4', 'markdown': '3.11', 'colorama': '0.4.6'}
    (root / 'uv.lock').write_text('version = 1\n[[package]]\nname = "triforce"\nversion = "2"\n'
                                  'source = { editable = "." }\n' + ''.join(
                                      f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
                                      f'source = {{ registry = "https://pypi.org/simple" }}\n'
                                      for name, version in locked.items()))
    # colorama is Windows' and maturin no library of the lock's: neither is a difference; nor is the project's version.
    installed(torch='2.16.0', nvidia_cublas='13.4', Markdown='3.12', maturin='1.17', triforce='1')
    assert job.checkout_flags(root, module=False) == []
    assert job.library_lines(root) == ["libraries: 1 not uv.lock's: markdown 3.12 (lock 3.11)"]
    installed(torch='2.15.0', Markdown='3.11')
    (flag,) = job.checkout_flags(root, module=False)
    assert (flag['code'], flag['level']) == ('libraries', 'note') and 'torch 2.15.0 (lock 2.16.0)' in flag['text']
    monkeypatch.setattr(build, 'problem', lambda root, module=None: None)
    assert job.main(['doctor', str(root)]) == 0
    assert "libraries: 1 not uv.lock's: torch 2.15.0 (lock 2.16.0)" in capsys.readouterr().out
    (root / 'uv.lock').write_text('<<<<<<< HEAD\n')
    assert "can't be read" in job.checkout_flags(root, module=False)[0]['text']


def test_a_training_flags_what_its_promoted_run_drew_and_it_does_not(tmp_path, monkeypatch):
    """``train.recipe_flags``: a continuation without --sil-coeff 0.1 is a note; a data set the family's promoted run
    drew and this training draws none of is red (Nov 23: 0 harvested states where the reference drew 3396); a count
    off by more than ``DATA_SHARE`` is a note."""
    from types import SimpleNamespace
    from triforce import registry, train
    seen = []
    monkeypatch.setattr(train, 'flag', lambda code, text, level='red': seen.append((level, code)))
    promoted = tmp_path / 'zol' / 'base'
    promoted.mkdir(parents=True)
    (promoted / 'run.json').write_text(json.dumps({'manifest': {'data': {
        'harvested': {'count': 3396}, 'curriculum': {'tracks': 40}, 'start_states': {'count': 12}}}}))
    monkeypatch.setattr(registry, 'promoted_run', lambda name, root=None, route=None: 'base')
    monkeypatch.setattr(registry, 'run_dir', lambda name, run, root=None: tmp_path / name / run)
    config = SimpleNamespace(name='zol', to_dict=lambda: {'state_routes': ['d3first']})
    recipe = {'data': {'harvested': {'count': 0}, 'curriculum': {'tracks': 30}, 'start_states': {'count': 12}}}
    train.recipe_flags(SimpleNamespace(sil_coeff=0.0), config, recipe, 1700, tmp_path)
    assert seen == [('note', 'continuation-sil'), ('red', 'no-harvested'), ('note', 'data-differs')]
    seen.clear()
    train.recipe_flags(SimpleNamespace(sil_coeff=0.1), config, {'data': {'harvested': {'count': 3400}}}, 0, tmp_path)
    assert not seen

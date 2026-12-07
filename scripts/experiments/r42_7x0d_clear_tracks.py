"""2.0.3.0 (Stage85, Dec 7): 7x0d's cleared-room tracks (the owner: "the cleared-room path [...] we should probably
do this every time for this room"). Real states only: a teacher's own clears. Kept as input to the next
generation's "phase starts from the walk" tool (its general form); not used in 2.0.3.0, whose wallmaster teacher
(gen3-wallmaster/s1, 7x0d alone with no 7x0d track) learned the finish by itself between it1300 and it1500.

1. **Harvest.** CHECKPOINT plays RUNS evaluation episodes of wallmaster@d3first from d3first_7_0dw_0 (an EnvPool of
   the task's EvalTask, act as the run's), the decisions recorded. **The replay check:** each episode is played again
   in one `Env` (the same task, the same seed, `explicit_starts`), decision by decision, and kept only if it ends as
   its pool record does (ending and steps): the pool's episodes replay exactly (0 of 16 differed, Dec 7). At the first
   decision with Link in 7:0x0d and no Wallmaster ($27) left after one was seen, the Env's snapshot is the clear,
   written as `<OUT>/states/d3first_7_0dw_0c<seed>.state` (with the saved memory).
2. **Finish.** From each clear's snapshot (`Env.restore`), `r26_d7_0d_demos.py`'s rule plays the rest of the room:
   its all-dead branch, the objective's target to the block, `MOVE W 16` beside it (the push), the target to the
   stairs. Its points (the clear is point 0) and actions are written as the track `d3first_7_0dw_0~clear<seed>`, whose
   `trajectory.json` names its seed state `d3first_7_0dw_0` (the curriculum keeps a track by that name:
   `env::curriculum::Curriculum::of_seeds`; 2 of 2 finished in the test, in 17 and 66 decisions, no heart lost).
   Where the rule fails, the explorer from the clear's state file (`Explorer(exact_starts=True)`, 10000 iterations):
   it found no path from either test clear in 3000 (mostly out the W door, some deaths).

A track starting at the clear trips `r40_tracks.py audit` (its 0000.state is not the seed's reset): stage a snapshot
by hand (gen11 hard-linked, wallmaster's 7x0d explorer track out, these in), not with `compose`.

    python scripts/experiments/r42_7x0d_clear_tracks.py CHECKPOINT RUNS FIRST_SEED KEEP OUT   (a job; from the
    checkout's root: the rule is imported from scripts/experiments)"""
import json
import os
import shutil
import sys
from pathlib import Path

from triforce import _native, registry
from triforce.jobs import require_job
from triforce.lab.collect import task_yaml
from triforce.paths import STATES_DIR
from triforce.specialist import load_specialist

SEED_STATE = 'd3first_7_0dw_0'
OBJ_TYPE, LEVEL, ROOM = 0x34F, 0x10, 0xEB


def wallmasters(ram):
    return sum(1 for s in range(1, 0x0C) if ram[OBJ_TYPE + s] == 0x27)


def bubbles(ram):
    return sum(1 for s in range(1, 0x0C) if ram[OBJ_TYPE + s] in (0x2B, 0x2C, 0x2D))


def hearts(ram):
    hc, p = ram[0x66F], ram[0x670]
    return (hc & 0x0F) + (1.0 if p >= 0x80 else 0.5 if p else 0.0)


def harvest(config, checkpoint, runs, first, keep, states):
    policy = registry.load_model(checkpoint)[0].to_native()
    act = registry.act_mode(checkpoint)
    jobs = [(SEED_STATE, first + i, None) for i in range(runs)]
    records, plays = {}, {}
    with _native.EnvPool(_native.EvalTask(config, jobs), num_envs=8, seed=first) as pool:
        pool.play([policy], act=act, record='actions')
        while True:
            idle = pool.wait_idle(timeout=0.5)
            for event in pool.poll_events():
                if event['type'] == 'eval':
                    records[int(event['record']['seed'])] = event['record']
            plays.update((int(p['job']), p) for p in pool.poll_plays())
            if idle:
                break
    print(f"harvest: {len(records)} episodes, endings "
          f"{dict(__import__('collections').Counter(r['ending'] for r in records.values()))}", flush=True)
    clears, mismatched = [], 0
    for job, play in sorted(plays.items()):
        seed = job                  # a play's `job` is its eval job's seed
        record = records[seed]
        env = _native.Env(config, strict_actions=False, explicit_starts=True)
        env.reset(seed=seed, options={'start_state': SEED_STATE})
        clear, info, steps, seen = None, {}, 0, 0
        for action in play['actions']:
            ram = bytes(env.state.ram)
            here = (ram[LEVEL], ram[ROOM]) == (7, 0x0D)
            seen = max(seen, wallmasters(ram)) if here else seen
            if clear is None and here and seen and not wallmasters(ram):
                clear = (steps, env.snapshot(), ram)
            _, _, terminated, truncated, info = env.step(tuple(int(a) for a in action))
            steps += 1
            if terminated or truncated:
                break
        same = info.get('ending') == record['ending'] and steps == record['steps']
        mismatched += not same
        if not same:
            print(f"  seed {seed}: replayed {info.get('ending')} in {steps} against the pool's {record['ending']} in "
                  f"{record['steps']}: not kept", flush=True)
            continue
        if clear is not None:
            at, snap, ram = clear
            clears.append((seed, at, snap, ram, record['ending']))
    print(f"harvest: {len(clears)} clears with Link in 0x0d; {mismatched} replays differed", flush=True)
    kept = clears[:keep]
    for seed, at, snap, ram, ending in kept:
        (states / f'{SEED_STATE}c{seed}.state').write_bytes(snap.state_file())
        print(f"  clear {seed}: decision {at}, Link ({ram[0x70]:02X},{ram[0x84]:02X}), {hearts(ram)} hearts, "
              f"{bubbles(ram)} Bubbles alive; the episode ended {ending}", flush=True)
    return kept


def write_track(track, seed, at, ram, points, actions, health, ending, how):
    track.mkdir(parents=True, exist_ok=True)
    for index, point in enumerate(points[:len(actions)]):
        (track / f'{index:04d}.state').write_bytes(point.state_file())
    meta = {'start_state': SEED_STATE, 'success': True, 'ending': ending, 'steps': len(actions), 'health': health,
            'actions': actions,
            'explore': {'iterations': 0, 'env_steps': len(actions), 'cells': 0, 'seconds': 0.0, 'seed': seed},
            'crafted': (f"2.0.3.0 (Stage85; the owner, Dec 7: the cleared-room path for 7x0d): the room cleared, five "
                        f"Wallmasters dead with Link in it and the Bubbles alive, from gen3-wallmaster/s1's own "
                        f"evaluation episode seed {seed} (decision {at}, Link at ({ram[0x70]:02X},{ram[0x84]:02X})); "
                        f"from that state to the block pushed W and the stairs by {how}")}
    (track / 'trajectory.json').write_text(json.dumps(meta, indent=1))


def finish(config, kept, states, out):
    """The rest of the room from each clear: r26_d7_0d_demos.py's rule (its all-dead branch: the objective's target
    to the block, MOVE W 16 beside it, the stairs), from the clear's snapshot in the same task's Env; where the rule
    doesn't finish, the explorer from the clear's state file (exact)."""
    sys.path.insert(0, str(Path.cwd() / 'scripts/experiments'))
    import r26_d7_0d_demos as rule                                  # pylint: disable=import-outside-toplevel
    written = 0
    for seed, at, snap, ram0, _ in kept:
        env = _native.Env(config, strict_actions=False, explicit_starts=True)
        env.reset(seed=seed, options={'start_state': SEED_STATE})
        obs, info = env.restore(snap, SEED_STATE)
        health = hearts(bytes(env.state.ram))
        points, actions = [], []
        for _ in range(600):
            ram = bytes(env.state.ram)
            step = rule.action(ram, obs)[0]
            if not step.startswith('WAIT') and not rule.offered(obs, step):
                step = 'WAIT 4'
            points.append(env.snapshot())
            actions.append(step)
            obs, _, terminated, truncated, info = env.step(step)
            if terminated or truncated:
                break
        won = info.get('outcome') == 'success'
        print(f"  rule from clear {seed}: {info.get('ending')} in {len(actions)} steps, hearts {health} -> "
              f"{hearts(bytes(env.state.ram))}", flush=True)
        track = out / 'wallmaster' / f'{SEED_STATE}~clear{seed}'
        if won:
            write_track(track, seed, at, ram0, points, actions, health, info['ending'],
                        'r26_d7_0d_demos.py\'s rule (its all-dead branch)')
            written += 1
            continue
        name = f'{SEED_STATE}c{seed}'
        explorer = _native.Explorer(config, seed=seed, states_dir=states, exact_starts=True)
        result = explorer.explore(name, iterations=10000, explore_steps=25, patience=300)
        print(f"  explore {name}: success {result.success}, {len(result.actions)} steps, ending {result.ending}, "
              f"{result.iterations} iterations, failures {result.failures}", flush=True)
        if result.success and explorer.write(result, track):
            meta = json.loads((track / 'trajectory.json').read_text())
            meta['start_state'] = SEED_STATE
            meta['crafted'] = 'explorer from the clear (exact); see the rule tracks beside it'
            (track / 'trajectory.json').write_text(json.dumps(meta, indent=1))
            written += 1
        else:
            shutil.rmtree(track, ignore_errors=True)
    print(f"finish: {written} tracks of {len(kept)} clears", flush=True)


def main():
    require_job()
    checkpoint, runs, first, keep, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    config = load_specialist(task_yaml('wallmaster@d3first'))
    states = out / 'states'
    states.mkdir(parents=True, exist_ok=True)
    for f in Path(STATES_DIR).iterdir():
        link = states / f.name
        if not link.exists():
            os.symlink(f.resolve(), link)
    kept = harvest(config, checkpoint, runs, first, keep, states)
    finish(config, kept, states, out)


if __name__ == '__main__':
    main()

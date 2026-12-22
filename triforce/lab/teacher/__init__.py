"""Judging a generation's teachers (docs/lab.md "Judging a teacher"; ``python -m triforce.lab.teacher VERB``).

What three agents ran by hand over 2.0.6.0's stage 1 (``~/git/triforce-gen69/target/s1run206/``), as tested modules:

- ``records``: a *read* (a checkpoint played from a harvest snapshot's arrivals) as episode rows, every episode one
  row; the readers of 2.0.6.0's stored reads and its games reference.
- ``stats``: the numbers and their standard errors, clustered by arrival.
- ``play``: plays a run or checkpoint from the arrivals; the games' own visits of the same arrivals.
- ``tables``: wins, deaths, p50, p90 and hits by door against named references, and the order a judgement goes in.
- ``sweep``: a run's checkpoints side by side, the pick, its confirmation on fresh seeds.
- ``reads``: the bomb read, the drops read, WAIT in frames.
- ``slots``: several runs of one teacher, the best of each by family and by room.
- ``launch``: the launch plan (lanes by GPU memory, every read chained behind its training).
- ``ledger``: a ledger row drafted from the results.
"""

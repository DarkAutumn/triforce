# Retrospectives

One document per version line, written after it closed: what the version is, the big changes that went into it, how
it was made, the results in depth (whole game, dungeon by dungeon, the 250 test, golden race, best runs, against the
version before), where games ended, what we learned and the lead's mistakes. Every number comes from a named source
(`docs/model-versions.md`, the round documents, `docs/decisions.md`, `docs/runs250/`, the replay store).

- [2.0.0](2.0.0.md): 2.0.0.0-2.0.0.16 (Nov 20-27), `d3first` the main route, played by specialists carried over from 1.x.
- [2.0.1](2.0.1.md): 2.0.1.0-2.0.1.2 (Nov 23-28), the first fresh generation, one network, PPO made to work.
- [2.0.2](2.0.2.md): 2.0.2.0 (Nov 28-Dec 3), the second fresh generation, a third of whole games finished.
- [2.0.3](2.0.3.md): 2.0.3.0 (Dec 3-8), the third fresh generation, no red ring, 44% of whole games won, the first clean golden path.
- [2.0.4](2.0.4.md): 2.0.4.0 (Dec 8-13), the fourth fresh generation, 62% of whole games won and about 16 s slower a win; the heart price's scale and the teachers' habits.
- [2.0.5](2.0.5.md): 2.0.5.0 (Dec 13-18), the fifth fresh generation, no boomerang, 67% of 5,000 whole games won, about 150 s faster a win, the best uncheated win 30:43.714.
- [2.0.6](2.0.6.md): 2.0.6.0 (Dec 18-24), the sixth fresh generation, the bomb proximity, 88% of 5,000 whole games won, about 39 s faster a win, the first uncheated win under 30:00 (29:58.155); kept as it went in [its ledger](2.0.6.0-ledger.md).
- [2.1.0](2.1.0.md): 2.1.0.0 (Dec 26-29), the seventh fresh generation, two networks: any% 90.6% of 5,000 whole games won, 39 s faster a win, 72 uncheated wins under 30:00 (best 29:25.410); the first 100%, 83.9% of 2,500.

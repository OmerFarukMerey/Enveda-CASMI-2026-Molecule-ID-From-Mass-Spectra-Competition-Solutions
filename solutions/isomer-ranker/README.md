<!-- index: isomer-ranker (closed): idea, outcome, how to rebuild the data, provenance -->
# isomer-ranker

**Status: closed.** Not adopted. The data builders, panels and evaluation code stay because
[`solutions/fm-adapt`](../fm-adapt/) reuses them.

Most remaining errors of the database route are same-formula isomer errors (discussion 743254). Hand-tuned
fragmentation scores improved isomer panels but not the leaderboard (our v3b, and NeckBeard in 743254). This solution
trained a model for exactly that decision: given all spectra of one molecule (several adducts and collision energies),
score each candidate structure so that the true one ranks above its isomers.

- Spectrum side: a peak transformer per spectrum (m/z, neutral loss, intensity; adduct / mode / CE / instrument
  embedding), pooled over the molecule's spectra.
- Molecule side: Morgan r2 + r3 + MACCS fingerprint → MLP.
- Loss: InfoNCE with same-formula hard negatives from the train ∪ COCONUT pool; auxiliary fingerprint BCE. A BCE-only
  model with the same architecture is the baseline.
- Panels: fixed structure holdouts (`np_b` = enveda NP timsTOF, `holdout_b`, `xinst_a`), with controls for the
  "seen in training" shortcut (status-matched MRR, spectrum swap).

## Outcome
Details and confidence intervals: [EXPERIMENTS.md](EXPERIMENTS.md). Gates were fixed in advance in IlkerOS
`isomer-ranker-plan.md`.

- The contrastive model beat its BCE baseline on the held-out panels (pooled `np_b` + `holdout_b`, n 4,313:
  status-matched MRR +0.042 [+0.031, +0.052]).
- **G1 failed** on the NP timsTOF panel `np_b` (n 241): status-matched Δ −0.031 [−0.084, +0.022]. Two targeted
  fixes (similarity-mined negatives, NP oversampling) did not change this.
- **G3 failed** as a fusion score channel on external validation v2 (fusion-v4n v4b): best model pooled
  +0.0139 [−0.0002, +0.0286].
- As a fusion channel on the leaderboard (v7a = v4b + channel, λ 0.25, submission 56775374): **public LB 0.400** vs
  0.409 for v4b.
- It cannot retrieve PubChem-only answers better than the team's PubChem channel (38 ext-v2 answers: 0 at rank 1
  among the 24 that channel misses).

The fusion integration (score channel, offline scorer, G3 gate, Kaggle model packager) is not on `main`, because
main's fusion-v4n has no channel for it. It is preserved at tag `archive/solutions-isomer-ranker-2026-10-07`.

## Rebuilding the data
Outputs go to `data/isoranker/` (git-ignored). Order: `tools/build_structures.py`, `tools/build_peaks.py`,
`tools/build_pool.py`, `tools/build_splits.py`, `tools/build_panels.py`, optionally `tools/build_neighbors.py`.
Training and panel scoring: `tools/train.py`, `tools/score_panels.py`, `tools/compare_runs.py`; Kaggle:
`tools/package_data.py`, `tools/build_kaggle_train.py`. Contracts: [AGENTS.md](AGENTS.md).

## Data provenance
See `solution.json → provenance`. Outputs live in `data/isoranker/` and are never committed.

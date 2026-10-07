<!-- index: list of solutions and the per-solution layout contract (README, AGENTS, solution.json, …) -->
# solutions/

One self-contained approach per folder. Each approach can be copied to Kaggle on its own.

| Folder | Owner | Summary | Best public LB |
|---|---|---|---|
| [fusion-v4n/](fusion-v4n/) | Hemre | Public 0.399 notebook restructured: config-driven, stage dumps, tested fusion core; PubChem candidates ranked by the main engine | **0.431** |
| [isomer-ranker/](isomer-ranker/) | İlker | **Closed.** Self-trained contrastive isomer ranker; beat its BCE baseline on held-out panels but failed G1 (NP timsTOF) and G3 (ext v2); fusion integration at tag `archive/solutions-isomer-ranker-2026-10-07` | 0.400 (as a fusion-v4n v4b channel; v4b 0.409) |
| [fm-adapt/](fm-adapt/) | İlker | GLACIER fine-tuned on competition timsTOF / NP / negative-mode spectra; passed its pre-registered panel gate. Not adopted | 0.414 (GLACIER weights swapped into v24a; v24a 0.437) |
| [research-pipeline/](research-pipeline/) | İlker | From-scratch pipeline + leak-aware proxies; pool reranked by fragmentation, analog propagation and an f·z channel | 0.260 |

## Layout contract (every solution)

```
solutions/<name>/
  README.md        humans: idea, how to run, results, data provenance
  AGENTS.md        agents: entry points, invariants, what not to touch
  solution.json    machine-readable manifest (see below)
  EXPERIMENTS.md   detailed per-solution log (LB rows also go to docs/experiments.md)
  tools/           scripts; tools/paths.py resolves <repo>/data
  tests/           run without competition data
  kaggle/          kernel-metadata.json (+ generated notebook, git-ignored)
```

`solution.json` keys: `name, owner, status, summary, based_on, entrypoints{build, push, test, ...}, kaggle{kernel_slug,
competition, datasets[]}, config, best_lb, provenance[]`.

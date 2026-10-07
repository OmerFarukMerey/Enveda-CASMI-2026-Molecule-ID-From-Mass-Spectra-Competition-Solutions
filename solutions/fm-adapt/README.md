<!-- index: fm-adapt for humans: idea, status, how to run, provenance -->
# fm-adapt — GLACIER adapted to timsTOF

The team's GLACIER channel uses the public MassSpecGym checkpoint. That checkpoint was trained on Orbitrap/QTOF spectra
with only `[M+H]+` / `[M+Na]+` adducts. The hidden test is all Bruker timsTOF, with 10 adducts including negative
mode. This solution continues training that checkpoint on competition spectra and measures whether isomer ranking
improves on held-out natural-product timsTOF panels.

- Plan and pre-registered gate: IlkerOS `fm-adapt-plan.md`
- Agent contracts: [AGENTS.md](AGENTS.md)
- Log: [EXPERIMENTS.md](EXPERIMENTS.md)

## Provenance
- Code: our own, plus coleygroup/ms-pred @ `708148c2a8eb` (MIT) with the patch in `patches/`.
- Starting weights: the official MassSpecGym GLACIER checkpoint.
- Data: `train.parquet` minus rows matching GNPS-NIST14-MATCHES.
- No NIST data or NIST-derived artefacts.

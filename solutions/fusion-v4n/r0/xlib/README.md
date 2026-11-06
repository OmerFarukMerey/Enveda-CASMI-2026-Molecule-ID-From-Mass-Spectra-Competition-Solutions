<!-- index: R0 external reference library (xlib): our own build of experimental MS2 spectra from MassBank 2026.03, the GNPS library export and MSnLib (Zenodo 2026-07-01), its source policy and filters, and the offline measurement rule fixed before the numbers -->
# xlib: external reference spectra, built from the primary sources

Replaces audit row #14 (`external_delta.parquet` of `dmitriigluzdov/casmi26-natural-product-knowledge-table`, dropped
because no harmonisation script was published; `docs/competition/dep-audit-2026-11-05.md`). The notebook uses it only
through the promotion step behind the switch `xlib_promote` (default `off`; section "Promotion step and replay").

| File | What |
|---|---|
| `policy.py` | release pins, GNPS / MassBank sub-library decisions, forbidden metadata terms, the ten test adducts and their mass shifts, build constants |
| `fetch.py` | downloads one source into `data/external/<source>-<release>/` with `PROVENANCE.json` (URL, time, size, sha256, licence and where it was read) |
| `parse.py` | text readers: MassBank record files in the release zip, GNPS library JSON (streamed with `json.JSONDecoder`), MGF |
| `build.py` | raw downloads -> `data/r0/xlib/xlib.parquet`, `dropped.parquet`, `train_keys.parquet`, `BUILD.json` |
| `measure.py` | offline measurement against the Enveda timsTOF spectra of train -> `data/r0/xlib/measure/MEASURE.json` |
| `compact.py` | the shippable copy -> `data/r0/xlib/compact/` (cleaned peaks, one SMILES per key, train key table, provenance) |
| `promote.py` | the promotion rule; pasted into the notebook cell by `../xlib_step.py`, imported by `replay.py` |
| `replay.py` | offline replay of the step on the two R0a validation runs -> `data/r0/xlib/replay/REPLAY.json` |

Tests: `solutions/fusion-v4n/tests/test_r0_xlib.py`, `test_r0_xlib_step.py` (no data, no network).

## Rebuild

```bash
source .venv/bin/activate
python -I solutions/fusion-v4n/r0/xlib/fetch.py massbank     # data/external/massbank-2026.03/ (237 MB zip)
python -I solutions/fusion-v4n/r0/xlib/fetch.py gnps         # data/external/gnps-<export date>/ (63 library JSON files)
python -I solutions/fusion-v4n/r0/xlib/fetch.py msnlib       # data/external/msnlib-zenodo21105617-2026-07-01/ (18 *_ms2.mgf)
python solutions/fusion-v4n/r0/xlib/build.py                 # data/r0/xlib/
python solutions/fusion-v4n/r0/xlib/measure.py               # data/r0/xlib/measure/
python solutions/fusion-v4n/r0/xlib/compact.py               # data/r0/xlib/compact/
python -I solutions/fusion-v4n/r0/xlib/replay.py --work <scratch>   # data/r0/xlib/replay/ (rebuilds the validation train copy, ~3 GB)
python solutions/fusion-v4n/r0/datasets.py assemble --only xlib     # data/r0/upload/casmi26-r0-xlib/
```

## Sources and policy

- **MassBank** release `2026.03` (GitHub `MassBank/MassBank-data`, source archive of the tag): one text record per
  spectrum; licence per record (`LICENSE`), copied to the column `licence`. Contributor folders dropped:
  `Literature_Specs` (spectra transcribed from papers), `Agilent`, `ENTACT_AGILENT`, `Waters`, `JEOL_Ltd` (contributed
  by instrument vendors), `SMB_Measured` (unknowns annotated by MS-FINDER, CFM-ID and library matches). MS2 only, `DEPRECATED` records dropped.
- **GNPS** library export (catalogue `https://external.gnps2.org/gnpslibrary`, per-library JSON): only catalogue
  type `GNPS` (deposited by the community; CC0 by GNPS's default). Dropped without download: type `GNPS-PROPOGATED`
  (computationally propagated annotations), `IMPORT` (MassBank, MoNA, HMDB, ReSpect, ... mirrors), `AGGREGATION`, and
  by name `GNPS-NIST14-MATCHES` (NIST match set; allowed by name, left out because train holds almost all of it),
  `GNPS-SCIEX-LIBRARY` (instrument vendor), `MSNLIB-POSITIVE/-NEGATIVE` (MSnLib is taken from its Zenodo record),
  `DEREPLICATOR_IDENTIFIED_LIBRARY` and `GNPS-N-ACYL-LIPIDS-MASSQL` (identities from in-silico or query matches).
  Per record: spectrum status active, library class gold / silver / bronze.
- **MSnLib** Zenodo record 21105617 (2026-07-01, CC BY 4.0): the 18 `*_ms2.mgf` files. `SPECTYPE=ALL_MSN_TO_PSEUDO_MS2`
  (an MSn tree merged into one spectrum) is dropped; single-scan, same-energy and all-energy MS2 spectra are kept.
- **Every record**: dropped if its metadata (names, comments, instrument, contributor; not the structure identifiers,
  peaks or citations) matches `policy.FORBIDDEN_TERMS` (NIST, METLIN, vendor libraries, in-silico / predicted /
  simulated / theoretical). Structure: SMILES as given (InChI when no SMILES), largest fragment, net charge 0, metric
  key `tools/metric.py ik14` (tautomer-canonical InChIKey14, RDKit 2026.03.3). Adduct one of the ten test adducts with
  a consistent ion mode; precursor within max(20 ppm, 5 mDa) of structure + adduct; at least 3 peaks after the hidden
  test's cleaning (m/z <= precursor + 2 Da); identical spectra (key, adduct, peaks to 1 mDa / 1e-3) kept once, in the
  order MassBank, MSnLib, GNPS. `in_train` = the key occurs among train's `normalized_smiles` keys (same function).
  Every dropped record is in `dropped.parquet` with its reason; counts per source and reason in `BUILD.json`.

Licences: per record in `licence` (MassBank: CC BY, CC BY-SA, CC BY-NC(-SA/-ND), CC0, DL-DE BY; GNPS: CC0 default;
MSnLib: CC BY 4.0). The host allows newer public releases including CC BY-SA and non-commercial open records (745228);
a public redistribution of the table would have to carry the share-alike and attribution terms of its records.

## Measurement rule (fixed 2026-11-06 before any number was computed; `measure.py` implements exactly this)

- **Queries**: train spectra of `enveda-np-examples` and `enveda-180` (both timsTOF, the hidden test's instrument) with a
  test adduct and a base peak of at least 1,000 counts or none given; at most 8 per structure in file order. A query
  molecule is one metric key; a key in both sources counts as NP panel. Train is never searched, only the library, so
  "train's own spectra of that structure are set aside" by construction.
- **References** of a query spectrum: library spectra of the same adduct whose structure's neutral mass is within
  10 ppm + 1 mDa of the query's (precursor minus the adduct shift).
- **Score**: greedy cosine, intensity power 1, m/z power 0, fragment tolerance 0.01 Da, on peaks below precursor - 1.6 Da
  that are at least 1 % of the remaining base peak, top 50; `n` = matched peaks of the pair.
- **Proposal** for (t, k): per query molecule and library structure the best score over the pairs with n >= k; the
  structure with the highest such score is the proposal; it is **promoted** when its score >= t. Grids: k in
  {1, 2, 3, 4, 5, 6, 8, 10}, t from 0.50 to 0.99 in steps of 0.01.
- **True hit** (item 2): molecule whose key is in the library, promoted proposal = its key. **False promotion**
  (item 3): molecule whose key is not in the library, any promotion. Also reported, not used for the choice: wrong
  promotions among in-library molecules, the leave-own-structure-out false rate (in-library molecules with their own
  structure removed from the library), and false promotions restricted to library structures outside train (on the
  not-in-library molecules, and on the in-library ones, whose truth is always a train structure).
- **Threshold**: for each k the smallest t with false-promotion rate <= 1 % over all not-in-library query molecules
  (both sources pooled); among those (t, k) the one with the highest true-hit rate over all in-library molecules,
  ties to the smaller k. The NP-panel rates are reported beside it; the panel is too small to set a threshold.
- **Secondary threshold** (added after a trial run on MassBank and MSnLib only, before the full build: the pooled set is
  99.99 % `enveda-180`, and on the NP panel the leave-own-structure-out false rate at the primary threshold was 17 %):
  the same rule with the leave-own-structure-out set (all in-library molecules, own structure removed) in place of the
  not-in-library set. Reported beside the primary one; which one a promotion step uses is not decided here.
- **Electron offset**: train's Enveda precursor and peak masses were not corrected by the electron mass that the hidden
  test's were on 2026-10-07. 0.55 mDa is 5 % of the 10 mDa fragment tolerance and under the 1 mDa added to the
  precursor window (train's Enveda precursor errors lie within -1.8 to +3.9 ppm at the 5-95 % quantiles), so no
  correction is applied and the train rates transfer to the corrected test at these tolerances.

## Result (2026-11-06; numbers from `data/r0/xlib/BUILD.json` and `measure/MEASURE.json`, not in git)

- Library: 593,041 spectra, 78,066 structures; **1,163 structures not in train** (GNPS 962, MassBank 152, MSnLib 74;
  821 of them from the two GNPS multiplexed-synthesis alkylamine libraries); 222 of the 1,163 are in an engine-1 pool,
  COCONUT or PubChemLite table.
- Overlap: 244 of 250 NP-panel structures, 1.25 % of `enveda-180` structures, 82 % of the other train sources'
  structures are in the library; of the 180,652 structures that only Enveda's two sources hold, 3.
- Primary threshold: **cosine >= 0.87 with >= 6 matched peaks**: false promotion 0.94 % (1,675 / 177,444, almost all
  `enveda-180`), true hits 78.1 % of in-library molecules (NP panel 75.8 %). Leave-own-structure-out false promotion
  at that threshold: 3.7 % overall, **20.5 % on the NP panel**. Secondary (leave-own-structure-out) threshold: cosine
  >= 0.96 with >= 8 peaks: true hits 43.4 % (panel 52.9 %), its false rate 0.88 % overall, 7.8 % on the panel.
- Promotions of a structure outside train: 1 of 177,444 not-in-library molecules and 1 of 2,499 in-library ones at
  the primary threshold. Details and the integration recommendation: `../../EXPERIMENTS.md`, section of 2026-11-06.

## Promotion step and replay (2026-11-06; rule and thresholds from `../../EXPERIMENTS.md`, "Decision on the external library")

**Step** (`promote.py`, one code path for the notebook and the replay). Outside train = library structures whose
metric key is not the key of any `normalized_smiles` in the run's `train.parquet` (`train_keys.parquet` maps them; a
SMILES missing from it is keyed with the metric's function). For each test spectrum: library spectra of those
structures with the same adduct and structure mass within 10 ppm + 1 mDa; greedy cosine 0.01 Da on peaks below precursor
- 1.6 Da at >= 1 % of base, top 50 (library peaks cleaned the same way in `compact.py`; equality with `measure.py` is a
test); per molecule and structure the best score over pairs with n >= k; the proposal is the best structure (ties: smaller
key). It goes to rank 1 when its score >= t and the chain's `LIB_MAX` of the molecule (max `library_max` of
`neural_candidate_features.parquet`, 0 when absent, as the MIDX layer's gate reads it) is below 0.87: moved if a list
entry has its key, else inserted with its library SMILES and rank 26 dropped. `strict` = 0.96 / 8, `primary` = 0.87 / 6.
Notebook: outer cell after base cell 15 (`../xlib_step.py`), dataset `ilkeryasin8/casmi26-r0-xlib` (version 1),
`xlib_promotions.json` per promotion (molecule, key, SMILES, score, n, source, record id, licence, the chain's value).
Local run of the generated cell (on the development Mac, CPU only): 1.9 s with the full train and the visible test, 20.8 s with the
validation train copy (11,241 searchable spectra); its promotions on `r0a-pc-val` equal the replay's.

**Replay** (`replay.py`; inputs: each run's dumped `test.parquet`, `val_labels.csv`, `lists/final_midx.csv` and
`neural_candidate_features.parquet`, so the lib match is the chain's own value). The train copy is not in the dumps; it is
rebuilt with `../val_set.py` from the same `train.parquet` and accepted because its labels sha256, counts and ids equal
the run's `VAL_SET.json` and its test spectra equal the dumped ones value by value (the parquet bytes differ with the
pyarrow version). In it: 0 of 200 purged answers, 165 of 200 kept answers (35 kept `enveda-180` molecules had all their
train rows taken as test spectra). Searchable: 1,286 structures / 11,241 spectra (the 1,163 new ones and the 123 purged
answers that are in the library: 61.5 % of the purged answers; 123 of 200 kept answers are in the library too, none
searchable). Paired MRR@25 with `tools/metric.py` (RDKit 2026.03.3), bootstrap over molecules (2,000, RandomState(0)):

| Run | Mode | Promotions | Lists changed | Right / wrong (purged) | Right / wrong (kept) | Rank-1 wins / losses | MRR@25 before -> after | Gain [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| `r0a-val` | strict | 52 | 8 | 52 / 0 | 0 / 0 | 8 / 0 | 0.8832 -> 0.8941 | +0.0108 [+0.0037, +0.0187] |
| `r0a-val` | primary | 91 | 16 | 91 / 0 | 0 / 0 | 16 / 0 | 0.8832 -> 0.9041 | +0.0208 [+0.0112, +0.0312] |
| `r0a-pc-val` | strict | 52 | 40 | 52 / 0 | 0 / 0 | 40 / 0 | 0.6725 -> 0.7494 | +0.0769 [+0.0552, +0.1006] |
| `r0a-pc-val` | primary | 91 | 72 | 91 / 0 | 0 / 0 | 72 / 0 | 0.6725 -> 0.8136 | +0.1411 [+0.1111, +0.1735] |

Adoption rule, literally: wrong promotions on kept molecules <= 1 % in both runs: **PASS** (0 / 200, 0 / 200); gain's
lower bound > 0 in at least one run: **PASS** (+0.0037, +0.0552). `strict` passes; `primary` is recorded only. The switch
stays `off` in r0a and r0b: by the decision the step is not proposed alone and rides with the next version that passes
gate item 3. Read the gains as an upper bound: every purged answer that is in the library is searchable here, while the
hidden test's share of structures among the 1,163 is unknown.

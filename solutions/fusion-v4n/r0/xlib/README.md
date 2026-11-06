<!-- index: R0 external reference library (xlib): our own build of experimental MS2 spectra from MassBank 2026.03, the GNPS library export and MSnLib (Zenodo 2026-07-01), its source policy and filters, and the offline measurement rule fixed before the numbers -->
# xlib: external reference spectra, built from the primary sources

Replaces audit row #14 (`external_delta.parquet` of `dmitriigluzdov/casmi26-natural-product-knowledge-table`, dropped
because no harmonisation script was published; `docs/competition/dep-audit-2026-11-05.md`). Nothing here is wired into
a notebook; the integration is a separate decision.

| File | What |
|---|---|
| `policy.py` | release pins, GNPS / MassBank sub-library decisions, forbidden metadata terms, the ten test adducts and their mass shifts, build constants |
| `fetch.py` | downloads one source into `data/external/<source>-<release>/` with `PROVENANCE.json` (URL, time, size, sha256, licence and where it was read) |
| `parse.py` | text readers: MassBank record files in the release zip, GNPS library JSON (streamed with `json.JSONDecoder`), MGF |
| `build.py` | raw downloads -> `data/r0/xlib/xlib.parquet`, `dropped.parquet`, `train_keys.parquet`, `BUILD.json` |
| `measure.py` | offline measurement against the Enveda timsTOF spectra of train -> `data/r0/xlib/measure/MEASURE.json` |

Tests: `solutions/fusion-v4n/tests/test_r0_xlib.py` (no data, no network).

## Rebuild

```bash
source .venv/bin/activate
python -I solutions/fusion-v4n/r0/xlib/fetch.py massbank     # data/external/massbank-2026.03/ (237 MB zip)
python -I solutions/fusion-v4n/r0/xlib/fetch.py gnps         # data/external/gnps-<export date>/ (63 library JSON files)
python -I solutions/fusion-v4n/r0/xlib/fetch.py msnlib       # data/external/msnlib-zenodo21105617-2026-07-01/ (18 *_ms2.mgf)
python solutions/fusion-v4n/r0/xlib/build.py                 # data/r0/xlib/
python solutions/fusion-v4n/r0/xlib/measure.py               # data/r0/xlib/measure/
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

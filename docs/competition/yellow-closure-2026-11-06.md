<!-- index: 2026-11-06 closure of the YELLOW provenance items of the R0 chain (popularity prior #13, v2 pool #11, engine-1 ranker and fe_v4 tables #9/#10, PubChem tier #12): producer per artifact from the authors' published scripts, rules recovered and reproduced byte for byte by r0/priors scripts, the growth supplement and the NIST-bearing spectral-library bit to neutralise, compute plan for what stays open, and the manifest producer fields -->

# YELLOW provenance closure (2026-11-06)

Scope: the YELLOW rows #9, #10, #11, #12, #13 of [dep-audit-2026-11-05.md](dep-audit-2026-11-05.md) as they enter the R0
chain (`solutions/fusion-v4n/r0/manifest.r0a.json`). Rule applied (host): third-party artifacts are acceptable when the
author's generation code and permitted input data are public; no rerun or bit-exactness is required; tables modified
after the original download need code for the steps.

Evidence markers as in the audit: **[V]** verified in a file I read or by a run whose output I compared; **[C]** stated
by the author and not re-derived; **[I]** my inference. Third-party code was read as text, never executed; every run
below is our own code under `solutions/fusion-v4n/r0/priors/`. Third-party arrays were opened with
`allow_pickle=False`; no pickle was opened.

Downloads (read-only, 4.4 GB in total, under `data/external/`): `ahmedberatozer__casmi26-training-code/` (whole
dataset, 3 MB), `dmitriigluzdov__casmi26-pubchem-popularity-prior/` (every file under 20 MB plus `pc_np`, `pc_lotus_refs`,
`pc_lsynonyms`, `pc_cid`, `pc_ik14`, `pool_popularity.csv`), `dmitriigluzdov__casmi26-natural-product-knowledge-table/`
(`build_np.py`, `natural_products.parquet`, notes), `ahmedberatozer__casmi26-pubchem-tier/pc_mass.npy`,
`lotus-2026-04-13/260413_frozen_metadata.csv.gz` (Zenodo 19360665, md5 `b17048b3…` = the author's record),
`npatlas-2024_09/NPAtlas_download.tsv` (md5 `10fd0816…` = the author's record), `pubchem-ftp-2026-11-05/CID-Synonym-filtered.gz`
(PubChem snapshot of 2026-11-04, md5 checked against the published `.md5`). Every downloaded popularity-prior and
v2-pool file used below has the sha256 that `manifest.r0a.json` pins [V].

## Verdicts

| Item | Verdict | Deciding fact |
|---|---|---|
| #13 popularity prior: core counts, depositor masks, pool arrays, delta core | covered by author code | `build_pop.py`, `build_annot.py`, `build_sources.py` + `make_source_groups.py` + `download_sources.py`, `build_delta.py` + `pubchem_gap.py` are complete for these arrays [V read] |
| #13 `pc_np`, `pc_lotus_refs`, `pool_np`, `pool_lotus_refs`, `delta_pc_np`, `delta_pc_lotus_refs`, `growth_pc_np`, `growth_pc_lotus_refs` | reproduced by our script | `r0/priors/pop_np_lotus.py` from raw LOTUS 2026-04-13 + NPAtlas v2024_09 + pool + tier keys: all eight byte-identical [V] |
| #13 `pool_popularity.csv` (the six columns MIDX reads) | reproduced by our script | `r0/priors/pop_pool_popularity.py`: 710,701 / 710,701 rows equal in every column [V] |
| #13 `*_lsynonyms` | reproduced by our script (rule; values drift) | `r0/priors/pop_synonyms.py`: 98.6 % of tier rows, 97.0 % of pool rows equal with the 2026-11-04 snapshot; the author's 2026-10-18 file is no longer served [V] |
| #13 `delta_pc_src_mask`, `*_src_observed`, `growth_pc_src_mask` | reproduced by our script | all zero, as documented ("not measured") [V] |
| #13 `growth_pc_*` (11,177 rows) | neutralise | no producer script; its inputs (PubChem 2026-10-19 snapshot) are gone; zero-row store or a two-site code patch makes it inert [V] |
| #13 spectral-library bit (`SRC_BONUS`, `SPEC_W`) | neutralise (precaution) | the bit is "deposited by MassBank Europe, MoNA **or NIST Mass Spectrometry Data Center**" (`make_source_groups.py` l.12, `SOURCE_GROUPS.csv` rows 2-4) [V] |
| #11 v2 pool `fp_bits.npy`, `train_fp_sel.npy` | covered by author code, reproduced by our script | producers are `scripts/04_make_split.py` l.46-48 and `scripts/09_predict.py` `build_train_fp_packed`; `r0/priors/v2pool_bits.py` reproduces both byte for byte [V] |
| #9 `ranker_v4b.pkl` + its ~1.2 M rows | covered by author code (documented gaps); open only if we want a rerun | every step has a published script whose inputs chain to `train.parquet`, COCONUT and the DreaMS SSL checkpoint; scripts edited after the runs and no fit log [V read, C] |
| #10 fe_v4 `res/**` | covered by author code (analog_struct, frag2 also reproduced byte for byte by us) | `res_fragnet.py` (incl. `sets`/`countA`/`featB`, the steps our comply README listed as unpublished) and `class3_v2/priors_build.py` are now public [V read] |
| #12 PubChem tier | covered by author code | `scripts/02c_build_pubchem.py` takes CID-SMILES + CID-Mass to `pc_mass/pc_off/pc_smiles`; its filter on our 2026-09-27 files matches 105,875,486 of 105,875,489 tier masses, plus 40,428 newer CIDs [V] |

## 1. Popularity prior (`dmitriigluzdov/casmi26-pubchem-popularity-prior`, audit #13)

### 1.1 Every script of the dataset (read in full)

| Script | What it does | Writes |
|---|---|---|
| `scripts/download_sources.py` | downloads `Source-Names`, `SID-Map.gz`, `CID-MeSH`, `CID-Title.gz` (optional `CID-SID.gz`) with md5 + Content-Length checks; pins the live PubChem source-category table (PUG REST `sourcetable/substance/JSON`) by sha256 | raw inputs + `.metadata.json` |
| `scripts/build_pop.py` | stages `download, cid, smiles, tier, pool, report` (+ `rdk`): SID records and distinct PMIDs per CID, summed over CIDs sharing the stereo-stripped SMILES (tier) or the InChIKey14 (pool); `rdk` fills unmatched tier rows by RDKit non-isomeric SMILES | `pc_lsid`, `pc_lpmid`, `pool_lsid`, `pool_lpmid`, `tier_match.json`, `pool_match.json` |
| `scripts/build_annot.py` | stages `patent, keys, tier, pool`: representative CID (most SIDs, then smallest CID), patents, NP bits (COCONUT pool / LOTUS / NPAtlas) | `pc_cid`, `pc_ik14`, `pc_lpatent`, `pc_np` (pre-refresh), `pool_cid`, `pool_lpatent`, `pool_np` (pre-refresh) |
| `scripts/make_source_groups.py` | exact-name depositor groups from the live source table; vendors = PubChem "Chemical Vendors" category | `SOURCE_GROUPS.csv`, `SOURCE_GROUP_STATUS.csv`, `SOURCE_CATALOGUE.csv` |
| `scripts/build_sources.py` | stages `index, cids, arrays, previews, manifest`: SID -> depositor (SID-Map + Source-Names), CID-SID join, OR of group bits per representative CID, depositor/vendor counts, MeSH terms; appends `src_*`, names to the CSV views | `pc_/pool_src_mask`, `_n_depositors`, `_n_vendors`, `_lmesh`, `SOURCE_INVENTORY.csv`, CSV columns |
| `scripts/pubchem_gap.py` | CIDs of PubChem 2026-09-27 whose InChIKey14 is absent from the tier, with the reason they were filtered | `clean_missing_cids.npy` |
| `scripts/build_delta.py` | the 36,303-row version-4 delta in tier format, mass 157-1159 Da | `delta_pc_{mass,off,smiles,lsid,lpmid,cid,ik14}` |
| `scripts/make_preview.py` | `pool_popularity.csv` (all pool rows) and `pubchem_tier_sample.csv` (10,000 tier rows, seed 20261002) | the two CSVs (first columns) |
| `scripts/evaluate_sources.py` | fixed-weight benchmark of the source columns on the 250-molecule panel (evaluation only) | `BENCHMARK_SOURCES.csv`, `BENCHMARK_METHOD.json` |
| `scripts/prepare_source_benchmark.py` | exact-formula membership of panel candidates (evaluation only) | benchmark work files |
| `scripts/visible_window_coverage.py` | annotation coverage in the visible-test mass windows (report only) | `VISIBLE_WINDOW_COVERAGE.json` |
| `aligned_public_priors.py` (root) | loader: `load_lotus_refs` (shape/dtype check), `lotus_log_prior`; frozen cell 26 pins its sha256 `89873c73…` | - |
| `fingerprint_index.py` (root) | reader of `fingerprints-*.bin` (not loaded by the chain) | - |

The four scripts the audit left unread are evaluation or report tools; none writes an array the chain loads [V].

### 1.2 Producer per array the chain uses

Frozen cell 26 asserts the presence of `pc_src_mask`, `pc_np`, `aligned_public_priors.py` (sha pinned), `pc_lotus_refs`,
`pc_lsynonyms`, `delta_pc_mass`, `growth_pc_mass`, `delta_pc_lsynonyms`, `growth_pc_lsynonyms`; the V17_PATCH loader of
frozen cell 34 then loads `pc_lsid`, `pc_lpmid` and, per supplement prefix, ten arrays (`mass, off, smiles, lsid, lpmid,
src_mask, np, lotus_refs, lsynonyms, src_observed`) with alignment asserts; frozen cell 39 loads `pool_lsid`,
`pool_lpmid`; the MIDX outer layer reads six columns of `pool_popularity.csv` [V `midx_FROZEN_B64.txt` l.666-686, 887;
`midx.txt` l.700-716].

| Array | Producer | Inputs (date) | Complete? |
|---|---|---|---|
| `pc_lsid`, `pc_lpmid` | `build_pop.py` cid/smiles/tier + `rdk` | PubChem Compound Extras CID-SMILES, CID-SID, CID-PMID, CID-InChI-Key, 2026-09-27 (`MANIFEST.json`); tier `pc_off/pc_smiles` | yes [V]. `tier_match.json` shows `matched_rdkit`, so the `rdk` stage (not in `all`) was run [V] |
| `pc_cid`, `pc_ik14` (inputs of the next rows) | `build_annot.py` keys/tier | same + CID-Patent | yes [V] |
| `pc_src_mask` | `download_sources.py` -> `build_sources.py index` -> `make_source_groups.py` -> `build_sources.py cids arrays` | `Source-Names`, `SID-Map.gz`, `CID-SID.gz` (all Last-Modified 2026-09-27), live source table retrieved 2026-10-16 (sha256 pinned in `SOURCE_GROUPS_SUMMARY.json`), `pc_cid` | yes; commands in `TECHNICAL_NOTES.md` l.156-162 [V] |
| `pc_np` | `build_annot.py` wrote the 2023-LOTUS version; the shipped file is the 2026-10-20 refresh (`MANIFEST_LOTUS2026.json`, `previous_sha256` differs), no script | LOTUS 260413 metadata, NPAtlas v2024_09, pool COCONUT keys, `pc_ik14`, `pc_cid` | **no** -> reproduced byte for byte by `pop_np_lotus.py` [V] |
| `pc_lotus_refs` | no script (refresh) | knowledge table `n_references` (= distinct LOTUS DOIs per ik14, its `build_np.py` l.69-81) | **no** -> reproduced byte for byte [V] |
| `pc_lsynonyms` | no script | `CID-Synonym-filtered.gz` 2026-10-18 (md5 `d78a86fe…`, `PUBCHEM_EXTRAS.json`), `pc_cid` | **no** -> rule reproduced, values 98.6 % equal (snapshot drift) [V] |
| `delta_pc_{mass,off,smiles,lsid,lpmid,cid,ik14}` | `pubchem_gap.py` -> `build_delta.py` | PubChem Extras 2026-09-27 | yes [V] |
| `delta_pc_np`, `delta_pc_lotus_refs` | no script (added 2026-10-20) | as `pc_np` | reproduced byte for byte [V] |
| `delta_pc_lsynonyms` | no script | as `pc_lsynonyms` | rule reproduced, 99.93 % equal [V] |
| `delta_pc_src_mask`, `delta_pc_src_observed` | no script | none: all zero ("not measured", `GROWTH_README.md`) | `np.zeros` [V] |
| `growth_pc_*` (12 arrays) | **no script**; only `GROWTH_MANIFEST.json`, `GROWTH_INPUTS.json`, `GROWTH_README.md` | PubChem Extras 2026-10-19 (CID-SMILES, CID-InChI-Key, CID-SID, CID-PMID, CID-Date, retrieved 2026-10-20), selection "connectivity absent from tier + delta" | **no**; `np`, `lotus_refs` reproduced, `src_*` zero, `lsynonyms` 99.93 %, but rows/SMILES/masses/SID/PMID cannot be rebuilt: the 2026-10-19 snapshot is not served any more -> neutralise (1.4) |
| `pool_lsid`, `pool_lpmid` | `build_pop.py pool` | CID-InChI-Key, CID-SID, CID-PMID 2026-09-27; `pool_meta.parquet` | yes [V] |
| `pool_popularity.csv` | `make_preview.py` -> `build_sources.py previews` -> refresh of the `np_*` columns (no script) | pool arrays | the six used columns reproduced exactly from the arrays [V] |

### 1.3 Rules recovered and checked (our scripts, runs of 2026-11-05)

`pop_np_lotus.py` (raw mode: `--lotus 260413_frozen_metadata.csv.gz --npatlas NPAtlas_download.tsv`):
- Knowledge columns rebuilt from the two releases by `build_np.py`'s rule: 153,964 keys, `in_lotus`, `in_npatlas`,
  `n_references` all equal to the published `natural_products.parquet` [V]. The knowledge table (RED #14 dataset) is
  therefore not an input of the prior; only the two public releases are.
- Sets: COCONUT = RDKit standard InChIKey14 of pool SMILES with `src >= 2` (`build_annot.py` `_np_sets`); LOTUS and
  NPAtlas = ik14 of the releases. Tier and supplement rows: bits on the raw `*_ik14`, zero where `pc_cid == 0`. Pool rows:
  standard key (all sets) | stored scorer key (LOTUS, NPAtlas) | `src >= 2` (`build_annot.py pool()`). Counts: the
  `n_references` of the row's raw key (pool: stored key), uint16 (tier, pool) / uint32 (supplements).
- Result: `pc_np`, `pc_lotus_refs`, `pool_np`, `pool_lotus_refs`, `delta_pc_np`, `delta_pc_lotus_refs`, `growth_pc_np`,
  `growth_pc_lotus_refs`: 0 differing rows, sha256 identical to the published files [V]. 114 s on 6 workers.

`pop_pool_popularity.py`: `inchikey14` = pool key, `pop = round(f16 lsid + f16 lpmid, 3)`, `np_coconut/np_lotus` = bits 1/2
of `pool_np`, `src_spectral_library` / `src_natural_product` = bits 1/4 of `pool_src_mask`: every one of 710,701 rows
equal in all six columns [V].

`pop_synonyms.py`: log1p of the number of `CID-Synonym-filtered` records of the representative CID, float16. With the
2026-11-04 snapshot: tier 104,428,710 / 105,875,489 rows equal (98.6 %; 7,160 rows gained and 1,290 lost every synonym;
median change of the differing rows is one record), pool 97.0 %, delta 99.93 %, growth 99.93 % [V]. The residual is
the 2.5 weeks of PubChem updates between the author's snapshot and ours [I]; a wrong rule would not agree on 98.6 % of
106 M rows [I].

### 1.4 Growth supplement: neutralise

What the code does with it [V `midx_FROZEN_B64.txt`]: cell 26 l.682-686 asserts `growth_pc_mass.npy` and
`growth_pc_lsynonyms.npy` exist and prints `len(growth_pc_mass)`; the V17_PATCH store union (cell 34) loads the ten
`growth_pc_*` arrays if `growth_pc_mass.npy` exists, asserts alignment, `off[0] == 0`, `off[-1] == len(buf)`, sorted
masses, and appends the store; `_window_bundle` searches every store per molecule and concatenates its candidates and
priors to the tier window. Neutral settings and what the asserts allow:
- Zero-row store (`r0/priors/pop_supplements.py`): every array empty, `off = [0]`. Passes every assert above (checked
  with a re-statement of the loader, `load_like_pipeline`, and in `tests/test_r0_priors.py`; `np.load(mmap_mode='r')` of
  an empty array works in numpy 2.5.4 [V]; on Kaggle's numpy [not verified]). Contributes no candidate. Requires that
  we own the folder the frozen code takes as `POP` (`dataset_dir('casmi26-pubchem-popularity-prior', 'pc_lsid.npy')`,
  shortest path), i.e. a copy of the whole prior dataset.
- Code patch (no new dataset; recommended while the third-party prior stays mounted): in the frozen payload, cell 34
  V17_PATCH string, replace `for prefix in (\'delta_pc\', \'growth_pc\'):` by `for prefix in (\'delta_pc\',):`; in cell
  26 drop `'growth_pc_mass.npy'` and `'growth_pc_lsynonyms.npy'` from the l.682 tuple and replace
  `len(_np.load(POP / 'growth_pc_mass.npy', mmap_mode='r'))` (l.686) by `0`. Then no `growth_pc_*` file is read. The
  frozen payload is pinned by SHA-256 in the outer code (audit section 1), so the builder must re-pin it.
- Effect: 11,177 candidates leave the PubChem channel; 9,399 of them were created in PubChem after 2026-09-27, none has a
  PubMed link, 414 have two or more substance records (`GROWTH_MANIFEST.json`) [V]. Expected score change: small [I].

### 1.5 The spectral-library depositor bit

- Definition [V]: `scripts/make_source_groups.py` l.11-12, `SELECTED['spectral_library'] = ['MassBank Europe',
  'MassBank of North America (MoNA)', 'NIST Mass Spectrometry Data Center']`, bit 1 (`GROUPS`, same file l.9 and
  `build_sources.py` l.27). The shipped `SOURCE_GROUPS.csv` rows 2-4 hold exactly these three (DSN 23999, 22043, `NIST`);
  `SOURCE_GROUP_STATUS.csv` marks all three `observed_in_SID_Map`; `SOURCE_INVENTORY.csv`: NIST MSDC 265,960 substance
  records, MoNA 1,318,192, MassBank Europe 20,615. "NIST Chemistry WebBook" (54,175 records) is not in the group [V].
  `build_sources.py cids` ORs the bit for a CID when any of its SIDs comes from one of those depositors.
- So the NIST Mass Spectrometry Data Center is counted. The bit says "NIST deposited a substance record for this
  compound in PubChem" (PubChem metadata), not NIST spectra; whether the host counts that as NIST-derived is a ruling we
  do not have [I].
- Where it acts: frozen `SRC_BONUS, SRC_BITS = 0.5, 1` (cell 26 l.666, passed as `CASMI_SRC_BONUS`/`CASMI_SRC_BITS`; the
  probe adds `0.5 * (pc_src_mask & 1 != 0)` to `pop`, which also enters the rank-1 promotion test `pop >= 5`); MIDX
  `SPEC_W = 0.05` on `src_spectral_library` of `pool_popularity.csv` for molecules whose library match reaches
  `LIB_HIT_GATE` (`midx.txt` l.50, 760). The same file's `src_natural_product` (bit 4: NPAtlas, RIKEN NPDepo) has no NIST
  member [V].
- Neutralise: `SRC_BONUS = 0` (frozen cell 26 l.666; the loader then never opens `pc_src_mask`, but the l.668 existence
  assert still needs the file, which the mounted prior has) and `SPEC_W = 0.0` (outer cell, already in
  `patches.SETTABLE`). `SRC_BITS = 0` is equivalent to the first.
- Alternative (keep MassBank/MoNA): rerun `build_sources.py cids arrays` with `SOURCE_GROUPS.csv` minus the NIST row. Needs
  `SID-Map.gz` (3.6 GB), `CID-SID.gz` (2.0 GB), `Source-Names` from the current PubChem release (the 2026-09-27 files are
  gone, so other depositor counts drift too), the representative CIDs (`pc_cid`, `pool_cid`), numba; CPU about 1-2 h
  [I]; writes new `pc_src_mask` and `pool_src_mask`, then `pop_pool_popularity.py` regenerates the CSV column. Only
  useful if we own a copy of the prior dataset.

## 2. v2 pool (`ahmedberatozer/casmi26-v2-pool`, audit #11)

- Producers [V read, `ahmedberatozer/casmi26-training-code`, MIT]: `scripts/01_build_train_structs.py` writes
  `train_structs.parquet` and the raw 16,551-bit `train_fp_raw.npy` (layout `casmi/chem.py` `FP_BLOCKS`: ECFP4 4096,
  ECFP6 4096, FCFP4 2048, RDKit path-6 2048, atom pairs 2048, torsions 2048, MACCS 167); `scripts/04_make_split.py`
  l.46-48 `structs.select_bits(fp, lo=0.005, hi=0.995, sample=200000)` -> `fp_bits.npy` (`casmi/structs.py` l.56-67:
  `default_rng(0).choice(n, 200000, replace=False)`, keep bits with sample frequency in [0.005, 0.995]);
  `scripts/09_predict.py` `build_train_fp_packed` -> `train_fp_sel.npy` (packbits of the kept bits of every training row);
  `scripts/05_build_pool.py` loads `fp_bits.npy` for `pool_fp.npy`; `scripts/10_make_kaggle.py` l.17-18 ships the seven
  pool files. The audit did not locate the producers because they sit in the split and predict scripts.
- Reproduction [V]: `r0/priors/v2pool_bits.py --pool data/input/datasets/ahmedberatozer/casmi26-v2-pool` (our
  re-implementation, no package import) on the 275,810 SMILES of `train_structs.parquet`: 0 parse failures, 10,226 bits,
  `fp_bits.npy` sha256 identical, `train_fp_sel.npy` sha256 identical (275,810 / 275,810 rows). 145 s on 8 workers. The
  local copy has the sha256 that `manifest.r0a.json` pins for the V4G copy the chain mounts.
- The selection is over a 200,000-structure sample of **training** structures, not the pool (our `clean/pool_build.py`
  selects over the pool: a different rule, which is why its bits differed).

## 3. Engine-1 ranker and fe_v4 tables (audit #9, #10)

`ahmedberatozer/casmi26-training-code` read end to end for these artifacts (README sections 2.3-2.6, 3, 5; the scripts
below; logs) [V]. Paths are the author's repo paths (README section 4 maps them to the package).

| Artifact | Script | Inputs | Inputs produced by a published script? | Gaps |
|---|---|---|---|---|
| sim1x rows (15,701 queries, 1,204,705 rows with truth groups, 94 base features) | `fe_v4/simulate_v1ctx.py` x 6 shards (`launch_sim1x.sh`, seed 21, folds np/nplib/syn/plusk, regimes c1/c2/c3) | `Library('work')` = spectrum cache; `Pool('work')` = v2 pool incl. `pool_frag_*`; `split.parquet`; `train_structs.parquet`; `train_fp_sel.npy`; engine bank FPNet A; model views FPNet A, B, fe_D; v1 engine code `v1fe_code_casmi/` (= `casmi26-v4b-models/code/casmi`) | spectrum cache: `03_build_spec_cache.py` (train.parquet); split: `04_make_split.py` (rng 2026); pool: `01`, `02_build_coconut.py` (COCONUT CSV lite 09-2026), `05`, `05b`; bits: section 2; FPNets: `06_train_fpnet.py` (GREEN #6); fe_D: `dreams_ft/` (GREEN #8, DreaMS SSL Zenodo 10997887) | script gained `--engine_models` / `--no_ctx` after the run (`after_sim1x_d2.log` shows the edited script reproduces all 15,701 draws) [C]; `ctxlib.py` edited 5 min after the first shards started [C]; GPU fp16 non-determinism [C]; rows not shipped |
| family features (66 of `v4b_only.txt`) | `fe_v4/build_feats.py --fams ids,derivation,frag2,analog_struct,model_views,fragnet` (`build_sim1x_loop.sh`) | sim1x contexts + res tables below | yes | none beyond the res-table gaps |
| `ranker_v4b.pkl` | `fe_v4/train_v4_ranker.py` (`casmi.ranker.RankerBag`, LightGBM lambdarank, 4 seeds x 500 rounds, lr 0.03, 12 threads) | rows + features | yes | launch command reconstructed (matches `ranker_v4b.json`, booster params and the identical v4d line in `after_sim1x_d2.sh`); no fit log; LightGBM `deterministic` 0 [C] |
| `res/derivation/prior_tables.pkl` | `class3_v2/priors_build.py build 30000` + `tables`, copied by `fe_v4/res_derivation.py` | `pool_meta.parquet` (COCONUT src 2/3, 5-80 heavy atoms, `sample(30000, random_state=2026)`), `split.parquet`, `casmi/derive.py` 71 transforms | yes | `priors.py` edited after the build; docstring says 24000, log says 30,000; pickle embeds build time [C]; not reproduced by us |
| `res/fragnet/stageA.npz`, `stageB.txt` (+ `rec_*`, `sets.pkl`, `countsA.npz`, `featB.npz`) | `fe_v4/res_fragnet.py --step rec / sets --nspec 32000 --seed 0 / countA / featB / fitA / fitB` | pool SMILES and formulas, spectrum cache (one weighted library spectrum per train-fold structure), `split.parquet`, `res/frag2/pool_f1_*`, `pool_frag_*` | yes: `sets`/`countA`/`featB` are in the published script (our `train/comply/README.md` says they are not shipped; that is now outdated) | `res_fragnet.py`, `fams/fragnet.py` edited after the fits; `--nspec 32000` must be passed (default 30,000); `rec_bond.npy` re-saved as uint8 without a command; no logs for `sets` and `fitA` [C] |
| `res/analog_struct/**`, `res/frag2/**` | `res_analog_struct.py`, `res_frag2.py` | pool + train SMILES | yes | reproduced byte for byte by our `clean/res_build.py` (17 binaries, `clean/RES_TABLES.md`) [V earlier] |

What is still not derived from raw data by us: the sim1x rows and `ranker_v4b.pkl`, `prior_tables.pkl`, and fragnet
`sets/countsA/featB` (we refit stage A/B from the shipped counts: `train/comply/fit_fragnet.py`, stage A byte-identical,
stage B equivalent). Each has a published producer whose inputs reach `train.parquet`, COCONUT CSV lite 09-2026 and the
approved DreaMS checkpoint, so under the host rule this is covered [I]. The gaps are edits after the runs and missing
logs, i.e. the exact revision that ran is not published [C].

From-raw builder, if we want to remove the remaining [C] (compute from the author's logs; nothing was rerun):
1. Spectrum cache (`03`), split (`04`), pool (`01`, `02`, `05`, `05b` with 20 workers), bits (our `v2pool_bits.py`, 145 s):
   CPU, a few hours, dominated by `05b` fragments [I].
2. fragnet: `rec` 198 s, `sets` ~60 s, `countA` 60 s, `featB` 112 s, `fitA` 1 s, `fitB` ~60 s on 4 processes
   (`res_fragnet_*.log`, docstring "~10 min"). Compare stage files by content.
3. derivation: `priors_build.py build 30000` 457 s on 6 processes + `tables` + `res_derivation.py` (8 s) (`priors_build.log`,
   `res_derivation.log`). Compare table values, not the pickle hash.
4. Simulation: 5,350 structures, 15,701 queries, 6 shards on one RTX 5090 laptop GPU: shards started 2026-09-24 18:50, resumed
   2026-09-25 10:12, final feature build 10:42 (`v1fe_sim1x/pids.txt`, `build_sim1x_loop.log`); the logged tail rates are
   1.7-7.4 s per query per shard with six shards sharing the GPU [V logs]. Estimate on Kaggle: CUDA is required (`device='cuda'`,
   fp16 asserted); about 10-16 GPU-hours, i.e. 2-3 T4 sessions of 6 shards each or 6 parallel single-shard sessions of
   2-3 h [I]. Plus `build_feats.py` (CPU, incremental; final pass minutes) [I].
5. Fit: `train_v4_ranker.py` as in README 2.4: 193 s for the identical v4d fit on 12 threads (`after_sim1x_d2.log`) [V].
6. Acceptance: same 15,701 draws (meta columns `sid, regime, qidx`), and ranker scores compared on a held-out simulated
   set, since bit-exactness is not expected.
Cheapest closing action if the host or a reviewer asks: steps 2 and 3 (CPU, under 20 min) to replace the last
count-table dependency; the simulation only if a rerun is demanded.

## 4. PubChem tier (`ahmedberatozer/casmi26-pubchem-tier`, audit #12)

- Producer [V read]: `scripts/02c_build_pubchem.py` streams `CID-Mass.gz` (columns cid, formula, monoisotopic mass) and
  `CID-SMILES.gz` merged by CID. Filters: `150 <= mass <= 1250`; formula only C, H, N, O, P, S, F, Cl, Br, I and contains C
  (any charge suffix such as `+` breaks the formula parse, so charged formulas drop); SMILES without `.` and without an
  isotope label `\[\d+[A-Za-z]`. Then `@`, `/`, `\` are removed (bracket atoms such as `[CH]` stay), rows are sorted by
  mass (stable), and `pc_mass` (float64), `pc_off` (int64), `pc_smiles` (uint8) are written; `pc_cid` is written but not
  shipped. No standardisation, no de-duplication: stereoisomer CIDs give repeated rows [V].
- Download date: not stated in the script or the tier dataset (files created 2026-09-23 on Kaggle) [V]. The popularity
  prior's delta (`delta_meta.json`) lists 36,303 PubChem 2026-09-27 structures absent from the tier with median CID
  179,102,496, so the tier predates the 2026-09-27 release [I].
- Check on local files (`data/external/pubchem-2026-09-27/`, our re-implementation `r0/priors/tier_check.py`). The
  full build was not run: the check applies the filter in one streaming pass and keeps only masses and CIDs (no SMILES
  buffer, no sort of the strings), 309 s on one core [V]:
  - Slice CID <= 2,000,000: 1,550,711 rows kept, every mass present in the tier's `pc_mass.npy` [V].
  - Whole release: 105,915,914 rows kept locally against 105,875,489 tier rows; as float64 multisets 105,875,486 tier
    rows are matched, 3 tier rows are not reproduced, 40,428 local rows are extra. The extra rows have CIDs from
    179,079,838 (5th percentile) to 179,123,114 (95th), i.e. compounds added to PubChem after the tier's snapshot [V].
  - The popularity prior's 10,000-row tier sample: the representative CID of every sampled row passes the filter
    locally; 9,989 have the same 5-decimal mass and 8,982 the same stripped SMILES. The representative CID is the
    best-documented stereo variant (`build_annot.py`), not necessarily the row's own CID, so string differences such as
    `[CH]` versus `C` are expected [I].
- Consequence: `02c_build_pubchem.py` is the producer and is complete; the tier equals the rule applied to a PubChem
  release that ends near CID 179.08 M (between mid and late September 2026) [I]. Our 2026-09-27 files would reproduce
  it up to 3 missing and 40,428 added rows, not byte for byte. Keep the public tier (GREEN in the audit).

## 5. Runs (2026-11-05, Mac, Python 3.12.9, RDKit 2026.03.3, numpy 2.5.4, pandas 3.1.1)

Outputs and `BUILD.json` files are in
`/private/tmp/claude-501/-Users-ilkeryasincakir--claude-spares-spare-DEI85n/9b7b8d15-685c-4c17-92b4-8fdc5ca32d3d/scratchpad/yellow/<name>/`.

```
python solutions/fusion-v4n/r0/priors/v2pool_bits.py --pool data/input/datasets/ahmedberatozer/casmi26-v2-pool --out $S/v2pool_bits --workers 8
  -> fp_bits: 10226 shared 10226, byte_identical True; train_fp_sel: 275810/275810 rows, byte_identical True
python solutions/fusion-v4n/r0/priors/pop_np_lotus.py --pop $P --lotus data/external/lotus-2026-04-13/260413_frozen_metadata.csv.gz \
  --npatlas data/external/npatlas-2024_09/NPAtlas_download.tsv --knowledge <kt>/natural_products.parquet \
  --pool_meta data/input/datasets/ahmedberatozer/casmi26-v2-pool/pool_meta.parquet --out $S/pop_np_lotus --workers 6
  -> knowledge table vs raw: same keys, in_lotus/in_npatlas/n_references equal; 8 arrays: differing_rows 0, byte_identical True
python solutions/fusion-v4n/r0/priors/pop_pool_popularity.py --pop $P --pool_meta <v2-pool>/pool_meta.parquet --out $S/pop_pool_popularity
  -> 710701 rows; all six columns all_equal True
python solutions/fusion-v4n/r0/priors/pop_synonyms.py --synonyms data/external/pubchem-ftp-2026-11-05/CID-Synonym-filtered.gz --pop $P --out $S/pop_synonyms
  -> equal fraction pc 0.98634, pool 0.97041, delta_pc 0.99928, growth_pc 0.99928 (not byte-identical: snapshot 2026-11-04 vs 2026-10-18)
python solutions/fusion-v4n/r0/priors/pop_supplements.py --out $S/pop_supplements --check $P
  -> zero-row growth store loads like the pipeline; delta/growth src_mask and src_observed: nonzero 0
python solutions/fusion-v4n/r0/priors/tier_check.py --smiles data/external/pubchem-2026-09-27/CID-SMILES.gz --mass data/external/pubchem-2026-09-27/CID-Mass.gz \
  --tier_mass data/external/ahmedberatozer__casmi26-pubchem-tier/pc_mass.npy [--max_cid 2000000 | --sample $P/pubchem_tier_sample.csv] --out $S/tier_{slice,full}
  -> slice: 1550711 kept, 1550711 found in tier; full: local 105915914, tier 105875489, in both 105875486, only_local 40428, only_tier 3;
     sample: 10000 kept, same mass 9989, same stripped SMILES 8982
python solutions/fusion-v4n/tests/test_r0_priors.py   -> 9 tests ok (also under pytest: 9 passed)
```
`$P` = `data/external/dmitriigluzdov__casmi26-pubchem-popularity-prior`.

## 6. Producer fields for `manifest.r0a.json` (for the manifest owner; not edited here)

`origin` stays `author-code` unless stated; "ours" means our script reproduces the published file and can replace it.

| Artifact id | `producer.code` | `inputs` | Note / action |
|---|---|---|---|
| `#11-pool-fp-bits` | `ahmedberatozer/casmi26-training-code: scripts/01_build_train_structs.py -> scripts/04_make_split.py l.46-48 (casmi/structs.py select_bits, lo 0.005, hi 0.995, sample 200000, seed 0)`; verified by `solutions/fusion-v4n/r0/priors/v2pool_bits.py` (byte-identical) | `train.parquet` (competition) | the current producer string names the v2-pool dataset, which has no scripts; point it at the training-code dataset |
| `#11-pool-train-fp-sel` | `ahmedberatozer/casmi26-training-code: scripts/01_build_train_structs.py -> scripts/09_predict.py build_train_fp_packed`; verified by `r0/priors/v2pool_bits.py` (byte-identical) | `train.parquet`, `fp_bits.npy` | as above |
| `#11-pool-pool-meta`, `-pool-fp`, `-pool-frag-off`, `-pool-frag-mass`, `-train-structs` | `ahmedberatozer/casmi26-training-code: scripts/01_build_train_structs.py, 02_build_coconut.py, 05_build_pool.py, 05b_build_frags.py` | `train.parquet`, COCONUT CSV lite 09-2026 | replace the dataset name `ahmedberatozer/casmi26-v2-pool` in `producer.code` by `ahmedberatozer/casmi26-training-code` |
| `#12-tier-pc-mass`, `-pc-off`, `-pc-smiles` | `ahmedberatozer/casmi26-training-code: scripts/02c_build_pubchem.py` | PubChem Compound Extras `CID-SMILES.gz`, `CID-Mass.gz`, release before 2026-09-23 (not recorded) | check: `r0/priors/tier_check.py` (section 4) |
| `#13-pop-pc-lsid`, `-pc-lpmid` | `dmitriigluzdov/casmi26-pubchem-popularity-prior: scripts/build_pop.py (cid, smiles, tier, rdk)` | PubChem Extras 2026-09-27: CID-SMILES, CID-SID, CID-PMID, CID-InChI-Key; tier `pc_off/pc_smiles` | complete |
| `#13-pop-pc-src-mask` | `...: scripts/download_sources.py -> build_sources.py index -> make_source_groups.py -> build_sources.py cids arrays` | Source-Names, SID-Map.gz, CID-SID.gz (2026-09-27), source table 2026-10-16; `pc_cid` from `build_annot.py` | complete; bit 1 includes NIST MSDC (section 1.5) |
| `#13-pop-pc-np` | `solutions/fusion-v4n/r0/priors/pop_np_lotus.py` (byte-identical; the dataset's `build_annot.py` made only the pre-refresh version) | LOTUS 260413_frozen_metadata.csv.gz (Zenodo 19360665, md5 b17048b3b77daae9ab1e480b6591aabd), NPAtlas_download.tsv v2024_09 (md5 10fd08163f5cda420e104dc21246db4f), v2 `pool_meta.parquet`, `pc_ik14.npy`, `pc_cid.npy` | origin can stay `author-code` with `verified_by` our script, or become `ours` if we re-host |
| `#13-pop-pc-lotus-refs` | `solutions/fusion-v4n/r0/priors/pop_np_lotus.py` (byte-identical) | as `pc-np` | replaces "tier alignment producer not found" |
| `#13-pop-pc-lsynonyms` | `solutions/fusion-v4n/r0/priors/pop_synonyms.py` (rule; 98.6 % rows equal with 2026-11-04) | PubChem `CID-Synonym-filtered.gz` 2026-10-18 (md5 d78a86fea4e567d9d53f1514e0418722, no longer served), `pc_cid.npy` | note the snapshot drift |
| `#13-pop-aligned-public-priors` | code file (helper), not a table | - | `producer.code` should say "code; sha pinned in frozen cell 26" |
| `#13-pop-delta-pc-{mass,off,smiles,lsid,lpmid}` | `...: scripts/pubchem_gap.py -> scripts/build_delta.py` | PubChem Extras 2026-09-27 | complete |
| `#13-pop-delta-pc-np`, `-delta-pc-lotus-refs` | `r0/priors/pop_np_lotus.py` (byte-identical) | as `pc-np`, `delta_pc_ik14.npy` | |
| `#13-pop-delta-pc-lsynonyms` | `r0/priors/pop_synonyms.py` (99.93 % equal) | as `pc-lsynonyms`, `delta_pc_cid.npy` | |
| `#13-pop-delta-pc-src-mask`, `-delta-pc-src-observed` | constant zeros (`r0/priors/pop_supplements.py --check`: nonzero 0) | none | |
| `#13-pop-growth-pc-*` (10 ids) | none; neutralise | - | either the cell 26 + cell 34 patch of section 1.4 (then these entries become `role: unused` or are dropped), or our zero-row store `r0/priors/pop_supplements.py` in an own copy of the prior |
| `#13-pop-pool-lsid`, `-pool-lpmid` | `...: scripts/build_pop.py pool` | CID-InChI-Key, CID-SID, CID-PMID 2026-09-27, v2 `pool_meta.parquet` | complete |
| `#13-pop-pool-popularity` | `...: scripts/make_preview.py -> build_sources.py previews`; the six read columns verified by `r0/priors/pop_pool_popularity.py` (all equal) | pool arrays | `src_spectral_library` includes NIST MSDC: set `SPEC_W=0.0` (section 1.5) |
| `#9-ranker-v4b` | `ahmedberatozer/casmi26-training-code: fe_v4/launch_sim1x.sh -> fe_v4/simulate_v1ctx.py (seed 21, 6 shards) -> fe_v4/build_sim1x_loop.sh (build_feats.py) -> fe_v4/train_v4_ranker.py (README 2.3 command)` | spectrum cache (`scripts/03`), `split.parquet` (`scripts/04`), v2 pool, FPNet A/B, fe_D | gaps: scripts edited after the run, no fit log (section 3) |
| `#10-res-derivation` | `...: class3_v2/priors_build.py build 30000 + tables -> fe_v4/res_derivation.py` | v2 `pool_meta.parquet`, `split.parquet` | `priors.py` edited after the build |
| `#10-res-fragnet` | `...: fe_v4/res_fragnet.py --step rec, sets --nspec 32000 --seed 0, countA, featB, fitA, fitB` | pool, spectrum cache, `split.parquet`, `res/frag2/pool_f1_*`, `pool_frag_*` | stage A/B also refit by `train/comply/fit_fragnet.py` from shipped counts |
| `#10-res-analog_struct`, `#10-res-frag2` | `...: fe_v4/res_analog_struct.py`, `fe_v4/res_frag2.py`; reproduced byte for byte by `solutions/fusion-v4n/clean/res_build.py` | pool + train SMILES | |

Builder constants (not manifest fields): frozen cell 26 `SRC_BONUS = 0` (or `SRC_BITS = 0`) and outer `SPEC_W = 0.0` to
drop the NIST-bearing bit; the growth patch of section 1.4.

## 7. Not verified

- That Kaggle's numpy maps zero-row `.npy` files with `mmap_mode='r'` as numpy 2.5.4 does (only relevant to the zero-row
  store route).
- The PubChem release the tier was built from (only bounded, section 4); `pc_lsid`/`pc_lpmid`/`pc_src_mask` were not
  rebuilt (their 2026-09-27 CID-SID and SID-Map inputs are no longer served; the scripts were read, not run).
- Any of the [C] statements about the ranker, derivation and fragnet runs; nothing of #9/#10 was rerun.
- Whether the host treats a NIST MSDC depositor flag in PubChem metadata as NIST-derived data.

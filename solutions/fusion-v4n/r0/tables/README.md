<!-- index: reproducible builders of the three engine-2 candidate tables and their 6,930-bit fingerprint list; commands, inputs, licences, verification -->
# r0/tables: engine-2 candidate tables, rebuilt

Engine 2 (`casmi_engine.build_pool`, frozen MIDX cell 32) reads three candidate tables by file name. These scripts rebuild
all three, plus the bit list that defines their columns, from published sources with stated rules. Outputs go to
`data/r0/<folder>/`. The folder names are the ones the engine's `find` calls resolve. Each folder gets a `BUILD.json`
(command, git commit, input and output sha256, counts, rules, versions) and a `VERIFY.json` (comparison with the public
original).

## Schema the loader assumes (from `nb/embed/eng/casmi_engine.py` and the MIDX frozen copy)
| folder (found by) | files | content |
|---|---|---|
| `coconut-casmi26-candidates` (`find('coco_fp.npy')`, the shortest glob hit) | `coco_fp.npy` uint8[N, 867]; `coco_mass.npy` float64[N]; `coco_meta.pkl` dict `keys`, `smiles` (object arrays), `nbits`; `fp_bits.npy` int64[6930] | `eng_runner` forces `fp_bits.npy` to come from this folder. `_fp_init` uses it to fingerprint training structures, so every table has to use the same bits |
| `casmi-chebi-lmsd-structures` (`find('casmi-chebi-lmsd-structures/bio_fp.npy')`) | `bio_fp.npy`, `bio_mass.npy`, `bio_meta.pkl` (`keys`, `smiles`, lists) | rows whose key is already in the COCONUT table are dropped at load |
| `casmi26-pubchemlite-cc0-candidate-fingerprints` (same pattern) | `pubchemlite_fp.npy`, `pubchemlite_mass.npy`, `pubchemlite_meta.pkl` (`keys`, `smiles`) | dropped at load if its key is in COCONUT or bio; any failure skips the table (`try`) |

Invariants: fingerprints are `np.packbits` of the selected bits, MSB first, and `pool_fps` keeps `[:, :6930]`, so the
list must have 6,930 bits. Masses must be finite (non-finite rows are cut when the pool is mass-sorted, and the tables
themselves need not be sorted). Keys are the first block of the **standard** InChIKey, not tautomer-canonical:
`train.parquet` `inchikey14` is mapped onto them (`row_p`), and training structures with keys not in the tables are
appended. Submission keys are recomputed with `canon_key`. RDKit 2026.03.3 throughout (`common.check_rdkit`).

## Commands (in this order; the bio and PubChemLite builds exclude the keys of our COCONUT table)
```bash
python solutions/fusion-v4n/r0/tables/select_bits.py         # fp_bits.npy                      60 s
python solutions/fusion-v4n/r0/tables/build_coco.py          # coconut-casmi26-candidates/     234 s
python solutions/fusion-v4n/r0/tables/build_bio.py           # casmi-chebi-lmsd-structures/     91 s
python solutions/fusion-v4n/r0/tables/build_pubchemlite.py   # casmi26-pubchemlite-cc0-...      94 s
python solutions/fusion-v4n/r0/tables/verify.py {coco,bio,pcl}
```
The times are wall clock on a 12-core Apple Silicon laptop with 16 GB RAM (`--workers` defaults to all cores). Every script
takes `--out` and its input paths as arguments. Defaults resolve through `tools/paths.py` (`$CASMI_DATA`). A rebuild
with a different worker count is byte-identical (checked on bio).

## Inputs
| input | version / date | sha256 | licence |
|---|---|---|---|
| `data/raw/train.parquet` (competition) | as downloaded 2026-09-15 | `9423f90e…41bcd98` | competition rules (used only for bits and key exclusion) |
| COCONUT `coconut_csv_lite-09-2026.zip` | 09-2026 release, downloaded 2026-09-30 | `75ca12f5…ae09614e` | CC0 (COCONUT) |
| ChEBI `chebi.sdf.gz` | release 255 (2026-09-09) | `9e180253…6ab3451` | CC BY 4.0 |
| LIPID MAPS `LMSD.sdf.zip` | 2026-09-30 (LMSD keeps no archive) | `92e5f92c…b6ab24e` | CC BY 4.0 |
| PubChemLite `PubChemLite_exposomics_20260828.csv` | 3.2.0, Zenodo record 22143400, downloaded 2026-11-05 | `ca8b8904…3ff7b1ce` | **CC BY 4.0** (Zenodo; the Kaggle copies say CC0) |

The featurizer `common.fp_and_mass` reimplements `casmi_engine.fp_and_mass` (prvsiyan's public notebook code, Apache-2.0).
The test checks that the two are bit-identical.

## Results against the public originals (VERIFY.json)
- **`fp_bits.npy`**: the rule reproduces the public file byte for byte (sha256 `a61e372f…3013`). Rule: frequency in
  [0.005, 0.995] over all 275,810 unique training structures. The margin is one structure: the cut is at 1,379.05,
  the rarest kept bit is in 1,380 structures, and the most common dropped bit is in 1,379.
- **COCONUT**: 435,990 rows here, 436,389 public. All our keys are public keys. The 399 public-only keys are 383 that
  COCONUT 09-2026 no longer contains, 4 that it now holds only as charged records, and 12 held only as isotope-labelled
  records (our extra rule).
  - **Fingerprints** are identical on 432,479 of the 435,990 shared rows. On 3,381 of the 3,511 that differ, the public
    table stands for the same key with another record or SMILES (stereo, kekulé versus aromatic, isotopologue). Its
    fingerprint is what `fp_and_mass` gives for its own SMILES. The other 130 public fingerprints cannot be reproduced
    from their own SMILES with RDKit 2026.03.3, which points to an older RDKit.
  - **Masses** agree within 1e-6 except 8 rows, where the public table picked an isotope-labelled record.
- **ChEBI + LMSD**: 98,458 rows here, 98,433 public, 98,432 shared.
  - **Fingerprints and masses** are identical on all shared rows. SMILES are identical on 98,430 of them.
  - **The 26 extra keys** are in the public COCONUT table but not in ours, a COCONUT-version effect on the exclusion.
  - **The 1 missing key** (CHEBI:146147): Uncharger leaves a ring that cannot be kekulized, its SMILES does not parse
    again, and we drop it. The public build kept a kekulé form. This is unexplained.
- **PubChemLite**: 385,803 rows here, 385,760 public, 385,753 shared.
  - **Fingerprints and SMILES** are identical on all shared rows. Masses agree within 5e-7, because the public table
    rounds them to 6 decimals.
  - **Extra rows**: 40 keys in the public COCONUT table but not ours, plus 4 rows (I2, HI, HIO, CH3I) that the
    intermediate CSV `cosmicbe/casmi26-pubchemlite` dropped without a stated rule.
  - **Key swaps**: 6 inorganic or hypervalent rows carry another key, and 1 more merges with an existing key, because
    RDKit's InChIKey differs from PubChem's `FirstBlock` for these 7 rows.

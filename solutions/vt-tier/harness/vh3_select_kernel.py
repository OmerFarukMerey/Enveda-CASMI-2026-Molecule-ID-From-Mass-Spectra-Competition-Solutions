"""vh3 H3 pick, Kaggle script kernel body (build_vh3.py --selection-kernel prepends vh3_select_h3.py and fills the two JSON placeholders).

Reads the competition's train.parquet and engine 2's mass tables and calls vh3_select_h3.run_pick on the local shortlist; writes
/kaggle/working/h3_pick.json: keys, exact masses, metric keys, per-molecule meta (src, parents, nbr_sim), the train twins of the H3
structures and the number of train rows the complete hold-out removes (vh2's 300 + H3 + all twins).
"""
import glob as _g
import numpy as _np
import pyarrow.parquet as _pq

SHORTLIST = json.loads(r'''__SHORTLIST_JSON__''')
VH2 = json.loads(r'''__VH2_SEL_JSON__''')
_first = lambda pat, key=len: sorted(_g.glob('/kaggle/input/**/' + pat, recursive=True), key=key)[0]
_tr = _pq.read_table(_first('train.parquet', key=lambda p: ('mass-spectra' not in p.lower(), len(p))),
                     columns=['inchikey14', 'instrument_type', 'adduct', 'collision_energy_ev', 'num_peaks', 'precursor_mz', 'ingest_lib']).to_pandas()
_e2 = _np.sort(_np.concatenate([_np.load(_first(n)) for n in ('coco_mass.npy', 'bio_mass.npy', 'pubchemlite_mass.npy')]))
_out = run_pick(SHORTLIST['rows'], VH2, _tr, _e2[_np.isfinite(_e2)])
open('/kaggle/working/h3_pick.json', 'w').write(json.dumps(_out, separators=(',', ':')))
print('H3 pick', json.dumps(_out['stats']), flush=True)

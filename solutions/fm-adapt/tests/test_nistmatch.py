"""GNPS-NIST14-MATCHES matching on synthetic spectra: mode, precursor window, top-peak m/z tolerance, peak counts."""
import numpy as np
from fmadapt import nistmatch
from isoranker.spectra import preprocess

MZ = [80.05, 95.1, 110.2, 121.3, 140.4, 152.5, 166.6, 180.7, 199.8, 210.9]
IT = [5.0, 100.0, 40.0, 30.0, 60.0, 20.0, 15.0, 80.0, 10.0, 50.0]


def mgf_entry(precursor, mode='Positive', mz=MZ, it=IT):
    peaks = '\n'.join(f'{m}\t{i}' for m, i in zip(mz, it))
    return f'BEGIN IONS\nTITLE=x\nPEPMASS={precursor}\nIONMODE={mode}\nNAME=a=b\n{peaks}\nEND IONS\n'


class Store:
    """PeakStore stand-in: row i -> preprocessed (mz, it)."""

    def __init__(self, spectra):
        self.spectra = spectra

    def get(self, i):
        return self.spectra[i]


def index_of(*entries):
    return nistmatch.LibraryIndex(nistmatch.parse_mgf(''.join(entries).splitlines()))


def cleaned(precursor, mz=MZ, it=IT):
    return preprocess(mz, it, precursor)


def test_parse_mgf_reads_mode_precursor_and_peaks():
    lib = nistmatch.parse_mgf((mgf_entry(250.1) + '\n' + mgf_entry(300.2, 'Positive-20eV') +
                               mgf_entry(310.0, 'Negative') + mgf_entry(320.0, 'N/A')).splitlines())
    assert [s['mode'] for s in lib] == [1, 1, 0, None]
    assert lib[0]['precursor'] == 250.1
    assert np.allclose(lib[0]['mz'], MZ) and np.allclose(lib[0]['it'], IT)


def test_identical_spectrum_matches_and_mode_must_agree():
    index = index_of(mgf_entry(250.1))
    mz, it = cleaned(250.1)
    assert index.matches(1, 250.1, mz, it)
    assert not index.matches(0, 250.1, mz, it)


def test_precursor_window_includes_rounding_boundary():
    index = index_of(mgf_entry(250.46))
    mz, it = cleaned(250.46)
    assert index.matches(1, 250.55, mz, it)       # rounds to 251, library bin 250
    assert not index.matches(1, 250.58, mz, it)   # 0.12 Da away


def test_top_peak_shift_beyond_tolerance_breaks_match():
    index = index_of(mgf_entry(250.1))
    shifted = list(MZ)
    shifted[1] += 0.02                             # 95.1 is the most intense peak
    assert not index.matches(1, 250.1, *cleaned(250.1, shifted))
    shifted[1] = MZ[1] + 0.008
    assert index.matches(1, 250.1, *cleaned(250.1, shifted))


def test_low_peaks_are_ignored_but_peak_count_must_agree():
    index = index_of(mgf_entry(250.1))
    moved = list(MZ)
    moved[0] = 82.0                                # 80.05 is outside the top 8 by intensity
    assert index.matches(1, 250.1, *cleaned(250.1, moved))
    assert not index.matches(1, 250.1, *cleaned(250.1, MZ + [230.0], IT + [3.0]))
    assert not index.matches(1, 250.1, *cleaned(250.1, MZ[:-1], IT[:-1]))


def test_match_rows_returns_sorted_matching_rows():
    index = index_of(mgf_entry(250.1), mgf_entry(400.3, 'Negative'))
    store = Store({0: cleaned(400.3), 1: cleaned(250.1), 2: cleaned(250.1), 3: cleaned(600.0)})
    hits = nistmatch.match_rows(index, [3, 2, 1, 0], [1, 1, 0, 0], [600.0, 250.12, 250.1, 400.3], store)
    assert hits.dtype == np.int64
    assert hits.tolist() == [0, 2]

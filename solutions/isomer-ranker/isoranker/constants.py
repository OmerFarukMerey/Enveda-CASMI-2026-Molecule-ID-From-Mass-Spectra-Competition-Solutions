"""Constants shared by every isoranker module: test adducts, instrument families, peak preprocessing, fingerprint layout."""

# The ten adducts of the hidden test set (competition data page). Order defines the adduct embedding index.
TEST_ADDUCTS = (
    '[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
    '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-',
)
ADDUCT_INDEX = {a: i for i, a in enumerate(TEST_ADDUCTS)}

# Instrument families; the hidden test is always timsTOF (0).
INSTR_TIMSTOF, INSTR_ORBITRAP, INSTR_QTOF, INSTR_OTHER = 0, 1, 2, 3
TIMSTOF_LIBS = ('enveda-180', 'enveda-np-examples')

# Row cleaning.
MAX_ABS_PRECURSOR_PPM = 20.0
MIN_PEAKS = 3

# Peak preprocessing (applied identically to train and test spectra).
PEAK_ABOVE_PRECURSOR_DA = 1.5
PEAK_REL_FLOOR = 0.002
MAX_PEAKS = 128

# Molecule fingerprint layout: Morgan r2 2048 + Morgan r3 2048 + MACCS 167 = 4263 bits, packed to 533 bytes.
FP_MORGAN_BITS = 2048
FP_MACCS_BITS = 167
FP_BITS = 2 * FP_MORGAN_BITS + FP_MACCS_BITS
FP_BYTES = (FP_BITS + 7) // 8

SEED = 2026

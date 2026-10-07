"""Contract constants shared by export, labelling and scoring. Owned by the main loop; lanes import, never redefine."""

# The 10 competition test adducts (isoranker naming) -> ms-pred / GLACIER adduct vocabulary (chem_utils.py:195-226).
ADDUCT_TO_MSP = {
    '[M+H]+': '[M+H]+',
    '[M+NH4]+': '[M+NH4]+',
    '[M-H2O+H]+': '[M-H2O+H]+',
    '[M-2H2O+H]+': '[M-H4O2+H]+',
    '[M+Na]+': '[M+Na]+',
    '[M+K]+': '[M+K]+',
    '[M-H]-': '[M-H]-',
    '[M-H2O-H]-': '[M-H2O-H]-',
    '[M+CH2O2-H]-': '[M+CHO2]-',
    '[M+Cl]-': '[M+Cl]-',
}

# isoranker instrument codes (isoranker/constants.py: 0 timsTOF, 1 Orbitrap, 2 QTOF, 3 other) -> GLACIER instrument
# vocabulary (Orbitrap, QTOF, IT-FT, Unknown). timsTOF is physically a Q-TOF; the team's runner maps it the same way.
INSTR_TO_MSP = {0: 'QTOF', 1: 'Orbitrap', 2: 'QTOF', 3: 'Unknown'}

# ms-pred pin and the official MassSpecGym GLACIER checkpoint (Dropbox GLACIER_checkpoint.zip -> best.ckpt).
MSPRED_COMMIT = '708148c2a8eb'
GLACIER_ZIP_SHA256 = '7e0fa24a19163513fe7cbeea3bf51a48cdd33bf2dbe8ac7a0457cbbf28d1258b'

# Similarity used to score a predicted spectrum against a query spectrum.
SIM_TOL_DA = 0.01
SIM_TOL_PPM = 20.0

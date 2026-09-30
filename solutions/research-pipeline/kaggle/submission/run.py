"""Kaggle submission entry point (internet disabled).

Installs the pinned RDKit wheel from the private wheels dataset, locates the
competition files, the candidate pool, the analog index and the code dataset
under /kaggle/input, unpacks the code and runs scripts/predict.py to write
/kaggle/working/submission.csv. Kaggle replaces test.parquet with the hidden
test set when the notebook is rerun for scoring.
"""

from pathlib import Path
import subprocess
import sys
import zipfile

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def find(pattern: str) -> Path:
    matches = sorted(INPUT.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one match for {pattern}, found {matches}")
    return matches[0]


wheel = find("**/rdkit-2026.3.3-*.whl")
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wheel.parent), "rdkit==2026.3.3"],
    check=True,
)

test = find("**/enveda-CASMI26-molecule-id-mass-spectra/test.parquet")
train = test.with_name("train.parquet")
pool = find("**/pool.parquet")
analog_index = find("**/fragments.npz").parent

archives = sorted(INPUT.glob("**/casmi_code.zip"))
if archives:
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(WORK / "code")
    predict = WORK / "code" / "scripts" / "predict.py"
else:  # Kaggle may unpack uploaded archives into a directory
    predict = find("**/scripts/predict.py")

print({"test": str(test), "train": str(train), "pool": str(pool), "analog_index": str(analog_index),
       "predict": str(predict)}, flush=True)
subprocess.run(
    [sys.executable, str(predict), "--test", str(test), "--train", str(train), "--pool", str(pool),
     "--analog-index", str(analog_index), "--output", str(WORK / "submission.csv")],
    check=True,
)

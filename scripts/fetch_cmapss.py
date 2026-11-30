"""Downloads NASA's C-MAPSS turbofan dataset and builds the sample files Aegis uses.

    uv run python scripts/fetch_cmapss.py

Outputs (all derived from NASA's FD001 subset: one operating condition, one fault mode):

* data/samples/fleet_snapshot.csv   The default dataset for runs: the first 20 engines of the
                                    FD001 *test* set. Each history stops some time before the
                                    engine would fail, like a fleet that is still in service.
* data/eval/fleet_snapshot_rul.csv  NASA's true remaining useful life (RUL) for those engines.
                                    The agents never see it; the evaluation scores against it.
* data/samples/fd001_train_5engines.csv  Engines 1-5 of the *training* set (run to failure),
                                    used by the offline tests.

The archive is checked against a SHA-256 before anything is extracted.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# NASA Prognostics Center of Excellence data mirror. The download is a zip that contains
# CMAPSSData.zip; the hash below is of that inner archive (the same file data.nasa.gov served).
DOWNLOAD_URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
INNER_NAME = "6. Turbofan Engine Degradation Simulation Data Set/CMAPSSData.zip"
EXPECTED_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"

FLEET_SIZE = 20

COLUMN_NAMES = [
    "unit_number",
    "time_cycles",
    "setting_1",
    "setting_2",
    "setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]


def _cmapss_archive(raw_dir: Path) -> bytes:
    """Returns the verified bytes of CMAPSSData.zip, downloading it once into raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    inner_path = raw_dir / "CMAPSSData.zip"
    if not inner_path.exists():
        outer_path = raw_dir / "turbofan.zip"
        if not outer_path.exists():
            print(f"Downloading {DOWNLOAD_URL} ...")
            req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "aegis-dataset-fetcher"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                outer_path.write_bytes(resp.read())
        with zipfile.ZipFile(outer_path) as outer:
            inner_path.write_bytes(outer.read(INNER_NAME))

    data = inner_path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != EXPECTED_SHA256:
        raise ValueError(f"Checksum mismatch for {inner_path}: expected {EXPECTED_SHA256}, got {actual}")
    print("Checksum verified.")
    return data


def _read_table(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(archive.read(name).decode("utf-8")), sep=r"\s+", header=None)
    df = df.iloc[:, : len(COLUMN_NAMES)]  # trailing spaces create empty columns
    df.columns = COLUMN_NAMES
    df["unit_number"] = df["unit_number"].astype(int)
    df["time_cycles"] = df["time_cycles"].astype(int)
    return df


def build_samples(raw_dir: Path = REPO_ROOT / "data" / "raw" / "cmapss") -> None:
    data = _cmapss_archive(raw_dir)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        test = _read_table(z, "test_FD001.txt")
        train = _read_table(z, "train_FD001.txt")
        rul = [int(x) for x in z.read("RUL_FD001.txt").decode("utf-8").split()]

    # The first N engines, not a hand-picked set, so the sample is not curated to an answer.
    fleet = test[test["unit_number"] <= FLEET_SIZE].copy()
    truth = pd.DataFrame(
        {
            "unit_number": range(1, FLEET_SIZE + 1),
            "last_cycle": [int(fleet.loc[fleet.unit_number == u, "time_cycles"].max()) for u in range(1, FLEET_SIZE + 1)],
            "true_rul": rul[:FLEET_SIZE],
        }
    )

    samples = REPO_ROOT / "data" / "samples"
    evals = REPO_ROOT / "data" / "eval"
    samples.mkdir(parents=True, exist_ok=True)
    evals.mkdir(parents=True, exist_ok=True)

    fleet.to_csv(samples / "fleet_snapshot.csv", index=False)
    truth.to_csv(evals / "fleet_snapshot_rul.csv", index=False)
    train[train["unit_number"] <= 5].to_csv(samples / "fd001_train_5engines.csv", index=False)

    print(f"fleet_snapshot.csv: {len(fleet)} rows, {fleet.unit_number.nunique()} engines")
    print(f"fleet_snapshot_rul.csv: true RUL for engines 1-{FLEET_SIZE}")
    print(f"fd001_train_5engines.csv: {int((train.unit_number <= 5).sum())} rows")


if __name__ == "__main__":
    build_samples()

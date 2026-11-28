"""Loading and describing the dataset a run analyses."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from aegis.config import Settings, get_settings


class DatasetError(ValueError):
    """The uploaded dataset is missing, too large or not a readable CSV."""


@dataclass(frozen=True)
class Dataset:
    name: str
    frame: pd.DataFrame
    is_sample: bool = False
    description: str = ""
    columns: List[str] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return int(len(self.frame))

    def prompt_summary(self) -> str:
        """What agents are told about the data: shape and columns, never the rows."""
        text = (
            f"A dataset named '{self.name}' is loaded as SQL table `dataset` "
            f"({self.row_count} rows; columns: {', '.join(self.columns)[:2000]}). "
            "Its rows are not included in this prompt: use the tools to read them."
        )
        if self.description:
            text += f"\nAbout this dataset: {self.description}"
        return text

    def info(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_sample": self.is_sample,
            "row_count": self.row_count,
            "columns": list(self.columns),
            "description": self.description,
        }


def sanitize_columns(columns: List[Any]) -> List[str]:
    """Lower-case, SQL-friendly, unique column names."""
    seen: Dict[str, int] = {}
    new_cols: List[str] = []
    for c in columns:
        clean = re.sub(r"[^a-zA-Z0-9_]+", "_", str(c).strip().lower()).strip("_")
        if not clean:
            clean = "col"
        if clean[0].isdigit():
            clean = f"c_{clean}"
        if clean in seen:
            seen[clean] += 1
            new_cols.append(f"{clean}_{seen[clean]}")
        else:
            seen[clean] = 0
            new_cols.append(clean)
    return new_cols


def load_csv_bytes(raw: bytes, name: str, settings: Optional[Settings] = None) -> Dataset:
    """Parses an uploaded CSV and enforces the size limits. Raises DatasetError."""
    cfg = settings or get_settings()
    if not raw:
        raise DatasetError("The uploaded file is empty.")
    if len(raw) > cfg.dataset_max_bytes:
        raise DatasetError(
            f"The file is {len(raw):,} bytes; the limit is {cfg.dataset_max_bytes:,} bytes."
        )
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # pandas raises many types for malformed input
        raise DatasetError(f"Could not read the file as CSV: {exc}") from exc
    if df.empty or len(df.columns) == 0:
        raise DatasetError("The CSV has no rows.")
    if len(df) > cfg.dataset_max_rows:
        raise DatasetError(f"The CSV has {len(df):,} rows; the limit is {cfg.dataset_max_rows:,}.")
    if len(df.columns) > cfg.dataset_max_cols:
        raise DatasetError(f"The CSV has {len(df.columns)} columns; the limit is {cfg.dataset_max_cols}.")

    df.columns = sanitize_columns(list(df.columns))
    safe_name = Path(name or "upload.csv").name[:120] or "upload.csv"
    return Dataset(name=safe_name, frame=df, columns=list(df.columns))


def _sample_description(path: Path) -> str:
    """Optional one-paragraph description stored next to the sample CSV."""
    note = path.with_suffix(".md")
    if note.is_file():
        return " ".join(note.read_text(encoding="utf-8").split())[:1500]
    return ""


@lru_cache(maxsize=4)
def _load_sample_cached(path_str: str, mtime: float) -> Dataset:
    path = Path(path_str)
    df = pd.read_csv(path)
    df.columns = sanitize_columns(list(df.columns))
    return Dataset(
        name=path.name,
        frame=df,
        is_sample=True,
        description=_sample_description(path),
        columns=list(df.columns),
    )


def load_sample_dataset(settings: Optional[Settings] = None) -> Optional[Dataset]:
    """The bundled sample dataset, or None when the file is not there."""
    cfg = settings or get_settings()
    path = Path(cfg.sample_dataset)
    if not path.is_file():
        return None
    return _load_sample_cached(str(path.resolve()), path.stat().st_mtime)


def varying_columns(dataset: Dataset, exclude: tuple = ("unit_number", "time_cycles")) -> List[str]:
    """Numeric columns that actually change; constant columns carry no information."""
    df = dataset.frame
    out: List[str] = []
    for col in df.columns:
        if col in exclude or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if float(df[col].std(ddof=0) or 0.0) > 1e-3:
            out.append(str(col))
    return out


def unit_series(dataset: Dataset, column: str, points: int = 40, window: int = 9) -> Optional[Dict[str, Any]]:
    """Each unit's history of one column, smoothed and thinned for a small chart.

    `trend` is the mean of the last k readings minus the mean of the first k, with
    k = min(15, a third of the history). Returns None unless the data has unit_number and
    time_cycles columns. Raises DatasetError for a column that is missing or not numeric.
    """
    df = dataset.frame
    if "unit_number" not in df.columns or "time_cycles" not in df.columns:
        return None
    if column not in df.columns or not pd.api.types.is_numeric_dtype(df[column]):
        raise DatasetError(f"'{column}' is not a numeric column of this dataset.")
    units: List[Dict[str, Any]] = []
    lo, hi = float("inf"), float("-inf")
    for unit, group in df.groupby("unit_number"):
        group = group.sort_values("time_cycles")
        raw = group[column].astype(float).to_numpy()
        smooth = group[column].astype(float).rolling(window, min_periods=1, center=True).mean().to_numpy()
        cycles = group["time_cycles"].to_numpy()
        n = len(cycles)
        m = min(points, n)
        idx = sorted({round(i * (n - 1) / max(m - 1, 1)) for i in range(m)})  # always keeps first and last
        k = max(1, min(15, n // 3))
        lo, hi = min(lo, float(smooth.min())), max(hi, float(smooth.max()))
        units.append(
            {
                "unit_number": int(unit),
                "last_cycle": int(cycles[-1]),
                "latest": round(float(raw[-1]), 6),
                "trend": round(float(raw[-k:].mean() - raw[:k].mean()), 6),
                "points": [[int(cycles[i]), round(float(smooth[i]), 6)] for i in idx],
            }
        )
    return {"column": column, "min": round(lo, 6), "max": round(hi, 6), "window": window, "units": units}


def unit_overview(dataset: Dataset, max_units: int = 200) -> Optional[List[Dict[str, Any]]]:
    """Per-unit row counts and last cycle for fleet-style data (unit_number + time_cycles)."""
    df = dataset.frame
    if "unit_number" not in df.columns or "time_cycles" not in df.columns:
        return None
    grouped = df.groupby("unit_number")["time_cycles"].agg(["count", "max"]).reset_index()
    rows = grouped.sort_values("unit_number").head(max_units)
    return [
        {"unit_number": int(r.unit_number), "rows": int(r["count"]), "last_cycle": int(r["max"])}
        for _, r in rows.iterrows()
    ]

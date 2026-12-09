"""
Provider abstractions and data-provenance metadata.

Every series the app touches is wrapped in a `SeriesResult` that carries
source, identifier, retrieval timestamp, frequency, units, status and the
list of transformations applied. The UI shows this metadata next to the data
so cached or historical values are never presented as real-time.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Callable, TypeVar

import pandas as pd

from ..utils.logging_config import get_logger

log = get_logger(__name__)
T = TypeVar("T")


class DataStatus(str, Enum):
    LATEST = "Latest available"      # freshly downloaded end-of-day observation
    HISTORICAL = "Historical"        # freshly downloaded, analysis window ends in the past
    CACHED = "Cached"                # served from disk/memory cache
    SIMULATED = "Simulated"          # synthetic data (notebook reproduction only)
    FAILED = "Unavailable"           # provider failed, no data


class ProviderError(RuntimeError):
    """Raised when a provider cannot deliver usable data."""


@dataclass
class SeriesMeta:
    source: str
    identifier: str
    name: str
    frequency: str
    units: str
    status: DataStatus
    retrieved_at: str
    first_obs: str | None = None
    last_obs: str | None = None
    n_obs: int = 0
    transformations: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        d["transformations"] = "; ".join(self.transformations)
        return d


@dataclass
class SeriesResult:
    data: pd.Series | pd.DataFrame
    meta: SeriesMeta


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def with_retry(fn: Callable[[], T], name: str, retries: int = 3, backoff: float = 1.5) -> T:
    """Call `fn` with exponential backoff. Re-raises the last exception as ProviderError."""
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - providers raise many exception types
            last = exc
            log.warning("%s attempt %d/%d failed: %s", name, attempt, retries, type(exc).__name__)
            if attempt < retries:
                time.sleep(backoff ** attempt)
    raise ProviderError(f"{name} failed after {retries} attempts: {type(last).__name__}: {last}")


def status_for(last_obs: pd.Timestamp | None, requested_end: pd.Timestamp | None) -> DataStatus:
    """A fresh download is 'Latest available' if it reaches (close to) today, else 'Historical'."""
    if last_obs is None:
        return DataStatus.FAILED
    today = pd.Timestamp.today().normalize()
    if requested_end is not None and requested_end < today - pd.Timedelta(days=7):
        return DataStatus.HISTORICAL
    return DataStatus.LATEST

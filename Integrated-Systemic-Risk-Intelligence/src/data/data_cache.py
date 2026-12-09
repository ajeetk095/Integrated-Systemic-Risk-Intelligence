"""
Small disk cache (parquet + JSON metadata) with a time-to-live.

Streamlit Community Cloud has an ephemeral filesystem, so this cache only
avoids repeated downloads within a container's lifetime; `st.cache_data` in
the service layer handles in-memory reuse across reruns.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from ..utils.config import CACHE_DIR
from ..utils.logging_config import get_logger

log = get_logger(__name__)


def _key(*parts) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


class DiskCache:
    def __init__(self, root: Path | str = CACHE_DIR, ttl_hours: float = 12.0):
        self.root = Path(root)
        self.ttl = ttl_hours * 3600

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.root / f"{key}.parquet", self.root / f"{key}.json"

    def get(self, *parts) -> tuple[pd.DataFrame, dict] | None:
        key = _key(*parts)
        p, m = self._paths(key)
        if not (p.exists() and m.exists()):
            return None
        try:
            meta = json.loads(m.read_text())
            if time.time() - meta.get("_cached_epoch", 0) > self.ttl:
                return None
            return pd.read_parquet(p), meta
        except Exception as exc:  # corrupted cache must never crash the app
            log.warning("Ignoring unreadable cache entry %s: %s", key, exc)
            return None

    def set(self, df: pd.DataFrame, meta: dict, *parts) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            key = _key(*parts)
            p, m = self._paths(key)
            out = df.copy()
            out.columns = [str(c) for c in out.columns]
            out.to_parquet(p)
            meta = dict(meta, _cached_epoch=time.time())
            m.write_text(json.dumps(meta, default=str))
        except Exception as exc:
            log.warning("Cache write failed (non-fatal): %s", exc)

    def clear(self) -> int:
        n = 0
        if self.root.exists():
            for f in self.root.glob("*"):
                if f.suffix in {".parquet", ".json"}:
                    f.unlink(missing_ok=True)
                    n += 1
        return n

"""Simple JSON file cache for agent results.

Caching avoids redundant LLM API calls when re-running backtests on the
same ticker/date combinations. Each entry is stored as a separate JSON file
under `.cache/<ticker>_<date>.json`.
"""

import json
from pathlib import Path
from datetime import datetime, timezone


class JSONCache:
    def __init__(self, cache_dir: str = ".cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, ticker: str, date: str) -> Path:
        return self.cache_dir / f"{ticker}_{date}.json"

    def get(self, ticker: str, date: str) -> dict | None:
        p = self._path(ticker, date)
        if p.exists():
            return json.loads(p.read_text())
        return None

    def set(self, ticker: str, date: str, data: dict) -> None:
        entry = {
            **data,
            "cached_at": datetime.now(timezone.utc).isoformat(),
        }
        self._path(ticker, date).write_text(json.dumps(entry, indent=2))

    def clear(self, ticker: str | None = None) -> int:
        """Delete cache entries. Pass ticker to clear only that ticker."""
        pattern = f"{ticker}_*.json" if ticker else "*.json"
        removed = 0
        for p in self.cache_dir.glob(pattern):
            p.unlink()
            removed += 1
        return removed

"""Small HTTP client: retries, per-host throttling, optional on-disk cache.

Only cache responses that can no longer change (finished games, settled
markets). Live data must always be fetched with cache=False.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from urllib.parse import urlencode, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PMLIVE_DATA", ROOT / "data"))

# Seconds between requests to the same host. Conservative defaults; the
# public endpoints all rate limit and will 429 if hammered.
DEFAULT_MIN_INTERVAL = {
    "api.elections.kalshi.com": 0.11,
    "gamma-api.polymarket.com": 0.12,
    "clob.polymarket.com": 0.08,
    "data-api.polymarket.com": 0.12,
    "site.api.espn.com": 0.10,
}


class Client:
    def __init__(self, cache_dir: Path | None = None, min_interval: dict | None = None):
        s = requests.Session()
        retry = Retry(
            total=8,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
        )
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=32))
        s.headers["User-Agent"] = "pmlive-research/0.1"
        self.s = s
        self.cache_dir = Path(cache_dir or DATA_DIR / "raw" / "http_cache")
        self.min_interval = {**DEFAULT_MIN_INTERVAL, **(min_interval or {})}
        self._next_ok: dict[str, float] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _full_url(url: str, params: dict | None) -> str:
        if not params:
            return url
        items = sorted((k, v) for k, v in params.items() if v is not None)
        return url + "?" + urlencode(items)

    def _cache_path(self, full_url: str) -> Path:
        h = hashlib.sha256(full_url.encode()).hexdigest()
        return self.cache_dir / urlparse(full_url).netloc / h[:2] / f"{h}.json.gz"

    def _throttle(self, host: str) -> None:
        gap = self.min_interval.get(host, 0.1)
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_ok.get(host, 0.0))
            self._next_ok[host] = start + gap
        if start > now:
            time.sleep(start - now)

    def get(self, url: str, params: dict | None = None, cache: bool = False):
        """GET JSON. Returns None on 404. Raises on other errors."""
        full = self._full_url(url, params)
        path = self._cache_path(full) if cache else None
        if path is not None and path.exists():
            return json.loads(gzip.decompress(path.read_bytes()))
        self._throttle(urlparse(url).netloc)
        r = self.s.get(full, timeout=30)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(data).encode()))
            tmp.replace(path)
        return data


_default: Client | None = None


def client() -> Client:
    global _default
    if _default is None:
        _default = Client()
    return _default

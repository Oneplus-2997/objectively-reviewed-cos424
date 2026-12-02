"""Small cached JSON client for ReccoBeats; Python 3.10 standard library only."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_URL = "https://api.reccobeats.com/v1"


class ApiError(OSError):
    pass


class ReccoBeatsClient:
    def __init__(self, cache_dir, *, delay=1.0, timeout=30.0, retries=2, refresh=False, offline=False):
        if delay < 0 or timeout <= 0 or retries < 0:
            raise ValueError("invalid delay, timeout, or retry count")
        self.cache_dir = Path(cache_dir)
        self.delay, self.timeout, self.retries = delay, timeout, retries
        self.refresh, self.offline = refresh, offline
        self.last_request = None

    def get(self, path, **params):
        if not path.startswith("/") or ":" in path or ".." in path:
            raise ValueError("expected an API-relative path")
        url = BASE_URL + path + ("?" + urlencode(sorted(params.items())) if params else "")
        cache = self.cache_dir / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        if cache.exists() and (self.offline or not self.refresh):
            return json.loads(cache.read_text(encoding="utf-8"))["response"]
        if self.offline:
            raise ApiError(f"offline cache miss: {url}")
        for attempt in range(self.retries + 1):
            if self.last_request is not None:
                time.sleep(max(0, self.delay - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            request = Request(url, headers={"Accept": "application/json", "User-Agent": "AlbumFeatureResearch/1.0"})
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    value = json.load(response)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_suffix(".tmp")
                temporary.write_text(json.dumps({
                    "url": url, "retrieved_at": datetime.now(timezone.utc).isoformat(), "response": value,
                }, ensure_ascii=False), encoding="utf-8")
                temporary.replace(cache)
                return value
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt == self.retries:
                    raise ApiError(f"HTTP {exc.code}: {url}") from exc
                wait = 2 ** attempt
                header = exc.headers.get("Retry-After") if exc.headers else None
                if header:
                    try:
                        wait = float(header)
                    except ValueError:
                        try:
                            wait = (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()
                        except (TypeError, ValueError):
                            pass
                if wait > 60:
                    raise ApiError(f"server requests a {wait:.0f}s wait; resume later: {url}") from exc
                time.sleep(max(0, wait))
            except (URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.retries:
                    raise ApiError(f"request failed: {url}: {exc}") from exc
                time.sleep(2 ** attempt)
        raise ApiError(f"request failed: {url}")

    def pages(self, path, *, max_pages=None, **params):
        """Return all available objects and whether every result page was read."""
        items, seen = [], set()
        page = 0
        while True:
            response = self.get(path, page=page, size=40, **params)
            if not isinstance(response, dict) or not isinstance(response.get("content"), list):
                raise ApiError(f"unexpected paginated response: {path}")
            block = response["content"]
            fingerprint = tuple(item.get("id") for item in block)
            if block and fingerprint in seen:
                raise ApiError(f"repeated result page: {path}")
            seen.add(fingerprint)
            items.extend(block)
            total_pages = response.get("totalPages")
            total = response.get("totalElements")
            if total_pages is None and total is None:
                raise ApiError(f"pagination metadata missing: {path}")
            if not block or (total_pages is not None and page + 1 >= int(total_pages)) or (
                total is not None and len(items) >= int(total)
            ):
                return items, total is None or len(items) == int(total)
            page += 1
            if max_pages is not None and page >= max_pages:
                return items, False

import logging
import re
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

USER_AGENT = "cbc-forecast (+https://github.com/lizmstanley/cbc-forecast)"
REQUEST_TIMEOUT_S = 30.0


class Fetcher(Protocol):
    def get_bytes(self, url: str) -> bytes: ...


class PoliteDownloader:
    """Downloads over HTTPS, waiting at least `min_interval_s` between requests."""

    def __init__(
        self,
        min_interval_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_interval_s = min_interval_s
        self._clock = clock
        self._sleep = sleep
        self._last_request_at: float | None = None

    def __call__(self, url: str) -> bytes:
        if urlsplit(url).scheme != "https":
            raise ValueError(f"fetch: only https URLs are fetched, got {url!r}")
        self._wait_for_turn()
        logger.info("fetching %s", url)
        # S310: the scheme is checked above, so no file: or custom scheme reaches urlopen.
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:  # noqa: S310
                body: bytes = response.read()
        finally:
            self._last_request_at = self._clock()
        return body

    def _wait_for_turn(self) -> None:
        if self._last_request_at is None:
            return
        remaining = self._min_interval_s - (self._clock() - self._last_request_at)
        if remaining > 0:
            self._sleep(remaining)


class CachedFetcher:
    """Reads each URL from the on-disk cache, downloading and saving it on a miss."""

    def __init__(self, cache_dir: Path, download: Callable[[str], bytes]) -> None:
        self._cache_dir = cache_dir
        self._download = download

    def get_bytes(self, url: str) -> bytes:
        path = self._cache_dir / cache_file_name(url)
        if not path.exists():
            body = self._download(url)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f"{path.name}.partial")
            partial.write_bytes(body)
            partial.replace(path)
        return path.read_bytes()


def cache_file_name(url: str) -> str:
    """One flat file name per URL, readable and safe on any file system."""
    parts = urlsplit(url)
    return re.sub(r"[^A-Za-z0-9.=-]+", "_", f"{parts.netloc}/{parts.path}?{parts.query}")

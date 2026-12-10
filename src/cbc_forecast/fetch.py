import hashlib
import http.client
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

# File systems allow 255 bytes, less the suffix of a download in progress.
MAX_NAME_LENGTH = 240
HASH_LENGTH = 16

logger = logging.getLogger(__name__)

USER_AGENT = "cbc-forecast (+https://github.com/lizmstanley/cbc-forecast)"
REQUEST_TIMEOUT_S = 30.0
RETRY_STATUSES = frozenset({429, 503})
MAX_ATTEMPTS = 6
FIRST_BACKOFF_S = 5.0
MAX_BACKOFF_S = 120.0


class DownloadThrottledError(OSError):
    """The server kept answering 429 or 503 through every allowed attempt."""

    def __init__(self, url: str, attempts: int, status: int) -> None:
        super().__init__(f"fetch: {url} still answered HTTP {status} after {attempts} attempts")
        self.url = url
        self.attempts = attempts
        self.status = status


class Fetcher(Protocol):
    def get_bytes(self, url: str) -> bytes: ...


class PoliteDownloader:
    """Downloads over HTTPS, waiting at least `min_interval_s` between requests.

    Retries 429 and 503 with backoff.

    @param secret_headers: sent only to the URL asked for, never to a redirect target, and
        never logged.
    """

    def __init__(
        self,
        min_interval_s: float = 1.0,
        timeout_s: float = REQUEST_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        secret_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._secret_headers = dict(secret_headers or {})
        self._min_interval_s = min_interval_s
        self._timeout_s = timeout_s
        self._clock = clock
        self._sleep = sleep
        self._last_request_at: float | None = None

    def __call__(self, url: str) -> bytes:
        if urlsplit(url).scheme != "https":
            raise ValueError(f"fetch: only https URLs are fetched, got {url!r}")
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return self._get(url)
            except urllib.error.HTTPError as err:
                if err.code not in RETRY_STATUSES:
                    raise
                err.close()
                if attempt == MAX_ATTEMPTS:
                    raise DownloadThrottledError(url, attempt, err.code) from err
                wait = _retry_wait_s(err, attempt)
                logger.warning(
                    "HTTP %d from %s; waiting %.0f s before attempt %d of %d",
                    err.code,
                    url,
                    wait,
                    attempt + 1,
                    MAX_ATTEMPTS,
                )
                self._sleep(wait)
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _get(self, url: str) -> bytes:
        self._wait_for_turn()
        logger.info("fetching %s", url)
        # S310: the scheme is checked above, so no file: or custom scheme reaches urlopen.
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
        for name, value in self._secret_headers.items():
            request.add_unredirected_header(name, value)
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:  # noqa: S310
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


def _retry_wait_s(err: urllib.error.HTTPError, attempt: int) -> float:
    """Seconds from a numeric Retry-After, else doubling backoff; capped either way."""
    retry_after = (err.headers.get("Retry-After") or "").strip() if err.headers else ""
    wait = float(retry_after) if retry_after.isdigit() else FIRST_BACKOFF_S * 2 ** (attempt - 1)
    return min(wait, MAX_BACKOFF_S)


def retrying(
    download: Callable[[str], bytes],
    attempts: int,
    wait_s: float,
    retry_on: tuple[type[Exception], ...] = (),
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[str], bytes]:
    """Wraps `download` to try again, `wait_s` times the attempt number apart, on a 5xx
    response, a network error, a cut-off body, or one of `retry_on`.

    @raises: the last attempt's error; any error at once when it is not transient.
    """
    retryable: tuple[type[Exception], ...] = (OSError, http.client.HTTPException, *retry_on)

    def download_with_retries(url: str) -> bytes:
        for attempt in range(1, attempts):
            try:
                return download(url)
            except retryable as err:
                if not _is_transient(err):
                    raise
                logger.warning("attempt %d failed for %s: %s; retrying", attempt, url, err)
                sleep(wait_s * attempt)
        return download(url)

    return download_with_retries


def _is_transient(err: Exception) -> bool:
    if isinstance(err, DownloadThrottledError):
        # PoliteDownloader already spent its own retries on it.
        return False
    return not isinstance(err, urllib.error.HTTPError) or err.code >= 500


class CachedFetcher:
    """Reads each URL from the on-disk cache, downloading it on a miss.

    @param is_refreshed: download again even when a saved copy exists, for a source that adds
        data to the same URL.
    @param keep: whether a download is saved; one it rejects is downloaded again next time.
    """

    def __init__(
        self,
        cache_dir: Path,
        download: Callable[[str], bytes],
        file_name: Callable[[str], str] | None = None,
        is_refreshed: bool = False,
        keep: Callable[[bytes], bool] = lambda _body: True,
    ) -> None:
        self._cache_dir = cache_dir
        self._download = download
        self._file_name = file_name or cache_file_name
        self._is_refreshed = is_refreshed
        self._keep = keep

    def get_bytes(self, url: str) -> bytes:
        path = self._cache_dir / self._file_name(url)
        if path.exists() and not self._is_refreshed:
            return path.read_bytes()
        body = self._download(url)
        if self._keep(body):
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(f"{path.name}.partial")
            partial.write_bytes(body)
            partial.replace(path)
        return body


def cache_file_name(url: str) -> str:
    """One flat file name per URL, readable and safe on any file system. A name past
    `MAX_NAME_LENGTH` keeps its start and ends in a hash of the whole URL."""
    parts = urlsplit(url)
    name = re.sub(r"[^A-Za-z0-9.=-]+", "_", f"{parts.netloc}/{parts.path}?{parts.query}")
    if len(name) <= MAX_NAME_LENGTH:
        return name
    digest = hashlib.sha256(url.encode()).hexdigest()[:HASH_LENGTH]
    return f"{name[: MAX_NAME_LENGTH - HASH_LENGTH - 1]}_{digest}"

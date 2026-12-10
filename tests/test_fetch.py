import http.client
import io
import re
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

from cbc_forecast.fetch import (
    MAX_NAME_LENGTH,
    USER_AGENT,
    CachedFetcher,
    DownloadThrottledError,
    PoliteDownloader,
    cache_file_name,
)

URL = "https://moumn.org/CBC/count_data.php?cid=157&cy=126"


def test_cached_page_is_downloaded_once(tmp_path: Path) -> None:
    downloads: list[str] = []

    def download(url: str) -> bytes:
        downloads.append(url)
        return "Gadwall – count week".encode()

    first = CachedFetcher(tmp_path, download).get_bytes(URL)
    second = CachedFetcher(tmp_path, download).get_bytes(URL)

    assert downloads == [URL]
    assert first == second == "Gadwall – count week".encode()
    assert [p.name for p in tmp_path.iterdir()] == ["moumn.org_CBC_count_data.php_cid=157_cy=126"]


def test_refreshed_fetcher_downloads_again_and_saves_the_new_copy(tmp_path: Path) -> None:
    bodies = iter([b"first", b"second"])

    def download(url: str) -> bytes:
        return next(bodies)

    CachedFetcher(tmp_path, download).get_bytes(URL)
    refreshed = CachedFetcher(tmp_path, download, is_refreshed=True).get_bytes(URL)
    cached = CachedFetcher(tmp_path, download).get_bytes(URL)

    assert (refreshed, cached) == (b"second", b"second")


def test_download_the_keep_rule_rejects_is_not_saved_and_is_downloaded_again(
    tmp_path: Path,
) -> None:
    bodies = iter([b"provisional", b"approved", b"never asked for"])
    downloads: list[str] = []

    def download(url: str) -> bytes:
        downloads.append(url)
        return next(bodies)

    fetcher = CachedFetcher(tmp_path, download, keep=lambda body: body == b"approved")
    bodies_read = [fetcher.get_bytes(URL) for _ in range(3)]

    assert bodies_read == [b"provisional", b"approved", b"approved"]
    assert downloads == [URL, URL]


class FakeResponse:
    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return b"page"


def test_downloader_spaces_requests_at_least_the_interval_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    sleeps: list[float] = []
    user_agents: list[str | None] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> FakeResponse:
        user_agents.append(request.get_header("User-agent"))
        return FakeResponse()

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    downloader = PoliteDownloader(min_interval_s=1.0, clock=lambda: now[0], sleep=sleep)

    downloader(URL)
    now[0] += 0.25
    downloader(URL)
    now[0] += 3.0
    downloader(URL)

    assert sleeps == [0.75]
    assert user_agents == [USER_AGENT] * 3


def test_secret_headers_go_to_the_url_asked_for_and_not_to_a_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[urllib.request.Request] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> FakeResponse:
        requests.append(request)
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    PoliteDownloader(secret_headers={"X-Key": "made-up"})(URL)
    redirected = urllib.request.HTTPRedirectHandler().redirect_request(
        requests[0],
        io.BytesIO(),
        302,
        "Found",
        http.client.HTTPMessage(),
        "https://example.com/elsewhere",
    )

    assert requests[0].get_header("X-key") == "made-up"
    assert redirected is not None
    assert redirected.get_header("X-key") is None
    assert redirected.get_header("User-agent") == USER_AGENT


def test_downloader_refuses_non_https_urls() -> None:
    with pytest.raises(ValueError, match="only https"):
        PoliteDownloader()("file:///etc/passwd")


def http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(URL, code, "refused", headers, None)


def fake_downloader(
    monkeypatch: pytest.MonkeyPatch, errors: list[urllib.error.HTTPError]
) -> tuple[PoliteDownloader, list[float], list[str]]:
    """A downloader whose requests raise `errors` in order, then succeed."""
    now = [100.0]
    sleeps: list[float] = []
    requests: list[str] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> FakeResponse:
        requests.append(request.full_url)
        if errors:
            raise errors.pop(0)
        return FakeResponse()

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    downloader = PoliteDownloader(min_interval_s=2.0, clock=lambda: now[0], sleep=sleep)
    return downloader, sleeps, requests


def test_downloader_backs_off_and_retries_when_throttled(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    downloader, sleeps, requests = fake_downloader(
        monkeypatch, [http_error(429), http_error(503), http_error(429)]
    )

    assert downloader(URL) == b"page"
    assert sleeps == [5.0, 10.0, 20.0]
    assert len(requests) == 4
    waits = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert waits[0] == f"HTTP 429 from {URL}; waiting 5 s before attempt 2 of 6"
    assert len(waits) == 3


def test_downloader_waits_as_long_as_retry_after_asks_up_to_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloader, sleeps, _ = fake_downloader(
        monkeypatch, [http_error(429, retry_after="30"), http_error(429, retry_after="900")]
    )

    downloader(URL)

    assert sleeps == [30.0, 120.0]


def test_downloader_gives_up_after_six_throttled_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    downloader, sleeps, requests = fake_downloader(monkeypatch, [http_error(429)] * 7)

    with pytest.raises(DownloadThrottledError, match=re.escape(URL)) as raised:
        downloader(URL)

    assert sleeps == [5.0, 10.0, 20.0, 40.0, 80.0]
    assert len(requests) == 6
    assert (raised.value.url, raised.value.attempts, raised.value.status) == (URL, 6, 429)
    assert isinstance(raised.value.__cause__, urllib.error.HTTPError)


@pytest.mark.parametrize("code", [404, 500], ids=["not-found", "server-error"])
def test_downloader_does_not_retry_other_http_errors(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    downloader, sleeps, requests = fake_downloader(monkeypatch, [http_error(code)])

    with pytest.raises(urllib.error.HTTPError, match=str(code)):
        downloader(URL)

    assert sleeps == []
    assert len(requests) == 1


def test_a_long_url_gets_a_short_name_that_differs_by_its_end() -> None:
    base = "https://example.org/asos.py?" + "&".join(f"data=field{i}" for i in range(40))
    first, second = cache_file_name(base + "&sts=1945"), cache_file_name(base + "&sts=1946")

    assert len(first) == MAX_NAME_LENGTH
    assert first.startswith("example.org_asos.py_data=field0_")
    assert first != second


def test_a_short_url_keeps_its_readable_name() -> None:
    assert cache_file_name("https://example.org/a?b=1") == "example.org_a_b=1"

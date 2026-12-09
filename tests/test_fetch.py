import urllib.request
from pathlib import Path

import pytest

from cbc_forecast.fetch import USER_AGENT, CachedFetcher, PoliteDownloader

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


def test_downloader_refuses_non_https_urls() -> None:
    with pytest.raises(ValueError, match="only https"):
        PoliteDownloader()("file:///etc/passwd")

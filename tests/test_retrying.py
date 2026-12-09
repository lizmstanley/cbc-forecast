import email.message
import urllib.error

import pytest

from cbc_forecast.fetch import DownloadThrottledError, retrying

URL = "https://example.test/coverage"


class FlakyDownload:
    """Raises each queued error in turn, then returns the body."""

    def __init__(self, errors: list[Exception]) -> None:
        self._errors = errors
        self.calls = 0

    def __call__(self, url: str) -> bytes:
        self.calls += 1
        if self._errors:
            raise self._errors.pop(0)
        return b"body"


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(URL, code, "error", email.message.Message(), None)


def test_retrying_waits_longer_after_each_transient_failure() -> None:
    download = FlakyDownload([_http_error(503), TimeoutError("read timed out")])
    waits: list[float] = []

    body = retrying(download, attempts=3, wait_s=10.0, sleep=waits.append)(URL)

    assert body == b"body"
    assert waits == [10.0, 20.0]


def test_retrying_raises_the_last_error_once_attempts_are_spent() -> None:
    download = FlakyDownload([TimeoutError("1"), TimeoutError("2"), TimeoutError("3")])

    with pytest.raises(TimeoutError, match="3"):
        retrying(download, attempts=3, wait_s=0.0, sleep=lambda _: None)(URL)
    assert download.calls == 3


def test_retrying_does_not_retry_a_client_error() -> None:
    download = FlakyDownload([_http_error(404)])

    with pytest.raises(urllib.error.HTTPError):
        retrying(download, attempts=3, wait_s=0.0, sleep=lambda _: None)(URL)
    assert download.calls == 1


def test_retrying_retries_an_error_the_caller_names() -> None:
    download = FlakyDownload([LookupError("cut off")])

    body = retrying(
        download, attempts=2, wait_s=0.0, retry_on=(LookupError,), sleep=lambda _: None
    )(URL)

    assert body == b"body"
    assert download.calls == 2


def test_retrying_does_not_retry_a_download_already_throttled_out() -> None:
    download = FlakyDownload([DownloadThrottledError(URL, attempts=6, status=503)])

    with pytest.raises(DownloadThrottledError):
        retrying(download, attempts=3, wait_s=0.0, sleep=lambda _: None)(URL)
    assert download.calls == 1

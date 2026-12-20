"""Download script tests with a fake fetcher: no network, no mocking library."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import pytest

from credit_agreement_rag.corpus import load_lock, load_manifest, sha256_bytes
from credit_agreement_rag.download import (
    DownloadError,
    RateLimiter,
    check_response,
    download_corpus,
    fetch_with_retry,
    run,
)
from credit_agreement_rag.models import FetchResponse, ManifestEntry

FAKE_AGENT = "credit-agreement-rag-tests/0.1 test@example.com"


def _html(title: str) -> bytes:
    filler = "<p>" + ("Lorem ipsum dolor sit amet. " * 40) + "</p>"
    return f"<html><body><h1>{title}</h1>{filler * 10}</body></html>".encode()


def _entry(doc_id: str = "a01", expect: str = "first amendment") -> ManifestEntry:
    return ManifestEntry(
        id=doc_id,
        title="First Amendment",
        doc_date=date(2021, 9, 30),
        accession="0000709283-21-000071",
        filename=f"{doc_id}.htm",
        expect_text=expect,
    )


def _ok(body: bytes) -> FetchResponse:
    return FetchResponse(status=200, headers={"content-type": "text/html"}, body=body)


class FakeFetcher:
    """Returns queued responses per URL and records every call."""

    def __init__(self, responses: dict[str, list[FetchResponse]]) -> None:
        self.responses = responses
        self.calls: list[tuple[str, dict[str, str]]] = []

    async def get(self, url: str, headers: Mapping[str, str]) -> FetchResponse:
        self.calls.append((url, dict(headers)))
        queue = self.responses[url]
        return queue.pop(0) if len(queue) > 1 else queue[0]


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


async def _download(
    entries: list[ManifestEntry],
    fetcher: FakeFetcher,
    tmp_path: Path,
    clock: FakeClock,
    *,
    force: bool = False,
):
    return await download_corpus(
        entries,
        fetcher,
        raw_dir=tmp_path / "raw",
        lock_path=tmp_path / "lock.json",
        user_agent=FAKE_AGENT,
        force=force,
        sleep=clock.sleep,
    )


# --- manifest -----------------------------------------------------------------------


def test_manifest_has_all_19_filings() -> None:
    entries = load_manifest(Path("corpus/documents.toml"))
    assert len(entries) == 19
    ids = [e.id for e in entries]
    assert ids[0] == "base" and ids[-1] == "a16"
    assert {"waiver", "agency"} <= set(ids)
    assert [e.id for e in entries if e.has_conformed_copy] == ["a03", "a04", "a10", "a15", "a16"]
    assert all(e.expect_text for e in entries)
    dates = [e.doc_date for e in entries]
    assert dates == sorted(dates)


# --- settings -----------------------------------------------------------------------


def test_missing_user_agent_exits_with_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("EDGAR_USER_AGENT", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    code = run(["--manifest", str(Path(__file__).parents[1] / "corpus/documents.toml")])
    assert code == 2
    assert "EDGAR_USER_AGENT is not set" in capsys.readouterr().err


# --- rate limiting and retries --------------------------------------------------------


async def test_rate_limiter_spaces_requests() -> None:
    clock = FakeClock()
    limiter = RateLimiter(5.0, clock=clock, sleep=clock.sleep)
    starts = []
    for _ in range(4):
        await limiter.wait()
        starts.append(clock.t)
    assert starts == pytest.approx([0.0, 0.2, 0.4, 0.6])


async def test_retry_on_429_then_success() -> None:
    entry = _entry()
    body = _html("First Amendment")
    fetcher = FakeFetcher({entry.url: [FetchResponse(status=429, headers={}, body=b""), _ok(body)]})
    clock = FakeClock()
    limiter = RateLimiter(1000.0, clock=clock, sleep=clock.sleep)
    resp = await fetch_with_retry(fetcher, entry.url, {}, limiter, sleep=clock.sleep)
    assert resp.status == 200
    assert len(fetcher.calls) == 2
    assert 1.0 in clock.sleeps  # first backoff


async def test_retry_gives_up_after_three_retries() -> None:
    entry = _entry()
    fetcher = FakeFetcher({entry.url: [FetchResponse(status=503, headers={}, body=b"")]})
    clock = FakeClock()
    limiter = RateLimiter(1000.0, clock=clock, sleep=clock.sleep)
    resp = await fetch_with_retry(fetcher, entry.url, {}, limiter, sleep=clock.sleep)
    assert resp.status == 503
    assert len(fetcher.calls) == 4  # first try plus three retries
    backoffs = [s for s in clock.sleeps if s >= 1.0]
    assert backoffs == [1.0, 2.0, 4.0]


async def test_no_retry_on_404() -> None:
    entry = _entry()
    fetcher = FakeFetcher({entry.url: [FetchResponse(status=404, headers={}, body=b"")]})
    clock = FakeClock()
    limiter = RateLimiter(1000.0, clock=clock, sleep=clock.sleep)
    resp = await fetch_with_retry(fetcher, entry.url, {}, limiter, sleep=clock.sleep)
    assert resp.status == 404
    assert len(fetcher.calls) == 1


# --- response checks -----------------------------------------------------------------


def test_check_accepts_right_exhibit() -> None:
    check_response(_entry(), _ok(_html("FIRST&nbsp;AMENDMENT TO TERM LOAN")))


@pytest.mark.parametrize(
    ("resp", "reason"),
    [
        (FetchResponse(status=403, headers={}, body=b""), "HTTP 403"),
        (
            FetchResponse(status=200, headers={"content-type": "application/pdf"}, body=b"x"),
            "expected HTML",
        ),
        (_ok(b"<html>First Amendment</html>"), "at least 10 KB"),
        (_ok(_html("Second Amendment")), "expect_text"),
    ],
)
def test_check_rejects_bad_responses(resp: FetchResponse, reason: str) -> None:
    with pytest.raises(DownloadError) as exc:
        check_response(_entry(), resp)
    assert exc.value.doc_id == "a01"
    assert reason in exc.value.reason


# --- whole download -------------------------------------------------------------------


async def test_download_saves_files_and_lock(tmp_path: Path) -> None:
    entries = [_entry("a01"), _entry("a02", expect="second amendment")]
    bodies = {"a01": _html("First Amendment"), "a02": _html("Second Amendment")}
    fetcher = FakeFetcher({e.url: [_ok(bodies[e.id])] for e in entries})
    clock = FakeClock()
    lock_path = tmp_path / "manifest.lock.json"
    report = await download_corpus(
        entries,
        fetcher,
        raw_dir=tmp_path / "raw",
        lock_path=lock_path,
        user_agent=FAKE_AGENT,
        limiter=RateLimiter(1000.0, clock=clock, sleep=clock.sleep),
        sleep=clock.sleep,
        now=lambda: "2026-12-19T22:00:00+00:00",
    )
    assert report.fetched == ["a01", "a02"]
    assert (tmp_path / "raw/a01.htm").read_bytes() == bodies["a01"]
    assert all(h["User-Agent"] == FAKE_AGENT for _, h in fetcher.calls)
    lock = json.loads(lock_path.read_text())
    assert lock["documents"]["a02"]["sha256"] == sha256_bytes(bodies["a02"])
    assert lock["documents"]["a02"]["bytes"] == len(bodies["a02"])


async def test_rerun_skips_matching_files_and_force_refetches(tmp_path: Path) -> None:
    entry = _entry()
    body = _html("First Amendment")
    clock = FakeClock()
    first = FakeFetcher({entry.url: [_ok(body)]})
    await _download([entry], first, tmp_path, clock)
    second = FakeFetcher({entry.url: [_ok(body)]})
    report = await _download([entry], second, tmp_path, clock)
    assert report.skipped == ["a01"] and second.calls == []
    forced = FakeFetcher({entry.url: [_ok(body)]})
    report = await _download([entry], forced, tmp_path, clock, force=True)
    assert report.fetched == ["a01"] and len(forced.calls) == 1


async def test_changed_file_is_refetched(tmp_path: Path) -> None:
    entry = _entry()
    body = _html("First Amendment")
    clock = FakeClock()
    await _download([entry], FakeFetcher({entry.url: [_ok(body)]}), tmp_path, clock)
    (tmp_path / "raw/a01.htm").write_bytes(b"tampered")
    again = FakeFetcher({entry.url: [_ok(body)]})
    report = await _download([entry], again, tmp_path, clock)
    assert report.fetched == ["a01"]
    assert load_lock(tmp_path / "lock.json").documents["a01"].sha256 == sha256_bytes(body)


async def test_failure_stops_run_and_names_document(tmp_path: Path) -> None:
    entries = [_entry("a01"), _entry("a07", expect="seventh amendment"), _entry("a08")]
    fetcher = FakeFetcher(
        {
            entries[0].url: [_ok(_html("First Amendment"))],
            entries[1].url: [_ok(_html("Annual Report on Form 10-K"))],
            entries[2].url: [_ok(_html("First Amendment"))],
        }
    )
    clock = FakeClock()
    with pytest.raises(DownloadError) as exc:
        await download_corpus(
            entries,
            fetcher,
            raw_dir=tmp_path / "raw",
            lock_path=tmp_path / "lock.json",
            user_agent=FAKE_AGENT,
            sleep=clock.sleep,
        )
    assert exc.value.doc_id == "a07"
    assert len(fetcher.calls) == 2  # stopped before a08
    assert list(load_lock(tmp_path / "lock.json").documents) == ["a01"]


def test_run_end_to_end_with_fake_fetcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "documents.toml"
    manifest.write_text(
        '[[documents]]\nid = "a01"\ntitle = "First Amendment"\ndoc_date = 2021-09-30\n'
        'accession = "0000709283-21-000071"\nfilename = "a01.htm"\n'
        'expect_text = "first amendment"\n'
    )
    monkeypatch.setenv("EDGAR_USER_AGENT", FAKE_AGENT)
    entry = load_manifest(manifest)[0]
    fetcher = FakeFetcher({entry.url: [_ok(_html("First Amendment"))]})
    code = run(
        [
            "--manifest",
            str(manifest),
            "--lock",
            str(tmp_path / "lock.json"),
            "--raw-dir",
            str(tmp_path / "raw"),
        ],
        fetcher=fetcher,
    )
    assert code == 0
    assert "Fetched 1" in capsys.readouterr().out

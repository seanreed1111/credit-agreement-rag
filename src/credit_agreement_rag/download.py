"""Download the 19 filings from SEC EDGAR into data/raw/, checking every file.

Sean runs this on his own machine (sec.gov refuses cloud workspaces). It uses one async
client, stays under SEC's fair-access limit, retries 429 and 5xx with backoff, checks each
response, saves data/raw/<id>.htm and records sha256s in corpus/manifest.lock.json.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx2
import structlog
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from credit_agreement_rag.corpus import (
    DEFAULT_LOCK,
    DEFAULT_MANIFEST,
    LockEntry,
    load_lock,
    load_manifest,
    save_lock,
    sha256_bytes,
    sha256_file,
)
from credit_agreement_rag.models import FetchResponse, ManifestEntry
from credit_agreement_rag.protocols import Fetcher
from credit_agreement_rag.textnorm import contains, html_visible_text

log = structlog.get_logger()

MIN_BYTES = 10 * 1024
MAX_RETRIES = 3
REQUESTS_PER_SECOND = 5.0  # SEC's fair-access limit is 10
USER_AGENT_HELP = (
    "EDGAR_USER_AGENT is not set. SEC asks for a descriptive User-Agent with contact details, "
    'for example: export EDGAR_USER_AGENT="credit-agreement-rag/0.1 Your Name you@example.com"'
)

Sleep = Callable[[float], Awaitable[None]]


class EdgarSettings(BaseSettings):
    """Reads EDGAR_USER_AGENT (no CRA_ prefix, no default)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    edgar_user_agent: str = Field(min_length=1)


class DownloadError(Exception):
    def __init__(self, doc_id: str, reason: str) -> None:
        super().__init__(f"{doc_id}: {reason}")
        self.doc_id = doc_id
        self.reason = reason


class RateLimiter:
    """Spaces request starts at least 1/rate seconds apart."""

    def __init__(
        self,
        rate_per_second: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._interval = 1.0 / rate_per_second
        self._clock = clock
        self._sleep = sleep
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = self._clock()
            if now < self._next:
                await self._sleep(self._next - now)
                now = self._next
            self._next = now + self._interval


class HttpxFetcher:
    """Fetcher backed by one shared httpx2.AsyncClient."""

    def __init__(self, client: httpx2.AsyncClient) -> None:
        self._client = client

    async def get(self, url: str, headers: Mapping[str, str]) -> FetchResponse:
        resp = await self._client.get(url, headers=dict(headers))
        return FetchResponse(
            status=resp.status_code,
            headers={k.lower(): v for k, v in resp.headers.items()},
            body=resp.content,
        )


def _retryable(status: int) -> bool:
    return status == 429 or 500 <= status < 600


async def fetch_with_retry(
    fetcher: Fetcher,
    url: str,
    headers: Mapping[str, str],
    limiter: RateLimiter,
    sleep: Sleep = asyncio.sleep,
    max_retries: int = MAX_RETRIES,
    base_delay: float = 1.0,
) -> FetchResponse:
    """GET with up to max_retries retries on 429 and 5xx, waiting 1 s, 2 s, 4 s, ..."""
    attempt = 0
    while True:
        await limiter.wait()
        resp = await fetcher.get(url, headers)
        if not _retryable(resp.status) or attempt >= max_retries:
            return resp
        delay = base_delay * 2**attempt
        log.warning("retrying", url=url, status=resp.status, delay_s=delay)
        await sleep(delay)
        attempt += 1


def check_response(entry: ManifestEntry, resp: FetchResponse) -> None:
    """Raise DownloadError unless the response looks like the right exhibit."""
    if resp.status != 200:
        raise DownloadError(entry.id, f"HTTP {resp.status} from {entry.url}")
    content_type = resp.headers.get("content-type", "")
    if "html" not in content_type.lower():
        raise DownloadError(entry.id, f"expected HTML, got content-type {content_type!r}")
    if len(resp.body) < MIN_BYTES:
        raise DownloadError(entry.id, f"only {len(resp.body)} bytes (expected at least 10 KB)")
    if not contains(html_visible_text(resp.body), entry.expect_text):
        raise DownloadError(entry.id, f"expect_text {entry.expect_text!r} not found in the file")


@dataclass
class DownloadReport:
    fetched: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def _now_utc() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


async def download_corpus(
    entries: Sequence[ManifestEntry],
    fetcher: Fetcher,
    *,
    raw_dir: Path,
    lock_path: Path,
    user_agent: str,
    force: bool = False,
    limiter: RateLimiter | None = None,
    sleep: Sleep = asyncio.sleep,
    now: Callable[[], str] = _now_utc,
) -> DownloadReport:
    """Fetch each entry in order. Stops at the first failure with a DownloadError."""
    limiter = limiter or RateLimiter(REQUESTS_PER_SECOND, sleep=sleep)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    raw_dir.mkdir(parents=True, exist_ok=True)
    lock = load_lock(lock_path)
    report = DownloadReport()
    for entry in entries:
        target = raw_dir / f"{entry.id}.htm"
        locked = lock.documents.get(entry.id)
        if (
            not force
            and locked is not None
            and target.exists()
            and sha256_file(target) == locked.sha256
        ):
            log.info("skip", doc_id=entry.id, reason="sha256 matches lock")
            report.skipped.append(entry.id)
            continue
        resp = await fetch_with_retry(fetcher, entry.url, headers, limiter, sleep=sleep)
        check_response(entry, resp)
        target.write_bytes(resp.body)
        lock.documents[entry.id] = LockEntry(
            filename=entry.filename,
            url=entry.url,
            sha256=sha256_bytes(resp.body),
            bytes=len(resp.body),
            fetched_at=now(),
        )
        save_lock(lock, lock_path)  # after each file, so a re-run resumes
        log.info("fetched", doc_id=entry.id, bytes=len(resp.body))
        report.fetched.append(entry.id)
    return report


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download the Quantum term loan filings from EDGAR.")
    p.add_argument("--force", action="store_true", help="refetch files that match the lock")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    return p.parse_args(argv)


def run(argv: Sequence[str] | None = None, fetcher: Fetcher | None = None) -> int:
    """Entry point for scripts/download_edgar.py. Returns a process exit code."""
    args = _parse_args(argv)
    try:
        settings = EdgarSettings()
    except ValidationError:
        print(USER_AGENT_HELP, file=sys.stderr)
        return 2
    entries = load_manifest(args.manifest)

    async def _download(f: Fetcher) -> DownloadReport:
        return await download_corpus(
            entries,
            f,
            raw_dir=args.raw_dir,
            lock_path=args.lock,
            user_agent=settings.edgar_user_agent,
            force=args.force,
        )

    async def _go() -> DownloadReport:
        if fetcher is not None:
            return await _download(fetcher)
        async with httpx2.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            return await _download(HttpxFetcher(client))

    try:
        report = asyncio.run(_go())
    except DownloadError as exc:
        print(f"Download stopped at {exc.doc_id}: {exc.reason}", file=sys.stderr)
        return 1
    print(
        f"Fetched {len(report.fetched)}, skipped {len(report.skipped)} "
        f"(already matching {args.lock}). Files are in {args.raw_dir}/."
    )
    return 0

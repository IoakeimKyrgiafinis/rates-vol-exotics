"""Shared, polite download helpers for the rvx market-data scripts (stdlib only).

Adapted from the download helper of the companion counterparty-credit-risk project; changes: REPO_ROOT / DATA_DIR point at this repo, the allowed
hosts are only files.erisfutures.com and pddata.dtcc.com (the DTCC and Eris sources of Phase 7), the User-Agent
is rvx-specific and import_ccr() is gone (the pipeline is stdlib only, no compiled binding).

Rules enforced for every downloader (as in the companion counterparty-credit-risk project):
  * only hosts in ALLOWED_HOSTS are ever contacted: the host of the initial URL *and* of every
    redirect target is checked before the request is made (HostNotAllowed otherwise);
  * a generic User-Agent, no cookies, no credentials;
  * at least MIN_DELAY_SECONDS between two requests of one process;
  * a file cache: a destination that already exists is not downloaded again (optionally unless
    it is older than max_age_hours).

API
  REPO_ROOT, DATA_DIR              pathlib.Path of the repo and of its gitignored data/ folder
  ALLOWED_HOSTS                    frozenset of host names
  HostNotAllowed(ValueError)       raised before any request to another host
  NotFound(Exception)              HTTP 404 (e.g. no Eris file for a holiday)
  check_url(url) -> url            validates scheme (https) and host, returns the url
  fetch_bytes(url) -> bytes        one GET (rate limited, redirects re-checked)
  fetch_to_file(url, dest, *, max_age_hours=None, force=False) -> (Path, bool downloaded)
"""
from __future__ import annotations

import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent  # python/rvx_data/ -> repo root
DATA_DIR = REPO_ROOT / "data"

USER_AGENT = "rvx-research-script/1.0"
MIN_DELAY_SECONDS = 1.0
TIMEOUT_SECONDS = 60

ALLOWED_HOSTS = frozenset(
    {
        "files.erisfutures.com",
        "pddata.dtcc.com",
    }
)


class HostNotAllowed(ValueError):
    """A URL points at a host outside ALLOWED_HOSTS."""


class NotFound(Exception):
    """HTTP 404 for a URL."""


def check_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        raise HostNotAllowed(f"Only https URLs are allowed, got: {url}")
    host = (parts.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise HostNotAllowed(f"Host '{host}' is not in ALLOWED_HOSTS: {url}")
    return url


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    """Re-check the host of every redirect target before it is followed."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(urllib.parse.urljoin(req.full_url, newurl))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_last_request = 0.0


def _wait_turn() -> None:
    global _last_request
    wait = MIN_DELAY_SECONDS - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()


def fetch_bytes(url: str) -> bytes:
    """GET url (host-checked, rate-limited). HTTP 404 raises NotFound; other errors propagate."""
    check_url(url)
    _wait_turn()
    opener = urllib.request.build_opener(_CheckedRedirects)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})  # FRED stalls requests without Accept
    try:
        with opener.open(req, timeout=TIMEOUT_SECONDS) as resp:
            check_url(resp.geturl())
            return resp.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise NotFound(url) from e
        raise


def fetch_to_file(url: str, dest, *, max_age_hours: float | None = None, force: bool = False):
    """Download url to dest unless it is already cached. Returns (dest Path, downloaded bool).

    A cached file is reused when it exists and (max_age_hours is None or younger than that).
    The file is written atomically (temp file, then rename) so a failed download leaves no
    half-written cache entry.
    """
    dest = Path(dest)
    check_url(url)  # fail on a bad host even when the cache would have answered
    if dest.exists() and not force:
        if max_age_hours is None or (time.time() - dest.stat().st_mtime) < max_age_hours * 3600:
            return dest, False
    data = fetch_bytes(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return dest, True

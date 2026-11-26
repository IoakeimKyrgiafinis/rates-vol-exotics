"""Download helper tests: host guard, redirects, cache, rate limit. Never touches the network."""
import os
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rvx_download as dl  # noqa: E402


class AllowedHosts(unittest.TestCase):
    def test_allowed_hosts_pass(self):
        for url in ("https://files.erisfutures.com/ftp/x.csv",
                    "https://pddata.dtcc.com/ppd/api/report/cumulative/cftc/x.zip"):
            self.assertEqual(dl.check_url(url), url)

    def test_other_hosts_and_schemes_rejected(self):
        for url in ("https://example.com/a", "https://files.erisfutures.com.evil.org/x",
                    "https://evilerisfutures.com/", "http://files.erisfutures.com/x",
                    "ftp://files.erisfutures.com/x", "https://pddata.dtcc.com.evil.org/x",
                    "https://dtcc.com/x", "not a url",
                    # hosts the companion project allowed but Phase 7 does not need
                    "https://erisfutures.com/", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=X",
                    "https://home.treasury.gov/resource-center/data.csv"):
            with self.assertRaises(dl.HostNotAllowed, msg=url):
                dl.check_url(url)

    def test_fetch_raises_before_any_request(self):
        with mock.patch.object(urllib.request, "build_opener", side_effect=AssertionError("network used")):
            with self.assertRaises(dl.HostNotAllowed):
                dl.fetch_bytes("https://example.com/data.csv")
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "x.csv"
            dest.write_text("cached")  # a cache hit must not hide a bad host
            with self.assertRaises(dl.HostNotAllowed):
                dl.fetch_to_file("https://example.com/data.csv", dest)

    def test_redirects_are_host_checked(self):
        handler = dl._CheckedRedirects()
        req = urllib.request.Request("https://files.erisfutures.com/ftp/a.csv")
        with self.assertRaises(dl.HostNotAllowed):
            handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.org/x.csv")
        with self.assertRaises(dl.HostNotAllowed):  # downgrade to http is refused too
            handler.redirect_request(req, None, 302, "Found", {}, "http://files.erisfutures.com/b.csv")
        ok = handler.redirect_request(req, None, 302, "Found", {}, "https://files.erisfutures.com/ftp/b.csv")  # same host
        self.assertEqual(ok.full_url, "https://files.erisfutures.com/ftp/b.csv")


class CacheAndRate(unittest.TestCase):
    def test_cache_skips_existing_file(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "sub" / "a.csv"
            with mock.patch.object(dl, "fetch_bytes", return_value=b"one") as fb:
                self.assertEqual(dl.fetch_to_file("https://files.erisfutures.com/ftp/a", dest), (dest, True))
                self.assertEqual(dl.fetch_to_file("https://files.erisfutures.com/ftp/a", dest), (dest, False))
                self.assertEqual(fb.call_count, 1)
                self.assertEqual(dest.read_bytes(), b"one")
                fb.return_value = b"two"
                self.assertEqual(dl.fetch_to_file("https://files.erisfutures.com/ftp/a", dest, force=True), (dest, True))
                self.assertEqual(dest.read_bytes(), b"two")
                self.assertFalse(list(dest.parent.glob("*.tmp")))

    def test_max_age_refreshes_old_files(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "a.csv"
            dest.write_text("old")
            with mock.patch.object(dl, "fetch_bytes", return_value=b"new") as fb:
                self.assertFalse(dl.fetch_to_file("https://files.erisfutures.com/ftp/a", dest, max_age_hours=1)[1])
                old = time.time() - 7200
                os.utime(dest, (old, old))
                self.assertTrue(dl.fetch_to_file("https://files.erisfutures.com/ftp/a", dest, max_age_hours=1)[1])
                self.assertEqual(fb.call_count, 1)

    def test_rate_limit_sleeps_between_requests(self):
        sleeps = []
        with mock.patch.object(dl.time, "sleep", side_effect=sleeps.append):
            dl._last_request = time.monotonic()
            dl._wait_turn()
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 0.5)
        self.assertLessEqual(sleeps[0], dl.MIN_DELAY_SECONDS)
        self.assertGreaterEqual(dl.MIN_DELAY_SECONDS, 1.0)

    def test_user_agent_is_generic(self):
        self.assertNotIn("python", dl.USER_AGENT.lower())


if __name__ == "__main__":
    unittest.main()

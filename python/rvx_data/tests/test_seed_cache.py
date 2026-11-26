"""seed_cache.py on temporary folders: copies matching files, skips existing, never writes the source."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import seed_cache as sc  # noqa: E402


def make_source(root: Path):
    (root / "eris").mkdir(parents=True)
    (root / "dtcc").mkdir()
    (root / "eris" / "Eris_20261120_EOD_DiscountFactors_SOFR.csv").write_text("eris-new")
    (root / "eris" / "Eris_Latest_EOD_DiscountFactors_SOFR.csv").write_text("latest")  # not a dated file
    (root / "eris" / "notes.txt").write_text("x")
    (root / "dtcc" / "CFTC_CUMULATIVE_RATES_2026_11_20.csv").write_text("csv")
    (root / "dtcc" / "CFTC_CUMULATIVE_RATES_2026_11_20.zip").write_text("zip")
    (root / "dtcc" / "CFTC_CUMULATIVE_RATES_2026_11_20.csv.tmp").write_text("tmp")
    (root / "fred").mkdir()
    (root / "fred" / "x.csv").write_text("other folder")


def listing(root: Path):
    return sorted(str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file())


class SeedCache(unittest.TestCase):
    def test_copies_only_matching_files_and_skips_existing(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "src", Path(td) / "dst"
            make_source(src)
            before = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
            (dst / "eris").mkdir(parents=True)
            (dst / "eris" / "Eris_20261120_EOD_DiscountFactors_SOFR.csv").write_text("already here")
            logs = []
            copied, skipped, missing = sc.seed(src, dst, log=logs.append)
            self.assertEqual(listing(dst), ["dtcc/CFTC_CUMULATIVE_RATES_2026_11_20.csv",
                                            "dtcc/CFTC_CUMULATIVE_RATES_2026_11_20.zip",
                                            "eris/Eris_20261120_EOD_DiscountFactors_SOFR.csv"])
            self.assertEqual((len(copied), len(skipped), missing), (2, 1, []))
            # an existing file is not overwritten
            self.assertEqual((dst / "eris" / "Eris_20261120_EOD_DiscountFactors_SOFR.csv").read_text(), "already here")
            self.assertEqual((dst / "dtcc" / "CFTC_CUMULATIVE_RATES_2026_11_20.zip").read_text(), "zip")
            # the source is untouched
            self.assertEqual({p: p.read_bytes() for p in src.rglob("*") if p.is_file()}, before)
            # a second run copies nothing
            copied2, skipped2, _ = sc.seed(src, dst, log=logs.append)
            self.assertEqual((len(copied2), len(skipped2)), (0, 3))

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "src", Path(td) / "dst"
            make_source(src)
            copied, _, _ = sc.seed(src, dst, dry_run=True, log=lambda *_: None)
            self.assertEqual(len(copied), 3)
            self.assertFalse(dst.exists())

    def test_main_requires_source(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as cm:
                sc.main([])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("--source", err.getvalue())

    def test_main_rejects_missing_or_identical_folders(self):
        with tempfile.TemporaryDirectory() as td:
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(sc.main(["--source", str(Path(td) / "nope"), "--dest", str(Path(td) / "d")]), 1)
                self.assertEqual(sc.main(["--source", td, "--dest", td]), 1)
            self.assertIn("not found", err.getvalue())
            self.assertIn("same folder", err.getvalue())


if __name__ == "__main__":
    unittest.main()
